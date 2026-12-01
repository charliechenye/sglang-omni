// SPDX-License-Identifier: Apache-2.0
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <torch/extension.h>
#include <vector>

#if CUDART_VERSION < 12080
#error "Conditional CodePredictor graphs require CUDA 12.8 or newer"
#endif

namespace {
constexpr int kRoundDepths = 14;
constexpr int kSwitchBodies = kRoundDepths;
constexpr int kTerminalDepth = 15;
constexpr int kReceiptColumns = 9;
constexpr int kMaxBatchSize = 64;

__global__ void validate_and_guard_feedback(int *state,
                                            const std::int64_t *ledger,
                                            const std::uint8_t *source,
                                            std::uint8_t *destination,
                                            int byte_count) {
  if (threadIdx.x == 0) {
    int depth = 1;
    int round_count = state[1];
    int accepted_total = 0;
    int committed_total = 0;
    bool valid = state[2] == 0 && state[0] == kTerminalDepth &&
                 round_count >= 1 && round_count <= kRoundDepths;

    for (int row_index = 0; row_index < kRoundDepths; ++row_index) {
      if (!valid) {
        break;
      }

      const auto *row = ledger + row_index * kReceiptColumns;
      if (row_index >= round_count) {
        for (int column = 0; column < kReceiptColumns; ++column) {
          valid = valid && row[column] == -1;
        }
        continue;
      }

      const int verify_width = min(4, kTerminalDepth - depth);
      const std::int64_t accepted_count = row[0];
      const std::int64_t active_count = row[1];
      const std::int64_t proposed_count = row[2];
      const std::int64_t committed_count = row[3];
      const std::int64_t bonus_count = row[4];
      const std::int64_t rejection_count = row[5];
      const std::int64_t target_count = row[6];
      const std::int64_t next_depth = row[7];
      const std::int64_t invalid_rows = row[8];
      const bool row_valid =
          invalid_rows == 0 && accepted_count <= proposed_count &&
          proposed_count == verify_width - 1 && target_count == verify_width &&
          committed_count >= 1 && committed_count <= verify_width &&
          accepted_count + 1 == committed_count &&
          next_depth == depth + committed_count &&
          next_depth <= kTerminalDepth &&
          active_count ==
              static_cast<std::int64_t>(next_depth < kTerminalDepth) &&
          bonus_count >= 0 && bonus_count <= 1 && rejection_count >= 0 &&
          rejection_count <= 1 &&
          rejection_count ==
              static_cast<std::int64_t>(accepted_count < proposed_count) &&
          bonus_count == static_cast<std::int64_t>(rejection_count == 0);
      if (!row_valid) {
        valid = false;
        break;
      }

      depth = static_cast<int>(next_depth);
      accepted_total += static_cast<int>(accepted_count);
      committed_total += static_cast<int>(committed_count);
    }
    valid = valid && depth == kTerminalDepth &&
            round_count + accepted_total == kTerminalDepth - 1 &&
            committed_total == kTerminalDepth - 1;
    if (!valid && state[2] == 0) {
      state[2] = 3;
    }
  }
  __syncthreads();

  const bool valid = state[2] == 0;
  for (int byte_index = threadIdx.x; byte_index < byte_count;
       byte_index += blockDim.x) {
    destination[byte_index] = valid ? source[byte_index] : 0;
  }
}

void check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorName(status) + ": " +
                             cudaGetErrorString(status));
  }
}

#define CUDA_CHECK(operation) check((operation), #operation)

struct ConditionalGraphController {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t executable = nullptr;

  ~ConditionalGraphController() {
    if (executable != nullptr) {
      cudaGraphExecDestroy(executable);
    }
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
    }
  }
};

__global__ void select_depth(cudaGraphConditionalHandle handle, int *state) {
  const int depth = state[0];
  const int round_index = state[1];
  if (state[2] != 0 || depth < 1 || depth >= kTerminalDepth ||
      round_index < 0 || round_index >= kRoundDepths) {
    if (state[2] == 0) {
      state[2] = 2;
    }
    cudaGraphSetConditional(handle, kRoundDepths);
  } else {
    cudaGraphSetConditional(handle, depth - 1);
  }
}

__global__ void continue_rounds(cudaGraphConditionalHandle handle, int *state) {
  const int depth = state[0];
  const int round_index = state[1];
  if (state[2] != 0 || depth == kTerminalDepth) {
    cudaGraphSetConditional(handle, 0);
  } else if (depth < 1 || depth > kTerminalDepth || round_index < 1 ||
             round_index >= kRoundDepths) {
    state[2] = 2;
    cudaGraphSetConditional(handle, 0);
  } else {
    cudaGraphSetConditional(handle, 1);
  }
}

__global__ void continue_batched_rounds(cudaGraphConditionalHandle handle,
                                        int *control_state,
                                        const int *row_state,
                                        const std::uint8_t *active_rows,
                                        int batch_size) {
  if (threadIdx.x == 0) {
    bool any_active = false;
    for (int row = 0; row < batch_size; ++row) {
      any_active = any_active || active_rows[row] != 0;
      if (row_state[row * 3 + 2] != 0 && control_state[1] == 0) {
        control_state[1] = row_state[row * 3 + 2];
      }
    }

    if (control_state[1] != 0) {
      cudaGraphSetConditional(handle, 0);
    } else if (control_state[0] >= kRoundDepths && any_active) {
      control_state[1] = 2;
      cudaGraphSetConditional(handle, 0);
    } else {
      cudaGraphSetConditional(handle, static_cast<int>(any_active));
    }
  }
}

__global__ void validate_and_guard_batched_feedback(
    const int *control_state, const int *row_state, const std::int64_t *ledger,
    const std::uint8_t *live_rows, const std::uint8_t *source,
    std::uint8_t *destination, int batch_size, int row_byte_count) {
  if (threadIdx.x == 0) {
    bool all_valid = control_state[1] == 0 && control_state[0] >= 1 &&
                     control_state[0] <= kRoundDepths;
    bool any_live = false;
    int maximum_round_count = 0;
    for (int row_index = 0; row_index < batch_size; ++row_index) {
      if (live_rows[row_index] == 0) {
        continue;
      }
      any_live = true;
      const int *state = row_state + row_index * 3;
      const int round_count = state[1];
      maximum_round_count = max(maximum_round_count, round_count);
      int depth = 1;
      int accepted_total = 0;
      int committed_total = 0;
      bool row_valid = state[2] == 0 && state[0] == kTerminalDepth &&
                       round_count >= 1 && round_count <= kRoundDepths;
      for (int round_index = 0; round_index < kRoundDepths; ++round_index) {
        const auto *record =
            ledger + (row_index * kRoundDepths + round_index) * kReceiptColumns;
        if (round_index >= round_count) {
          for (int column = 0; column < kReceiptColumns; ++column) {
            row_valid = row_valid && record[column] == -1;
          }
          continue;
        }

        const int proposal_count = min(3, kTerminalDepth - 1 - depth);
        const std::int64_t accepted_count = record[0];
        const std::int64_t active_count = record[1];
        const std::int64_t proposed_count = record[2];
        const std::int64_t committed_count = record[3];
        const std::int64_t bonus_count = record[4];
        const std::int64_t rejection_count = record[5];
        const std::int64_t target_count = record[6];
        const std::int64_t next_depth = record[7];
        const std::int64_t invalid_rows = record[8];
        const bool round_valid =
            invalid_rows == 0 && accepted_count <= proposed_count &&
            proposed_count == proposal_count &&
            target_count == proposal_count + 1 && committed_count >= 1 &&
            committed_count <= proposal_count + 1 &&
            accepted_count + 1 == committed_count &&
            next_depth == depth + committed_count &&
            next_depth <= kTerminalDepth &&
            active_count ==
                static_cast<std::int64_t>(next_depth < kTerminalDepth) &&
            bonus_count >= 0 && bonus_count <= 1 && rejection_count >= 0 &&
            rejection_count <= 1 &&
            rejection_count ==
                static_cast<std::int64_t>(accepted_count < proposed_count) &&
            bonus_count == static_cast<std::int64_t>(rejection_count == 0);
        row_valid = row_valid && round_valid;
        if (!round_valid) {
          break;
        }
        depth = static_cast<int>(next_depth);
        accepted_total += static_cast<int>(accepted_count);
        committed_total += static_cast<int>(committed_count);
      }
      row_valid = row_valid && depth == kTerminalDepth &&
                  round_count + accepted_total == kTerminalDepth - 1 &&
                  committed_total == kTerminalDepth - 1;
      all_valid = all_valid && row_valid;
    }
    all_valid = all_valid && any_live;
    all_valid = all_valid && control_state[0] == maximum_round_count;
    if (!all_valid && control_state[1] == 0) {
      control_state[1] = 3;
    }
  }
  __syncthreads();

  const bool valid = control_state[1] == 0;
  const int total_bytes = batch_size * row_byte_count;
  for (int byte_index = threadIdx.x; byte_index < total_bytes;
       byte_index += blockDim.x) {
    const int row_index = byte_index / row_byte_count;
    const bool copy_row = valid && live_rows[row_index] != 0;
    destination[byte_index] = copy_row ? source[byte_index] : 0;
  }
}

cudaGraphNode_t add_kernel(cudaGraph_t graph, cudaGraphNode_t dependency,
                           void *function, void **arguments) {
  cudaKernelNodeParams parameters{};
  parameters.func = function;
  parameters.gridDim = dim3(1);
  parameters.blockDim = dim3(1);
  parameters.kernelParams = arguments;
  cudaGraphNode_t node{};
  CUDA_CHECK(cudaGraphAddKernelNode(
      &node, graph, dependency == nullptr ? nullptr : &dependency,
      dependency == nullptr ? 0 : 1, &parameters));
  return node;
}

cudaGraphNode_t add_child(cudaGraph_t graph, cudaGraph_t child) {
  cudaGraphNode_t node{};
  CUDA_CHECK(cudaGraphAddChildGraphNode(&node, graph, nullptr, 0, child));
  return node;
}

cudaGraphNode_t add_conditional(cudaGraph_t graph, cudaGraphNode_t dependency,
                                cudaGraphConditionalHandle handle,
                                cudaGraphConditionalNodeType type,
                                unsigned int body_count,
                                std::vector<cudaGraph_t> &bodies) {
  cudaGraphNodeParams parameters{};
  parameters.type = cudaGraphNodeTypeConditional;
  parameters.conditional.handle = handle;
  parameters.conditional.type = type;
  parameters.conditional.size = body_count;
  cudaGraphNode_t node{};
#if CUDART_VERSION >= 13000
  CUDA_CHECK(cudaGraphAddNode(
      &node, graph, dependency == nullptr ? nullptr : &dependency, nullptr,
      dependency == nullptr ? 0 : 1, &parameters));
#else
  CUDA_CHECK(cudaGraphAddNode(&node, graph,
                              dependency == nullptr ? nullptr : &dependency,
                              dependency == nullptr ? 0 : 1, &parameters));
#endif
  bodies.assign(parameters.conditional.phGraph_out,
                parameters.conditional.phGraph_out + body_count);
  return node;
}

std::uintptr_t
create_controller(const std::vector<std::uintptr_t> &child_graph_addresses,
                  std::uintptr_t state_address) {
  if (child_graph_addresses.size() != kRoundDepths + 1) {
    throw std::invalid_argument(
        "conditional CodePredictor graph set must contain 15 children");
  }
  if (state_address == 0) {
    throw std::invalid_argument(
        "conditional CodePredictor state address is null");
  }

  auto *controller = new ConditionalGraphController;
  try {
    int *state = reinterpret_cast<int *>(state_address);
    CUDA_CHECK(cudaGraphCreate(&controller->graph, 0));
    const auto opening =
        reinterpret_cast<cudaGraph_t>(child_graph_addresses[0]);
    const auto opening_node = add_child(controller->graph, opening);

    cudaGraphConditionalHandle loop_handle{};
    cudaGraphConditionalHandle switch_handle{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&loop_handle, controller->graph,
                                                1, cudaGraphCondAssignDefault));
    CUDA_CHECK(cudaGraphConditionalHandleCreate(
        &switch_handle, controller->graph, 0, cudaGraphCondAssignDefault));

    std::vector<cudaGraph_t> loop_bodies;
    std::vector<cudaGraph_t> switch_bodies;
    add_conditional(controller->graph, opening_node, loop_handle,
                    cudaGraphCondTypeWhile, 1, loop_bodies);
    void *selection_arguments[] = {&switch_handle, &state};
    const auto selection =
        add_kernel(loop_bodies[0], nullptr,
                   reinterpret_cast<void *>(select_depth), selection_arguments);
    const auto dispatch =
        add_conditional(loop_bodies[0], selection, switch_handle,
                        cudaGraphCondTypeSwitch, kSwitchBodies, switch_bodies);
    for (int depth = 1; depth <= kRoundDepths; ++depth) {
      const auto child =
          reinterpret_cast<cudaGraph_t>(child_graph_addresses[depth]);
      add_child(switch_bodies[depth - 1], child);
    }
    void *continuation_arguments[] = {&loop_handle, &state};
    add_kernel(loop_bodies[0], dispatch,
               reinterpret_cast<void *>(continue_rounds),
               continuation_arguments);
    CUDA_CHECK(cudaGraphInstantiateWithFlags(&controller->executable,
                                             controller->graph, 0));
    return reinterpret_cast<std::uintptr_t>(controller);
  } catch (...) {
    delete controller;
    throw;
  }
}

std::uintptr_t create_batched_controller(
    const std::vector<std::uintptr_t> &child_graph_addresses,
    std::uintptr_t control_state_address, std::uintptr_t row_state_address,
    std::uintptr_t active_rows_address, int batch_size) {
  if (child_graph_addresses.size() != 2) {
    throw std::invalid_argument("batched conditional CodePredictor graph set "
                                "must contain opening and round children");
  }
  if (control_state_address == 0 || row_state_address == 0 ||
      active_rows_address == 0 || batch_size <= 1 ||
      batch_size > kMaxBatchSize) {
    throw std::invalid_argument(
        "batched conditional CodePredictor state resources are invalid");
  }

  auto *controller = new ConditionalGraphController;
  try {
    int *control_state = reinterpret_cast<int *>(control_state_address);
    int *row_state = reinterpret_cast<int *>(row_state_address);
    auto *active_rows = reinterpret_cast<std::uint8_t *>(active_rows_address);
    CUDA_CHECK(cudaGraphCreate(&controller->graph, 0));
    const auto opening =
        reinterpret_cast<cudaGraph_t>(child_graph_addresses[0]);
    const auto round = reinterpret_cast<cudaGraph_t>(child_graph_addresses[1]);
    const auto opening_node = add_child(controller->graph, opening);

    cudaGraphConditionalHandle loop_handle{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&loop_handle, controller->graph,
                                                1, cudaGraphCondAssignDefault));
    std::vector<cudaGraph_t> loop_bodies;
    add_conditional(controller->graph, opening_node, loop_handle,
                    cudaGraphCondTypeWhile, 1, loop_bodies);
    const auto round_node = add_child(loop_bodies[0], round);
    void *continuation_arguments[] = {&loop_handle, &control_state, &row_state,
                                      &active_rows, &batch_size};
    add_kernel(loop_bodies[0], round_node,
               reinterpret_cast<void *>(continue_batched_rounds),
               continuation_arguments);
    CUDA_CHECK(cudaGraphInstantiateWithFlags(&controller->executable,
                                             controller->graph, 0));
    return reinterpret_cast<std::uintptr_t>(controller);
  } catch (...) {
    delete controller;
    throw;
  }
}

void launch_controller(std::uintptr_t controller_address,
                       std::uintptr_t stream_address) {
  if (controller_address == 0) {
    throw std::invalid_argument(
        "conditional CodePredictor controller is closed");
  }
  auto *controller =
      reinterpret_cast<ConditionalGraphController *>(controller_address);
  CUDA_CHECK(cudaGraphLaunch(controller->executable,
                             reinterpret_cast<cudaStream_t>(stream_address)));
}

void destroy_controller(std::uintptr_t controller_address) {
  delete reinterpret_cast<ConditionalGraphController *>(controller_address);
}

void guard_feedback(torch::Tensor state, torch::Tensor ledger,
                    torch::Tensor source, torch::Tensor destination) {
  TORCH_CHECK(state.is_cuda() && ledger.is_cuda() && source.is_cuda() &&
                  destination.is_cuda(),
              "conditional feedback guard requires CUDA tensors");
  TORCH_CHECK(state.scalar_type() == at::kInt && state.numel() == 3,
              "conditional feedback state must contain three int32 values");
  TORCH_CHECK(ledger.scalar_type() == at::kLong && ledger.numel() == 126,
              "conditional feedback ledger must contain 126 int64 values");
  TORCH_CHECK(source.device() == state.device() &&
                  destination.device() == state.device() &&
                  source.scalar_type() == destination.scalar_type() &&
                  source.numel() == destination.numel() &&
                  source.is_contiguous() && destination.is_contiguous(),
              "conditional feedback snapshots have incompatible storage");
  TORCH_CHECK(state.is_contiguous() && ledger.is_contiguous(),
              "conditional receipt must be contiguous");

  const int byte_count = static_cast<int>(source.nbytes());
  const auto stream = at::cuda::getCurrentCUDAStream(state.get_device());
  validate_and_guard_feedback<<<1, 256, 0, stream>>>(
      state.data_ptr<int>(), ledger.data_ptr<std::int64_t>(),
      reinterpret_cast<const std::uint8_t *>(source.data_ptr()),
      reinterpret_cast<std::uint8_t *>(destination.data_ptr()), byte_count);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void guard_batched_feedback(torch::Tensor control_state,
                            torch::Tensor row_state, torch::Tensor ledger,
                            torch::Tensor live_rows, torch::Tensor source,
                            torch::Tensor destination) {
  TORCH_CHECK(control_state.is_cuda() && row_state.is_cuda() &&
                  ledger.is_cuda() && live_rows.is_cuda() && source.is_cuda() &&
                  destination.is_cuda(),
              "batched conditional feedback guard requires CUDA tensors");
  const auto batch_size = row_state.size(0);
  TORCH_CHECK(
      control_state.scalar_type() == at::kInt && control_state.dim() == 1 &&
          control_state.size(0) == 2,
      "batched conditional control state must contain two int32 values");
  TORCH_CHECK(row_state.scalar_type() == at::kInt && row_state.dim() == 2 &&
                  row_state.size(1) == 3,
              "batched conditional row state must have shape [batch, 3]");
  TORCH_CHECK(ledger.scalar_type() == at::kLong && ledger.dim() == 3 &&
                  ledger.size(0) == batch_size &&
                  ledger.size(1) == kRoundDepths &&
                  ledger.size(2) == kReceiptColumns,
              "batched conditional ledger must have shape [batch, 14, 9]");
  TORCH_CHECK(live_rows.scalar_type() == at::kBool && live_rows.dim() == 1 &&
                  live_rows.size(0) == batch_size,
              "batched conditional live-row mask must align with row state");
  TORCH_CHECK(
      source.device() == control_state.device() &&
          destination.device() == control_state.device() &&
          source.scalar_type() == destination.scalar_type() &&
          source.sizes() == destination.sizes() && source.dim() >= 2 &&
          source.size(0) == batch_size && source.is_contiguous() &&
          destination.is_contiguous(),
      "batched conditional feedback snapshots have incompatible storage");
  TORCH_CHECK(
      control_state.device() == row_state.device() &&
          control_state.device() == ledger.device() &&
          control_state.device() == live_rows.device() &&
          control_state.is_contiguous() && row_state.is_contiguous() &&
          ledger.is_contiguous() && live_rows.is_contiguous(),
      "batched conditional receipt tensors must share contiguous storage");

  const int row_byte_count =
      static_cast<int>(source.nbytes() / static_cast<std::size_t>(batch_size));
  const auto stream =
      at::cuda::getCurrentCUDAStream(control_state.get_device());
  validate_and_guard_batched_feedback<<<1, 256, 0, stream>>>(
      control_state.data_ptr<int>(), row_state.data_ptr<int>(),
      ledger.data_ptr<std::int64_t>(),
      reinterpret_cast<const std::uint8_t *>(live_rows.data_ptr<bool>()),
      reinterpret_cast<const std::uint8_t *>(source.data_ptr()),
      reinterpret_cast<std::uint8_t *>(destination.data_ptr()),
      static_cast<int>(batch_size), row_byte_count);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("create", &create_controller);
  module.def("create_batched", &create_batched_controller);
  module.def("launch", &launch_controller);
  module.def("destroy", &destroy_controller);
  module.def("guard_feedback", &guard_feedback);
  module.def("guard_batched_feedback", &guard_batched_feedback);
}
