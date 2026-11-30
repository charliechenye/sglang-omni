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
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("create", &create_controller);
  module.def("launch", &launch_controller);
  module.def("destroy", &destroy_controller);
  module.def("guard_feedback", &guard_feedback);
}
