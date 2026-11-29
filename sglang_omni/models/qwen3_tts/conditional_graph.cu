// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>

#if CUDART_VERSION < 12080
#error "Conditional CodePredictor graphs require CUDA 12.8 or newer"
#endif

namespace {
constexpr int kRoundDepths = 14;
constexpr int kSwitchBodies = kRoundDepths + 1;
constexpr int kTerminalDepth = 15;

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
    cudaGraphSetConditional(handle, kSwitchBodies - 1);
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
} // namespace

#include <torch/extension.h>

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("create", &create_controller);
  module.def("launch", &launch_controller);
  module.def("destroy", &destroy_controller);
}
