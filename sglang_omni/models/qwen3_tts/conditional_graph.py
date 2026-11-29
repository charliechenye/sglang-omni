# SPDX-License-Identifier: Apache-2.0
"""Lazy CUDA conditional graph bridge for Qwen3-TTS CodePredictor."""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import torch
from torch.utils.cpp_extension import load


def load_conditional_graph_extension() -> ModuleType:
    source_path = Path(__file__).with_name("conditional_graph.cu")
    if not source_path.is_file():
        raise FileNotFoundError(
            f"conditional CodePredictor graph source is missing: {source_path}"
        )
    else:
        pass
    extension = load(
        name="sglang_omni_qwen3_tts_conditional_graph",
        sources=[str(source_path)],
        extra_cuda_cflags=["-std=c++17"],
        with_cuda=True,
        is_python_module=True,
        verbose=False,
    )
    return extension


class ConditionalGraphController:
    """Own an instantiated CUDA conditional graph and its child templates."""

    def __init__(
        self,
        extension: ModuleType,
        graphs: list[torch.cuda.CUDAGraph],
        state: torch.Tensor,
    ) -> None:
        if len(graphs) != 15 or state.shape != (3,) or state.dtype is not torch.int32:
            raise ValueError(
                "conditional CodePredictor controller resources are invalid"
            )
        else:
            pass
        self.extension = extension
        self.graphs = tuple(graphs)
        self.state = state
        graph_addresses = [int(graph.raw_cuda_graph()) for graph in graphs]
        self.handle = int(extension.create(graph_addresses, int(state.data_ptr())))

    def launch(self) -> None:
        if self.handle == 0:
            raise RuntimeError("conditional CodePredictor controller is closed")
        else:
            pass
        with torch.cuda.device(self.state.device):
            current_stream = torch.cuda.current_stream(self.state.device)
            self.extension.launch(self.handle, int(current_stream.cuda_stream))

    def close(self) -> None:
        if self.handle == 0:
            return
        else:
            pass
        with torch.cuda.device(self.state.device):
            torch.cuda.synchronize(self.state.device)
            self.extension.destroy(self.handle)
        self.handle = 0
        self.graphs = ()
