# SPDX-License-Identifier: Apache-2.0
"""Lazy CUDA conditional graph bridge for Qwen3-TTS CodePredictor."""

from __future__ import annotations

import logging
from importlib import import_module
from pathlib import Path
from types import ModuleType

import torch

from sglang_omni.utils.process import terminate_gpu_worker

logger = logging.getLogger(__name__)


def load_conditional_graph_extension() -> ModuleType:
    cpp_extension = import_module("torch.utils.cpp_extension")
    source_path = Path(__file__).with_name("conditional_graph.cu")
    if not source_path.is_file():
        raise FileNotFoundError(
            f"conditional CodePredictor graph source is missing: {source_path}"
        )
    extension = cpp_extension.load(
        name="sglang_omni_qwen3_tts_conditional_graph",
        sources=[str(source_path)],
        extra_cuda_cflags=["-std=c++20"],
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
        self.extension = extension
        self.graphs = tuple(graphs)
        self.state = state
        graph_addresses = [int(graph.raw_cuda_graph()) for graph in graphs]
        self.handle = int(extension.create(graph_addresses, int(state.data_ptr())))

    def launch(self) -> None:
        if self.handle == 0:
            raise RuntimeError("conditional CodePredictor controller is closed")
        with torch.cuda.device(self.state.device):
            current_stream = torch.cuda.current_stream(self.state.device)
            self.extension.launch(self.handle, int(current_stream.cuda_stream))

    def guard_feedback(
        self,
        ledger: torch.Tensor,
        source: torch.Tensor,
        destination: torch.Tensor,
    ) -> None:
        if self.handle == 0:
            raise RuntimeError("conditional CodePredictor controller is closed")
        else:
            pass
        with torch.cuda.device(self.state.device):
            self.extension.guard_feedback(
                self.state,
                ledger,
                source,
                destination,
            )

    def close(self) -> None:
        if self.handle == 0:
            return
        with torch.cuda.device(self.state.device):
            try:
                torch.cuda.synchronize(self.state.device)
            except Exception:
                # A failed drain cannot prove that child graph buffers are idle.
                logger.exception(
                    "Conditional CodePredictor graph drain failed; terminating GPU worker"
                )
                terminate_gpu_worker()
            self.extension.destroy(self.handle)
        self.handle = 0
        self.graphs = ()
