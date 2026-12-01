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
        *,
        row_state: torch.Tensor | None = None,
        active_rows: torch.Tensor | None = None,
    ) -> None:
        if row_state is None and active_rows is None:
            if (
                len(graphs) != 15
                or state.shape != (3,)
                or state.dtype is not torch.int32
            ):
                raise ValueError(
                    "conditional CodePredictor controller resources are invalid"
                )
            graph_addresses = [int(graph.raw_cuda_graph()) for graph in graphs]
            self.batch_size = None
            self.row_state = None
            self.active_rows = None
            self.handle = int(extension.create(graph_addresses, int(state.data_ptr())))
        elif row_state is None or active_rows is None:
            raise ValueError(
                "conditional CodePredictor controller resources are invalid"
            )
        elif (
            len(graphs) != 2
            or state.shape != (2,)
            or state.dtype is not torch.int32
            or row_state.ndim != 2
            or row_state.shape[1] != 3
            or row_state.dtype is not torch.int32
            or active_rows.shape != (row_state.shape[0],)
            or active_rows.dtype is not torch.bool
            or any(tensor.device != state.device for tensor in (row_state, active_rows))
            or not state.is_contiguous()
            or not row_state.is_contiguous()
            or not active_rows.is_contiguous()
        ):
            raise ValueError(
                "batched conditional CodePredictor controller resources are invalid"
            )
        else:
            graph_addresses = [int(graph.raw_cuda_graph()) for graph in graphs]
            self.batch_size = int(row_state.shape[0])
            self.row_state = row_state
            self.active_rows = active_rows
            self.handle = int(
                extension.create_batched(
                    graph_addresses,
                    int(state.data_ptr()),
                    int(row_state.data_ptr()),
                    int(active_rows.data_ptr()),
                    self.batch_size,
                )
            )
        self.extension = extension
        self.graphs = tuple(graphs)
        self.state = state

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
        *,
        live_rows: torch.Tensor | None = None,
    ) -> None:
        if self.handle == 0:
            raise RuntimeError("conditional CodePredictor controller is closed")
        else:
            pass
        with torch.cuda.device(self.state.device):
            if self.batch_size is None:
                self.extension.guard_feedback(
                    self.state,
                    ledger,
                    source,
                    destination,
                )
            elif live_rows is None:
                raise ValueError("batched conditional feedback requires live row masks")
            else:
                self.extension.guard_batched_feedback(
                    self.state,
                    self.row_state,
                    ledger,
                    live_rows,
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
