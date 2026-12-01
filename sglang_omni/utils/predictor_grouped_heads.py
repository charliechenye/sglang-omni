# SPDX-License-Identifier: Apache-2.0
"""Indexed grouped LM-head projections for packed Predictor rows."""

from __future__ import annotations

import torch

WARP_ACCUMULATE_OUTPUTS_PER_CTA = 4
WARP_ACCUMULATE_BLOCK_HIDDEN = 64

try:
    from flashinfer.grouped_mm import grouped_mm_bf16
except ImportError:  # pragma: no cover - depends on runtime image
    grouped_mm_bf16 = None

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - depends on runtime image
    triton = None
    tl = None
else:
    pass


if triton is not None:

    @triton.jit
    def grouped_lm_head_warp_accumulate_kernel(
        hidden_states,
        packed_weights,
        hidden_indices,
        head_indices,
        active_rows,
        logits,
        source_rows: tl.constexpr,
        head_count: tl.constexpr,
        vocab_size: tl.constexpr,
        hidden_size: tl.constexpr,
        outputs_per_cta: tl.constexpr,
        block_hidden: tl.constexpr,
        implicit_hidden_indices: tl.constexpr,
        head_stride: tl.constexpr,
        active_stride: tl.constexpr,
    ):
        row = tl.program_id(0)
        output_offsets = tl.program_id(1) * outputs_per_cta + tl.arange(
            0, outputs_per_cta
        )
        hidden_offsets = tl.arange(0, block_hidden)
        is_active = tl.load(active_rows + row * active_stride)
        if implicit_hidden_indices:
            hidden_index = row
        else:
            hidden_index = tl.load(hidden_indices + row)
        head_index = tl.load(head_indices + row * head_stride)
        is_valid = (
            is_active
            & (hidden_index >= 0)
            & (hidden_index < source_rows)
            & (head_index >= 0)
            & (head_index < head_count)
        )
        safe_hidden_index = tl.minimum(tl.maximum(hidden_index, 0), source_rows - 1)
        safe_head_index = tl.minimum(tl.maximum(head_index, 0), head_count - 1)
        lane_accumulators = tl.zeros((outputs_per_cta, block_hidden), dtype=tl.float32)
        for hidden_start in range(0, hidden_size, block_hidden):
            hidden_offsets_at_block = hidden_start + hidden_offsets
            hidden_tile = tl.load(
                hidden_states
                + safe_hidden_index * hidden_size
                + hidden_offsets_at_block,
                mask=is_valid & (hidden_offsets_at_block < hidden_size),
                other=0.0,
            )
            weight_tile = tl.load(
                packed_weights
                + safe_head_index * vocab_size * hidden_size
                + output_offsets[:, None] * hidden_size
                + hidden_offsets_at_block[None, :],
                mask=is_valid
                & (output_offsets[:, None] < vocab_size)
                & (hidden_offsets_at_block[None, :] < hidden_size),
                other=0.0,
            )
            lane_accumulators += (
                weight_tile.to(tl.float32) * hidden_tile.to(tl.float32)[None, :]
            )
        output = tl.sum(lane_accumulators, axis=1).to(tl.bfloat16)
        tl.store(
            logits + row * vocab_size + output_offsets,
            tl.where(is_valid, output, 0.0),
            mask=output_offsets < vocab_size,
        )

else:
    grouped_lm_head_warp_accumulate_kernel = None


def grouped_lm_head_warp_accumulate_available() -> bool:
    """Return whether the one-output-per-warp BF16 projection is importable."""
    return triton is not None and grouped_lm_head_warp_accumulate_kernel is not None


def grouped_lm_head_gemm_available() -> bool:
    """Return whether FlashInfer's grouped BF16 GEMM can be imported."""
    return grouped_mm_bf16 is not None


class GroupedLMHeadGemm:
    """Route fixed row buckets through FlashInfer's cuDNN grouped BF16 GEMM."""

    def __init__(
        self,
        head_count: int,
        vocab_size: int,
        hidden_size: int,
        max_rows: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if head_count <= 0 or vocab_size <= 0 or hidden_size <= 0 or max_rows <= 0:
            raise ValueError("grouped LM-head GEMM dimensions must be positive")
        elif dtype is not torch.bfloat16:
            raise ValueError("grouped LM-head GEMM requires BF16 tensors")
        elif not grouped_lm_head_gemm_available():
            raise RuntimeError("FlashInfer grouped BF16 GEMM is unavailable")
        else:
            self.head_count: int = head_count
            self.vocab_size: int = vocab_size
            self.hidden_size: int = hidden_size
            self.max_rows: int = max_rows
            self.safe_head_indices: torch.Tensor = torch.empty(
                (max_rows,), device=device, dtype=torch.long
            )
            self.sorted_head_indices: torch.Tensor = torch.empty(
                (max_rows,), device=device, dtype=torch.long
            )
            self.permutation: torch.Tensor = torch.empty(
                (max_rows,), device=device, dtype=torch.long
            )
            self.row_valid: torch.Tensor = torch.empty(
                (max_rows,), device=device, dtype=torch.bool
            )
            self.selector_valid: torch.Tensor = torch.empty(
                (max_rows,), device=device, dtype=torch.bool
            )
            self.sorted_hidden_indices: torch.Tensor = torch.empty(
                (max_rows,), device=device, dtype=torch.long
            )
            self.head_ids: torch.Tensor = torch.arange(
                head_count, device=device, dtype=torch.long
            )
            self.group_membership: torch.Tensor = torch.empty(
                (max_rows, head_count), device=device, dtype=torch.bool
            )
            self.group_counts: torch.Tensor = torch.empty(
                (head_count,), device=device, dtype=torch.int32
            )
            self.group_indptr: torch.Tensor = torch.empty(
                (head_count + 1,), device=device, dtype=torch.int32
            )
            self.sorted_hidden_states: torch.Tensor = torch.empty(
                (max_rows, hidden_size), device=device, dtype=dtype
            )
            self.sorted_logits: torch.Tensor = torch.empty(
                (max_rows, vocab_size), device=device, dtype=dtype
            )

    @torch.no_grad()
    def project(
        self,
        hidden_states: torch.Tensor,
        packed_weights: torch.Tensor,
        hidden_indices: torch.Tensor | None,
        head_indices: torch.Tensor,
        active_rows: torch.Tensor,
        *,
        output: torch.Tensor,
    ) -> torch.Tensor:
        if head_indices.ndim != 1:
            raise ValueError("grouped LM-head selectors must be one-dimensional")
        else:
            rows = head_indices.shape[0]
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.hidden_size:
            raise ValueError("grouped LM-head hidden states have an invalid shape")
        elif packed_weights.shape != (
            self.head_count,
            self.vocab_size,
            self.hidden_size,
        ):
            raise ValueError("grouped LM-head weights have an invalid shape")
        elif active_rows.shape != (rows,):
            raise ValueError("grouped LM-head selectors must align with rows")
        elif (
            active_rows.dtype is not torch.bool or head_indices.dtype is not torch.long
        ):
            raise ValueError("grouped LM-head selectors must use bool and int64")
        elif hidden_indices is not None and (
            hidden_indices.shape != (rows,) or hidden_indices.dtype is not torch.long
        ):
            raise ValueError("grouped LM-head hidden indices must align with rows")
        elif rows > self.max_rows or (
            hidden_indices is None and rows > hidden_states.shape[0]
        ):
            raise ValueError("grouped LM-head rows exceed reserved capacity")
        elif output.shape != (rows, self.vocab_size):
            raise ValueError("grouped LM-head output has an invalid shape")
        elif any(
            tensor.device != hidden_states.device
            for tensor in (packed_weights, head_indices, active_rows, output)
        ):
            raise ValueError("grouped LM-head tensors must share one device")
        elif (
            hidden_indices is not None and hidden_indices.device != hidden_states.device
        ):
            raise ValueError("grouped LM-head tensors must share one device")
        elif (
            hidden_states.device != self.head_ids.device
            or not hidden_states.is_contiguous()
            or not packed_weights.is_contiguous()
            or not output.is_contiguous()
        ):
            raise ValueError("grouped LM-head GEMM tensors have unsupported storage")
        elif (
            hidden_states.dtype is not torch.bfloat16
            or packed_weights.dtype is not torch.bfloat16
            or output.dtype is not torch.bfloat16
        ):
            raise ValueError("grouped LM-head GEMM requires BF16 tensors")
        else:
            pass
        row_valid = self.row_valid[:rows]
        selector_valid = self.selector_valid[:rows]
        torch.ge(head_indices, 0, out=row_valid)
        torch.lt(head_indices, self.head_count, out=selector_valid)
        row_valid.logical_and_(selector_valid)
        row_valid.logical_and_(active_rows)
        if hidden_indices is not None:
            torch.ge(hidden_indices, 0, out=selector_valid)
            row_valid.logical_and_(selector_valid)
            torch.lt(hidden_indices, hidden_states.shape[0], out=selector_valid)
            row_valid.logical_and_(selector_valid)
        else:
            pass
        safe_head_indices = self.safe_head_indices[:rows]
        torch.where(row_valid, head_indices, 0, out=safe_head_indices)
        torch.sort(
            safe_head_indices,
            stable=True,
            out=(self.sorted_head_indices[:rows], self.permutation[:rows]),
        )
        permutation = self.permutation[:rows]
        if hidden_indices is None:
            torch.index_select(
                hidden_states,
                0,
                permutation,
                out=self.sorted_hidden_states[:rows],
            )
        else:
            torch.where(row_valid, hidden_indices, 0, out=safe_head_indices)
            torch.index_select(
                safe_head_indices,
                0,
                permutation,
                out=self.sorted_hidden_indices[:rows],
            )
            torch.index_select(
                hidden_states,
                0,
                self.sorted_hidden_indices[:rows],
                out=self.sorted_hidden_states[:rows],
            )
        torch.eq(
            self.sorted_head_indices[:rows, None],
            self.head_ids[None, :],
            out=self.group_membership[:rows],
        )
        torch.sum(
            self.group_membership[:rows],
            dim=0,
            dtype=torch.int32,
            out=self.group_counts,
        )
        self.group_indptr.zero_()
        torch.cumsum(
            self.group_counts,
            dim=0,
            dtype=torch.int32,
            out=self.group_indptr[1:],
        )
        grouped_mm_bf16(
            self.sorted_hidden_states[:rows],
            packed_weights,
            self.group_indptr,
            out=self.sorted_logits[:rows],
            out_dtype=torch.bfloat16,
            backend="cudnn",
        )
        output.index_copy_(0, permutation, self.sorted_logits[:rows])
        output.masked_fill_(~row_valid[:, None], 0.0)
        return output


def grouped_lm_head_warp_accumulate(
    hidden_states: torch.Tensor,
    packed_weights: torch.Tensor,
    hidden_indices: torch.Tensor | None,
    head_indices: torch.Tensor,
    active_rows: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Project draft rows with the selected one-output-per-warp kernel."""
    if hidden_states.ndim != 2 or packed_weights.ndim != 3:
        raise ValueError("grouped LM-head inputs have invalid rank")
    else:
        pass
    if head_indices.ndim != 1 or (
        hidden_indices is not None and hidden_indices.shape != head_indices.shape
    ):
        raise ValueError(
            "grouped LM-head selectors must be one-dimensional and aligned"
        )
    else:
        pass
    if active_rows.shape != head_indices.shape or active_rows.dtype is not torch.bool:
        raise ValueError("grouped LM-head active mask must align with its selectors")
    else:
        pass
    if hidden_states.shape[1] != packed_weights.shape[2]:
        raise ValueError("grouped LM-head hidden width does not match its weights")
    elif hidden_indices is None and head_indices.shape[0] > hidden_states.shape[0]:
        raise ValueError("implicit hidden rows exceed the hidden-state buffer")
    else:
        pass
    if any(
        tensor.device != hidden_states.device
        for tensor in (packed_weights, head_indices, active_rows)
    ):
        raise ValueError("grouped LM-head tensors must share one device")
    elif hidden_indices is not None and hidden_indices.device != hidden_states.device:
        raise ValueError("grouped LM-head tensors must share one device")
    else:
        pass

    rows = head_indices.shape[0]
    if output is None:
        logits = torch.empty(
            (rows, packed_weights.shape[1]),
            device=hidden_states.device,
            dtype=hidden_states.dtype,
        )
    elif (
        output.shape != (rows, packed_weights.shape[1])
        or output.device != hidden_states.device
        or output.dtype != hidden_states.dtype
        or not output.is_contiguous()
    ):
        raise ValueError("grouped LM-head output does not match its rows")
    else:
        logits = output
    if rows == 0:
        return logits
    else:
        pass
    if hidden_states.is_cuda:
        if not grouped_lm_head_warp_accumulate_available():
            raise RuntimeError("warp-accumulate CUDA LM-head kernel is unavailable")
        else:
            pass
        if (
            hidden_states.dtype is not torch.bfloat16
            or packed_weights.dtype is not torch.bfloat16
            or not hidden_states.is_contiguous()
            or not packed_weights.is_contiguous()
            or (hidden_indices is not None and not hidden_indices.is_contiguous())
        ):
            raise RuntimeError("grouped CUDA LM-head inputs are unsupported")
        else:
            pass
        grouped_lm_head_warp_accumulate_kernel[
            (
                rows,
                triton.cdiv(packed_weights.shape[1], WARP_ACCUMULATE_OUTPUTS_PER_CTA),
            )
        ](
            hidden_states,
            packed_weights,
            head_indices if hidden_indices is None else hidden_indices,
            head_indices,
            active_rows,
            logits,
            hidden_states.shape[0],
            packed_weights.shape[0],
            packed_weights.shape[1],
            packed_weights.shape[2],
            WARP_ACCUMULATE_OUTPUTS_PER_CTA,
            WARP_ACCUMULATE_BLOCK_HIDDEN,
            hidden_indices is None,
            head_indices.stride(0),
            active_rows.stride(0),
            num_warps=4,
        )
    else:
        if hidden_indices is None:
            hidden_selector_valid = (
                torch.arange(rows, device=hidden_states.device) < hidden_states.shape[0]
            )
            safe_hidden_indices = None
        else:
            hidden_selector_valid = (hidden_indices >= 0) & (
                hidden_indices < hidden_states.shape[0]
            )
            safe_hidden_indices = hidden_indices.clamp(0, hidden_states.shape[0] - 1)
        valid_rows = (
            active_rows
            & hidden_selector_valid
            & (head_indices >= 0)
            & (head_indices < packed_weights.shape[0])
        )
        safe_head_indices = head_indices.clamp(0, packed_weights.shape[0] - 1)
        for row in range(rows):
            hidden_index = (
                row if safe_hidden_indices is None else safe_hidden_indices[row]
            )
            logits[row].copy_(
                torch.nn.functional.linear(
                    hidden_states[hidden_index],
                    packed_weights[safe_head_indices[row]],
                )
            )
        logits.masked_fill_(~valid_rows[:, None], 0.0)
    return logits
