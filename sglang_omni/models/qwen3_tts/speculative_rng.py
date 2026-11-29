# SPDX-License-Identifier: Apache-2.0
"""Seed-isolated draws for speculative CodePredictor sampling.

The seed is the request's subtalker sampling seed. Transport request IDs are not
part of the stream so explicit seeds remain reproducible across submissions.
"""

from __future__ import annotations

from typing import Literal

import torch

from sglang_omni.models.qwen3_tts.sampling_kernels import (
    murmur_hash32_pytorch,
    speculative_uniforms_frame_pool_kernel,
    triton,
)

if triton is not None:
    import triton.language as tl
else:
    tl = None

SpeculativeDrawPurpose = Literal["proposal", "acceptance", "correction", "bonus"]

SPECULATIVE_DRAW_SALTS: dict[SpeculativeDrawPurpose, int] = {
    "proposal": 0x68E31DA4,
    "acceptance": 0x1D8E4E27,
    "correction": 0x7A4C2D61,
    "bonus": 0x3C6EF372,
}


def speculative_uniforms(
    seeds: torch.Tensor,
    semantic_positions: torch.Tensor,
    round_index: int,
    num_code_groups: int,
    column_count: int,
    purpose: SpeculativeDrawPurpose,
) -> torch.Tensor:
    """Build graph-safe draws from seed, position, round, purpose, and index."""
    if seeds.ndim != 1 or semantic_positions.shape != seeds.shape:
        raise ValueError("speculative RNG seeds and positions must be aligned rows")
    else:
        pass
    if seeds.device != semantic_positions.device:
        raise ValueError("speculative RNG tensors must share one device")
    else:
        pass
    if (
        isinstance(round_index, bool)
        or not isinstance(round_index, int)
        or round_index < 0
        or round_index >= num_code_groups
    ):
        raise ValueError("speculative RNG round index is outside the frame")
    else:
        pass
    if column_count <= 0 or num_code_groups <= 0:
        raise ValueError("speculative RNG dimensions must be positive")
    else:
        pass
    try:
        salt = SPECULATIVE_DRAW_SALTS[purpose]
    except KeyError as exc:
        raise ValueError("unsupported speculative draw purpose") from exc
    position = semantic_positions.to(torch.long) * (2 * num_code_groups) + round_index
    hashes = murmur_hash32_pytorch(seeds ^ salt, position, column_count)
    uniforms = (hashes.to(torch.float64) + 0.5) / float(2**32)
    return uniforms.to(torch.float32).clamp_(max=1.0 - 2.0**-24)


def speculative_uniforms_frame_pool(
    seeds: torch.Tensor,
    semantic_positions: torch.Tensor,
    num_code_groups: int,
    max_rounds: int,
    max_verify_width: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Precompute four request-isolated draw domains for every legal frame round."""
    if seeds.ndim != 1 or semantic_positions.shape != seeds.shape:
        raise ValueError("speculative RNG seeds and positions must be aligned rows")
    elif seeds.device != semantic_positions.device:
        raise ValueError("speculative RNG tensors must share one device")
    elif num_code_groups <= 2 or max_rounds != num_code_groups - 2:
        raise ValueError("frame RNG pool must cover every speculative frame round")
    elif max_verify_width < 2:
        raise ValueError("frame RNG pool must cover a proposal and target row")
    elif (
        not seeds.is_cuda
        or triton is None
        or speculative_uniforms_frame_pool_kernel is None
    ):
        raise RuntimeError("frame speculative RNG pool requires CUDA and Triton")
    elif output is not None and (
        output.ndim != 4
        or output.shape[0] < seeds.shape[0]
        or output.shape[1] != 4
        or output.shape[2] < max_rounds
        or output.shape[3] < max_verify_width
        or output.device != seeds.device
        or output.dtype is not torch.float32
    ):
        raise ValueError("persistent speculative RNG pool has an invalid shape")
    else:
        pass
    if output is None:
        output = torch.empty(
            (seeds.shape[0], 4, max_rounds, max_verify_width),
            device=seeds.device,
            dtype=torch.float32,
        )
    else:
        pass
    if (
        not output.is_contiguous()
        or not seeds.is_contiguous()
        or not semantic_positions.is_contiguous()
    ):
        raise ValueError("speculative RNG pool inputs must be contiguous")
    else:
        pass
    speculative_uniforms_frame_pool_kernel[(seeds.shape[0], max_rounds)](
        seeds,
        semantic_positions,
        output,
        OUTPUT_STRIDE_ROW=output.stride(0),
        OUTPUT_STRIDE_PURPOSE=output.stride(1),
        OUTPUT_STRIDE_ROUND=output.stride(2),
        OUTPUT_STRIDE_COLUMN=output.stride(3),
        NUM_CODE_GROUPS=num_code_groups,
        MAX_COLUMNS=max_verify_width,
        BLOCK_COLUMNS=triton.next_power_of_2(max_verify_width),
        PROPOSAL_SALT=SPECULATIVE_DRAW_SALTS["proposal"],
        ACCEPTANCE_SALT=SPECULATIVE_DRAW_SALTS["acceptance"],
        CORRECTION_SALT=SPECULATIVE_DRAW_SALTS["correction"],
        BONUS_SALT=SPECULATIVE_DRAW_SALTS["bonus"],
        num_warps=4,
    )
    return output[: seeds.shape[0], :, :max_rounds, :max_verify_width]


if triton is not None:

    @triton.jit
    def gather_conditional_round_uniforms_kernel(POOL, STATE, OUTPUT):
        round_index = tl.load(STATE + 1)
        lane = tl.arange(0, 16)
        offset = (lane // 4) * 56 + round_index * 4 + lane % 4
        tl.store(OUTPUT + lane, tl.load(POOL + offset))

    @triton.jit
    def publish_conditional_round_kernel(
        STATE,
        METADATA,
        LEDGER,
        DEPTH: tl.constexpr,
        WIDTH: tl.constexpr,
    ):
        current_depth = tl.load(STATE)
        round_index = tl.load(STATE + 1)
        accepted_count = tl.load(METADATA).to(tl.int32)
        active_count = tl.load(METADATA + 1).to(tl.int32)
        proposed_count = tl.load(METADATA + 2).to(tl.int32)
        committed_count = tl.load(METADATA + 3).to(tl.int32)
        valid_target_count = tl.load(METADATA + 6).to(tl.int32)
        next_depth = tl.load(METADATA + 7).to(tl.int32)
        invalid_rows = tl.load(METADATA + 8)
        valid_index = (round_index >= 0) & (round_index < 14)
        valid_round = (
            (current_depth == DEPTH)
            & valid_index
            & (invalid_rows == 0)
            & (committed_count >= 1)
            & (committed_count <= WIDTH)
            & (accepted_count + 1 == committed_count)
            & (proposed_count == WIDTH - 1)
            & (valid_target_count == WIDTH)
            & (next_depth == DEPTH + committed_count)
            & (next_depth <= 15)
            & (active_count == (next_depth < 15).to(tl.int32))
        )
        column = tl.arange(0, 16)
        metadata_values = tl.load(METADATA + column, mask=column < 9, other=0)
        tl.store(
            LEDGER + round_index * 9 + column,
            metadata_values,
            mask=(column < 9) & valid_index,
        )
        tl.store(STATE, next_depth, mask=valid_round)
        tl.store(STATE + 1, round_index + 1, mask=valid_round)
        tl.store(STATE + 2, tl.where(invalid_rows != 0, 7, 3), mask=~valid_round)

else:
    pass


def gather_conditional_round_uniforms(
    rng_pool: torch.Tensor, state: torch.Tensor, uniforms: torch.Tensor
) -> None:
    if triton is None or tl is None:
        raise RuntimeError("conditional speculative RNG requires Triton")
    else:
        pass
    assert rng_pool.shape == (1, 4, 14, 4)
    assert state.shape == (3,) and uniforms.shape == (1, 4, 4)
    assert rng_pool.is_contiguous() and uniforms.is_contiguous()
    gather_conditional_round_uniforms_kernel[(1,)](
        rng_pool, state, uniforms, num_warps=1
    )


def publish_conditional_round(
    state: torch.Tensor,
    metadata: torch.Tensor,
    ledger: torch.Tensor,
    round_depth: int,
    verify_width: int,
) -> None:
    if triton is None or tl is None:
        raise RuntimeError("conditional speculative state requires Triton")
    else:
        pass
    assert state.shape == (3,)
    assert metadata.shape == (1, 9) and metadata.dtype is torch.long
    assert ledger.shape == (14, 9) and ledger.dtype is torch.long
    publish_conditional_round_kernel[(1,)](
        state,
        metadata,
        ledger,
        DEPTH=round_depth,
        WIDTH=verify_width,
        num_warps=1,
    )
