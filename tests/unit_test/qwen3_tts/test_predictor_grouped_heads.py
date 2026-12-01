# SPDX-License-Identifier: Apache-2.0
"""CUDA parity tests for row-selected CodePredictor LM heads."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sglang_omni.models.qwen3_tts.sampling_kernels import (
    build_speculative_probability_candidates,
)
from sglang_omni.utils.predictor_grouped_heads import (
    GroupedLMHeadGemm,
    grouped_lm_head_gemm_available,
    grouped_lm_head_warp_accumulate,
    grouped_lm_head_warp_accumulate_available,
)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(
    not grouped_lm_head_warp_accumulate_available(),
    reason="Triton warp-accumulate kernel is required",
)
@pytest.mark.parametrize(
    ("batch_size", "verify_width"),
    [
        (1, 1),
        (1, 2),
        (1, 3),
        (1, 4),
        (2, 4),
        (4, 4),
        (8, 4),
        (16, 4),
        (32, 4),
        (64, 4),
    ],
)
def test_warp_accumulate_lm_head_cuda_matches_native_linear(
    batch_size: int,
    verify_width: int,
) -> None:
    torch.manual_seed(17)
    head_count = 16
    vocab_size = 2048
    hidden_size = 1024
    row_count = batch_size * verify_width
    hidden = torch.randn(row_count, hidden_size, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(
        head_count,
        vocab_size,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )
    hidden_indices = torch.arange(row_count, device="cuda")
    head_indices = torch.arange(row_count, device="cuda") % head_count
    active_rows = torch.ones(row_count, device="cuda", dtype=torch.bool)
    if row_count > 1:
        active_rows[-1] = False
    else:
        pass

    actual = grouped_lm_head_warp_accumulate(
        hidden, weights, hidden_indices, head_indices, active_rows
    )
    expected = torch.empty_like(actual)
    for head_index in range(head_count):
        head_rows = head_indices == head_index
        expected[head_rows] = F.linear(hidden[head_rows], weights[head_index])
    if row_count > 1:
        expected[-1].zero_()
    else:
        pass

    torch.testing.assert_close(actual, expected, atol=0.08, rtol=0.02)
    temperatures = torch.tensor(
        [0.7 + 0.1 * (row % 3) for row in range(row_count)], device="cuda"
    )
    top_ks = torch.full((row_count,), 4, device="cuda", dtype=torch.long)
    top_ps = torch.tensor(
        [0.6 if row % 2 == 0 else 1.0 for row in range(row_count)], device="cuda"
    )
    grouped_candidates = build_speculative_probability_candidates(
        actual.contiguous(),
        temperatures,
        top_ks,
        top_ps,
        active_rows,
        max_top_k=4,
        has_top_p=True,
        has_unbounded_top_k=False,
    )
    native_candidates = build_speculative_probability_candidates(
        expected.contiguous(),
        temperatures,
        top_ks,
        top_ps,
        active_rows,
        max_top_k=4,
        has_top_p=True,
        has_unbounded_top_k=False,
    )
    assert grouped_candidates is not None
    assert native_candidates is not None
    grouped_probabilities = torch.zeros((row_count, vocab_size), device="cuda")
    native_probabilities = torch.zeros_like(grouped_probabilities)
    grouped_probabilities.scatter_add_(
        1, grouped_candidates[1].long(), grouped_candidates[0]
    )
    native_probabilities.scatter_add_(
        1, native_candidates[1].long(), native_candidates[0]
    )
    torch.testing.assert_close(
        grouped_probabilities, native_probabilities, atol=3e-5, rtol=3e-4
    )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(
    not grouped_lm_head_warp_accumulate_available(),
    reason="Triton warp-accumulate kernel is required",
)
def test_warp_accumulate_lm_head_accepts_strided_per_request_selectors() -> None:
    torch.manual_seed(29)
    batch_size = 8
    verify_width = 4
    head_count = 16
    vocab_size = 2048
    hidden_size = 1024
    hidden = torch.randn(batch_size, hidden_size, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(
        head_count,
        vocab_size,
        hidden_size,
        device="cuda",
        dtype=torch.bfloat16,
    )
    head_selector_matrix = (
        torch.arange(batch_size * verify_width, device="cuda")
        .reshape(batch_size, verify_width)
        .remainder(head_count)
    )
    active_selector_matrix = torch.ones(
        batch_size, verify_width, device="cuda", dtype=torch.bool
    )
    active_selector_matrix[-1, 2] = False
    active_rows = active_selector_matrix[:, 2]
    head_indices = head_selector_matrix[:, 2]

    actual = grouped_lm_head_warp_accumulate(
        hidden,
        weights,
        None,
        head_indices,
        active_rows,
    )
    expected = torch.stack(
        [F.linear(hidden[row], weights[head_indices[row]]) for row in range(batch_size)]
    )
    expected[-1].zero_()

    torch.testing.assert_close(actual, expected, atol=0.08, rtol=0.02)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(
    not grouped_lm_head_gemm_available(),
    reason="FlashInfer grouped BF16 GEMM is required",
)
@torch.inference_mode()
def test_grouped_gemm_lm_head_matches_selected_native_projection_top_k_50() -> None:
    device = torch.device("cuda")
    head_count = 16
    vocab_size = 2048
    hidden_size = 1024
    row_count = 8
    vocab_indices = torch.arange(vocab_size, device=device)
    hidden_scales = torch.tensor(
        [1.0, 0.5, 2.0, 1.0, 0.5, 2.0, 1.0, 0.5],
        device=device,
        dtype=torch.bfloat16,
    )
    hidden_states = torch.empty(
        (row_count, hidden_size), device=device, dtype=torch.bfloat16
    )
    hidden_states.copy_(hidden_scales[:, None] / 32.0)
    head_values = torch.arange(head_count, device=device)[:, None]
    logit_values = 100 - (vocab_indices[None, :] + 137 * head_values).remainder(
        vocab_size
    )
    packed_weights = (
        logit_values.to(torch.bfloat16)[:, :, None]
        .div(32.0)
        .expand(head_count, vocab_size, hidden_size)
        .contiguous()
    )
    head_indices = torch.tensor(
        [2, 2, 7, 3, 8, 9, 0, 4], device=device, dtype=torch.long
    )
    active_rows = torch.tensor(
        [True, True, True, False, True, True, True, True],
        device=device,
        dtype=torch.bool,
    )
    hidden_indices = torch.tensor(
        [7, 6, 5, 4, 3, 2, 1, 0], device=device, dtype=torch.long
    )
    output = torch.empty((row_count, vocab_size), device=device, dtype=torch.bfloat16)
    runtime = GroupedLMHeadGemm(
        head_count,
        vocab_size,
        hidden_size,
        row_count,
        device,
        torch.bfloat16,
    )
    actual = runtime.project(
        hidden_states,
        packed_weights,
        hidden_indices,
        head_indices,
        active_rows,
        output=output,
    )
    expected = torch.zeros_like(actual)
    for row_index in range(row_count):
        if active_rows[row_index]:
            expected[row_index].copy_(
                F.linear(
                    hidden_states[hidden_indices[row_index]],
                    packed_weights[head_indices[row_index]],
                )
            )
        else:
            expected[row_index].zero_()

    logits_difference = (actual.float() - expected.float()).abs()
    torch.testing.assert_close(
        actual,
        expected,
        atol=0,
        rtol=0,
        msg=(
            "maximum grouped LM-head logit difference: "
            f"{logits_difference.max().item()}"
        ),
    )
    assert torch.count_nonzero(actual[3]).item() == 0

    temperatures = torch.full((row_count,), 1.0, device=device, dtype=torch.float32)
    top_ks = torch.full((row_count,), 50, device=device, dtype=torch.long)
    top_ps = torch.ones((row_count,), device=device, dtype=torch.float32)
    grouped_candidates = build_speculative_probability_candidates(
        actual.contiguous(),
        temperatures,
        top_ks,
        top_ps,
        active_rows,
        max_top_k=50,
        has_top_p=False,
        has_unbounded_top_k=False,
    )
    native_candidates = build_speculative_probability_candidates(
        expected.contiguous(),
        temperatures,
        top_ks,
        top_ps,
        active_rows,
        max_top_k=50,
        has_top_p=False,
        has_unbounded_top_k=False,
    )
    assert grouped_candidates is not None
    assert native_candidates is not None
    torch.testing.assert_close(
        grouped_candidates[0], native_candidates[0], atol=0, rtol=0
    )
    assert torch.equal(grouped_candidates[1], native_candidates[1])
