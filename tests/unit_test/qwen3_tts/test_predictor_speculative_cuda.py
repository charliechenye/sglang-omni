# SPDX-License-Identifier: Apache-2.0
"""CUDA correctness gates for the supported P16 sampling and commit kernels."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from sglang_omni.models.qwen3_tts.conditional_graph import (
    ConditionalGraphController,
    load_conditional_graph_extension,
)
from sglang_omni.models.qwen3_tts.model_runner import (
    PendingConditionalFramePublication,
    Qwen3TTSModelRunner,
)
from sglang_omni.models.qwen3_tts.sampling_kernels import (
    build_speculative_probability_candidates,
    sample_from_logits_with_seed_top_k_top_p,
)
from sglang_omni.models.qwen3_tts.speculative_acceptance import (
    accept_speculative_candidates_compact,
)
from sglang_omni.models.qwen3_tts.speculative_commit import commit_speculative_codes
from sglang_omni.models.qwen3_tts.speculative_draft import P16DraftRuntime
from sglang_omni.models.qwen3_tts.speculative_draft import (
    triton as speculative_draft_triton,
)
from sglang_omni.models.qwen3_tts.speculative_execution import (
    ConditionalCompletionReceipt,
    ConditionalPendingSpeculativeFrame,
    ConditionalPredictorRuntime,
    PredictorSpeculativeMixin,
    conditional_receipt_packet_views,
)
from sglang_omni.models.qwen3_tts.speculative_prepare import (
    SpeculativeVerifierInputs,
    prepare_speculative_round_metadata,
    prepare_speculative_verification_inputs,
)
from sglang_omni.models.qwen3_tts.speculative_rng import (
    SPECULATIVE_DRAW_SALTS,
    speculative_uniforms,
    speculative_uniforms_frame_pool,
)
from sglang_omni.utils.predictor_grouped_heads import (
    GroupedLMHeadGemm,
    grouped_lm_head_gemm_available,
)
from sglang_omni.utils.predictor_layers import MAX_FUSED_ROWS, FullBatchPredictorGemm
from sglang_omni.vendor.sglang.layers import RMSNorm
from tests.unit_test.qwen3_tts.test_predictor_cuda_graph import (
    BF16_GEMM_ROUNDING,
    DTYPE,
    FUSED_HIDDEN,
    real_shape_layer,
    real_shape_talker,
)

pytestmark = pytest.mark.accelerator


def conditional_round_ledger(device: torch.device) -> torch.Tensor:
    ledger = torch.full((14, 9), -1, device=device, dtype=torch.long)
    depth = 1
    for round_index in range(14):
        verify_width = min(4, 15 - depth)
        next_depth = depth + 1
        ledger[round_index] = torch.tensor(
            [
                0,
                int(next_depth < 15),
                verify_width - 1,
                1,
                int(verify_width == 1),
                int(verify_width > 1),
                verify_width,
                next_depth,
                0,
            ],
            device=device,
            dtype=torch.long,
        )
        depth = next_depth
    return ledger


def conditional_batch_round_ledger(
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    ledger = torch.full((3, 14, 9), -1, device=device, dtype=torch.long)
    states = torch.tensor(
        [[15, 4, 0], [15, 14, 0], [1, 0, 0]],
        device=device,
        dtype=torch.int32,
    )
    for row_index, accept_all in enumerate((True, False)):
        depth = 1
        round_index = 0
        while depth < 15:
            verify_width = min(4, 15 - depth)
            proposal_count = verify_width - 1
            accepted_count = proposal_count if accept_all else 0
            committed_count = accepted_count + 1
            rejected = int(accepted_count < proposal_count)
            next_depth = depth + committed_count
            ledger[row_index, round_index] = torch.tensor(
                [
                    accepted_count,
                    int(next_depth < 15),
                    proposal_count,
                    committed_count,
                    int(rejected == 0),
                    rejected,
                    verify_width,
                    next_depth,
                    0,
                ],
                device=device,
                dtype=torch.long,
            )
            depth = next_depth
            round_index += 1
    return ledger, states


def conditional_cuda_receipt(
    device: torch.device,
) -> tuple[ConditionalCompletionReceipt, torch.Tensor, torch.Tensor]:
    device_packet = torch.zeros((128,), device=device, dtype=torch.long)
    host_packet = torch.empty((128,), dtype=torch.long, pin_memory=True)
    device_state, device_ledger = conditional_receipt_packet_views(device_packet)
    host_state, host_ledger = conditional_receipt_packet_views(host_packet)
    return (
        ConditionalCompletionReceipt(
            device_packet=device_packet,
            host_packet=host_packet,
            device_state=device_state,
            device_ledger=device_ledger,
            host_state=host_state,
            host_ledger=host_ledger,
            completion_event=torch.cuda.Event(),
        ),
        device_state,
        device_ledger,
    )


def conditional_resolver_talker(
    receipt: ConditionalCompletionReceipt,
    pending_frame: ConditionalPendingSpeculativeFrame,
    controller: object,
) -> SimpleNamespace:
    counters = (
        "round_count",
        "full_round_graph_replay_count",
        "opening_graph_replay_count",
        "proposed_count",
        "accepted_count",
        "committed_count",
        "bonus_count",
        "rejection_count",
        "packed_forward_count",
        "fused_predictor_forward_count",
        "draft_head_evaluation_count",
        "target_head_evaluation_count",
        "packed_query_slots",
        "padded_query_slots",
        "frame_count",
        "invalid_probability_rows",
        "cuda_errors",
    )
    talker = SimpleNamespace(
        code_predictor_conditional_runtime=ConditionalPredictorRuntime(
            controller=controller,
            receipt=receipt,
            pending_frame=pending_frame,
        ),
        code_predictor_p16_telemetry=None,
        code_predictor_spec_conditional_graph_launch_count=0,
        code_predictor_spec_effective_width_histogram={},
        code_predictor_spec_probability_backend_execution_counts={"split_top_k": 0},
        code_predictor_spec_acceptance_backend_execution_counts={"compact": 0},
        code_predictor_spec_correction_forward_watch=False,
        code_predictor_spec_audit_observer=None,
        publish_conditional_audit_snapshots=lambda _ledger_rows: None,
    )
    for counter in counters:
        setattr(talker, f"code_predictor_spec_{counter}", 0)
    talker.resolve_code_predictor_conditional_frame = (
        PredictorSpeculativeMixin.resolve_code_predictor_conditional_frame.__get__(
            talker
        )
    )
    return talker


def require_h200_conditional_graph(device: torch.device) -> None:
    device_name = torch.cuda.get_device_properties(device).name
    cuda_version = torch.version.cuda
    if (
        "H200" not in device_name
        or cuda_version is None
        or tuple(int(part) for part in cuda_version.split(".")[:2]) < (12, 8)
    ):
        pytest.skip("conditional graph bridge requires H200 and CUDA 12.8 or newer")


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("batch_size", [2, 4, 8, 16, 32, 64])
def test_batched_round_metadata_preserves_row_major_and_query_selectors(
    batch_size: int,
) -> None:
    device = torch.device("cuda")
    verify_width = 4
    proposal_width = verify_width - 1
    proposal_rows = batch_size * proposal_width
    target_rows = batch_size * verify_width
    depth_pattern = [1, 13, 14, 4, 10, 2, 14, 5, 1, 13, 14, 3, 8, 5, 12, 2]
    committed_depths = torch.tensor(
        [depth_pattern[row % len(depth_pattern)] for row in range(batch_size)],
        device=device,
        dtype=torch.long,
    )
    active_rows = torch.ones(batch_size, device=device, dtype=torch.bool)
    temperatures = torch.full((batch_size,), 0.9, device=device)
    top_ks = torch.full((batch_size,), 50, device=device, dtype=torch.long)
    top_ps = torch.ones(batch_size, device=device)
    proposal_head_offsets = torch.arange(
        proposal_rows, device=device, dtype=torch.long
    ).remainder_(proposal_width)
    proposal_head_indices = torch.empty(proposal_rows, device=device, dtype=torch.long)
    proposal_active_rows = torch.empty(proposal_rows, device=device, dtype=torch.bool)
    proposal_counts = torch.empty(batch_size, device=device, dtype=torch.long)
    valid_query_counts = torch.empty_like(proposal_counts)
    proposal_temperatures = torch.empty(proposal_rows, device=device)
    proposal_top_ks = torch.empty(proposal_rows, device=device, dtype=torch.long)
    proposal_top_ps = torch.empty(proposal_rows, device=device)
    target_temperatures = torch.empty(target_rows, device=device)
    target_top_ks = torch.empty(target_rows, device=device, dtype=torch.long)
    target_top_ps = torch.empty(target_rows, device=device)
    query_head_indices = torch.empty(
        proposal_width, batch_size, device=device, dtype=torch.long
    )
    query_active_rows = torch.empty(
        proposal_width, batch_size, device=device, dtype=torch.bool
    )
    query_temperatures = torch.empty(proposal_width, batch_size, device=device)
    query_top_ks = torch.empty(
        proposal_width, batch_size, device=device, dtype=torch.long
    )
    query_top_ps = torch.empty(proposal_width, batch_size, device=device)

    assert prepare_speculative_round_metadata(
        committed_depths,
        active_rows,
        temperatures,
        top_ks,
        top_ps,
        proposal_head_offsets,
        proposal_head_indices,
        proposal_active_rows,
        proposal_counts,
        valid_query_counts,
        proposal_temperatures,
        proposal_top_ks,
        proposal_top_ps,
        target_temperatures,
        target_top_ks,
        target_top_ps,
        verify_width,
        16,
        proposal_query_head_indices=query_head_indices,
        proposal_query_active_rows=query_active_rows,
        proposal_query_temperatures=query_temperatures,
        proposal_query_top_ks=query_top_ks,
        proposal_query_top_ps=query_top_ps,
    )

    expected_proposals = (14 - committed_depths).clamp(max=proposal_width)
    torch.testing.assert_close(proposal_counts, expected_proposals)
    torch.testing.assert_close(valid_query_counts, expected_proposals + 1)
    expected_active = (
        torch.arange(proposal_width, device=device)[None, :]
        < expected_proposals[:, None]
    )
    expected_row_major_heads = (
        committed_depths[:, None] + torch.arange(proposal_width, device=device)
    ).reshape(-1)
    torch.testing.assert_close(proposal_head_indices, expected_row_major_heads)
    torch.testing.assert_close(
        query_head_indices,
        (
            committed_depths[:, None] + torch.arange(proposal_width, device=device)
        ).transpose(0, 1),
    )
    torch.testing.assert_close(proposal_active_rows, expected_active.reshape(-1))
    torch.testing.assert_close(query_active_rows, expected_active.transpose(0, 1))


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_batched_verifier_uses_each_request_depth_and_kv_position() -> None:
    device = torch.device("cuda")
    batch_size = 4
    verify_width = 4
    hidden_size = 16
    projected_tables = (
        torch.arange(14 * 32 * hidden_size, device=device, dtype=torch.float32)
        .reshape(14, 32, hidden_size)
        .to(torch.bfloat16)
    )
    pending_tokens = torch.tensor([3, 9, 17, 10000], device=device)
    draft_tokens = torch.tensor(
        [[4, 5, 6], [10, 11, 12], [18, 19, 10000], [10000, 10000, 10000]],
        device=device,
    )
    committed_depths = torch.tensor([1, 4, 12, 7], device=device)
    logical_kv_lengths = torch.tensor([2, 8, 19, 14], device=device)
    active_rows = torch.tensor([True, True, True, False], device=device)
    proposal_counts = torch.tensor([3, 3, 2, 0], device=device)
    outputs = SpeculativeVerifierInputs(
        token_embeddings=torch.empty(
            (batch_size, verify_width, hidden_size),
            device=device,
            dtype=torch.bfloat16,
        ),
        positions=torch.empty(
            batch_size * verify_width, device=device, dtype=torch.long
        ),
        target_head_indices=torch.empty(
            (batch_size, verify_width), device=device, dtype=torch.long
        ),
        valid_queries=torch.empty(
            (batch_size, verify_width), device=device, dtype=torch.bool
        ),
    )

    assert prepare_speculative_verification_inputs(
        pending_tokens,
        draft_tokens,
        committed_depths,
        logical_kv_lengths,
        active_rows,
        proposal_counts,
        projected_tables,
        outputs,
    )

    expected_valid = torch.tensor(
        [
            [True, True, True, True],
            [True, True, True, True],
            [True, True, True, False],
            [False, False, False, False],
        ],
        device=device,
    )
    expected_tokens = torch.tensor(
        [[3, 4, 5, 6], [9, 10, 11, 12], [17, 18, 19, 0], [10000, 0, 0, 0]],
        device=device,
    )
    expected_depths = (
        committed_depths[:, None] + torch.arange(verify_width, device=device)[None, :]
    )
    expected_positions = torch.tensor(
        [[2, 3, 4, 5], [8, 9, 10, 11], [19, 20, 21, -1], [-1, -1, -1, -1]],
        device=device,
    )
    expected_heads = torch.tensor(
        [[1, 2, 3, 4], [4, 5, 6, 7], [12, 13, 14, 0], [0, 0, 0, 0]],
        device=device,
    )
    assert torch.equal(outputs.valid_queries, expected_valid)
    assert torch.equal(
        outputs.positions.view(batch_size, verify_width), expected_positions
    )
    assert torch.equal(outputs.target_head_indices, expected_heads)
    for row_index in range(batch_size - 1):
        valid_count = int(proposal_counts[row_index]) + 1
        torch.testing.assert_close(
            outputs.token_embeddings[row_index, :valid_count],
            projected_tables[
                expected_depths[row_index, :valid_count] - 1,
                expected_tokens[row_index, :valid_count],
            ],
            atol=0,
            rtol=0,
        )
    assert torch.count_nonzero(outputs.token_embeddings[3]) == 0


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.cuda.is_bf16_supported()
    or speculative_draft_triton is None,
    reason="CUDA BF16 is required",
)
def test_batched_draft_step_matches_depth_selected_rows_and_masks_inactive() -> None:
    device = torch.device("cuda")
    batch_size = 3
    batch_capacity = 4
    hidden_size = 1024
    embedding_depth_lut = torch.zeros(
        (14 * 2048, hidden_size), device=device, dtype=torch.bfloat16
    )
    depth_values = torch.tensor([1, 4, 7], device=device)
    token_values = torch.tensor([3, 17, 511], device=device)
    lut_values = (0.25, 0.5, 0.75)
    for row_index in (0, 2):
        table_row = (int(depth_values[row_index]) - 1) * 2048 + int(
            token_values[row_index]
        )
        embedding_depth_lut[table_row].fill_(lut_values[row_index])
    runtime = P16DraftRuntime(
        hidden_weight=torch.eye(hidden_size, device=device, dtype=torch.bfloat16),
        output_weight=torch.eye(hidden_size, device=device, dtype=torch.bfloat16),
        output_bias=torch.zeros(hidden_size, device=device, dtype=torch.bfloat16),
        embedding_depth_lut=embedding_depth_lut,
        activation=torch.full(
            (batch_capacity, hidden_size), -7.0, device=device, dtype=torch.bfloat16
        ),
        output=torch.full(
            (batch_capacity, hidden_size), -9.0, device=device, dtype=torch.bfloat16
        ),
        output_alternate=torch.empty(
            (batch_capacity, hidden_size), device=device, dtype=torch.bfloat16
        ),
        depth_rows=torch.empty(batch_capacity, device=device, dtype=torch.long),
        active_rows=torch.empty(batch_capacity, device=device, dtype=torch.bool),
    )
    hidden_states = torch.zeros(
        (batch_size, hidden_size), device=device, dtype=torch.bfloat16
    )
    hidden_states[:, 0] = torch.tensor(
        [0.125, 0.25, 0.375], device=device, dtype=torch.bfloat16
    )
    token_values[1] = 10000
    depth_values[1] = 99
    active_rows = torch.tensor([True, False, True], device=device)

    actual = runtime.step(
        hidden_states,
        token_values,
        depth_values,
        active_rows=active_rows,
    )

    assert actual.shape == (batch_size, hidden_size)
    for row_index in (0, 2):
        projected = (hidden_states[row_index].float() + lut_values[row_index]).to(
            torch.bfloat16
        )
        activation = (projected.float() / (1.0 + torch.exp(-projected.float()))).to(
            torch.bfloat16
        )
        expected = (activation.float() + hidden_states[row_index].float()).to(
            torch.bfloat16
        )
        torch.testing.assert_close(actual[row_index], expected, atol=0, rtol=0)
    assert actual[1].eq(-9.0).all()
    assert runtime.activation[1].eq(-7.0).all()
    assert runtime.output[3].eq(-9.0).all()


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not torch.cuda.is_bf16_supported()
    or speculative_draft_triton is None,
    reason="CUDA BF16 is required",
)
@torch.inference_mode()
def test_batched_draft_gemm_matches_three_chained_gemv_steps() -> None:
    device = torch.device("cuda")
    batch_size = 4
    hidden_size = 1024
    active_rows = torch.tensor([True, False, True, True], device=device)
    active_row_indices = torch.tensor([0, 2, 3], device=device)
    embedding_depth_lut = torch.zeros(
        (14 * 2048, hidden_size), device=device, dtype=torch.bfloat16
    )
    step_depths = (
        torch.tensor([1, 99, 4, 7], device=device),
        torch.tensor([2, 99, 8, 3], device=device),
        torch.tensor([10, 0, 14, 6], device=device),
    )
    step_tokens = (
        torch.tensor([3, 10000, 511, 19], device=device),
        torch.tensor([41, 10000, 9, 2047], device=device),
        torch.tensor([202, 10000, 1023, 77], device=device),
    )
    step_embedding_values = (
        (0.25, 0.5, 0.75),
        (0.125, 0.375, 0.625),
        (0.2, 0.4, 0.8),
    )
    for step_index in range(3):
        for active_row_index, row_index in enumerate((0, 2, 3)):
            table_row = (int(step_depths[step_index][row_index]) - 1) * 2048 + int(
                step_tokens[step_index][row_index]
            )
            embedding_depth_lut[table_row].fill_(
                step_embedding_values[step_index][active_row_index]
            )

    hidden_weight = torch.eye(hidden_size, device=device, dtype=torch.bfloat16)
    output_weight = torch.eye(hidden_size, device=device, dtype=torch.bfloat16)
    output_bias = torch.zeros(hidden_size, device=device, dtype=torch.bfloat16)

    def make_runtime() -> P16DraftRuntime:
        return P16DraftRuntime(
            hidden_weight=hidden_weight,
            output_weight=output_weight,
            output_bias=output_bias,
            embedding_depth_lut=embedding_depth_lut,
            activation=torch.full(
                (batch_size, hidden_size),
                -7.0,
                device=device,
                dtype=torch.bfloat16,
            ),
            output=torch.full(
                (batch_size, hidden_size),
                -9.0,
                device=device,
                dtype=torch.bfloat16,
            ),
            output_alternate=torch.full(
                (batch_size, hidden_size),
                -11.0,
                device=device,
                dtype=torch.bfloat16,
            ),
            depth_rows=torch.empty(batch_size, device=device, dtype=torch.long),
            active_rows=torch.empty(batch_size, device=device, dtype=torch.bool),
        )

    gemv_runtime = make_runtime()
    gemm_runtime = make_runtime()
    gemm_runtime.reserve_batched_gemm(batch_size)
    gemv_hidden = torch.zeros(
        (batch_size, hidden_size), device=device, dtype=torch.bfloat16
    )
    gemv_hidden[:, 0] = torch.tensor(
        [0.125, 0.25, 0.375, 0.5], device=device, dtype=torch.bfloat16
    )
    gemm_hidden = gemv_hidden.clone()
    for step_index in range(3):
        gemm_input_hidden = gemm_hidden
        if step_index % 2 == 0:
            gemv_output = gemv_runtime.output
            gemm_output = gemm_runtime.output
        else:
            gemv_output = gemv_runtime.output_alternate
            gemm_output = gemm_runtime.output_alternate
        gemv_hidden = gemv_runtime.step(
            gemv_hidden,
            step_tokens[step_index],
            step_depths[step_index],
            active_rows=active_rows,
            hidden_output=gemv_output,
        )
        gemm_hidden = gemm_runtime.step(
            gemm_hidden,
            step_tokens[step_index],
            step_depths[step_index],
            active_rows=active_rows,
            hidden_output=gemm_output,
            use_batched_gemm=True,
        )
        torch.testing.assert_close(
            gemm_hidden[active_row_indices],
            gemv_hidden[active_row_indices],
            **BF16_GEMM_ROUNDING,
        )
        expected_input_projection = gemm_hidden.new_empty(
            (batch_size, hidden_size), dtype=torch.float32
        )
        expected_input_projection.copy_(
            torch.mm(
                gemm_input_hidden.float(),
                hidden_weight.float().T,
            )
        )
        expected_input_projection.add_(
            embedding_depth_lut[
                (step_depths[step_index] - 1).clamp(0, 13) * 2048
                + step_tokens[step_index].clamp(0, 2047)
            ].float()
        )
        expected_projection_bf16 = expected_input_projection.to(torch.bfloat16)
        expected_activation = (
            expected_projection_bf16.float()
            / (1.0 + torch.exp(-expected_projection_bf16.float()))
        ).to(torch.bfloat16)
        expected_residual = (gemm_input_hidden.float() + output_bias.float()).to(
            torch.bfloat16
        )
        expected_hidden = (expected_activation.float() + expected_residual.float()).to(
            torch.bfloat16
        )
        torch.testing.assert_close(
            gemm_hidden[active_row_indices],
            expected_hidden[active_row_indices],
            **BF16_GEMM_ROUNDING,
        )
        inactive_value = -9.0 if step_index % 2 == 0 else -11.0
        assert torch.equal(
            gemm_hidden[1],
            torch.full_like(gemm_hidden[1], inactive_value),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("batch_size", [1, 3, 32, 64])
@torch.inference_mode()
def test_packed_predictor_matches_sequential_native_hidden_and_kv_prefixes(
    batch_size: int,
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(108)
    layers = [real_shape_layer(device) for _ in range(5)]
    final_norm = RMSNorm(FUSED_HIDDEN, eps=1e-6).to(device=device, dtype=DTYPE)
    talker = real_shape_talker(device, layers, final_norm, fused=True)
    talker.predictor_device = device
    talker.code_predictor_spec_correction_forward_watch = False
    talker.code_predictor_spec_standalone_correction_forward_count = 0
    talker.code_predictor_generic_forward_count = 0
    query_embeddings = torch.randn(
        (batch_size, 3, FUSED_HIDDEN), device=device, dtype=DTYPE
    )
    packed_positions = torch.tensor([2, 3, -1], device=device, dtype=torch.long).repeat(
        batch_size
    )
    fused = talker.predictor_fused_layers
    assert fused is not None
    tile_rows: list[int] = []

    def record_packed_forward(
        *,
        layers: torch.nn.ModuleList,
        final_norm: torch.nn.Module,
        token_embeds: torch.Tensor,
        batch_size: int,
        positions: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
    ) -> torch.Tensor:
        tile_batch = batch_size
        tile_tokens = token_embeds.shape[1]
        tile_rows.append(tile_batch * tile_tokens)
        assert tile_rows[-1] <= MAX_FUSED_ROWS
        return fused.forward_packed(
            layers=layers,
            final_norm=final_norm,
            token_embeds=token_embeds,
            batch_size=batch_size,
            positions=positions,
            k_cache=k_cache,
            v_cache=v_cache,
        )

    object.__setattr__(
        talker,
        "predictor_fused_layers",
        SimpleNamespace(
            max_rows=fused.max_rows,
            shape=fused.shape,
            forward_packed=record_packed_forward,
        ),
    )
    packed_hiddens = talker.predictor_forward_packed_tokens(
        token_embeds=query_embeddings,
        positions=packed_positions,
        batch_size=batch_size,
        output=torch.empty_like(query_embeddings),
    )
    assert sum(tile_rows) == batch_size * 3
    if batch_size * 3 > MAX_FUSED_ROWS:
        assert len(tile_rows) > 1
    else:
        assert len(tile_rows) == 1
    object.__setattr__(talker, "predictor_fused_layers", fused)
    packed_key_prefix = talker.predictor_k_cache[:, :batch_size, :4].clone()
    packed_value_prefix = talker.predictor_v_cache[:, :batch_size, :4].clone()

    talker.predictor_k_cache.zero_()
    talker.predictor_v_cache.zero_()
    native_hiddens = torch.cat(
        [
            talker.predictor_forward_tokens(
                token_embeds=query_embeddings[:, offset : offset + 1],
                batch_size=batch_size,
                cache_len=offset + 2,
            )
            for offset in range(2)
        ],
        dim=1,
    )

    torch.testing.assert_close(
        packed_hiddens[:, :2], native_hiddens, atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        talker.predictor_k_cache[:, :batch_size, :4],
        packed_key_prefix,
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        talker.predictor_v_cache[:, :batch_size, :4],
        packed_value_prefix,
        atol=2e-2,
        rtol=2e-2,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    ("batch_size", "verify_width"), [(3, 2), (3, 4), (64, 2), (64, 4)]
)
@torch.inference_mode()
def test_full_batch_predictor_gemm_matches_tiled_hidden_and_kv(
    batch_size: int,
    verify_width: int,
) -> None:
    device = torch.device("cuda")
    torch.manual_seed(286)
    layers = [real_shape_layer(device) for _ in range(5)]
    final_norm = RMSNorm(FUSED_HIDDEN, eps=1e-6).to(device=device, dtype=DTYPE)
    reference = real_shape_talker(device, layers, final_norm, fused=True)
    fused = reference.predictor_fused_layers
    assert fused is not None
    runtime = FullBatchPredictorGemm(
        fused.shape,
        layers,
        64,
        device,
        DTYPE,
    )
    query_embeddings = torch.randn(
        (batch_size, verify_width, FUSED_HIDDEN), device=device, dtype=DTYPE
    )
    position_values = [
        [
            (
                2 + row_index % 7 + query_index
                if query_index <= row_index % verify_width
                else -1
            )
            for query_index in range(verify_width)
        ]
        for row_index in range(batch_size)
    ]
    positions = torch.tensor(position_values, device=device, dtype=torch.long).reshape(
        -1
    )
    initial_keys = torch.randn_like(reference.predictor_k_cache)
    initial_values = torch.randn_like(reference.predictor_v_cache)
    candidate_keys = initial_keys.clone()
    candidate_values = initial_values.clone()
    reference.predictor_k_cache.copy_(initial_keys)
    reference.predictor_v_cache.copy_(initial_values)

    actual = runtime.forward_packed(
        layers=layers,
        final_norm=final_norm,
        token_embeds=query_embeddings,
        batch_size=batch_size,
        positions=positions,
        k_cache=candidate_keys,
        v_cache=candidate_values,
    )
    expected = torch.empty_like(query_embeddings)
    tile_batch_size = max(1, min(fused.max_rows, MAX_FUSED_ROWS) // verify_width)
    for row_start in range(0, batch_size, tile_batch_size):
        row_end = min(batch_size, row_start + tile_batch_size)
        row_start_flat = row_start * verify_width
        row_end_flat = row_end * verify_width
        expected[row_start:row_end].copy_(
            fused.forward_packed(
                layers=layers,
                final_norm=final_norm,
                token_embeds=query_embeddings[row_start:row_end],
                batch_size=row_end - row_start,
                positions=positions[row_start_flat:row_end_flat],
                k_cache=reference.predictor_k_cache[:, row_start:row_end],
                v_cache=reference.predictor_v_cache[:, row_start:row_end],
            )
        )
    valid_queries = positions.view(batch_size, verify_width) >= 0
    hidden_difference = (
        actual[valid_queries].float() - expected[valid_queries].float()
    ).abs()
    torch.testing.assert_close(
        actual[valid_queries],
        expected[valid_queries],
        **BF16_GEMM_ROUNDING,
        msg=f"maximum valid hidden difference: {hidden_difference.max().item()}",
    )

    valid_slots = torch.zeros(
        (batch_size, candidate_keys.shape[2]), device=device, dtype=torch.bool
    )
    valid_positions = positions.view(batch_size, verify_width)
    valid_slots.scatter_(
        1,
        valid_positions.clamp_min(0),
        valid_queries,
    )
    changed_cache_slots = valid_slots[None, :, :, None, None].expand_as(candidate_keys)
    key_difference = (
        candidate_keys[changed_cache_slots].float()
        - reference.predictor_k_cache[changed_cache_slots].float()
    ).abs()
    value_difference = (
        candidate_values[changed_cache_slots].float()
        - reference.predictor_v_cache[changed_cache_slots].float()
    ).abs()
    torch.testing.assert_close(
        candidate_keys[changed_cache_slots],
        reference.predictor_k_cache[changed_cache_slots],
        **BF16_GEMM_ROUNDING,
        msg=f"maximum valid key difference: {key_difference.max().item()}",
    )
    torch.testing.assert_close(
        candidate_values[changed_cache_slots],
        reference.predictor_v_cache[changed_cache_slots],
        **BF16_GEMM_ROUNDING,
        msg=f"maximum valid value difference: {value_difference.max().item()}",
    )
    unchanged_cache_slots = ~changed_cache_slots
    assert torch.equal(
        candidate_keys[unchanged_cache_slots], initial_keys[unchanged_cache_slots]
    )
    assert torch.equal(
        candidate_values[unchanged_cache_slots], initial_values[unchanged_cache_slots]
    )


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(
    not grouped_lm_head_gemm_available(),
    reason="FlashInfer grouped BF16 GEMM is required",
)
@torch.inference_mode()
def test_p26_components_replay_in_conditional_child_with_current_inputs() -> None:
    device = torch.device("cuda")
    require_h200_conditional_graph(device)
    torch.manual_seed(731)
    batch_size = 3
    verify_width = 4
    layers = [real_shape_layer(device) for _ in range(5)]
    final_norm = RMSNorm(FUSED_HIDDEN, eps=1e-6).to(device=device, dtype=DTYPE)
    talker = real_shape_talker(device, layers, final_norm, fused=True)
    fused = talker.predictor_fused_layers
    assert fused is not None
    predictor_runtime = FullBatchPredictorGemm(
        fused.shape, layers, batch_size, device, DTYPE
    )
    query_embeddings = torch.randn(
        (batch_size, verify_width, FUSED_HIDDEN), device=device, dtype=DTYPE
    )
    positions = torch.tensor(
        [[3, 4, -1, -1], [6, 7, 8, -1], [10, 11, 12, 13]],
        device=device,
        dtype=torch.long,
    ).reshape(-1)
    draft_hidden_states = torch.randn(
        (batch_size, 1024), device=device, dtype=torch.bfloat16
    )
    draft_embedding_lut = torch.zeros(
        (14 * 2048, 1024), device=device, dtype=torch.bfloat16
    )
    draft_runtime = P16DraftRuntime(
        hidden_weight=torch.eye(1024, device=device, dtype=torch.bfloat16),
        output_weight=torch.eye(1024, device=device, dtype=torch.bfloat16),
        output_bias=torch.zeros(1024, device=device, dtype=torch.bfloat16),
        embedding_depth_lut=draft_embedding_lut,
        activation=torch.zeros((batch_size, 1024), device=device, dtype=torch.bfloat16),
        output=torch.zeros((batch_size, 1024), device=device, dtype=torch.bfloat16),
        output_alternate=torch.zeros(
            (batch_size, 1024), device=device, dtype=torch.bfloat16
        ),
        depth_rows=torch.empty(batch_size, device=device, dtype=torch.long),
        active_rows=torch.empty(batch_size, device=device, dtype=torch.bool),
    )
    draft_runtime.reserve_batched_gemm(batch_size)
    initial_draft_tokens = (3, 8, 19)
    initial_draft_depths = (1, 4, 7)
    draft_token_ids = torch.tensor(
        initial_draft_tokens, device=device, dtype=torch.long
    )
    draft_depths = torch.tensor(initial_draft_depths, device=device, dtype=torch.long)
    draft_active_rows = torch.ones(batch_size, device=device, dtype=torch.bool)
    for row_index, (draft_depth, draft_token) in enumerate(
        zip(initial_draft_depths, initial_draft_tokens, strict=True)
    ):
        table_row = (draft_depth - 1) * 2048 + draft_token
        draft_embedding_lut[table_row].fill_(0.125 * (row_index + 1))
    head_count = 16
    vocab_size = 2048
    lm_head_weights = torch.randn(
        (head_count, vocab_size, FUSED_HIDDEN), device=device, dtype=torch.bfloat16
    )
    grouped_runtime = GroupedLMHeadGemm(
        head_count,
        vocab_size,
        FUSED_HIDDEN,
        batch_size * verify_width,
        device,
        torch.bfloat16,
    )
    proposal_head_indices = torch.tensor([2, 2, 7], device=device, dtype=torch.long)
    proposal_active_rows = torch.tensor(
        [True, True, False], device=device, dtype=torch.bool
    )
    proposal_logits = torch.empty(
        (batch_size, vocab_size), device=device, dtype=torch.bfloat16
    )
    target_head_indices = torch.arange(
        batch_size * verify_width, device=device, dtype=torch.long
    ).remainder(head_count)
    target_active_rows = positions >= 0
    target_logits = torch.empty(
        (batch_size * verify_width, vocab_size),
        device=device,
        dtype=torch.bfloat16,
    )
    control_state = torch.zeros((2,), device=device, dtype=torch.int32)
    row_state = torch.zeros((batch_size, 3), device=device, dtype=torch.int32)
    live_rows = torch.ones(batch_size, device=device, dtype=torch.bool)
    controller_active_rows = torch.empty_like(live_rows)
    captured_predictor_outputs: list[torch.Tensor | None] = [None]

    def run_candidate_operations() -> None:
        captured_predictor_outputs[0] = predictor_runtime.forward_packed(
            layers=layers,
            final_norm=final_norm,
            token_embeds=query_embeddings,
            batch_size=batch_size,
            positions=positions,
            k_cache=talker.predictor_k_cache,
            v_cache=talker.predictor_v_cache,
        )
        draft_runtime.step(
            draft_hidden_states,
            draft_token_ids,
            draft_depths,
            active_rows=draft_active_rows,
            hidden_output=draft_runtime.output,
            use_batched_gemm=True,
        )
        grouped_runtime.project(
            draft_runtime.output,
            lm_head_weights,
            None,
            proposal_head_indices,
            proposal_active_rows,
            output=proposal_logits,
        )
        grouped_runtime.project(
            captured_predictor_outputs[0].reshape(
                batch_size * verify_width, FUSED_HIDDEN
            ),
            lm_head_weights,
            None,
            target_head_indices,
            target_active_rows,
            output=target_logits,
        )

    run_candidate_operations()
    talker.predictor_k_cache.zero_()
    talker.predictor_v_cache.zero_()
    opening_graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(opening_graph):
        control_state.zero_()
        row_state.zero_()
        row_state[:, 0].fill_(1)
        controller_active_rows.copy_(live_rows)
    opening_graph.instantiate()

    round_graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(round_graph):
        run_candidate_operations()
        row_state[:, 0].fill_(15)
        row_state[:, 1].add_(1)
        controller_active_rows.zero_()
        control_state[0].add_(1)
    round_graph.instantiate()
    controller = ConditionalGraphController(
        load_conditional_graph_extension(),
        [opening_graph, round_graph],
        control_state,
        row_state=row_state,
        active_rows=controller_active_rows,
    )
    try:
        controller.launch()
        completion_event = torch.cuda.Event()
        completion_event.record()
        completion_event.synchronize()
        first_predictor_output = captured_predictor_outputs[0]
        assert first_predictor_output is not None
        first_predictor_output = first_predictor_output.clone()
        first_draft_output = draft_runtime.output.clone()
        first_proposal_logits = proposal_logits.clone()
        first_target_logits = target_logits.clone()
        first_key_cache = talker.predictor_k_cache.clone()
        first_value_cache = talker.predictor_v_cache.clone()

        torch.manual_seed(732)
        query_embeddings.copy_(torch.randn_like(query_embeddings))
        positions.copy_(
            torch.tensor(
                [[6, 7, -1, -1], [9, 10, 11, -1], [12, 13, 14, -1]],
                device=device,
                dtype=torch.long,
            ).reshape(-1)
        )
        torch.manual_seed(733)
        draft_hidden_states.copy_(torch.randn_like(draft_hidden_states))
        draft_token_ids.copy_(torch.tensor([41, 29, 17], device=device))
        draft_depths.copy_(torch.tensor([3, 8, 12], device=device))
        replay_draft_tokens = (41, 29, 17)
        replay_draft_depths = (3, 8, 12)
        for row_index, (draft_depth, draft_token) in enumerate(
            zip(replay_draft_depths, replay_draft_tokens, strict=True)
        ):
            table_row = (draft_depth - 1) * 2048 + draft_token
            draft_embedding_lut[table_row].fill_(0.25 * (row_index + 1))
        draft_active_rows.copy_(torch.tensor([True, False, True], device=device))
        proposal_head_indices.copy_(torch.tensor([9, 4, 1], device=device))
        proposal_active_rows.copy_(torch.tensor([True, False, True], device=device))
        target_head_indices.copy_(
            torch.tensor(
                [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4],
                device=device,
                dtype=torch.long,
            )
        )
        target_active_rows.copy_(positions >= 0)
        talker.predictor_k_cache.zero_()
        talker.predictor_v_cache.zero_()
        controller.launch()
        completion_event.record()
        completion_event.synchronize()

        second_predictor_output = captured_predictor_outputs[0]
        assert second_predictor_output is not None
        assert not torch.equal(first_predictor_output, second_predictor_output)
        assert not torch.equal(first_draft_output, draft_runtime.output)
        assert not torch.equal(first_proposal_logits, proposal_logits)
        assert not torch.equal(first_target_logits, target_logits)
        assert not torch.equal(first_key_cache, talker.predictor_k_cache)
        assert not torch.equal(first_value_cache, talker.predictor_v_cache)
        assert torch.count_nonzero(target_logits[~target_active_rows]).item() == 0
        assert row_state[:, 0].eq(15).all()
        assert not controller_active_rows.any()
    finally:
        controller.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_conditional_graph_replays_selected_child_and_retains_graph_lifetime() -> None:
    device = torch.device("cuda")
    require_h200_conditional_graph(device)

    state = torch.zeros((3,), device=device, dtype=torch.int32)
    child_graphs: list[torch.cuda.CUDAGraph] = []
    for child_index in range(15):
        child_graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(child_graph):
            if child_index == 0:
                state.zero_()
                state[0].fill_(1)
            else:
                state[0].fill_(15)
                state[1].add_(1)
        child_graph.instantiate()
        child_graphs.append(child_graph)

    controller = ConditionalGraphController(
        load_conditional_graph_extension(), child_graphs, state
    )
    del child_graphs
    assert len(controller.graphs) == 15

    controller.launch()
    completion_event = torch.cuda.Event()
    completion_event.record()
    completion_event.synchronize()

    assert state.tolist() == [15, 1, 0]
    controller.close()
    assert controller.handle == 0
    assert controller.graphs == ()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_batched_conditional_graph_and_guard_handle_divergent_rows() -> None:
    device = torch.device("cuda")
    require_h200_conditional_graph(device)
    extension = load_conditional_graph_extension()
    control_state = torch.zeros((2,), device=device, dtype=torch.int32)
    row_state = torch.zeros((3, 3), device=device, dtype=torch.int32)
    live_rows = torch.tensor([True, True, False], device=device)
    active_rows = torch.empty_like(live_rows)
    increments = torch.tensor([4, 1, 0], device=device, dtype=torch.int32)

    opening_graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(opening_graph):
        control_state.zero_()
        row_state.zero_()
        row_state[:, 0].fill_(1)
        active_rows.copy_(live_rows)
    opening_graph.instantiate()

    round_graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(round_graph):
        next_depth = torch.minimum(
            row_state[:, 0] + increments, row_state[:, 0] * 0 + 15
        )
        row_state[:, 0].copy_(torch.where(active_rows, next_depth, row_state[:, 0]))
        row_state[:, 1].add_(active_rows.to(torch.int32))
        active_rows.copy_(live_rows & (row_state[:, 0] < 15))
        control_state[0].add_(1)
    round_graph.instantiate()

    controller = ConditionalGraphController(
        extension,
        [opening_graph, round_graph],
        control_state,
        row_state=row_state,
        active_rows=active_rows,
    )
    try:
        controller.launch()
        completion_event = torch.cuda.Event()
        completion_event.record()
        completion_event.synchronize()

        assert row_state.tolist() == [[15, 4, 0], [15, 14, 0], [1, 0, 0]]
        assert control_state.tolist() == [14, 0]
        assert active_rows.tolist() == [False, False, False]

        ledger, expected_states = conditional_batch_round_ledger(device)
        assert torch.equal(row_state, expected_states)
        source = torch.randn((3, 8), device=device)
        destination = torch.empty_like(source)
        extension.guard_batched_feedback(
            control_state,
            row_state,
            ledger,
            live_rows,
            source,
            destination,
        )
        torch.testing.assert_close(destination[:2], source[:2], rtol=0, atol=0)
        assert torch.count_nonzero(destination[2]).item() == 0

        invalid_control = control_state.clone()
        invalid_rows = row_state.clone()
        invalid_ledger = ledger.clone()
        invalid_ledger[0, 0, 1] = 55
        invalid_destination = torch.empty_like(source)
        extension.guard_batched_feedback(
            invalid_control,
            invalid_rows,
            invalid_ledger,
            live_rows,
            source,
            invalid_destination,
        )
        assert torch.count_nonzero(invalid_destination).item() == 0
        assert int(invalid_control[1]) != 0
    finally:
        controller.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_conditional_feedback_guard_agrees_with_host_receipt_validation() -> None:
    """The actual CUDA guard and production host validator accept/reject together."""
    device = torch.device("cuda")
    require_h200_conditional_graph(device)
    extension = load_conditional_graph_extension()

    for invalid_kind in (None, "state", "ledger"):
        receipt, device_state, device_ledger = conditional_cuda_receipt(device)
        device_state.copy_(torch.tensor([15, 14, 0], device=device, dtype=torch.int32))
        device_ledger.copy_(conditional_round_ledger(device))
        if invalid_kind == "state":
            device_state[2] = 7
        elif invalid_kind == "ledger":
            device_ledger[0, 1] = 55
        else:
            pass

        source = torch.randn((1, 8), device=device, dtype=torch.float32)
        destination = torch.empty_like(source)
        extension.guard_feedback(device_state, device_ledger, source, destination)

        pending_frame = ConditionalPendingSpeculativeFrame(
            output_codes=torch.full((1, 16, 1), 3, device=device, dtype=torch.long),
            summed_embeddings=torch.zeros((1, 1, 8), device=device),
            receipt=receipt,
            completion_recorded=True,
        )

        class GuardController:
            def guard_feedback(
                self,
                ledger: torch.Tensor,
                guard_source: torch.Tensor,
                guard_destination: torch.Tensor,
            ) -> None:
                extension.guard_feedback(
                    device_state, ledger, guard_source, guard_destination
                )

        talker = conditional_resolver_talker(receipt, pending_frame, GuardController())
        receipt.host_packet.copy_(receipt.device_packet, non_blocking=True)
        receipt.completion_event.record(torch.cuda.current_stream(device))
        receipt.completion_event.synchronize()

        if invalid_kind is None:
            torch.testing.assert_close(destination, source, rtol=0, atol=0)
            codes, embeddings = (
                PredictorSpeculativeMixin.resolve_code_predictor_conditional_frame(
                    talker, pending_frame
                )
            )
            assert torch.equal(codes, pending_frame.output_codes)
            assert embeddings.shape == (1, 1, 8)
            assert pending_frame.resolved is True
        else:
            assert torch.count_nonzero(destination).item() == 0
            assert int(receipt.host_state[2]) != 0
            with pytest.raises(RuntimeError, match="device execution failed"):
                PredictorSpeculativeMixin.resolve_code_predictor_conditional_frame(
                    talker, pending_frame
                )
            assert pending_frame.resolved is True
            assert talker.code_predictor_conditional_runtime.pending_frame is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_deferred_conditional_snapshots_survive_workspace_reuse() -> None:
    """Committed codec and guarded-feedback snapshots outlive later graph writes."""
    device = torch.device("cuda")
    require_h200_conditional_graph(device)
    extension = load_conditional_graph_extension()
    receipt, device_state, device_ledger = conditional_cuda_receipt(device)
    output_codes = torch.empty((1, 16), device=device, dtype=torch.long)
    output_embeds = torch.empty((1, 8), device=device, dtype=torch.float32)
    valid_state = torch.tensor([15, 14, 0], device=device, dtype=torch.int32)
    valid_ledger = conditional_round_ledger(device)

    class FakeConditionalController:
        launches = 0

        def launch(self) -> None:
            self.launches += 1
            output_codes.fill_(self.launches)
            output_embeds.fill_(self.launches * 10)
            device_state.copy_(valid_state)
            device_ledger.copy_(valid_ledger)

        def guard_feedback(
            self,
            ledger: torch.Tensor,
            source: torch.Tensor,
            destination: torch.Tensor,
        ) -> None:
            extension.guard_feedback(device_state, ledger, source, destination)

    controller = FakeConditionalController()
    runtime = ConditionalPredictorRuntime(
        opening_graph=SimpleNamespace(stage=lambda *_args: None),
        controller=controller,
        receipt=receipt,
    )
    talker = conditional_resolver_talker(
        receipt,
        ConditionalPendingSpeculativeFrame(
            output_codes=output_codes[:1].unsqueeze(-1),
            summed_embeddings=output_embeds[:1].unsqueeze(1),
            receipt=receipt,
        ),
        controller,
    )
    talker.code_predictor_conditional_runtime = runtime
    talker.code_predictor_p16_backend = "conditional"
    talker.code_predictor_p16_frame_ineligibility_reason = lambda *_args: None
    talker.code_predictor_spec_frame_ineligibility_reason = None
    talker.code_predictor_spec_conditional_graph_launch_count = 0
    talker.predictor_device = device
    talker.output_codes = output_codes
    talker.output_embeds = output_embeds
    talker.code_predictor_p16_semantic_positions = lambda positions: positions.to(
        device=device, dtype=torch.long
    ).reshape(-1)
    talker.ensure_code_predictor_speculative_workspace = lambda: SimpleNamespace(
        rng_pool=torch.empty((1,), device=device)
    )

    request_data = SimpleNamespace(
        output_codes=[],
        latest_stream_code_chunk=None,
        codes_ready_event=None,
        stream_codec_output=False,
        pending_feedback_queue=[],
    )
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.model = talker
    runner.p23_deferred_completion_counters = None
    runner.provisional_talker_owner = None
    runner.has_pending_code_step = True
    runner.codes_event_module = None

    for frame_index in (1, 2):
        pending_frame = (
            PredictorSpeculativeMixin.launch_code_predictor_conditional_frame(
                talker,
                torch.tensor([[7]], device=device, dtype=torch.long),
                torch.zeros((1, 1, 8), device=device),
                torch.tensor([frame_index], device=device, dtype=torch.long),
                defer_completion=True,
            )
        )
        assert pending_frame is not None
        PredictorSpeculativeMixin.complete_code_predictor_conditional_frame(
            talker, pending_frame, guard_feedback=True
        )
        runner.pending_conditional_frame_publication = (
            PendingConditionalFramePublication(
                owner_request_id="snapshot-test",
                owner_data=request_data,
                owner_generation_step=frame_index - 1,
                speculative_frame=pending_frame,
                eligibility_reason=None,
                counters_before=None,
            )
        )
        runner.resolve_pending_frame(
            runner.pending_conditional_frame_publication,
            publish=True,
            queue_feedback=True,
        )

    receipt.completion_event.synchronize()
    assert torch.equal(
        request_data.output_codes[0],
        torch.ones((16,), device=device, dtype=torch.long),
    )
    assert torch.equal(
        request_data.output_codes[1],
        torch.full((16,), 2, device=device, dtype=torch.long),
    )
    assert torch.equal(
        request_data.pending_feedback_queue[0],
        torch.full((8,), 10, device=device),
    )
    assert torch.equal(
        request_data.pending_feedback_queue[1],
        torch.full((8,), 20, device=device),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_compact_acceptance_rejects_each_proposal_position_and_accepts_bonus() -> None:
    device = torch.device("cuda")
    batch_size = 3
    draft_width = 3
    verify_width = draft_width + 1
    candidate_ids = torch.tensor([0, 1], device=device, dtype=torch.int32)
    draft_probabilities = (
        torch.tensor([0.5, 0.5], device=device, dtype=torch.float32)
        .expand(batch_size * draft_width, -1)
        .contiguous()
    )
    draft_token_ids = candidate_ids.expand(batch_size * draft_width, -1).contiguous()
    target_probabilities = torch.full(
        (batch_size * verify_width, 2), 0.5, device=device, dtype=torch.float32
    )
    target_token_ids = candidate_ids.expand(batch_size * verify_width, -1).contiguous()
    target_probabilities[1] = torch.tensor([0.25, 0.75], device=device)
    target_probabilities[4] = torch.tensor([0.1, 0.9], device=device)
    target_probabilities[8:11] = torch.tensor([1.0, 0.0], device=device)
    target_probabilities[11] = torch.tensor([0.0, 1.0], device=device)
    draft_tokens = torch.zeros(
        (batch_size, draft_width), device=device, dtype=torch.long
    )
    proposal_counts = torch.full(
        (batch_size,), draft_width, device=device, dtype=torch.long
    )
    active_rows = torch.ones((batch_size,), device=device, dtype=torch.bool)
    acceptance_uniforms = torch.tensor(
        [[0.1, 0.9, 0.1], [0.5, 0.1, 0.1], [0.0, 0.0, 0.0]],
        device=device,
        dtype=torch.float32,
    )
    correction_uniforms = torch.zeros((batch_size, verify_width), device=device)
    bonus_uniforms = torch.zeros_like(correction_uniforms)

    result = accept_speculative_candidates_compact(
        draft_tokens,
        draft_probabilities,
        draft_token_ids,
        target_probabilities,
        target_token_ids,
        proposal_counts,
        active_rows,
        acceptance_uniforms,
        correction_uniforms,
        bonus_uniforms,
    )

    assert result.accepted_draft_counts.tolist() == [1, 0, 3]
    assert result.committed_token_counts.tolist() == [2, 1, 4]
    assert result.rejected_rows.tolist() == [True, True, False]
    assert result.bonus_rows.tolist() == [False, False, True]
    assert result.invalid_rows.tolist() == [False, False, False]
    assert result.committed_tokens.tolist() == [
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 1],
    ]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_batched_compact_acceptance_handles_divergent_tails_and_padding() -> None:
    device = torch.device("cuda")
    batch_size = 4
    proposal_width = 3
    verify_width = proposal_width + 1
    candidate_ids = torch.tensor([0, 1], device=device, dtype=torch.int32)
    draft_probabilities = torch.full(
        (batch_size * proposal_width, 2), 0.5, device=device, dtype=torch.float32
    )
    draft_token_ids = candidate_ids.expand(batch_size * proposal_width, -1).contiguous()
    target_probabilities = torch.full(
        (batch_size * verify_width, 2), 0.5, device=device, dtype=torch.float32
    )
    target_probabilities[5] = torch.tensor([0.0, 1.0], device=device)
    target_probabilities[8] = torch.tensor([0.25, 0.75], device=device)
    target_token_ids = candidate_ids.expand(batch_size * verify_width, -1).contiguous()
    proposal_counts = torch.tensor([3, 1, 0, 0], device=device, dtype=torch.long)
    active_rows = torch.tensor([True, True, True, False], device=device)
    draft_tokens = torch.zeros(
        (batch_size, proposal_width), device=device, dtype=torch.long
    )
    acceptance_uniforms = torch.zeros(
        (batch_size, proposal_width), device=device, dtype=torch.float32
    )
    correction_uniforms = torch.zeros(
        (batch_size, verify_width), device=device, dtype=torch.float32
    )
    bonus_uniforms = torch.zeros_like(correction_uniforms)
    bonus_uniforms[2, 0] = 0.5

    result = accept_speculative_candidates_compact(
        draft_tokens,
        draft_probabilities,
        draft_token_ids,
        target_probabilities,
        target_token_ids,
        proposal_counts,
        active_rows,
        acceptance_uniforms,
        correction_uniforms,
        bonus_uniforms,
    )

    assert result.accepted_draft_counts.tolist() == [3, 1, 0, 0]
    assert result.committed_token_counts.tolist() == [4, 2, 1, 0]
    assert result.committed_tokens.tolist() == [
        [0, 0, 0, 0],
        [0, 1, 0, 0],
        [1, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    assert result.invalid_rows.tolist() == [False, False, False, False]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_compact_w1_samples_target_and_rejects_invalid_target_mass() -> None:
    device = torch.device("cuda")
    draft_tokens = torch.empty((1, 0), device=device, dtype=torch.long)
    draft_probabilities = torch.empty((0, 2), device=device, dtype=torch.float32)
    draft_token_ids = torch.empty((0, 2), device=device, dtype=torch.long)
    target_token_ids = torch.tensor([[5, 6]], device=device, dtype=torch.long)
    proposal_counts = torch.zeros((1,), device=device, dtype=torch.long)
    active_rows = torch.ones((1,), device=device, dtype=torch.bool)
    acceptance_uniforms = torch.empty((1, 0), device=device)
    correction_uniforms = torch.zeros((1, 1), device=device)
    bonus_uniforms = torch.tensor([[0.7]], device=device)

    valid = accept_speculative_candidates_compact(
        draft_tokens,
        draft_probabilities,
        draft_token_ids,
        torch.tensor([[0.25, 0.75]], device=device),
        target_token_ids,
        proposal_counts,
        active_rows,
        acceptance_uniforms,
        correction_uniforms,
        bonus_uniforms,
    )
    invalid = accept_speculative_candidates_compact(
        draft_tokens,
        draft_probabilities,
        draft_token_ids,
        torch.zeros((1, 2), device=device),
        target_token_ids,
        proposal_counts,
        active_rows,
        acceptance_uniforms,
        correction_uniforms,
        bonus_uniforms,
    )

    assert valid.committed_tokens.tolist() == [[6]]
    assert valid.committed_token_counts.tolist() == [1]
    assert valid.invalid_rows.tolist() == [False]
    assert invalid.committed_tokens.tolist() == [[0]]
    assert invalid.committed_token_counts.tolist() == [0]
    assert invalid.invalid_rows.tolist() == [True]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_split_top_k_probability_support_matches_seeded_native_samples() -> None:
    device = torch.device("cuda")
    sample_count = 2048
    base_logits = torch.full((1, 2048), -8.0, device=device, dtype=torch.bfloat16)
    base_logits[0, :8] = torch.tensor(
        [4.0, 3.0, 3.0, 2.0, 2.0, 1.0, 0.0, -1.0],
        device=device,
        dtype=torch.bfloat16,
    )
    logits = base_logits.expand(sample_count, -1).contiguous()
    temperatures = torch.full((sample_count,), 0.7, device=device)
    top_ks = torch.full((sample_count,), 8, device=device, dtype=torch.long)
    top_ps = torch.full((sample_count,), 0.75, device=device)
    active_rows = torch.ones((sample_count,), device=device, dtype=torch.bool)
    candidates = build_speculative_probability_candidates(
        logits,
        temperatures,
        top_ks,
        top_ps,
        active_rows,
        max_top_k=8,
        has_top_p=True,
        has_unbounded_top_k=False,
    )
    assert candidates is not None
    probabilities, token_ids = candidates
    expected_distribution = torch.zeros(2048, device=device)
    expected_distribution.scatter_add_(0, token_ids[0].long(), probabilities[0])

    seeds = torch.arange(1, sample_count + 1, device=device, dtype=torch.long)
    positions = torch.zeros_like(seeds)
    samples = sample_from_logits_with_seed_top_k_top_p(
        logits,
        temperatures,
        top_ks,
        top_ps,
        seeds,
        positions,
        max_top_k=8,
        has_top_p=True,
    )
    assert samples is not None
    observed_distribution = torch.bincount(samples, minlength=2048).float()
    observed_distribution /= sample_count
    torch.testing.assert_close(
        observed_distribution, expected_distribution, atol=0.045, rtol=0.0
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_frame_rng_pool_matches_each_round_and_draw_domain() -> None:
    device = torch.device("cuda")
    seeds = torch.tensor([17, 2**40 + 29], device=device, dtype=torch.long)
    semantic_positions = torch.tensor([0, 19], device=device, dtype=torch.long)
    num_code_groups = 16
    max_rounds = num_code_groups - 2
    max_verify_width = 4
    pool_storage = torch.empty(
        (2, 4, max_rounds, max_verify_width), device=device, dtype=torch.float32
    )
    actual_pool = speculative_uniforms_frame_pool(
        seeds,
        semantic_positions,
        num_code_groups,
        max_rounds,
        max_verify_width,
        pool_storage,
    )
    row_order = torch.tensor([1, 0], device=device, dtype=torch.long)
    reordered_pool = speculative_uniforms_frame_pool(
        seeds[row_order],
        semantic_positions[row_order],
        num_code_groups,
        max_rounds,
        max_verify_width,
        torch.empty_like(pool_storage),
    )
    assert torch.equal(reordered_pool, actual_pool[row_order])

    for round_index in range(max_rounds):
        expected = tuple(
            speculative_uniforms(
                seeds,
                semantic_positions,
                round_index,
                num_code_groups,
                (
                    max_verify_width - 1
                    if purpose in ("proposal", "acceptance")
                    else max_verify_width
                ),
                purpose,
            )
            for purpose in SPECULATIVE_DRAW_SALTS
        )
        actual = (
            actual_pool[:, 0, round_index, :3],
            actual_pool[:, 1, round_index, :3],
            actual_pool[:, 2, round_index, :4],
            actual_pool[:, 3, round_index, :4],
        )
        for actual_draws, expected_draws in zip(actual, expected, strict=True):
            assert torch.equal(actual_draws, expected_draws)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_commit_preserves_bf16_order_and_only_writes_committed_codes() -> None:
    device = torch.device("cuda")
    codec_tables = torch.randn((15, 17, 32), device=device, dtype=torch.bfloat16)
    committed_tokens = torch.tensor([[3, 8, 4, 0]], device=device, dtype=torch.long)
    commit_counts = torch.tensor([3], device=device, dtype=torch.long)
    committed_depths = torch.tensor([1], device=device, dtype=torch.long)
    output_codes = torch.full((1, 16), -1, device=device, dtype=torch.long)
    summed_embeddings = torch.randn((1, 32), device=device, dtype=torch.bfloat16)
    expected_codes = output_codes.clone()
    expected_embeddings = summed_embeddings.clone()
    for offset in range(3):
        output_depth = 2 + offset
        token_id = int(committed_tokens[0, offset].item())
        expected_codes[0, output_depth] = token_id
        expected_embeddings[0].add_(codec_tables[output_depth - 1, token_id])

    commit_speculative_codes(
        committed_tokens,
        commit_counts,
        committed_depths,
        codec_tables,
        output_codes,
        summed_embeddings,
    )

    assert torch.equal(output_codes, expected_codes)
    assert torch.equal(summed_embeddings, expected_embeddings)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_verifier_preparation_uses_projected_codec_lookup_for_one_request() -> None:
    device = torch.device("cuda")
    verify_width = 4
    hidden_size = 16
    projected_tables = torch.randn(
        (14, 32, hidden_size), device=device, dtype=torch.bfloat16
    )
    pending_tokens = torch.tensor([4], device=device, dtype=torch.long)
    draft_tokens = torch.tensor([[7, 8, 9]], device=device, dtype=torch.long)
    committed_depths = torch.tensor([1], device=device, dtype=torch.long)
    logical_kv_lengths = torch.tensor([2], device=device, dtype=torch.long)
    active_rows = torch.tensor([True], device=device)
    proposal_counts = torch.tensor([3], device=device, dtype=torch.long)
    outputs = SpeculativeVerifierInputs(
        token_embeddings=torch.empty(
            (1, verify_width, hidden_size), device=device, dtype=torch.bfloat16
        ),
        positions=torch.empty(verify_width, device=device, dtype=torch.long),
        target_head_indices=torch.empty(
            (1, verify_width), device=device, dtype=torch.long
        ),
        valid_queries=torch.empty((1, verify_width), device=device, dtype=torch.bool),
    )

    assert prepare_speculative_verification_inputs(
        pending_tokens,
        draft_tokens,
        committed_depths,
        logical_kv_lengths,
        active_rows,
        proposal_counts,
        projected_tables,
        outputs,
    )
    expected_tokens = torch.cat((pending_tokens[:, None], draft_tokens), dim=1)
    expected_depths = (
        committed_depths[:, None] + torch.arange(verify_width, device=device)[None, :]
    )
    assert torch.equal(outputs.positions, torch.tensor([2, 3, 4, 5], device=device))
    assert torch.equal(
        outputs.target_head_indices, torch.tensor([[1, 2, 3, 4]], device=device)
    )
    assert bool(outputs.valid_queries.all())
    assert torch.equal(
        outputs.token_embeddings, projected_tables[expected_depths - 1, expected_tokens]
    )
