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
from sglang_omni.models.qwen3_tts.speculative_execution import (
    ConditionalCompletionReceipt,
    ConditionalPendingSpeculativeFrame,
    ConditionalPredictorRuntime,
    PredictorSpeculativeMixin,
    conditional_receipt_packet_views,
)
from sglang_omni.models.qwen3_tts.speculative_prepare import (
    SpeculativeVerifierInputs,
    prepare_speculative_verification_inputs,
)
from sglang_omni.models.qwen3_tts.speculative_rng import (
    SPECULATIVE_DRAW_SALTS,
    speculative_uniforms,
    speculative_uniforms_frame_pool,
)
from sglang_omni.vendor.sglang.layers import RMSNorm
from tests.unit_test.qwen3_tts.test_predictor_cuda_graph import (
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@torch.inference_mode()
def test_packed_predictor_matches_sequential_native_hidden_and_kv_prefixes() -> None:
    device = torch.device("cuda")
    torch.manual_seed(108)
    layers = [real_shape_layer(device) for _ in range(5)]
    final_norm = RMSNorm(FUSED_HIDDEN, eps=1e-6).to(device=device, dtype=DTYPE)
    talker = real_shape_talker(device, layers, final_norm, fused=True)
    talker.predictor_device = device
    talker.code_predictor_spec_correction_forward_watch = False
    talker.code_predictor_spec_standalone_correction_forward_count = 0
    talker.code_predictor_generic_forward_count = 0
    query_embeddings = torch.randn((1, 3, FUSED_HIDDEN), device=device, dtype=DTYPE)
    packed_positions = torch.tensor([2, 3, -1], device=device, dtype=torch.long)
    packed_hiddens = talker.predictor_forward_packed_tokens(
        token_embeds=query_embeddings,
        positions=packed_positions,
        batch_size=1,
    )
    packed_key_prefix = talker.predictor_k_cache[:, :1, :4].clone()
    packed_value_prefix = talker.predictor_v_cache[:, :1, :4].clone()

    talker.predictor_k_cache.zero_()
    talker.predictor_v_cache.zero_()
    native_hiddens = torch.cat(
        [
            talker.predictor_forward_tokens(
                token_embeds=query_embeddings[:, offset : offset + 1],
                batch_size=1,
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
        talker.predictor_k_cache[:, :1, :4], packed_key_prefix, atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        talker.predictor_v_cache[:, :1, :4], packed_value_prefix, atol=2e-2, rtol=2e-2
    )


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
    talker.code_predictor_p16_single_position = lambda positions: positions.to(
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
