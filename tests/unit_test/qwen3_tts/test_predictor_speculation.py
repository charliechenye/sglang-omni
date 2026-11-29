# SPDX-License-Identifier: Apache-2.0
"""CPU contract checks for the fixed P16 runtime helpers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

import pytest
import torch

from sglang_omni.models.qwen3_tts.speculative_execution import (
    ConditionalPendingSpeculativeFrame,
    PredictorSpeculativeMixin,
)
from sglang_omni.models.qwen3_tts.speculative_runtime import (
    is_fatal_cuda_capture_error,
    speculative_opening_code_output_view,
    speculative_sampling_fallback_reason,
)
from sglang_omni.utils.predictor_layers import (
    fused_predictor_scratch_rows,
    p16_fused_predictor_scratch_rows,
    resolve_fused_predictor_width,
)


class FakeCompletionEvent:
    def __init__(self, ready: bool = True) -> None:
        self.ready = ready
        self.record_count = 0
        self.query_count = 0
        self.synchronize_count = 0

    def record(self) -> None:
        self.record_count += 1

    def query(self) -> bool:
        self.query_count += 1
        return self.ready

    def synchronize(self) -> None:
        self.synchronize_count += 1


def make_conditional_talker(
    receipt_state: torch.Tensor,
    receipt_ledger: torch.Tensor,
    completion_event: FakeCompletionEvent,
) -> SimpleNamespace:
    conditional_state = torch.zeros((3,), dtype=torch.int32)
    conditional_ledger = torch.full((14, 9), -1, dtype=torch.long)
    host_state = torch.empty_like(conditional_state)
    host_ledger = torch.empty_like(conditional_ledger)
    output_codes = torch.zeros((1, 16), dtype=torch.long)
    output_embeddings = torch.zeros((1, 8))
    workspace = SimpleNamespace(rng_pool=torch.empty((1,)))
    staged_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    published_ledgers: list[list[list[int]]] = []

    def launch() -> None:
        conditional_state.copy_(receipt_state)
        conditional_ledger.copy_(receipt_ledger)

    def normalize_positions(
        positions: torch.Tensor,
        *,
        batch_size: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        return positions.reshape(batch_size, seq_len).to(device=device)

    def frame_ineligibility_reason(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None,
    ) -> None:
        return None

    talker = SimpleNamespace(
        code_predictor_p16_backend="conditional",
        code_predictor_spec_conditional_failed=False,
        code_predictor_spec_conditional_pending_frame=None,
        code_predictor_spec_conditional_opening=SimpleNamespace(
            stage=lambda codes, hidden, positions: staged_inputs.append(
                (codes, hidden, positions)
            )
        ),
        code_predictor_spec_conditional_controller=SimpleNamespace(launch=launch),
        code_predictor_spec_conditional_host_state=host_state,
        code_predictor_spec_conditional_host_ledger=host_ledger,
        code_predictor_spec_conditional_event=completion_event,
        code_predictor_spec_conditional_state=conditional_state,
        code_predictor_spec_conditional_ledger=conditional_ledger,
        code_predictor_spec_conditional_graph_launch_count=0,
        code_predictor_spec_cuda_errors=0,
        code_predictor_spec_invalid_probability_rows=0,
        code_predictor_spec_round_count=0,
        code_predictor_spec_full_round_graph_replay_count=0,
        code_predictor_spec_opening_graph_replay_count=0,
        code_predictor_spec_proposed_count=0,
        code_predictor_spec_accepted_count=0,
        code_predictor_spec_committed_count=0,
        code_predictor_spec_bonus_count=0,
        code_predictor_spec_rejection_count=0,
        code_predictor_spec_packed_forward_count=0,
        code_predictor_spec_fused_predictor_forward_count=0,
        code_predictor_spec_draft_head_evaluation_count=0,
        code_predictor_spec_target_head_evaluation_count=0,
        code_predictor_spec_packed_query_slots=0,
        code_predictor_spec_padded_query_slots=0,
        code_predictor_spec_effective_width_histogram={},
        code_predictor_spec_probability_backend_execution_counts={"split_top_k": 0},
        code_predictor_spec_acceptance_backend_execution_counts={"compact": 0},
        code_predictor_spec_correction_forward_watch=False,
        code_predictor_spec_frame_count=0,
        code_predictor_p16_frame_ineligibility_reason=frame_ineligibility_reason,
        predictor_device=torch.device("cpu"),
        normalize_semantic_positions=normalize_positions,
        ensure_code_predictor_speculative_workspace=lambda: workspace,
        output_codes=output_codes,
        output_embeds=output_embeddings,
        publish_conditional_audit_snapshots=published_ledgers.append,
        staged_inputs=staged_inputs,
        published_ledgers=published_ledgers,
    )
    return talker


@pytest.mark.parametrize("event_ready", [True, False])
def test_conditional_launch_and_receipt_use_actual_round_ledger(
    event_ready: bool,
) -> None:
    receipt_state = torch.tensor([15, 14, 0], dtype=torch.int32)
    receipt_ledger = torch.full((14, 9), -1, dtype=torch.long)
    current_depth = 1
    for round_index in range(14):
        verify_width = min(4, 15 - current_depth)
        next_depth = current_depth + 1
        receipt_ledger[round_index] = torch.tensor(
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
            dtype=torch.long,
        )
        current_depth = next_depth
    completion_event = FakeCompletionEvent(ready=event_ready)
    talker = make_conditional_talker(receipt_state, receipt_ledger, completion_event)
    layer0_codes = torch.tensor([[7]], dtype=torch.long)
    talker_hidden = torch.ones((1, 1, 8))
    semantic_positions = torch.tensor([11], dtype=torch.long)

    pending_frame = PredictorSpeculativeMixin.launch_code_predictor_conditional_frame(
        talker, layer0_codes, talker_hidden, semantic_positions
    )

    assert isinstance(pending_frame, ConditionalPendingSpeculativeFrame)
    assert pending_frame.output_codes.shape == (1, 16, 1)
    assert pending_frame.summed_embeddings.shape == (1, 1, 8)
    assert talker.code_predictor_spec_conditional_graph_launch_count == 1
    assert completion_event.record_count == 1
    assert completion_event.query_count == completion_event.synchronize_count == 0
    assert talker.staged_inputs[0][0] is layer0_codes
    assert talker.staged_inputs[0][1] is talker_hidden
    torch.testing.assert_close(talker.staged_inputs[0][2], semantic_positions)

    resolved_codes, resolved_embeddings = (
        PredictorSpeculativeMixin.resolve_code_predictor_conditional_frame(
            talker, pending_frame
        )
    )

    assert resolved_codes.shape == (1, 16, 1)
    assert resolved_embeddings.shape == (1, 1, 8)
    assert talker.code_predictor_spec_round_count == 14
    assert talker.code_predictor_spec_full_round_graph_replay_count == 14
    assert talker.code_predictor_spec_opening_graph_replay_count == 1
    assert talker.code_predictor_spec_proposed_count == 36
    assert talker.code_predictor_spec_committed_count == 14
    assert talker.code_predictor_spec_probability_backend_execution_counts == {
        "split_top_k": 50
    }
    assert talker.code_predictor_spec_acceptance_backend_execution_counts == {
        "compact": 14
    }
    assert completion_event.query_count == 1
    assert completion_event.synchronize_count == int(not event_ready)
    assert pending_frame.resolved is True
    assert talker.code_predictor_spec_conditional_pending_frame is None
    assert talker.published_ledgers == [receipt_ledger.tolist()]
    with pytest.raises(RuntimeError, match="already resolved"):
        PredictorSpeculativeMixin.resolve_code_predictor_conditional_frame(
            talker, pending_frame
        )


def test_conditional_device_error_is_fatal_without_telemetry() -> None:
    receipt_state = torch.tensor([1, 0, 7], dtype=torch.int32)
    receipt_ledger = torch.full((14, 9), -1, dtype=torch.long)
    receipt_ledger[0] = torch.tensor([0, 1, 3, 1, 0, 1, 4, 2, 1])
    completion_event = FakeCompletionEvent()
    talker = make_conditional_talker(receipt_state, receipt_ledger, completion_event)
    pending_frame = PredictorSpeculativeMixin.launch_code_predictor_conditional_frame(
        talker,
        torch.tensor([[7]], dtype=torch.long),
        torch.ones((1, 1, 8)),
        torch.tensor([11], dtype=torch.long),
    )

    assert isinstance(pending_frame, ConditionalPendingSpeculativeFrame)
    with pytest.raises(RuntimeError, match="device execution failed with status 7"):
        PredictorSpeculativeMixin.resolve_code_predictor_conditional_frame(
            talker, pending_frame
        )

    assert completion_event.record_count == completion_event.query_count == 1
    assert completion_event.synchronize_count == 0
    assert talker.code_predictor_spec_conditional_failed is True
    assert talker.code_predictor_spec_cuda_errors == 1
    assert talker.code_predictor_spec_invalid_probability_rows == 1
    assert talker.code_predictor_spec_conditional_pending_frame is None


@pytest.mark.parametrize("backend", ["host", "conditional"])
def test_unsupported_speculative_dispatch_checks_eligibility_once(
    backend: Literal["host", "conditional"],
) -> None:
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    layer0_codes = torch.tensor([[7]], dtype=torch.long)
    talker_hidden = torch.ones((1, 1, 8))
    expected_result = (torch.tensor([1]), torch.tensor([2]))
    dispatch_calls = 0
    native_calls = 0
    talker = SimpleNamespace(
        code_predictor_spec_requested_width=4,
        code_predictor_p16_backend=backend,
        code_predictor_p16_telemetry=None,
        code_predictor_spec_frame_ineligibility_reason=None,
        code_predictor_output_frame_count=0,
        code_predictor_spec_native_fallback_count=0,
        code_predictor_spec_fallback_reason=None,
        code_predictor_p16_static_fallback_reason=None,
        code_predictor_p16_enabled=False,
    )

    def native_forward(
        codes: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal native_calls
        assert codes is layer0_codes
        assert hidden is talker_hidden
        assert positions is None
        native_calls += 1
        return expected_result

    def reject_host_speculation(
        codes: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        nonlocal dispatch_calls
        assert codes is layer0_codes
        assert hidden is talker_hidden
        assert positions is None
        dispatch_calls += 1
        talker.code_predictor_spec_frame_ineligibility_reason = "unsupported_batch"
        return None

    def reject_conditional_speculation(
        codes: torch.Tensor,
        hidden: torch.Tensor,
        positions: torch.Tensor | None,
    ) -> ConditionalPendingSpeculativeFrame | None:
        nonlocal dispatch_calls
        assert codes is layer0_codes
        assert hidden is talker_hidden
        assert positions is None
        dispatch_calls += 1
        talker.code_predictor_spec_frame_ineligibility_reason = "unsupported_batch"
        return None

    talker.code_predictor_forward_native = native_forward
    if backend == "host":
        talker.code_predictor_forward_speculative = reject_host_speculation
        result = Qwen3TTSTalker.code_predictor_forward(
            talker, layer0_codes, talker_hidden
        )
    else:
        talker.launch_code_predictor_conditional_frame = reject_conditional_speculation
        result = Qwen3TTSTalker.code_predictor_forward_async(
            talker, layer0_codes, talker_hidden
        )

    assert result is expected_result
    assert dispatch_calls == 1
    assert native_calls == 1
    assert talker.code_predictor_output_frame_count == 1
    assert talker.code_predictor_spec_native_fallback_count == 1
    assert talker.code_predictor_spec_frame_ineligibility_reason == "unsupported_batch"


@pytest.mark.parametrize("batch_size", [1, 2])
def test_opening_pair_code_output_view_supports_batched_copies(
    batch_size: int,
) -> None:
    output_codes = torch.full((batch_size, 16), -1, dtype=torch.long)
    layer0_codes = torch.arange(10, 10 + batch_size, dtype=torch.long).unsqueeze(1)
    layer1_codes = torch.arange(30, 30 + batch_size, dtype=torch.long)
    pending_tokens = torch.full((batch_size,), -1, dtype=torch.long)

    code_outputs = speculative_opening_code_output_view(output_codes, batch_size)
    code_outputs[:, 0].copy_(layer0_codes[:, 0])
    code_outputs[:, 1].copy_(layer1_codes)
    pending_tokens.copy_(code_outputs[:, 1])

    assert code_outputs.shape == (batch_size, 16)
    assert code_outputs[:, 0].shape == (batch_size,)
    assert code_outputs[:, 1].shape == (batch_size,)
    assert pending_tokens.shape == (batch_size,)
    torch.testing.assert_close(code_outputs[:, 0], layer0_codes[:, 0])
    torch.testing.assert_close(code_outputs[:, 1], layer1_codes)
    torch.testing.assert_close(pending_tokens, layer1_codes)


def test_p16_sampling_eligibility_keeps_native_fallbacks() -> None:
    assert (
        speculative_sampling_fallback_reason(
            ("request",),
            (True,),
            has_unbounded_top_k=False,
        )
        is None
    )
    assert (
        speculative_sampling_fallback_reason(
            ("request-a", "request-b"),
            (True, False),
            has_unbounded_top_k=False,
        )
        == "greedy-or-mixed-sampling-requires-native-decoding"
    )
    assert (
        speculative_sampling_fallback_reason(
            ("request",),
            (True,),
            has_unbounded_top_k=True,
        )
        == "unsupported-sampling-configuration"
    )


@pytest.mark.parametrize("capacity", [1, 2, 4, 16, 40])
def test_p16_scratch_capacity_preserves_native_rows_and_supports_c1_w4(
    capacity: int,
) -> None:
    native_rows = fused_predictor_scratch_rows(capacity, 2)
    enabled_rows = p16_fused_predictor_scratch_rows(native_rows)

    assert enabled_rows == max(native_rows, 4)
    assert resolve_fused_predictor_width(4, 1, enabled_rows, 16, 8) == 4
    assert resolve_fused_predictor_width(2, capacity, enabled_rows, 16, 8) == min(
        2, enabled_rows // capacity
    )
    if capacity == 1:
        assert native_rows == 2
        assert enabled_rows == 4
    else:
        assert enabled_rows >= native_rows


def test_p16_scratch_resize_happens_before_predictor_graph_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sglang_omni.models.qwen3_tts.speculative_execution as speculative_execution

    original = SimpleNamespace(shape=object(), max_rows=2)
    created: list[SimpleNamespace] = []

    def make_layers(shape, max_rows, device, dtype):
        del device, dtype
        value = SimpleNamespace(shape=shape, max_rows=max_rows)
        created.append(value)
        return value

    monkeypatch.setattr(speculative_execution, "FusedPredictorLayers", make_layers)
    talker = SimpleNamespace(
        predictor_fused_layers=original,
        predictor_graphs={},
        predictor_graph_capture_count=0,
        predictor_device=torch.device("cpu"),
        predictor_k_cache=torch.empty((), dtype=torch.bfloat16),
    )

    PredictorSpeculativeMixin.ensure_code_predictor_p16_fused_capacity(talker)

    assert created == [talker.predictor_fused_layers]
    assert talker.predictor_fused_layers.max_rows == 4
    assert talker.predictor_fused_layers.shape is original.shape

    talker.predictor_fused_layers = original
    talker.predictor_graphs = {"captured": object()}
    with pytest.raises(RuntimeError, match="after graph capture"):
        PredictorSpeculativeMixin.ensure_code_predictor_p16_fused_capacity(talker)


def p16_eligibility_talker(
    *, telemetry: object | None, enabled: bool = False
) -> object:
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = Qwen3TTSTalker.__new__(Qwen3TTSTalker)
    talker.config = SimpleNamespace(
        code_predictor_config=SimpleNamespace(vocab_size=2048)
    )
    talker.model = SimpleNamespace(
        codec_embedding=SimpleNamespace(weight=torch.empty(1))
    )
    talker.sub_temperature_tensor = torch.empty(1, dtype=torch.float32)
    talker.sub_top_p_tensor = torch.empty(1, dtype=torch.float32)
    talker.sub_top_k_tensor = torch.empty(1, dtype=torch.long)
    talker.semantic_sampling_seed_tensor = torch.empty(1, dtype=torch.long)
    talker.sub_sampling_seed_tensor = torch.empty(1, dtype=torch.long)
    talker.sub_do_sample_tensor = torch.empty(1, dtype=torch.bool)
    talker.decode_prep_rids = None
    talker.decode_prep_epoch = 0
    talker.sub_seed_offsets = torch.arange(1, 16, dtype=torch.long)
    talker.code_predictor_spec_requested_width = 4 if enabled else 0
    talker.code_predictor_spec_effective_width = 0
    talker.code_predictor_p16_telemetry = telemetry
    talker.code_predictor_p16_enabled = False
    talker.code_predictor_p16_static_fallback_reason = None
    talker.code_predictor_p16_runtime_fallback_reason = lambda: None
    talker.predictor_graph_signature = lambda batch_size, positions: (  # noqa: ARG005
        "sampled",
        50,
        False,
        False,
        False,
    )
    return talker


def test_p16_off_telemetry_stages_metadata_for_feature_independent_eligibility() -> (
    None
):
    from sglang_omni.models.qwen3_tts.request_builders import Qwen3TTSSGLangRequestData
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    request = SimpleNamespace(
        request_id="off-telemetry",
        data=Qwen3TTSSGLangRequestData(
            semantic_sampling_seed=11,
            subtalker_dosample=True,
            subtalker_temperature=0.9,
            subtalker_top_p=1.0,
            subtalker_top_k=50,
            subtalker_sampling_seed=17,
        ),
    )
    off_with_telemetry = p16_eligibility_talker(telemetry=object())
    Qwen3TTSTalker.prepare_decode_buffers(off_with_telemetry, [request])
    layer0 = torch.zeros((1, 1), dtype=torch.long)
    hidden = torch.zeros((1, 1, 4), dtype=torch.float32)
    assert (
        PredictorSpeculativeMixin.code_predictor_p16_frame_ineligibility_reason(
            off_with_telemetry, layer0, hidden, torch.zeros(1, dtype=torch.long)
        )
        is None
    )
    assert off_with_telemetry.sub_request_ids == ("off-telemetry",)
    assert off_with_telemetry.sub_sample_rows == (True,)
    assert off_with_telemetry.sub_sampling_parameters == ((0.9, 1.0, 50, True),)
    assert off_with_telemetry.code_predictor_spec_requested_width == 0
    assert off_with_telemetry.sub_speculative_seed_tensor is None

    off_without_telemetry = p16_eligibility_talker(telemetry=None)
    request_no_telemetry = SimpleNamespace(
        request_id="off-no-telemetry", data=request.data
    )
    Qwen3TTSTalker.prepare_decode_buffers(off_without_telemetry, [request_no_telemetry])
    assert off_without_telemetry.sub_request_ids == ()
    assert off_without_telemetry.sub_sample_rows == ()
    assert off_without_telemetry.sub_sampling_parameters == ()


def test_enabled_p16_eligibility_uses_the_same_staged_request_metadata() -> None:
    from sglang_omni.models.qwen3_tts.request_builders import Qwen3TTSSGLangRequestData
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = p16_eligibility_talker(telemetry=None, enabled=True)
    request = SimpleNamespace(
        request_id="on-eligible",
        data=Qwen3TTSSGLangRequestData(
            semantic_sampling_seed=11,
            subtalker_dosample=True,
            subtalker_temperature=0.9,
            subtalker_top_p=1.0,
            subtalker_top_k=50,
            subtalker_sampling_seed=17,
        ),
    )
    Qwen3TTSTalker.prepare_decode_buffers(talker, [request])
    candidate_width = 64
    workspace = SimpleNamespace(
        max_batch_size=1,
        max_verify_width=4,
        candidate_width=candidate_width,
    )
    talker.code_predictor_p16_enabled = True
    talker.code_predictor_p16_draft = object()
    talker.code_predictor_spec_lm_head_weights = torch.empty(1)
    talker.predictor_fused_layers = SimpleNamespace(max_rows=4)
    talker.sub_speculative_seed_tensor = torch.empty(1)
    talker.sub_speculative_uniforms_tensor = torch.empty(1)
    talker.sub_speculative_rng_pool_tensor = torch.empty(1)
    talker.code_predictor_spec_workspaces = {50: workspace}
    talker.code_predictor_spec_active_workspace = workspace
    talker.code_predictor_spec_effective_width = 4

    reason = PredictorSpeculativeMixin.code_predictor_p16_frame_ineligibility_reason(
        talker,
        torch.zeros((1, 1), dtype=torch.long),
        torch.zeros((1, 1, 4), dtype=torch.float32),
        torch.zeros(1, dtype=torch.long),
    )

    assert reason is None
    assert talker.sub_request_ids == ("on-eligible",)
    assert talker.sub_sample_rows == (True,)
    assert talker.sub_sampling_parameters == ((0.9, 1.0, 50, True),)


def test_enabled_eligible_p16_frame_fails_if_resources_are_missing() -> None:
    from sglang_omni.models.qwen3_tts.request_builders import Qwen3TTSSGLangRequestData
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = p16_eligibility_talker(telemetry=None, enabled=True)
    request = SimpleNamespace(
        request_id="missing-resources",
        data=Qwen3TTSSGLangRequestData(
            semantic_sampling_seed=11,
            subtalker_dosample=True,
            subtalker_temperature=0.9,
            subtalker_top_p=1.0,
            subtalker_top_k=50,
            subtalker_sampling_seed=17,
        ),
    )
    Qwen3TTSTalker.prepare_decode_buffers(talker, [request])
    talker.code_predictor_p16_enabled = True
    layer0 = torch.zeros((1, 1), dtype=torch.long)
    hidden = torch.zeros((1, 1, 4), dtype=torch.float32)

    with pytest.raises(RuntimeError, match="missing configured speculative resources"):
        PredictorSpeculativeMixin.code_predictor_p16_frame_ineligibility_reason(
            talker, layer0, hidden, torch.zeros(1, dtype=torch.long)
        )


@pytest.mark.parametrize(
    ("batch_size", "top_k", "expected_reason"),
    [(2, 50, "unsupported_batch"), (1, 49, "unsupported_sampling")],
)
def test_p16_eligibility_reports_staged_unsupported_request(
    batch_size: int, top_k: int, expected_reason: str
) -> None:
    from sglang_omni.models.qwen3_tts.request_builders import Qwen3TTSSGLangRequestData
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = p16_eligibility_talker(telemetry=object())
    talker.sub_temperature_tensor = torch.empty(batch_size, dtype=torch.float32)
    talker.sub_top_p_tensor = torch.empty(batch_size, dtype=torch.float32)
    talker.sub_top_k_tensor = torch.empty(batch_size, dtype=torch.long)
    talker.semantic_sampling_seed_tensor = torch.empty(batch_size, dtype=torch.long)
    talker.sub_sampling_seed_tensor = torch.empty(batch_size, dtype=torch.long)
    talker.sub_do_sample_tensor = torch.empty(batch_size, dtype=torch.bool)
    requests = [
        SimpleNamespace(
            request_id=f"unsupported-{batch_size}-{index}",
            data=Qwen3TTSSGLangRequestData(
                semantic_sampling_seed=11 + index,
                subtalker_dosample=True,
                subtalker_temperature=0.9,
                subtalker_top_p=1.0,
                subtalker_top_k=top_k,
                subtalker_sampling_seed=17 + index,
            ),
        )
        for index in range(batch_size)
    ]
    Qwen3TTSTalker.prepare_decode_buffers(talker, requests)

    reason = PredictorSpeculativeMixin.code_predictor_p16_frame_ineligibility_reason(
        talker,
        torch.zeros((batch_size, 1), dtype=torch.long),
        torch.zeros((batch_size, 1, 4), dtype=torch.float32),
        torch.zeros(batch_size, dtype=torch.long),
    )

    assert reason == expected_reason


@pytest.mark.parametrize(
    "message",
    ["CUDA error 719: unspecified launch failure", "device-side assert triggered"],
)
def test_fatal_cuda_capture_errors_are_not_retryable(message: str) -> None:
    assert is_fatal_cuda_capture_error(RuntimeError(message))


def test_ordinary_capture_error_is_not_fatal() -> None:
    assert not is_fatal_cuda_capture_error(RuntimeError("capture shape mismatch"))


def test_speculative_audit_observer_cannot_reuse_graphs_with_stale_buffers() -> None:
    talker = SimpleNamespace(
        code_predictor_spec_audit_observer=None,
        code_predictor_spec_effective_width=4,
        code_predictor_spec_round_graphs={"captured": object()},
        code_predictor_spec_opening_graphs={},
    )

    with pytest.raises(RuntimeError, match="before graph capture"):
        PredictorSpeculativeMixin.set_code_predictor_speculative_audit_observer(
            talker, lambda event, data: None
        )


def test_p16_terminal_cleanup_prevents_request_id_reuse_leaks() -> None:
    from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner
    from sglang_omni.models.qwen3_tts.speculative_telemetry import P16GraphDiagnostics

    class Telemetry:
        def __init__(self) -> None:
            self.completed: list[str] = []
            self.discarded: list[str] = []
            self.graph_diagnostics: list[P16GraphDiagnostics | None] = []

        def complete_request(
            self,
            request_id: str,
            graph_diagnostics: P16GraphDiagnostics | None = None,
        ) -> None:
            self.completed.append(request_id)
            self.graph_diagnostics.append(graph_diagnostics)

        def discard_request(self, request_id: str) -> None:
            self.discarded.append(request_id)

    diagnostics: P16GraphDiagnostics = {
        "opening_pair_graph_captures": 0,
        "full_round_graph_captures": 0,
        "graph_captures": 0,
        "graph_capture_time_ms": 0.0,
        "graph_capture_memory_allocated_baseline_bytes": 0,
        "graph_capture_memory_allocated_current_bytes": 0,
        "graph_capture_memory_allocated_growth_bytes": 0,
        "graph_capture_memory_reserved_baseline_bytes": 0,
        "graph_capture_memory_reserved_current_bytes": 0,
        "graph_capture_memory_reserved_growth_bytes": 0,
        "graph_capture_memory_budget_bytes": 512 * 1024 * 1024,
        "graph_capture_memory_budget_exceeded": False,
    }
    telemetry = Telemetry()
    runner = SimpleNamespace(
        model=SimpleNamespace(
            code_predictor_p16_telemetry=telemetry,
            predictor_speculative_graph_diagnostics=lambda: diagnostics,
        ),
        pending_p16_frame_telemetry={"reused": "stale-frame"},
        pending_p16_finish_reasons={"reused": "abort"},
        pending_conditional_frame_publication=None,
    )

    Qwen3TTSModelRunner.on_request_terminal(runner, "reused", succeeded=False)

    assert runner.pending_p16_frame_telemetry == {}
    assert runner.pending_p16_finish_reasons == {}
    assert telemetry.discarded == ["reused"]

    runner.pending_p16_frame_telemetry["reused"] = "new-frame"
    runner.pending_p16_finish_reasons["reused"] = None
    Qwen3TTSModelRunner.on_request_terminal(runner, "reused", succeeded=True)

    assert runner.pending_p16_frame_telemetry == {}
    assert runner.pending_p16_finish_reasons == {}
    assert telemetry.completed == ["reused"]
    assert telemetry.graph_diagnostics == [diagnostics]
