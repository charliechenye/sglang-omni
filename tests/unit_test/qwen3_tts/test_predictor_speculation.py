# SPDX-License-Identifier: Apache-2.0
"""CPU contract checks for the fixed P16 runtime helpers."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Literal

import pytest
import torch

from sglang_omni.models.qwen3_tts.engine_builder import parse_p26_components
from sglang_omni.models.qwen3_tts.speculative_execution import (
    ConditionalCompletionReceipt,
    ConditionalPendingSpeculativeFrame,
    ConditionalPredictorRuntime,
    PredictorSpeculativeMixin,
    PredictorSpeculativeOpeningGraph,
    conditional_receipt_packet_views,
)
from sglang_omni.models.qwen3_tts.speculative_prepare import SpeculativeVerifierInputs
from sglang_omni.models.qwen3_tts.speculative_runtime import (
    is_fatal_cuda_capture_error,
    speculative_sampling_fallback_reason,
)
from sglang_omni.models.qwen3_tts.speculative_workspace import (
    PredictorSpeculativeWorkspace,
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
    device_packet = torch.zeros((128,), dtype=torch.long)
    host_packet = torch.empty_like(device_packet)
    conditional_state, conditional_ledger = conditional_receipt_packet_views(
        device_packet
    )
    host_state, host_ledger = conditional_receipt_packet_views(host_packet)
    receipt = ConditionalCompletionReceipt(
        device_packet=device_packet,
        host_packet=host_packet,
        device_state=conditional_state,
        device_ledger=conditional_ledger,
        host_state=host_state,
        host_ledger=host_ledger,
        completion_event=completion_event,
    )
    output_codes = torch.zeros((1, 16), dtype=torch.long)
    output_embeddings = torch.zeros((1, 8))
    workspace = SimpleNamespace(rng_pool=torch.empty((1,)))
    staged_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    published_ledgers: list[list[list[int]]] = []

    def launch() -> None:
        conditional_state.copy_(receipt_state)
        conditional_ledger.copy_(receipt_ledger)

    def frame_ineligibility_reason(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None,
    ) -> None:
        return None

    talker = SimpleNamespace(
        code_predictor_p16_backend="conditional",
        code_predictor_conditional_runtime=ConditionalPredictorRuntime(
            opening_graph=SimpleNamespace(
                stage=lambda codes, hidden, positions: staged_inputs.append(
                    (codes, hidden, positions)
                )
            ),
            controller=SimpleNamespace(launch=launch),
            receipt=receipt,
        ),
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
        code_predictor_p16_semantic_positions=lambda positions: positions.to(
            dtype=torch.long
        ).reshape(1),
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
    talker.code_predictor_spec_correction_forward_watch = True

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
    assert talker.code_predictor_spec_correction_forward_watch is False
    assert completion_event.query_count == 1
    assert completion_event.synchronize_count == int(not event_ready)
    assert pending_frame.resolved is True
    assert talker.code_predictor_conditional_runtime.pending_frame is None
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
    assert talker.code_predictor_conditional_runtime.failed is True
    assert talker.code_predictor_spec_cuda_errors == 1
    assert talker.code_predictor_spec_invalid_probability_rows == 1
    assert talker.code_predictor_conditional_runtime.pending_frame is None


def test_failed_conditional_wait_terminates_worker_without_releasing_receipt(
    monkeypatch,
) -> None:
    """An unestablished completion cannot return to the serving scheduler."""
    import sglang_omni.models.qwen3_tts.speculative_execution as speculative_execution

    completion_event = FakeCompletionEvent(ready=False)
    termination_error = RuntimeError("fatal GPU worker termination")
    termination_calls: list[bool] = []

    def terminate_worker() -> None:
        termination_calls.append(True)
        raise termination_error

    monkeypatch.setattr(speculative_execution, "terminate_gpu_worker", terminate_worker)

    def fail_synchronize() -> None:
        completion_event.synchronize_count += 1
        raise RuntimeError("completion event wait failed")

    completion_event.synchronize = fail_synchronize
    talker = make_conditional_talker(
        torch.tensor([0, 0, 0], dtype=torch.int32),
        torch.full((14, 9), -1, dtype=torch.long),
        completion_event,
    )
    pending_frame = PredictorSpeculativeMixin.launch_code_predictor_conditional_frame(
        talker,
        torch.tensor([[7]], dtype=torch.long),
        torch.ones((1, 1, 8)),
        torch.tensor([11], dtype=torch.long),
    )
    assert isinstance(pending_frame, ConditionalPendingSpeculativeFrame)

    with pytest.raises(RuntimeError, match="fatal GPU worker termination") as error:
        PredictorSpeculativeMixin.resolve_code_predictor_conditional_frame(
            talker, pending_frame
        )

    runtime = talker.code_predictor_conditional_runtime
    assert error.value is termination_error
    assert termination_calls == [True]
    assert completion_event.query_count == 1
    assert completion_event.synchronize_count == 1
    assert runtime.failed is True
    assert runtime.pending_frame is pending_frame
    assert pending_frame.resolved is False
    assert pending_frame.completion_check_started is True
    assert pending_frame.receipt is runtime.receipt
    close_count = 0

    def close_controller() -> None:
        nonlocal close_count
        close_count += 1

    runtime.controller.close = close_controller
    with pytest.raises(RuntimeError, match="unresolved receipt"):
        PredictorSpeculativeMixin.close_code_predictor_speculative_backend(talker)
    assert close_count == 0
    assert talker.code_predictor_conditional_runtime is runtime
    assert runtime.pending_frame is pending_frame
    assert completion_event.query_count == 1


def test_failed_conditional_completion_record_terminates_worker(monkeypatch) -> None:
    import sglang_omni.models.qwen3_tts.speculative_execution as speculative_execution

    completion_event = FakeCompletionEvent()
    completion_error = RuntimeError("completion event record failed")
    termination_error = RuntimeError("fatal GPU worker termination")
    termination_calls: list[bool] = []

    def fail_record() -> None:
        completion_event.record_count += 1
        raise completion_error

    def terminate_worker() -> None:
        termination_calls.append(True)
        raise termination_error

    completion_event.record = fail_record
    monkeypatch.setattr(speculative_execution, "terminate_gpu_worker", terminate_worker)
    talker = make_conditional_talker(
        torch.tensor([15, 14, 0], dtype=torch.int32),
        torch.full((14, 9), -1, dtype=torch.long),
        completion_event,
    )

    with pytest.raises(RuntimeError, match="fatal GPU worker termination") as error:
        PredictorSpeculativeMixin.launch_code_predictor_conditional_frame(
            talker,
            torch.tensor([[7]], dtype=torch.long),
            torch.ones((1, 1, 8)),
            torch.tensor([11], dtype=torch.long),
        )

    runtime = talker.code_predictor_conditional_runtime
    assert error.value is termination_error
    assert termination_calls == [True]
    assert completion_event.record_count == 1
    assert runtime.failed is True
    assert runtime.pending_frame is not None
    assert runtime.pending_frame.completion_recorded is False


def test_conditional_controller_close_keeps_graphs_when_device_drain_fails(
    monkeypatch,
) -> None:
    import sglang_omni.models.qwen3_tts.conditional_graph as conditional_graph

    termination_error = RuntimeError("fatal GPU worker termination")
    destroyed: list[int] = []

    def fail_synchronize(_device: torch.device) -> None:
        raise RuntimeError("CUDA drain failed")

    def terminate_worker() -> None:
        raise termination_error

    monkeypatch.setattr(
        conditional_graph.torch.cuda, "device", lambda _device: nullcontext()
    )
    monkeypatch.setattr(conditional_graph.torch.cuda, "synchronize", fail_synchronize)
    monkeypatch.setattr(conditional_graph, "terminate_gpu_worker", terminate_worker)
    controller = object.__new__(conditional_graph.ConditionalGraphController)
    controller.handle = 17
    controller.state = SimpleNamespace(device=torch.device("cpu"))
    controller.extension = SimpleNamespace(destroy=destroyed.append)
    controller.graphs = (object(),)

    with pytest.raises(RuntimeError, match="fatal GPU worker termination") as error:
        conditional_graph.ConditionalGraphController.close(controller)

    assert error.value is termination_error
    assert controller.handle == 17
    assert len(controller.graphs) == 1
    assert destroyed == []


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
        code_predictor_conditional_runtime=SimpleNamespace(
            pending_frame=None,
            failed=False,
        ),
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
def test_opening_pair_writes_two_dimensional_code_output_storage(
    batch_size: int,
) -> None:
    """Opening writes must match the real output buffer for B=1 and B=2."""
    output_codes = torch.full((batch_size, 16), -1, dtype=torch.long)
    layer0_codes = torch.arange(10, 10 + batch_size, dtype=torch.long).unsqueeze(1)
    layer1_codes = torch.arange(30, 30 + batch_size, dtype=torch.long)
    pending_tokens = torch.full((batch_size,), -1, dtype=torch.long)
    embedding_buffer = torch.zeros((batch_size, 8), dtype=torch.float32)

    class FakeLmHead(torch.nn.Module):
        def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
            return (
                torch.zeros((batch_size, hidden_states.shape[1], 32)),
                None,
            )

    class FakeTalker:
        def __init__(self) -> None:
            self.output_codes = output_codes
            self.output_embeds = torch.zeros((batch_size, 8), dtype=torch.float32)
            self.input_embedding = torch.nn.Embedding(64, 8)
            self.predictor_k_cache = SimpleNamespace(dtype=torch.float32)
            self.predictor_embedding_buffer = embedding_buffer
            self.predictor_projected_buffer = None
            self.predictor_projected_embeddings = None
            self.code_predictor_spec_audit_observer = None
            self.code_predictor = SimpleNamespace(
                project_input=torch.nn.Identity(),
                lm_head=[FakeLmHead()],
                model=SimpleNamespace(
                    codec_embedding=SimpleNamespace(
                        weight=torch.zeros((16, 32, 8), dtype=torch.float32)
                    )
                ),
            )

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self.input_embedding

        def predictor_forward_tokens(
            self,
            *,
            token_embeds: torch.Tensor,
            batch_size: int,
            cache_len: int,
        ) -> torch.Tensor:
            assert batch_size == output_codes.shape[0]
            assert cache_len == 0
            return token_embeds

        def sub_seed_positions(
            self, semantic_positions: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return semantic_positions, semantic_positions

        def sample_subtalker_embedding(
            self,
            logits: torch.Tensor,
            codec_table: torch.Tensor,
            summed_embedding: torch.Tensor,
            output_code: torch.Tensor,
            projected_table: torch.Tensor | None,
            target_embedding_buffer: torch.Tensor,
            projected_buffer: torch.Tensor | None,
            seed_positions: torch.Tensor,
        ) -> None:
            output_code.copy_(layer1_codes)
            summed_embedding.copy_(
                layer1_codes.to(torch.float32)
                .unsqueeze(-1)
                .expand(-1, summed_embedding.shape[-1])
            )

    workspace = SimpleNamespace(
        committed_depths=torch.zeros((batch_size,), dtype=torch.long),
        logical_kv_lengths=torch.zeros((batch_size,), dtype=torch.long),
        pending_tokens=pending_tokens,
        preceding_hidden=torch.zeros((batch_size, 8), dtype=torch.float32),
        active_rows=torch.zeros((batch_size,), dtype=torch.bool),
        live_rows=torch.ones((batch_size,), dtype=torch.bool),
    )
    PredictorSpeculativeMixin.execute_speculative_opening_pair(
        FakeTalker(),
        layer0_codes,
        torch.zeros((batch_size, 1, 8), dtype=torch.float32),
        torch.zeros((batch_size,), dtype=torch.long),
        workspace,
    )
    code_outputs = output_codes

    assert code_outputs.shape == (batch_size, 16)
    assert code_outputs[:, 0].shape == (batch_size,)
    assert code_outputs[:, 1].shape == (batch_size,)
    assert pending_tokens.shape == (batch_size,)
    torch.testing.assert_close(code_outputs[:, 0], layer0_codes[:, 0])
    torch.testing.assert_close(code_outputs[:, 1], layer1_codes)
    torch.testing.assert_close(pending_tokens, layer1_codes)


def test_conditional_receipt_packet_views_preserve_header_and_ledger_abi() -> None:
    packet = torch.zeros((128,), dtype=torch.long)
    header, ledger = conditional_receipt_packet_views(packet)
    header.copy_(torch.tensor([15, 14, 0], dtype=torch.int32))
    ledger[0].copy_(torch.arange(9, dtype=torch.long))

    assert header.shape == (3,)
    assert header.dtype is torch.int32
    assert ledger.shape == (14, 9)
    assert ledger.dtype is torch.long
    assert ledger.data_ptr() - packet.data_ptr() == 16
    assert packet[:2].view(torch.int32)[:3].tolist() == [15, 14, 0]
    assert packet[2:11].tolist() == list(range(9))


def test_workspace_reservation_does_not_require_live_sampling_metadata() -> None:
    from sglang_omni.models.qwen3_tts.sampling_kernels import fused_raw_logit_block_k

    workspace = SimpleNamespace(
        max_batch_size=1,
        max_verify_width=4,
        candidate_width=fused_raw_logit_block_k(50),
    )
    talker = SimpleNamespace(
        code_predictor_spec_requested_width=4,
        code_predictor_spec_workspaces={50: workspace},
        code_predictor_spec_active_workspace=None,
        code_predictor_spec_effective_width=0,
        sub_sampled_max_top_k=0,
    )

    assert (
        PredictorSpeculativeMixin.ensure_code_predictor_speculative_workspace(talker)
        is workspace
    )
    assert talker.code_predictor_spec_active_workspace is workspace


@pytest.mark.parametrize(
    "positions",
    [torch.tensor([17], dtype=torch.int32), torch.tensor([[17]], dtype=torch.int32)],
)
def test_semantic_positions_keep_the_supported_values(
    positions: torch.Tensor,
) -> None:
    talker = SimpleNamespace(predictor_device=torch.device("cpu"))

    talker.sub_batch_size = 1
    normalized = PredictorSpeculativeMixin.code_predictor_p16_semantic_positions(
        talker, positions
    )

    assert normalized.shape == (1,)
    assert normalized.dtype is torch.long
    assert normalized.tolist() == [17]


def test_speculative_workspace_reserves_row_major_batch_capacity() -> None:
    batch_capacity = 3
    hidden_size = 4
    verifier_buffers = {
        verify_width: SpeculativeVerifierInputs(
            token_embeddings=torch.empty(batch_capacity, verify_width, hidden_size),
            positions=torch.empty(batch_capacity * verify_width, dtype=torch.long),
            target_head_indices=torch.empty(
                batch_capacity, verify_width, dtype=torch.long
            ),
            valid_queries=torch.empty(batch_capacity, verify_width, dtype=torch.bool),
        )
        for verify_width in range(1, 5)
    }
    workspace = PredictorSpeculativeWorkspace(
        max_batch_size=batch_capacity,
        max_verify_width=4,
        vocab_size=8,
        hidden_size=hidden_size,
        hidden_dtype=torch.bfloat16,
        device=torch.device("cpu"),
        max_top_k=4,
        candidate_width=4,
        split_top_k_chunks=1,
        seed_rows=torch.zeros(batch_capacity, dtype=torch.long),
        uniforms=None,
        rng_pool=None,
        metadata_device=torch.empty(batch_capacity, 9, dtype=torch.long),
        metadata_host=torch.empty(batch_capacity, 9, dtype=torch.long),
        verifier_input_buffers=verifier_buffers,
    )

    round_workspace = workspace.rounds[4]
    assert workspace.max_batch_size == batch_capacity
    assert round_workspace.proposal_head_offsets.tolist() == [0, 1, 2] * batch_capacity
    assert round_workspace.proposal_hidden_rows.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert round_workspace.target_logits.shape == (batch_capacity * 4, 8)
    assert round_workspace.verified_hidden_states.shape == (
        batch_capacity,
        4,
        hidden_size,
    )


def test_opening_graph_pads_non_power_of_two_batch_without_reordering() -> None:
    graph = PredictorSpeculativeOpeningGraph(
        4,
        device=torch.device("cpu"),
        hidden_size=3,
        hidden_dtype=torch.float32,
    )
    layer0_codes = torch.tensor([[3], [7], [11]], dtype=torch.long)
    talker_hidden = torch.arange(9, dtype=torch.float32).reshape(3, 1, 3)
    semantic_positions = torch.tensor([13, 17, 19], dtype=torch.long)

    graph.stage(layer0_codes, talker_hidden, semantic_positions)

    assert graph.layer0_codes[:, 0].tolist() == [3, 7, 11, 0]
    assert graph.talker_hidden[:3].equal(talker_hidden)
    assert torch.count_nonzero(graph.talker_hidden[3]) == 0
    assert graph.semantic_positions.tolist() == [13, 17, 19, 0]


def test_predictor_graph_capture_state_stages_and_restores_warmup_sampling() -> None:
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = SimpleNamespace(
        sub_batch_size=0,
        sub_has_sampled_rows=False,
        sub_sampled_max_top_k=0,
        sub_sampled_has_top_p=False,
        sub_sampled_has_unbounded_top_k=False,
        sub_has_argmax_rows=False,
        sub_temperature_tensor=torch.tensor([0.0]),
        sub_top_p_tensor=torch.tensor([0.0]),
        sub_top_k_tensor=torch.tensor([0]),
        sub_sampling_seed_tensor=torch.tensor([0]),
        sub_do_sample_tensor=torch.tensor([False]),
        sub_speculative_seed_tensor=torch.tensor([0]),
    )

    with Qwen3TTSTalker.predictor_graph_capture_state(
        talker,
        1,
        ("sampled", 50, False, False, False),
        sampling_state=(0.9, 1.0, 50, True, 1),
    ):
        assert talker.sub_batch_size == 1
        assert talker.sub_has_sampled_rows is True
        assert talker.sub_sampled_max_top_k == 50
        assert talker.sub_temperature_tensor.tolist() == [0.9]
        assert talker.sub_top_p_tensor.tolist() == [1.0]
        assert talker.sub_top_k_tensor.tolist() == [50]
        assert talker.sub_do_sample_tensor.tolist() == [True]
        assert talker.sub_sampling_seed_tensor.tolist() == [1]
        assert talker.sub_speculative_seed_tensor.tolist() == [1]

    assert talker.sub_batch_size == 0
    assert talker.sub_has_sampled_rows is False
    assert talker.sub_sampled_max_top_k == 0
    assert talker.sub_temperature_tensor.tolist() == [0.0]
    assert talker.sub_top_p_tensor.tolist() == [0.0]
    assert talker.sub_top_k_tensor.tolist() == [0]
    assert talker.sub_do_sample_tensor.tolist() == [False]
    assert talker.sub_sampling_seed_tensor.tolist() == [0]
    assert talker.sub_speculative_seed_tensor.tolist() == [0]


def test_conditional_child_capture_orders_capture_and_caller_streams(
    monkeypatch,
) -> None:
    import sglang_omni.models.qwen3_tts.speculative_execution as speculative_execution

    operations: list[str] = []

    class FakeStream:
        def __init__(self, name: str) -> None:
            self.name = name

        def wait_stream(self, other: FakeStream) -> None:
            operations.append(f"{self.name}-waits-{other.name}")

    class FakeGraph:
        def instantiate(self) -> None:
            operations.append("instantiate")

        def reset(self) -> None:
            operations.append("reset")

    caller_stream = FakeStream("caller")
    capture_stream = FakeStream("capture")
    graph = FakeGraph()

    @contextmanager
    def capture_context():
        operations.append("capture-begin")
        yield
        operations.append("capture-end")

    monkeypatch.setattr(
        speculative_execution.torch.cuda,
        "CUDAGraph",
        lambda keep_graph: graph,
    )
    monkeypatch.setattr(
        speculative_execution.torch.cuda,
        "current_stream",
        lambda device: caller_stream,
    )
    monkeypatch.setattr(
        speculative_execution.torch.cuda,
        "device",
        lambda device: nullcontext(),
    )
    monkeypatch.setattr(
        speculative_execution.torch.cuda,
        "stream",
        lambda stream: nullcontext(),
    )
    monkeypatch.setattr(
        speculative_execution.torch.cuda,
        "graph",
        lambda captured_graph, *, stream: capture_context(),
    )
    monkeypatch.setattr(
        speculative_execution.current_platform,
        "graph_capture_attention",
        nullcontext,
    )
    talker = SimpleNamespace(predictor_device=torch.device("cpu"))

    def capture_operation() -> None:
        operations.append("operation")

    captured_graph, outputs, _ = (
        PredictorSpeculativeMixin.capture_code_predictor_conditional_child(
            talker, capture_operation, capture_stream
        )
    )

    assert captured_graph is graph
    assert outputs is None
    assert operations.index("capture-waits-caller") < operations.index("operation")
    assert operations.index("operation") < operations.index("instantiate")
    assert operations.index("instantiate") < operations.index("caller-waits-capture")


def test_static_head_layout_result_is_not_recomputed_per_frame(monkeypatch) -> None:
    import sglang_omni.models.qwen3_tts.speculative_execution as speculative_execution

    monkeypatch.setattr(speculative_execution.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        speculative_execution.current_platform,
        "get_device_graph_backend",
        lambda device: object(),
    )
    monkeypatch.setattr(
        speculative_execution,
        "get_parallel",
        lambda: SimpleNamespace(tp_size=1),
    )
    monkeypatch.setattr(
        speculative_execution,
        "get_exec",
        lambda: SimpleNamespace(graph=SimpleNamespace(disable_cuda_graph=False)),
    )
    monkeypatch.setattr(
        speculative_execution, "grouped_lm_head_warp_accumulate_available", lambda: True
    )
    talker = SimpleNamespace(
        predictor_device=torch.device("cuda"),
        predictor_k_cache=SimpleNamespace(dtype=torch.bfloat16),
        predictor_cutedsl_layers=None,
        predictor_fused_layers=object(),
        code_predictor_p16_head_layout_fallback_reason="unsupported-draft-head-layout",
    )

    reason = PredictorSpeculativeMixin.code_predictor_p16_runtime_fallback_reason
    assert reason(talker) == "unsupported-draft-head-layout"
    assert reason(talker) == "unsupported-draft-head-layout"


def test_p26_components_are_opt_in_and_keep_the_batch_one_path() -> None:
    assert parse_p26_components(None) == frozenset()
    assert parse_p26_components("") == frozenset()
    for component in ("verifier", "draft", "heads"):
        selected_components = parse_p26_components(component)
        assert selected_components == frozenset((component,))
        talker = SimpleNamespace(
            code_predictor_p26_components=selected_components,
            code_predictor_p16_enabled=True,
            code_predictor_p16_backend="conditional",
        )
        assert not PredictorSpeculativeMixin.code_predictor_p26_enabled_for_batch(
            talker, component, 1
        )
        assert PredictorSpeculativeMixin.code_predictor_p26_enabled_for_batch(
            talker, component, 2
        )
        for other_component in ("verifier", "draft", "heads"):
            if other_component == component:
                continue
            assert not PredictorSpeculativeMixin.code_predictor_p26_enabled_for_batch(
                talker, other_component, 2
            )


def test_conditional_close_keeps_resources_when_controller_destroy_fails() -> None:
    class Controller:
        def close(self) -> None:
            raise RuntimeError("destroy failed")

    runtime = SimpleNamespace(
        failed=True,
        pending_frame=None,
        controller=Controller(),
        opening_graph=object(),
        receipt=ConditionalCompletionReceipt(
            device_packet=torch.zeros((128,), dtype=torch.long),
            host_packet=torch.zeros((128,), dtype=torch.long),
            device_state=torch.zeros((3,), dtype=torch.int32),
            device_ledger=torch.zeros((14, 9), dtype=torch.long),
            host_state=torch.zeros((3,), dtype=torch.int32),
            host_ledger=torch.zeros((14, 9), dtype=torch.long),
            completion_event=FakeCompletionEvent(),
        ),
    )
    talker = SimpleNamespace(
        code_predictor_conditional_runtime=runtime,
        code_predictor_spec_conditional_graph_launch_count=1,
    )

    with pytest.raises(RuntimeError, match="destroy failed"):
        PredictorSpeculativeMixin.close_code_predictor_speculative_backend(talker)

    assert talker.code_predictor_conditional_runtime is runtime
    assert talker.code_predictor_conditional_runtime.pending_frame is None
    assert talker.code_predictor_conditional_runtime.receipt is not None


def test_unresolved_conditional_frame_blocks_native_predictor_dispatch() -> None:
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = SimpleNamespace(
        code_predictor_conditional_runtime=SimpleNamespace(
            pending_frame=object(),
            failed=False,
        ),
        code_predictor_spec_requested_width=4,
        code_predictor_p16_backend="conditional",
    )

    with pytest.raises(RuntimeError, match="still pending"):
        Qwen3TTSTalker.dispatch_code_predictor(
            talker,
            torch.zeros((1, 1), dtype=torch.long),
            torch.zeros((1, 1, 8)),
            None,
        )


def test_disabled_native_api_skips_speculative_dispatch() -> None:
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    native_result = (torch.tensor([1]), torch.tensor([10]))
    calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []

    def native_forward(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        calls.append((layer0_codes, talker_hidden, semantic_positions))
        return native_result

    talker = SimpleNamespace(
        code_predictor_spec_requested_width=0,
        code_predictor_p16_backend="host",
        code_predictor_p16_enabled=False,
        code_predictor_p16_telemetry=None,
        code_predictor_forward_native=native_forward,
    )

    result = Qwen3TTSTalker.code_predictor_forward_async(
        talker,
        torch.zeros((1,), dtype=torch.long),
        torch.zeros((1, 8)),
    )

    assert result is native_result
    assert len(calls) == 1
    assert calls[0][0].shape == (1, 1)
    assert calls[0][1].shape == (1, 1, 8)


def test_native_host_and_conditional_dispatch_can_alternate_safely(
    monkeypatch,
) -> None:
    import sglang_omni.models.qwen3_tts.speculative_execution as speculative_execution
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    monkeypatch.setattr(
        speculative_execution,
        "load_conditional_graph_extension",
        lambda: pytest.fail("Predictor dispatch must not build the CUDA bridge"),
    )
    native_result = (torch.tensor([1]), torch.tensor([10]))
    host_result = (torch.tensor([2]), torch.tensor([20]))
    device_packet = torch.zeros((128,), dtype=torch.long)
    host_packet = torch.zeros_like(device_packet)
    device_state, device_ledger = conditional_receipt_packet_views(device_packet)
    host_state, host_ledger = conditional_receipt_packet_views(host_packet)
    receipt = ConditionalCompletionReceipt(
        device_packet=device_packet,
        host_packet=host_packet,
        device_state=device_state,
        device_ledger=device_ledger,
        host_state=host_state,
        host_ledger=host_ledger,
        completion_event=FakeCompletionEvent(),
    )
    pending_frame = ConditionalPendingSpeculativeFrame(
        output_codes=torch.zeros((1, 16, 1), dtype=torch.long),
        summed_embeddings=torch.zeros((1, 1, 8)),
        receipt=receipt,
    )

    def native_forward(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert layer0_codes.shape == (1, 1)
        assert talker_hidden.shape == (1, 1, 8)
        assert semantic_positions is None
        return native_result

    def host_forward(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert layer0_codes.shape == (1, 1)
        assert talker_hidden.shape == (1, 1, 8)
        assert semantic_positions is None
        return host_result

    def launch_conditional(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None,
    ) -> ConditionalPendingSpeculativeFrame:
        assert layer0_codes.shape == (1, 1)
        assert talker_hidden.shape == (1, 1, 8)
        assert semantic_positions is None
        talker.code_predictor_conditional_runtime.pending_frame = pending_frame
        return pending_frame

    talker = SimpleNamespace(
        code_predictor_spec_requested_width=0,
        code_predictor_p16_backend="host",
        code_predictor_p16_telemetry=None,
        code_predictor_spec_frame_ineligibility_reason=None,
        code_predictor_output_frame_count=0,
        code_predictor_spec_native_fallback_count=0,
        code_predictor_spec_fallback_reason=None,
        code_predictor_p16_static_fallback_reason=None,
        code_predictor_p16_enabled=True,
        code_predictor_forward_native=native_forward,
    )
    talker.code_predictor_spec_requested_width = 0
    assert (
        Qwen3TTSTalker.code_predictor_forward_async(
            talker, torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 1, 8))
        )
        is native_result
    )
    assert not hasattr(talker, "code_predictor_conditional_runtime")

    talker.code_predictor_spec_requested_width = 4
    talker.code_predictor_forward_speculative = host_forward
    assert (
        Qwen3TTSTalker.code_predictor_forward_async(
            talker, torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 1, 8))
        )
        is host_result
    )

    talker.code_predictor_p16_backend = "conditional"
    talker.code_predictor_conditional_runtime = SimpleNamespace(
        pending_frame=None,
        failed=False,
        receipt=receipt,
    )

    talker.launch_code_predictor_conditional_frame = launch_conditional
    assert (
        Qwen3TTSTalker.code_predictor_forward_async(
            talker, torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 1, 8))
        )
        is pending_frame
    )
    talker.code_predictor_spec_requested_width = 0
    with pytest.raises(RuntimeError, match="still pending"):
        Qwen3TTSTalker.code_predictor_forward_async(
            talker, torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 1, 8))
        )
    talker.code_predictor_conditional_runtime.pending_frame = None
    assert (
        Qwen3TTSTalker.code_predictor_forward_async(
            talker, torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, 1, 8))
        )
        is native_result
    )


def test_host_round_graph_hit_does_not_run_lazy_operation_factory() -> None:
    signature = ("sampled", 50, False, False, False)
    graph_key = (1, 1, 1, signature, None, "split_top_k", "compact")
    graph_replays: list[bool] = []
    graph = SimpleNamespace(
        replay=lambda: graph_replays.append(True),
        proposal_probability_backend=None,
        target_probability_backend="split_top_k",
    )
    talker = SimpleNamespace(
        predictor_graph_signature=lambda batch_size, semantic_positions: signature,
        code_predictor_spec_round_graphs={graph_key: graph},
        code_predictor_spec_round_graph_disabled=set(),
        code_predictor_spec_full_round_graph_replay_count=0,
        predictor_device=torch.device("cpu"),
    )
    operation_calls: list[bool] = []

    backends = PredictorSpeculativeMixin.try_replay_full_round_graph(
        talker,
        1,
        1,
        1,
        SimpleNamespace(semantic_positions=torch.zeros((1,), dtype=torch.long)),
        lambda: operation_calls.append(True),
    )

    assert backends == (None, "split_top_k", "compact")
    assert graph_replays == [True]
    assert operation_calls == []


def test_conditional_bridge_uses_integer_handles_for_all_entrypoints() -> None:
    from pathlib import Path

    source_path = (
        Path(__file__).parents[3] / "sglang_omni/models/qwen3_tts/conditional_graph.cu"
    )
    source = source_path.read_text()

    assert "std::uintptr_t\ncreate_controller(" in source
    assert "launch_controller(std::uintptr_t controller_address" in source
    assert "destroy_controller(std::uintptr_t controller_address" in source
    assert "constexpr int kSwitchBodies = kRoundDepths;" in source
    assert "cudaGraphSetConditional(handle, kRoundDepths);" in source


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
    talker.code_predictor_p16_backend = "conditional"
    talker.predictor_max_batch_size = 64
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


def test_prepare_decode_buffers_stages_batched_speculative_seeds_by_request() -> None:
    from sglang_omni.models.qwen3_tts.request_builders import Qwen3TTSSGLangRequestData
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = p16_eligibility_talker(telemetry=object())
    for name, dtype in (
        ("sub_temperature_tensor", torch.float32),
        ("sub_top_p_tensor", torch.float32),
        ("sub_top_k_tensor", torch.long),
        ("semantic_sampling_seed_tensor", torch.long),
        ("sub_sampling_seed_tensor", torch.long),
        ("sub_do_sample_tensor", torch.bool),
    ):
        setattr(talker, name, torch.empty(2, dtype=dtype))
    talker.sub_speculative_seed_tensor = torch.empty(2, dtype=torch.long)

    def request(request_id: str, seed: int) -> object:
        return SimpleNamespace(
            request_id=request_id,
            data=Qwen3TTSSGLangRequestData(
                semantic_sampling_seed=seed + 100,
                subtalker_dosample=True,
                subtalker_temperature=0.9,
                subtalker_top_p=1.0,
                subtalker_top_k=50,
                subtalker_sampling_seed=seed,
            ),
        )

    first = request("request-a", 17)
    second = request("request-b", 29)
    Qwen3TTSTalker.prepare_decode_buffers(talker, [first, second])
    assert talker.sub_speculative_seed_tensor.tolist() == [17, 29]
    assert talker.sub_request_ids == ("request-a", "request-b")

    Qwen3TTSTalker.prepare_decode_buffers(talker, [second, first])
    assert talker.sub_speculative_seed_tensor.tolist() == [29, 17]
    assert talker.sub_request_ids == ("request-b", "request-a")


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
    ("batch_size", "top_k", "backend", "expected_reason"),
    [
        (2, 50, "host", "unsupported_batch"),
        (2, 50, "conditional", None),
        (1, 49, "conditional", "unsupported_sampling"),
    ],
)
def test_p16_eligibility_reports_staged_unsupported_request(
    batch_size: int,
    top_k: int,
    backend: str,
    expected_reason: str | None,
) -> None:
    from sglang_omni.models.qwen3_tts.request_builders import Qwen3TTSSGLangRequestData
    from sglang_omni.models.qwen3_tts.sglang_model import Qwen3TTSTalker

    talker = p16_eligibility_talker(telemetry=object())
    talker.code_predictor_p16_backend = backend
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
            self.fail_discard = False

        def complete_request(
            self,
            request_id: str,
            graph_diagnostics: P16GraphDiagnostics | None = None,
        ) -> None:
            self.completed.append(request_id)
            self.graph_diagnostics.append(graph_diagnostics)

        def discard_request(self, request_id: str) -> None:
            self.discarded.append(request_id)
            if self.fail_discard:
                raise RuntimeError("optional telemetry discard failed")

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
        "graph_capture_memory_device_used_baseline_bytes": 0,
        "graph_capture_memory_device_used_current_bytes": 0,
        "graph_capture_memory_device_used_growth_bytes": 0,
        "graph_capture_memory_budget_bytes": 512 * 1024 * 1024,
        "graph_capture_memory_budget_exceeded": False,
    }
    telemetry = Telemetry()
    telemetry.fail_discard = True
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


def test_p16_terminal_receipt_error_is_preserved_and_discards_telemetry() -> None:
    from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner

    receipt_error = RuntimeError("completed conditional frame reported an error")
    discarded: list[str] = []

    class Telemetry:
        def discard_request(self, request_id: str) -> None:
            discarded.append(request_id)

    def fail_resolution(_frame: object) -> None:
        raise receipt_error

    pending_frame = SimpleNamespace(
        owner_request_id="failed",
        counters_before=None,
        speculative_frame=SimpleNamespace(
            deferred_completion_requested=False,
            resolved=False,
        ),
    )
    runner = SimpleNamespace(
        model=SimpleNamespace(
            code_predictor_p16_telemetry=Telemetry(),
            resolve_code_predictor_conditional_frame=fail_resolution,
        ),
        pending_conditional_frame_publication=pending_frame,
        has_pending_code_step=True,
        provisional_talker_owner=None,
        p23_deferred_completion_counters=None,
        pending_p16_frame_telemetry={"failed": object()},
        pending_p16_finish_reasons={"failed": None},
    )

    with pytest.raises(RuntimeError, match="completed conditional frame") as error:
        Qwen3TTSModelRunner.on_request_terminal(runner, "failed", succeeded=True)

    assert error.value is receipt_error
    assert runner.pending_conditional_frame_publication is pending_frame
    assert runner.has_pending_code_step is True
    assert runner.pending_p16_frame_telemetry == {}
    assert runner.pending_p16_finish_reasons == {}
    assert discarded == ["failed"]
