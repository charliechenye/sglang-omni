# SPDX-License-Identifier: Apache-2.0
"""Contracts of the Qwen3-TTS decode step around the code predictor.

The layer 0 token id is the only value the host reads from a step, so its
pinned copy is enqueued before the predictor and the token finalize wait returns
while the predictor still runs. Conditional frames normally resolve at output
finalization; the opt-in P23 path stages guarded feedback before the next sample.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

import pytest
import torch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.qwen3_tts import request_builders
from sglang_omni.models.qwen3_tts.model_runner import (
    PendingConditionalFrameOwner,
    PendingConditionalFramePublication,
    Qwen3TTSModelRunner,
)
from sglang_omni.models.qwen3_tts.request_builders import Qwen3TTSSGLangRequestData
from sglang_omni.models.qwen3_tts.speculative_execution import (
    ConditionalCompletionReceipt,
    ConditionalPendingSpeculativeFrame,
    conditional_receipt_packet_views,
)
from sglang_omni.models.qwen3_tts.speculative_telemetry import P16FrameTelemetry
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.sglang_backend.output_processor import SGLangOutputProcessor
from sglang_omni.scheduling.types import RequestOutput

EOS = 42
PREDICTOR_CYCLES = 1_000_000_000


class FakeCompletionEvent:
    def query(self) -> bool:
        return True

    def record(self) -> None:
        return None

    def synchronize(self) -> None:
        return None


@pytest.fixture(autouse=True)
def require_cuda_for_accelerator_tests(request: pytest.FixtureRequest):
    if request.node.get_closest_marker("accelerator") and not torch.cuda.is_available():
        pytest.skip("token id staging on a stream needs CUDA")


def make_runner(code_predictor_forward, device: torch.device) -> Qwen3TTSModelRunner:
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.has_pending_code_step = False
    runner.token_id_host_bufs = None
    runner.token_id_host_slot = 0
    runner.token_id_events = []
    runner.token_id_event_slot = 0
    runner.pending_conditional_frame_publication = None
    runner.p23_deferred_completion_enabled = False
    runner.p23_deferred_completion_counters = None
    runner.provisional_talker_owner = None
    runner.model = SimpleNamespace(
        config=SimpleNamespace(codec_eos_token_id=EOS),
        code_predictor_p16_enabled=False,
        code_predictor_p16_backend="host",
        code_predictor_forward=code_predictor_forward,
        output_codes=torch.zeros((4, 3), dtype=torch.long, device=device),
        output_embeds=torch.zeros((4, 2), device=device),
    )
    return runner


def make_p23_runner(
    model: SimpleNamespace,
    counters: dict[str, int] | None = None,
) -> Qwen3TTSModelRunner:
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    vars(model).setdefault(
        "code_predictor_conditional_runtime",
        SimpleNamespace(pending_frame=None),
    )
    runner.model = model
    runner.pending_conditional_frame_publication = None
    runner.p23_deferred_completion_enabled = True
    runner.p23_deferred_completion_counters = counters
    runner.provisional_talker_owner = None
    runner.has_pending_code_step = False
    runner.codes_event_module = None
    runner.pending_p16_frame_telemetry = {}
    runner.pending_p16_finish_reasons = {}
    runner.token_id_host_bufs = None
    runner.token_id_host_slot = 0
    runner.token_id_events = []
    runner.token_id_event_slot = 0
    runner.row_ids_cache = None
    runner.beam_coordinator = None
    runner.retain_prefill_input_embeds = False
    runner.retained_prefill_input_embeds = None
    runner.leading_silence_mask_frames = 0
    runner.silence_codec_ids = torch.empty((0,), dtype=torch.long)
    return runner


@pytest.mark.parametrize(
    ("batch_size", "enabled", "backend", "is_decode", "expected"),
    [
        (1, True, "conditional", True, True),
        (2, True, "conditional", True, True),
        (1, False, "conditional", True, False),
        (1, True, "host", True, False),
        (1, True, "conditional", False, False),
    ],
)
def test_deferred_eligibility_uses_initialized_capacity_and_actual_batch(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
    enabled: bool,
    backend: str,
    is_decode: bool,
    expected: bool,
) -> None:
    """Deferral requires initialized Conditional support for the actual batch."""

    def initialize_base(
        runner: Qwen3TTSModelRunner,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
    ) -> None:
        runner.device = torch.device("cpu")

    monkeypatch.setattr(ModelRunner, "__init__", initialize_base)
    monkeypatch.setenv("SGLANG_OMNI_QTTS_P23_DEFERRED_COMPLETION", "1")
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    tp_worker = ModelWorker.__new__(ModelWorker)
    tp_worker.server_args = SimpleNamespace(max_running_requests=64)
    output_processor = SGLangOutputProcessor.__new__(SGLangOutputProcessor)
    runner.__init__(
        tp_worker,
        output_processor,
        leading_silence_mask_frames=0,
        silence_codec_ids=torch.empty((0,), dtype=torch.long),
    )

    _, forward_batch, requests = step(torch.zeros(batch_size, dtype=torch.long))
    runner.model = SimpleNamespace(
        code_predictor_p16_enabled=enabled,
        code_predictor_p16_backend=backend,
        code_predictor_p16_frame_ineligibility_reason=lambda *_args: None,
    )
    for request in requests:
        request.data.stage_payload = SimpleNamespace(data={"task_type": "CustomVoice"})
    forward_batch.forward_mode = SimpleNamespace(is_decode=lambda: is_decode)

    assert (
        runner.can_defer_conditional_completion(
            forward_batch,
            requests,
            torch.zeros((batch_size, 1), dtype=torch.long),
            torch.zeros((batch_size, 1, 2)),
            torch.zeros((batch_size,), dtype=torch.long),
        )
        is expected
    )


def test_original_conditional_dispatch_stays_non_deferred_without_p23() -> None:
    result, forward_batch, requests = step(torch.tensor([7], dtype=torch.long))
    output_codes = torch.tensor([[[7], [8], [9]]], dtype=torch.long)
    output_embeddings = torch.tensor([[[0.7, 0.8]]])
    pending_frame = make_pending_frame(output_codes, output_embeddings)
    pending_frame.completion_recorded = True
    dispatches: list[str] = []

    def conditional_forward(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None = None,
    ) -> ConditionalPendingSpeculativeFrame:
        assert layer0_codes.shape == (1, 1)
        assert talker_hidden.shape == (1, 1, 2)
        assert semantic_positions is not None
        dispatches.append("conditional")
        return pending_frame

    runner = make_p23_runner(
        SimpleNamespace(
            code_predictor_p16_enabled=True,
            code_predictor_p16_backend="conditional",
            code_predictor_p16_telemetry=None,
            code_predictor_spec_frame_ineligibility_reason=None,
            code_predictor_forward_async=conditional_forward,
        )
    )
    runner.p23_deferred_completion_enabled = False
    runner.p23_deferred_completion_counters = None
    assert runner.requires_scheduler_thread_ownership() is True
    runner.stage_token_ids = lambda _result, _ids: None
    runner.sample_positions = lambda _batch, _device: None

    runner.collect_codes(result, forward_batch, None, requests)

    assert dispatches == ["conditional"]
    assert runner.pending_conditional_frame_publication is not None
    assert (
        runner.pending_conditional_frame_publication.speculative_frame is pending_frame
    )
    assert pending_frame.deferred_completion_requested is False
    runner.model.code_predictor_p16_enabled = False
    assert runner.requires_scheduler_thread_ownership() is False


def test_conditional_runtime_frame_blocks_resource_transition_before_publication() -> (
    None
):
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.pending_conditional_frame_publication = None
    runner.provisional_talker_owner = None
    runner.model = SimpleNamespace(
        code_predictor_conditional_runtime=SimpleNamespace(pending_frame=object())
    )

    assert runner.can_flush_cache() is False


def make_pending_frame(
    output_codes: torch.Tensor,
    summed_embeddings: torch.Tensor,
) -> ConditionalPendingSpeculativeFrame:
    device_packet = torch.zeros((128,), dtype=torch.long, device=output_codes.device)
    host_packet = torch.zeros((128,), dtype=torch.long)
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
    return ConditionalPendingSpeculativeFrame(
        output_codes=output_codes,
        summed_embeddings=summed_embeddings,
        receipt=receipt,
    )


def make_publication(
    request: SimpleNamespace,
    frame: ConditionalPendingSpeculativeFrame,
    generation_step: int = 0,
) -> PendingConditionalFramePublication:
    return PendingConditionalFramePublication(
        owner_request_id=request.request_id,
        owner_data=request.data,
        owner_generation_step=generation_step,
        speculative_frame=frame,
        eligibility_reason=None,
        counters_before=None,
    )


def step(ids: torch.Tensor):
    batch_size = ids.shape[0]
    result = SimpleNamespace(
        next_token_ids=ids,
        logits_output=SimpleNamespace(
            hidden_states=torch.ones((batch_size, 2), device=ids.device)
        ),
    )
    forward_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        input_ids=torch.zeros((batch_size,), dtype=torch.long, device=ids.device),
        positions=torch.full((batch_size,), 3, dtype=torch.long, device=ids.device),
    )
    requests = [
        SimpleNamespace(
            request_id=f"r{row}",
            data=Qwen3TTSSGLangRequestData(
                req=SimpleNamespace(inflight_middle_chunks=0)
            ),
        )
        for row in range(batch_size)
    ]
    return result, forward_batch, requests


def test_collect_codes_stages_the_ids_before_the_predictor_runs():
    ids = torch.tensor([7, EOS, 9], dtype=torch.long)
    result, forward_batch, requests = step(ids)
    staged_when_called = []

    def code_predictor_forward(layer0_codes, hidden, semantic_positions=None):
        staged_when_called.append(
            result._host_token_ids
        )  # noqa: leading-underscore  # production name
        runner.model.output_codes[:3] = layer0_codes + torch.arange(3)
        runner.model.output_embeds[:3] = layer0_codes.to(torch.float32)

    runner = make_runner(code_predictor_forward, torch.device("cpu"))

    runner.collect_codes(result, forward_batch, object(), requests)

    assert len(staged_when_called) == 1
    assert staged_when_called[0] is ids

    outputs = {
        req.request_id: RequestOutput(req.request_id, data=int(ids[row]))
        for row, req in enumerate(requests)
    }
    runner.post_process_outputs(result, SimpleNamespace(requests=requests), outputs)
    runner.model.output_codes.zero_()
    runner.model.output_embeds.zero_()

    assert [c.tolist() for c in requests[0].data.output_codes] == [[7, 8, 9]]
    assert requests[0].data.pending_feedback_queue[0].tolist() == [7.0, 7.0]
    assert requests[1].data.output_codes == []
    assert len(requests[1].data.pending_feedback_queue) == 0
    assert [c.tolist() for c in requests[2].data.output_codes] == [[9, 10, 11]]
    assert requests[2].data.pending_feedback_queue[0].tolist() == [9.0, 9.0]
    assert [request.data.speech_output_tokens for request in requests] == [1, 1, 1]


def test_conditional_frame_resolves_once_before_outputs_are_published():
    result, forward_batch, requests = step(torch.tensor([7], dtype=torch.long))
    output_codes = torch.tensor([[[7], [8], [9]]], dtype=torch.long)
    output_embeds = torch.tensor([[0.7, 0.8]])
    pending_frame = make_pending_frame(output_codes, output_embeds.unsqueeze(1))
    pending_frames = [
        pending_frame,
        make_pending_frame(output_codes, output_embeds.unsqueeze(1)),
        make_pending_frame(output_codes, output_embeds.unsqueeze(1)),
    ]
    expected_pending_frames = tuple(pending_frames)
    resolved_frames = []

    def launch_async(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None = None,
    ) -> ConditionalPendingSpeculativeFrame:
        return pending_frames.pop(0)

    def resolve_frame(frame: ConditionalPendingSpeculativeFrame) -> None:
        resolved_frames.append(frame)
        frame.resolved = True

    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.pending_conditional_frame_publication = None
    runner.p23_deferred_completion_counters = None
    runner.provisional_talker_owner = None
    runner.has_pending_code_step = False
    runner.token_id_host_bufs = None
    runner.token_id_host_slot = 0
    runner.token_id_events = []
    runner.token_id_event_slot = 0
    runner.model = SimpleNamespace(
        config=SimpleNamespace(codec_eos_token_id=EOS),
        code_predictor_p16_enabled=True,
        code_predictor_p16_backend="conditional",
        code_predictor_p16_telemetry=None,
        code_predictor_forward_async=launch_async,
        resolve_code_predictor_conditional_frame=resolve_frame,
        output_codes=output_codes,
        output_embeds=output_embeds,
    )

    runner.collect_codes(result, forward_batch, object(), requests)
    assert resolved_frames == []
    assert requests[0].data.output_codes == []

    with pytest.raises(RuntimeError, match="frame is still pending"):
        runner.collect_codes(
            SimpleNamespace(next_token_ids=None), forward_batch, object(), requests
        )
    assert runner.pending_conditional_frame_publication is not None
    assert runner.has_pending_code_step is True

    runner.post_process_outputs(
        result,
        SimpleNamespace(requests=requests),
        {requests[0].request_id: RequestOutput(requests[0].request_id, data=7)},
    )

    assert resolved_frames == [pending_frame]
    assert requests[0].data.output_codes[0].tolist() == [[7], [8], [9]]
    assert requests[0].data.pending_feedback_queue[0].tolist() == [0.7, 0.8]
    assert runner.pending_conditional_frame_publication is not None
    assert (
        runner.pending_conditional_frame_publication.speculative_frame is pending_frame
    )
    assert runner.has_pending_code_step is True

    output_codes.copy_(torch.tensor([[[10], [11], [12]]], dtype=torch.long))
    output_embeds.copy_(torch.tensor([[1.0, 2.0]]))
    second_result, second_forward_batch, _ = step(torch.tensor([8], dtype=torch.long))
    runner.collect_codes(second_result, second_forward_batch, object(), requests)
    runner.post_process_outputs(
        second_result,
        SimpleNamespace(requests=requests),
        {requests[0].request_id: RequestOutput(requests[0].request_id, data=8)},
    )

    assert [codes.tolist() for codes in requests[0].data.output_codes] == [
        [[7], [8], [9]],
        [[10], [11], [12]],
    ]
    assert [
        embeddings.tolist() for embeddings in requests[0].data.pending_feedback_queue
    ] == [[0.7, 0.8], [1.0, 2.0]]

    reused_result, reused_forward_batch, reused_requests = step(
        torch.tensor([9], dtype=torch.long)
    )
    output_codes.copy_(torch.tensor([[[20], [21], [22]]], dtype=torch.long))
    output_embeds.copy_(torch.tensor([[2.0, 3.0]]))
    runner.collect_codes(reused_result, reused_forward_batch, object(), reused_requests)
    replacement_request = SimpleNamespace(
        request_id=reused_requests[0].request_id,
        data=Qwen3TTSSGLangRequestData(req=SimpleNamespace(inflight_middle_chunks=0)),
    )

    with pytest.raises(RuntimeError, match="output owner changed"):
        runner.post_process_outputs(
            reused_result,
            SimpleNamespace(requests=[replacement_request]),
            {
                replacement_request.request_id: RequestOutput(
                    replacement_request.request_id, data=9
                )
            },
        )

    assert resolved_frames == list(expected_pending_frames)
    assert replacement_request.data.output_codes == []
    assert replacement_request.data.pending_feedback_queue == []
    assert runner.pending_conditional_frame_publication is None


def test_conditional_completion_error_prevents_code_and_feedback_publication():
    result, forward_batch, requests = step(torch.tensor([7], dtype=torch.long))
    pending_frame = make_pending_frame(
        torch.tensor([[[7], [8], [9]]], dtype=torch.long),
        torch.tensor([[[0.7, 0.8]]]),
    )

    def launch_async(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None = None,
    ) -> ConditionalPendingSpeculativeFrame:
        assert layer0_codes.shape == (1, 1)
        assert talker_hidden.shape == (1, 1, 2)
        assert semantic_positions is not None
        return pending_frame

    def fail_receipt(frame: ConditionalPendingSpeculativeFrame) -> None:
        assert frame is pending_frame
        raise RuntimeError("invalid conditional receipt")

    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.has_pending_code_step = False
    runner.token_id_host_bufs = None
    runner.token_id_host_slot = 0
    runner.token_id_events = []
    runner.token_id_event_slot = 0
    runner.pending_conditional_frame_publication = None
    runner.p23_deferred_completion_counters = None
    runner.provisional_talker_owner = None
    runner.model = SimpleNamespace(
        config=SimpleNamespace(codec_eos_token_id=EOS),
        code_predictor_p16_enabled=True,
        code_predictor_p16_backend="conditional",
        code_predictor_p16_telemetry=None,
        code_predictor_forward_async=launch_async,
        resolve_code_predictor_conditional_frame=fail_receipt,
        output_codes=pending_frame.output_codes,
        output_embeds=pending_frame.summed_embeddings,
    )
    runner.collect_codes(result, forward_batch, object(), requests)

    with pytest.raises(RuntimeError, match="invalid conditional receipt"):
        runner.post_process_outputs(
            result,
            SimpleNamespace(requests=requests),
            {requests[0].request_id: RequestOutput(requests[0].request_id, data=7)},
        )

    assert requests[0].data.output_codes == []
    assert requests[0].data.pending_feedback_queue == []
    assert runner.pending_conditional_frame_publication is not None
    assert (
        runner.pending_conditional_frame_publication.speculative_frame is pending_frame
    )
    assert runner.has_pending_code_step is True


@pytest.mark.parametrize("receipt_valid", [True, False])
def test_deferred_frame_orders_forward_receipt_and_sampling(
    receipt_valid: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    result, forward_batch, requests = step(torch.tensor([7], dtype=torch.long))
    request_data = requests[0].data
    request_data.stage_payload = SimpleNamespace(data={"task_type": "CustomVoice"})
    request_data.pending_text_queue.append(torch.tensor([0.1, 0.2]))
    model_codes = torch.tensor([[[7], [8], [9]]], dtype=torch.long)
    model_embeddings = torch.tensor([[0.7, 0.8]])
    pending_frame = make_pending_frame(model_codes, model_embeddings.unsqueeze(1))
    pending_frame.deferred_completion_requested = True
    next_predictor_frame = make_pending_frame(
        torch.tensor([[[10], [11], [12]]], dtype=torch.long),
        torch.tensor([[[1.0, 1.1]]]),
    )
    launch_results = [pending_frame, next_predictor_frame]
    events: list[str] = []
    resolve_calls: list[ConditionalPendingSpeculativeFrame] = []

    def launch_async(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None = None,
        *,
        defer_completion: bool = False,
    ) -> ConditionalPendingSpeculativeFrame:
        assert defer_completion is True
        assert semantic_positions is not None
        assert runner.pending_conditional_frame_publication is None
        return launch_results.pop(0)

    def complete_frame(
        frame: ConditionalPendingSpeculativeFrame,
        *,
        guard_feedback: bool,
    ) -> None:
        assert frame is pending_frame
        assert guard_feedback is True
        frame.output_codes = model_codes.detach().clone()
        if receipt_valid:
            frame.summed_embeddings = model_embeddings.detach().clone().unsqueeze(1)
        else:
            frame.summed_embeddings = torch.zeros_like(model_embeddings.unsqueeze(1))
        frame.snapshot_ready_event = FakeCompletionEvent()
        frame.completion_recorded = True
        events.append("snapshot")

    def resolve_frame(frame: ConditionalPendingSpeculativeFrame) -> None:
        assert frame is pending_frame
        resolve_calls.append(frame)
        events.append("resolve")
        frame.resolved = True
        if not receipt_valid:
            raise RuntimeError("invalid receipt")
        else:
            pass

    runner = make_p23_runner(
        SimpleNamespace(
            config=SimpleNamespace(codec_eos_token_id=EOS),
            code_predictor_p16_enabled=True,
            code_predictor_p16_backend="conditional",
            code_predictor_p16_frame_ineligibility_reason=lambda *_args: None,
            code_predictor_p16_telemetry=None,
            code_predictor_spec_frame_ineligibility_reason=None,
            code_predictor_forward_async=launch_async,
            complete_code_predictor_conditional_frame=complete_frame,
            resolve_code_predictor_conditional_frame=resolve_frame,
            output_codes=model_codes,
            output_embeds=model_embeddings,
            decode_feedback_embedding=SimpleNamespace(
                weight=torch.zeros((4, 2), dtype=torch.float32)
            ),
            prepare_decode_buffers=lambda active_requests: events.append("prepare"),
        )
    )
    runner.p23_deferred_completion_counters = {
        "deferred_frames": 0,
        "early_talker_forwards": 0,
        "resolved_deferred_frames": 0,
        "receipt_failures": 0,
    }
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_tts.model_runner.has_device_streams",
        lambda device: True,
    )
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda device: SimpleNamespace(
            current_stream=lambda active_device: SimpleNamespace(
                wait_event=lambda event: events.append("feedback_wait")
            )
        ),
    )

    def forward(active_forward_batch):
        assert runner.pending_conditional_frame_publication is not None
        assert (
            runner.provisional_talker_owner
            is runner.pending_conditional_frame_publication
        )
        assert resolve_calls == []
        expected_feedback = (
            torch.tensor([0.8, 1.0]) if receipt_valid else torch.tensor([0.1, 0.2])
        )
        assert torch.equal(
            runner.model.decode_feedback_embedding.weight[0], expected_feedback
        )
        events.append("forward")
        return SimpleNamespace(
            logits_output=SimpleNamespace(
                next_token_logits=torch.zeros((1, 8), dtype=torch.float32)
            ),
            next_token_ids=None,
        )

    runner.tp_worker = SimpleNamespace(forward_batch_generation=forward)
    runner.collect_codes(result, forward_batch, object(), requests)
    runner.post_process_outputs(
        result,
        SimpleNamespace(requests=requests),
        {requests[0].request_id: RequestOutput(requests[0].request_id, data=7)},
    )
    assert events == ["snapshot"]
    assert request_data.output_codes == []
    assert len(request_data.pending_feedback_queue) == 0
    model_codes.zero_()
    model_embeddings.zero_()
    request_data.generation_steps = 1

    forward_batch.input_ids = torch.zeros((1,), dtype=torch.long)
    schedule_batch = SimpleNamespace(is_prefill_only=False)

    def sample_next_token_ids(
        logits_output,
        active_forward_batch,
        active_schedule_batch,
        active_requests,
    ):
        assert receipt_valid
        assert len(active_requests[0].data.output_codes) == 1
        assert active_requests[0].data.output_codes[0].shape == (3,)
        assert active_requests[0].data.output_codes[0].flatten().tolist() == [7, 8, 9]
        assert len(active_requests[0].data.pending_feedback_queue) == 0
        assert len(active_requests[0].data.decode_input_embeds) == 1
        events.append("sample")
        return torch.tensor([8], dtype=torch.long)

    runner.sample_next_token_ids = sample_next_token_ids
    if receipt_valid:
        runner.prepare_and_forward(forward_batch, schedule_batch, requests, False)
    else:

        def terminate_worker() -> None:
            raise RuntimeError("worker terminated")

        monkeypatch.setattr(
            "sglang_omni.models.qwen3_tts.model_runner.terminate_gpu_worker",
            terminate_worker,
        )
        with pytest.raises(RuntimeError, match="worker terminated"):
            runner.prepare_and_forward(forward_batch, schedule_batch, requests, False)

    assert resolve_calls == [pending_frame]
    if receipt_valid:
        assert events == [
            "snapshot",
            "feedback_wait",
            "prepare",
            "forward",
            "resolve",
            "sample",
        ]
        assert len(request_data.pending_text_queue) == 0
        assert request_data.pending_feedback_queue == []
        assert request_data.decode_input_embeds[0].tolist() == [0.8, 1.0]
        next_result, next_forward_batch, _ = step(torch.tensor([8], dtype=torch.long))
        runner.collect_codes(next_result, next_forward_batch, object(), requests)
        assert (
            runner.pending_conditional_frame_publication.speculative_frame
            is next_predictor_frame
        )
    else:
        assert events == [
            "snapshot",
            "feedback_wait",
            "prepare",
            "forward",
            "resolve",
        ]
        assert len(request_data.output_codes) == 0
        assert len(request_data.pending_text_queue) == 1
        assert len(request_data.pending_feedback_queue) == 0
        assert len(request_data.decode_input_embeds) == 0
        assert runner.pending_conditional_frame_publication is None

    deferred_metrics = runner.p23_deferred_completion_counters
    assert deferred_metrics["deferred_frames"] == (2 if receipt_valid else 1)
    assert deferred_metrics["early_talker_forwards"] == int(receipt_valid)
    assert deferred_metrics["resolved_deferred_frames"] == int(receipt_valid)
    assert deferred_metrics["receipt_failures"] == int(not receipt_valid)


def test_partial_early_forward_failure_blocks_request_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A submitted provisional forward makes ordinary cleanup fatal."""
    _, _, requests = step(torch.tensor([7], dtype=torch.long))
    request = requests[0]
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    publication = object()
    runner.provisional_talker_owner = publication
    runner.pending_conditional_frame_publication = publication
    termination_calls: list[str] = []

    def terminate_worker() -> None:
        termination_calls.append(request.request_id)
        raise RuntimeError("worker terminated before KV cleanup")

    monkeypatch.setattr(
        "sglang_omni.models.qwen3_tts.model_runner.terminate_gpu_worker",
        terminate_worker,
    )

    with pytest.raises(RuntimeError, match="before KV cleanup"):
        runner.before_request_cleanup(request.request_id, succeeded=False)

    assert termination_calls == [request.request_id]
    assert runner.provisional_talker_owner is publication
    assert runner.pending_conditional_frame_publication is not None


def test_post_resolve_history_failure_terminates_provisional_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Receipt resolution alone cannot authorize cleanup after early forward work."""
    from sglang_omni.models.qwen3_tts import model_runner as model_runner_module

    _, _, requests = step(torch.tensor([7], dtype=torch.long))
    request = requests[0]
    request.data.generation_steps = 1
    pending_frame = make_pending_frame(
        torch.tensor([[[7], [8], [9]]], dtype=torch.long),
        torch.tensor([[[0.7, 0.8]]]),
    )
    pending_frame.deferred_completion_requested = True
    pending_frame.completion_recorded = True
    pending_frame.snapshot_ready_event = FakeCompletionEvent()
    pending_frame.staged_decode_history = torch.tensor([0.7, 0.8])
    publication = make_publication(request, pending_frame)
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.pending_conditional_frame_publication = publication
    runner.provisional_talker_owner = publication
    runner.p23_deferred_completion_counters = None
    runner.has_pending_code_step = True
    runner.codes_event_module = None

    def resolve_frame(frame: ConditionalPendingSpeculativeFrame) -> None:
        assert frame is pending_frame
        frame.resolved = True

    runner.model = SimpleNamespace(
        code_predictor_p16_telemetry=None,
        resolve_code_predictor_conditional_frame=resolve_frame,
    )

    def fail_history_commit(*_args: object) -> None:
        raise RuntimeError("decode history commit failed")

    def terminate_worker() -> None:
        raise RuntimeError("worker terminated after history failure")

    monkeypatch.setattr(
        model_runner_module.QwenTalkerModelRunner,
        "append_decode_input_history",
        fail_history_commit,
    )
    monkeypatch.setattr(model_runner_module, "terminate_gpu_worker", terminate_worker)

    with pytest.raises(RuntimeError, match="worker terminated after history failure"):
        runner.before_sample_next_token_ids(None, None, requests)

    assert pending_frame.resolved is True
    assert runner.provisional_talker_owner is publication
    assert runner.pending_conditional_frame_publication is None
    assert request.data.output_codes[0].tolist() == [7, 8, 9]


@pytest.mark.parametrize(
    ("completion", "token_id"),
    [("eos", EOS), ("length", 7), ("middle", 7)],
)
def test_deferred_ineligible_frames_resolve_without_lookahead(
    completion: Literal["eos", "length", "middle"],
    token_id: int,
) -> None:
    result, _, requests = step(torch.tensor([token_id], dtype=torch.long))
    request_data = requests[0].data
    if completion == "length":
        request_data.max_new_tokens = 1
    elif completion == "middle":
        request_data.req.inflight_middle_chunks = 1
    else:
        pass
    output_codes = torch.tensor([[[7], [8], [9]]], dtype=torch.long)
    output_embeddings = torch.tensor([[0.7, 0.8]])
    speculative_frame = make_pending_frame(output_codes, output_embeddings.unsqueeze(1))
    speculative_frame.deferred_completion_requested = True
    events: list[tuple[str, bool | None]] = []

    def complete_frame(
        pending_speculative_frame: ConditionalPendingSpeculativeFrame,
        *,
        guard_feedback: bool,
    ) -> None:
        assert pending_speculative_frame is speculative_frame
        events.append(("complete", guard_feedback))
        pending_speculative_frame.snapshot_ready_event = FakeCompletionEvent()
        pending_speculative_frame.completion_recorded = True

    def resolve_frame(
        pending_speculative_frame: ConditionalPendingSpeculativeFrame,
    ) -> None:
        assert pending_speculative_frame is speculative_frame
        events.append(("resolve", None))
        pending_speculative_frame.resolved = True

    runner = make_p23_runner(
        SimpleNamespace(
            config=SimpleNamespace(codec_eos_token_id=EOS),
            code_predictor_p16_telemetry=None,
            complete_code_predictor_conditional_frame=complete_frame,
            resolve_code_predictor_conditional_frame=resolve_frame,
            output_codes=output_codes,
            output_embeds=output_embeddings,
        )
    )
    runner.has_pending_code_step = True
    runner.pending_conditional_frame_publication = make_publication(
        requests[0], speculative_frame
    )

    runner.post_process_outputs(
        result,
        SimpleNamespace(requests=requests),
        {requests[0].request_id: RequestOutput(requests[0].request_id, data=token_id)},
    )

    assert events == [("complete", False), ("resolve", None)]
    assert runner.pending_conditional_frame_publication is None
    if completion == "eos":
        assert request_data.output_codes == []
        assert request_data.pending_feedback_queue == []
        assert request_data.speech_output_tokens == 1
    elif completion == "middle":
        assert request_data.output_codes == []
        assert request_data.pending_feedback_queue == []
        assert request_data.speech_output_tokens == 0
    else:
        assert [codec_frame.tolist() for codec_frame in request_data.output_codes] == [
            [7, 8, 9]
        ]
        assert request_data.pending_feedback_queue == []
        assert request_data.speech_output_tokens == 1


def test_committed_stream_frames_keep_frame_axis_when_combined() -> None:
    _, _, requests = step(torch.tensor([7], dtype=torch.long))
    request_data = requests[0].data
    request_data.stream_codec_output = True
    request_data.latest_stream_code_chunk = torch.tensor([4, 5, 6], dtype=torch.long)
    output_codes = torch.tensor([[7, 8, 9]], dtype=torch.long)
    output_embeddings = torch.tensor([[0.7, 0.8]])
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.has_pending_code_step = True
    runner.pending_conditional_frame_publication = None
    runner.codes_event_module = None
    runner.model = SimpleNamespace(
        config=SimpleNamespace(codec_eos_token_id=EOS),
        code_predictor_p16_telemetry=None,
        output_codes=output_codes,
        output_embeds=output_embeddings,
    )

    runner.post_process_outputs(
        None,
        SimpleNamespace(requests=requests),
        {requests[0].request_id: RequestOutput(requests[0].request_id, data=7)},
    )

    assert request_data.latest_stream_code_chunk is not None
    assert request_data.latest_stream_code_chunk.shape == (2, 3)
    assert request_data.latest_stream_code_chunk.tolist() == [[4, 5, 6], [7, 8, 9]]


@pytest.fixture
def pending_publication_case():
    _, _, requests = step(torch.tensor([7], dtype=torch.long))
    speculative_frame = make_pending_frame(
        torch.tensor([[[7], [8], [9]]], dtype=torch.long),
        torch.tensor([[[0.7, 0.8]]]),
    )
    speculative_frame.completion_recorded = True
    resolved_frames: list[ConditionalPendingSpeculativeFrame] = []
    resolution_order: list[str] = []

    def resolve_frame(frame: ConditionalPendingSpeculativeFrame) -> None:
        resolved_frames.append(frame)
        resolution_order.append("resolve")
        frame.resolved = True

    runner = make_p23_runner(
        SimpleNamespace(
            code_predictor_p16_telemetry=None,
            resolve_code_predictor_conditional_frame=resolve_frame,
        )
    )
    runner.pending_conditional_frame_publication = make_publication(
        requests[0], speculative_frame
    )
    runner.has_pending_code_step = True
    return runner, requests[0], speculative_frame, resolved_frames, resolution_order


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("succeeded", [True, False])
def test_terminal_cleanup_publishes_only_validated_frames_before_result(
    pending_publication_case,
    succeeded: bool,
    streaming: bool,
) -> None:
    runner, request, speculative_frame, resolved_frames, resolution_order = (
        pending_publication_case
    )
    request_data = request.data
    request_data.stage_payload = StagePayload(
        request_id=request.request_id,
        request=OmniRequest(inputs="target", params={"stream": streaming}),
        data={},
    )
    request_data.stream_codec_output = streaming
    runner.before_request_cleanup(request.request_id, succeeded)
    assert resolved_frames == [speculative_frame]
    _, result_adapter, stream_output_builder = (
        request_builders.make_qwen3_tts_scheduler_adapters(
            model=None,
            wrapper=None,
        )
    )
    if succeeded:
        assert len(request_data.output_codes) == 1
        assert request_data.output_codes[0].shape == (3,)
        assert request_data.output_codes[0].tolist() == [7, 8, 9]
        assert [
            feedback.tolist() for feedback in request_data.pending_feedback_queue
        ] == [[0.7, 0.8]]
        stream_messages = stream_output_builder.flush(request.request_id, request_data)
        if streaming:
            (message,) = stream_messages
            resolution_order.append("flush")
            assert message.data.tolist() == [[7, 8, 9]]
        else:
            assert stream_messages == []
        result = result_adapter(request_data)
        resolution_order.append("result")
        assert resolution_order == (
            ["resolve", "flush", "result"] if streaming else ["resolve", "result"]
        )
        assert result.data["audio_codes"].tolist() == [[7, 8, 9]]
        assert stream_output_builder(request.request_id, request_data, None) == []
    else:
        assert resolution_order == ["resolve"]
        assert request_data.output_codes == []
        assert request_data.pending_feedback_queue == []
        assert stream_output_builder.flush(request.request_id, request_data) == []
    assert runner.pending_conditional_frame_publication is None
    assert runner.has_pending_code_step is False


@pytest.mark.parametrize(
    ("transition", "batch_size"),
    [("decode", 1), ("decode", 2), ("prefill", 1)],
)
def test_deferred_frame_resolves_before_incompatible_transition(
    monkeypatch: pytest.MonkeyPatch,
    transition: Literal["decode", "prefill"],
    batch_size: int,
) -> None:
    """A pending frame stays with its owner across decode and prefill transitions."""
    owner_request = step(torch.tensor([7], dtype=torch.long))[2][0]
    owner_request.request_id = "owner-a"
    owner_data = owner_request.data
    owner_data.stage_payload = StagePayload(
        request_id=owner_request.request_id,
        request=OmniRequest(inputs="owner", params={"stream": True}),
        data={},
    )
    owner_data.stream_codec_output = True
    pending_frame = make_pending_frame(
        torch.tensor([[[7], [8], [9]]], dtype=torch.long),
        torch.tensor([[[0.7, 0.8]]]),
    )
    pending_frame.deferred_completion_requested = True
    pending_frame.completion_recorded = True
    pending_frame.snapshot_ready_event = FakeCompletionEvent()
    events: list[str] = []
    prefill_embeds = torch.tensor([[1.0, 2.0]])

    def resolve_frame(frame: ConditionalPendingSpeculativeFrame) -> None:
        assert frame is pending_frame
        events.append("resolve")
        frame.resolved = True

    def attach_prefill_inputs(_forward_batch, prefill_inputs) -> None:
        assert prefill_inputs.input_embeds is prefill_embeds
        events.append("attach")

    runner = make_p23_runner(
        SimpleNamespace(
            code_predictor_p16_telemetry=None,
            resolve_code_predictor_conditional_frame=resolve_frame,
            prepare_decode_buffers=lambda _requests: events.append("prepare"),
        )
    )
    runner.pending_conditional_frame_publication = make_publication(
        owner_request, pending_frame
    )
    runner.has_pending_code_step = True
    _, forward_batch, replacement_requests = step(
        torch.arange(8, 8 + batch_size, dtype=torch.long)
    )
    replacement_request = replacement_requests[0]
    replacement_request.request_id = "owner-b"
    replacement_request.data.stage_payload = StagePayload(
        request_id="owner-b",
        request=OmniRequest(inputs="replacement", params={"stream": True}),
        data={},
    )
    if transition == "decode":
        if batch_size == 2:
            next_requests = [owner_request, replacement_request]
        else:
            next_requests = replacement_requests
        runner.write_feedback_buffers = lambda _forward_batch, _requests: events.append(
            "write"
        )
        runner.before_decode(forward_batch, SimpleNamespace(), next_requests)
        assert events == ["resolve", "prepare", "write"]
    else:
        runner.build_prefill_input_embeds = lambda _batch, _requests: prefill_embeds
        monkeypatch.setattr(
            "sglang_omni.models.qwen3_tts.model_runner.attach_omni_prefill_inputs",
            attach_prefill_inputs,
        )
        runner.before_prefill(forward_batch, None, replacement_requests)
        assert events == ["resolve", "prepare", "attach"]
    assert runner.pending_conditional_frame_publication is None
    assert [frame.tolist() for frame in owner_data.output_codes] == [[7, 8, 9]]
    assert [feedback.tolist() for feedback in owner_data.pending_feedback_queue] == [
        [0.7, 0.8]
    ]
    assert replacement_request.data is not owner_data
    assert replacement_request.data.output_codes == []
    assert replacement_request.data.pending_feedback_queue == []
    stream_output_builder = request_builders.make_qwen3_tts_scheduler_adapters(
        model=None,
        wrapper=None,
    )[2]
    (message,) = stream_output_builder.flush(owner_request.request_id, owner_data)
    assert message.data.tolist() == [[7, 8, 9]]
    assert owner_data.latest_stream_code_chunk is None


def test_cancelled_conditional_frame_resolves_without_publication(
    pending_publication_case,
) -> None:
    """Cancellation resolves its receipt once and does not publish the frame."""
    runner, request, pending_frame, resolved_frames, _resolution_order = (
        pending_publication_case
    )
    runner.on_request_terminal(request.request_id, succeeded=False)

    assert resolved_frames == [pending_frame]
    assert request.data.output_codes == []
    assert request.data.pending_feedback_queue == []
    assert request.data.latest_stream_code_chunk is None
    assert runner.pending_conditional_frame_publication is None
    assert runner.has_pending_code_step is False
    assert request.data.speech_output_tokens == 0


def test_batched_receipt_cancellation_publishes_only_the_other_owner() -> None:
    _, _, requests = step(torch.tensor([7, 8], dtype=torch.long))
    owners = tuple(
        PendingConditionalFrameOwner(
            request.request_id,
            request.data,
            request.data.generation_steps,
        )
        for request in requests
    )
    pending_frame = make_pending_frame(
        torch.tensor(
            [
                [[10], [11], [12]],
                [[20], [21], [22]],
            ],
            dtype=torch.long,
        ),
        torch.tensor([[[0.1, 0.2]], [[0.3, 0.4]]]),
    )
    pending_frame.batch_size = 2
    pending_frame.completion_recorded = True
    runtime = SimpleNamespace(pending_frame=pending_frame)
    resolved: list[ConditionalPendingSpeculativeFrame] = []

    def resolve_frame(frame: ConditionalPendingSpeculativeFrame) -> None:
        resolved.append(frame)
        frame.resolved = True
        runtime.pending_frame = None

    runner = make_p23_runner(
        SimpleNamespace(
            code_predictor_p16_telemetry=None,
            code_predictor_conditional_runtime=runtime,
            resolve_code_predictor_conditional_frame=resolve_frame,
        )
    )
    runner.pending_conditional_frame_publication = PendingConditionalFramePublication(
        owner_request_id=owners[0].owner_request_id,
        owner_data=owners[0].owner_data,
        owner_generation_step=owners[0].owner_generation_step,
        speculative_frame=pending_frame,
        eligibility_reason=None,
        counters_before=None,
        owners=owners,
    )
    runner.has_pending_code_step = True

    runner.before_request_cleanup(requests[0].request_id, succeeded=False)

    assert resolved == [pending_frame]
    assert requests[0].data.output_codes == []
    assert requests[0].data.pending_feedback_queue == []
    assert [codes.tolist() for codes in requests[1].data.output_codes] == [[20, 21, 22]]
    assert [
        feedback.tolist() for feedback in requests[1].data.pending_feedback_queue
    ] == [[0.3, 0.4]]
    assert runner.pending_conditional_frame_publication is None


def test_batched_receipt_mixed_length_limit_and_eos_publish_only_valid_row() -> None:
    _, _, requests = step(torch.tensor([7, EOS], dtype=torch.long))
    requests[0].data.max_new_tokens = 1
    owners = tuple(
        PendingConditionalFrameOwner(
            request.request_id,
            request.data,
            request.data.generation_steps,
        )
        for request in requests
    )
    pending_frame = make_pending_frame(
        torch.tensor(
            [
                [[10], [11], [12]],
                [[20], [21], [22]],
            ],
            dtype=torch.long,
        ),
        torch.tensor([[[0.1, 0.2]], [[0.3, 0.4]]]),
    )
    pending_frame.batch_size = 2
    pending_frame.deferred_completion_requested = True
    pending_frame.snapshot_ready_event = FakeCompletionEvent()
    events: list[tuple[str, bool | None]] = []

    def complete_frame(
        frame: ConditionalPendingSpeculativeFrame,
        *,
        guard_feedback: bool,
    ) -> None:
        assert frame is pending_frame
        events.append(("complete", guard_feedback))
        frame.completion_recorded = True

    def resolve_frame(frame: ConditionalPendingSpeculativeFrame) -> None:
        assert frame is pending_frame
        events.append(("resolve", None))
        frame.resolved = True

    runner = make_p23_runner(
        SimpleNamespace(
            config=SimpleNamespace(codec_eos_token_id=EOS),
            code_predictor_p16_telemetry=None,
            complete_code_predictor_conditional_frame=complete_frame,
            resolve_code_predictor_conditional_frame=resolve_frame,
        )
    )
    runner.has_pending_code_step = True
    runner.pending_conditional_frame_publication = PendingConditionalFramePublication(
        owner_request_id=owners[0].owner_request_id,
        owner_data=owners[0].owner_data,
        owner_generation_step=owners[0].owner_generation_step,
        speculative_frame=pending_frame,
        eligibility_reason=None,
        counters_before=None,
        owners=owners,
    )

    runner.post_process_outputs(
        None,
        SimpleNamespace(requests=requests),
        {
            requests[0].request_id: RequestOutput(requests[0].request_id, data=7),
            requests[1].request_id: RequestOutput(requests[1].request_id, data=EOS),
        },
    )

    assert events == [("complete", False), ("resolve", None)]
    assert [codes.tolist() for codes in requests[0].data.output_codes] == [[10, 11, 12]]
    assert requests[0].data.pending_feedback_queue == []
    assert requests[1].data.output_codes == []
    assert requests[1].data.pending_feedback_queue == []
    assert runner.pending_conditional_frame_publication is None


def test_stable_batched_deferred_receipt_preserves_order_and_histories(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = step(torch.tensor([7, 8], dtype=torch.long))[2]
    for row, request in enumerate(requests):
        request.data.generation_steps = 1
        request.data.stage_payload = SimpleNamespace(data={"task_type": "CustomVoice"})
        request.data.pending_text_queue.append(
            torch.tensor([float(row + 1), float(row + 2)])
        )
    owners = tuple(
        PendingConditionalFrameOwner(
            request.request_id,
            request.data,
            request.data.generation_steps - 1,
        )
        for request in requests
    )
    pending_frame = make_pending_frame(
        torch.tensor(
            [
                [[10], [11], [12]],
                [[20], [21], [22]],
            ],
            dtype=torch.long,
        ),
        torch.tensor([[[0.1, 0.2]], [[0.3, 0.4]]]),
    )
    pending_frame.batch_size = 2
    pending_frame.deferred_completion_requested = True
    pending_frame.completion_recorded = True
    pending_frame.snapshot_ready_event = FakeCompletionEvent()
    runtime = SimpleNamespace(pending_frame=pending_frame)
    resolved: list[ConditionalPendingSpeculativeFrame] = []

    def resolve_frame(frame: ConditionalPendingSpeculativeFrame) -> None:
        resolved.append(frame)
        frame.resolved = True
        runtime.pending_frame = None

    runner = make_p23_runner(
        SimpleNamespace(
            config=SimpleNamespace(codec_eos_token_id=EOS),
            code_predictor_p16_telemetry=None,
            code_predictor_conditional_runtime=runtime,
            decode_feedback_embedding=SimpleNamespace(
                weight=torch.zeros((2, 2), dtype=torch.float32)
            ),
            prepare_decode_buffers=lambda _requests: None,
            resolve_code_predictor_conditional_frame=resolve_frame,
        )
    )
    runner.pending_conditional_frame_publication = PendingConditionalFramePublication(
        owner_request_id=owners[0].owner_request_id,
        owner_data=owners[0].owner_data,
        owner_generation_step=owners[0].owner_generation_step,
        speculative_frame=pending_frame,
        eligibility_reason=None,
        counters_before=None,
        owners=owners,
    )
    runner.has_pending_code_step = True
    forward_batch = step(torch.tensor([0, 0], dtype=torch.long))[1]
    events: list[str] = []
    monkeypatch.setattr(
        "sglang_omni.models.qwen3_tts.model_runner.has_device_streams",
        lambda _device: True,
    )
    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda _device: SimpleNamespace(
            current_stream=lambda _active_device: SimpleNamespace(
                wait_event=lambda _event: events.append("ready")
            )
        ),
    )

    runner.before_decode(forward_batch, None, requests)

    assert forward_batch.input_ids.tolist() == [0, 1]
    torch.testing.assert_close(
        runner.model.decode_feedback_embedding.weight,
        torch.tensor([[1.1, 2.2], [2.3, 3.4]]),
    )
    assert pending_frame.staged_text_rows == (True, True)
    assert resolved == []
    assert events == ["ready"]

    runner.before_sample_next_token_ids(None, None, requests)

    assert resolved == [pending_frame]
    assert [
        codes.tolist() for request in requests for codes in request.data.output_codes
    ] == [
        [10, 11, 12],
        [20, 21, 22],
    ]
    assert [request.data.pending_feedback_queue for request in requests] == [[], []]
    assert [
        [row.tolist() for row in request.data.decode_input_embeds]
        for request in requests
    ] == [[[1.1, 2.2]], [[2.3, 3.4]]]
    assert [list(request.data.pending_text_queue) for request in requests] == [[], []]
    assert runner.provisional_talker_owner is None
    assert runner.pending_conditional_frame_publication is None


def test_batch_composition_change_drains_once_then_keeps_conditional_dispatch() -> None:
    _, _, previous_requests = step(torch.tensor([7, 8], dtype=torch.long))
    previous_owners = tuple(
        PendingConditionalFrameOwner(
            request.request_id,
            request.data,
            request.data.generation_steps,
        )
        for request in previous_requests
    )
    for request in previous_requests:
        request.data.stage_payload = SimpleNamespace(data={"task_type": "CustomVoice"})
    previous_requests[0].data.generation_steps = 1
    pending_frame = make_pending_frame(
        torch.tensor(
            [
                [[10], [11], [12]],
                [[20], [21], [22]],
            ],
            dtype=torch.long,
        ),
        torch.tensor([[[0.1, 0.2]], [[0.3, 0.4]]]),
    )
    pending_frame.batch_size = 2
    pending_frame.deferred_completion_requested = True
    pending_frame.completion_recorded = True
    pending_frame.snapshot_ready_event = FakeCompletionEvent()
    runtime = SimpleNamespace(pending_frame=pending_frame)
    events: list[str] = []

    def resolve_frame(frame: ConditionalPendingSpeculativeFrame) -> None:
        assert frame is pending_frame
        events.append("resolve")
        frame.resolved = True
        runtime.pending_frame = None

    model = SimpleNamespace(
        config=SimpleNamespace(codec_eos_token_id=EOS),
        code_predictor_p16_enabled=True,
        code_predictor_p16_backend="conditional",
        code_predictor_p16_telemetry=None,
        code_predictor_spec_frame_ineligibility_reason=None,
        code_predictor_conditional_runtime=runtime,
        prepare_decode_buffers=lambda _requests: events.append("prepare"),
        resolve_code_predictor_conditional_frame=resolve_frame,
    )
    next_frame = make_pending_frame(
        torch.tensor(
            [
                [[30], [31], [32]],
                [[40], [41], [42]],
            ],
            dtype=torch.long,
        ),
        torch.tensor([[[0.5, 0.6]], [[0.7, 0.8]]]),
    )
    next_frame.batch_size = 2
    next_frame.completion_recorded = True
    dispatches: list[tuple[torch.Tensor, torch.Tensor]] = []

    def launch_conditional(
        layer0_codes: torch.Tensor,
        hidden: torch.Tensor,
        *,
        semantic_positions: torch.Tensor | None = None,
        defer_completion: bool = False,
    ) -> ConditionalPendingSpeculativeFrame:
        assert semantic_positions is not None
        assert defer_completion is False
        dispatches.append((layer0_codes.clone(), hidden.clone()))
        events.append("conditional")
        runtime.pending_frame = next_frame
        return next_frame

    model.code_predictor_forward_async = launch_conditional
    runner = make_p23_runner(model)
    runner.p23_deferred_completion_enabled = False
    runner.pending_conditional_frame_publication = PendingConditionalFramePublication(
        owner_request_id=previous_owners[0].owner_request_id,
        owner_data=previous_owners[0].owner_data,
        owner_generation_step=previous_owners[0].owner_generation_step,
        speculative_frame=pending_frame,
        eligibility_reason=None,
        counters_before=None,
        owners=previous_owners,
    )
    runner.has_pending_code_step = True
    runner.write_feedback_buffers = lambda _batch, _requests: events.append("write")
    replacement_request = step(torch.tensor([9], dtype=torch.long))[2][0]
    replacement_request.request_id = "replacement"
    replacement_request.data.stage_payload = SimpleNamespace(
        data={"task_type": "CustomVoice"}
    )
    next_requests = [previous_requests[0], replacement_request]
    forward_batch = step(torch.tensor([0, 0], dtype=torch.long))[1]
    runner.before_decode(forward_batch, None, next_requests)

    assert events == ["resolve", "prepare", "write"]
    assert [len(request.data.output_codes) for request in previous_requests] == [1, 1]
    assert [
        len(request.data.pending_feedback_queue) for request in previous_requests
    ] == [
        1,
        1,
    ]
    assert runner.model.code_predictor_p16_enabled is True
    assert runner.model.code_predictor_p16_backend == "conditional"

    result = SimpleNamespace(
        next_token_ids=torch.tensor([51, 61], dtype=torch.long),
        logits_output=SimpleNamespace(
            hidden_states=torch.ones((2, 2), dtype=torch.float32)
        ),
    )
    runner.stage_token_ids = lambda _result, _ids: None
    runner.sample_positions = lambda _batch, _device: torch.tensor([3, 5])
    runner.collect_codes(result, forward_batch, None, next_requests)

    assert len(dispatches) == 1
    assert dispatches[0][0].tolist() == [[51], [61]]
    assert dispatches[0][1].shape == (2, 1, 2)
    assert events[-1] == "conditional"
    assert runner.pending_conditional_frame_publication is not None
    assert tuple(
        owner.owner_request_id
        for owner in runner.pending_conditional_frame_publication.ordered_owners()
    ) == (previous_requests[0].request_id, replacement_request.request_id)


def test_runner_uses_dispatch_eligibility_for_frame_telemetry() -> None:
    ids = torch.tensor([7], dtype=torch.long)
    result, forward_batch, requests = step(ids)
    recorded_frames: list[tuple[str, P16FrameTelemetry]] = []

    class Telemetry:
        def record_frame(
            self, request_id: str, frame_telemetry: P16FrameTelemetry
        ) -> None:
            recorded_frames.append((request_id, frame_telemetry))

    reason = "unsupported_sampling"
    counters = {
        "frames": 0,
        "rounds": 0,
        "proposed": 0,
        "accepted": 0,
        "committed": 0,
        "spec_graph_replays": 0,
        "conditional_graph_launches": 0,
        "spec_openings": 0,
        "graph_capture_failures": 0,
        "eager_spec_rounds": 0,
        "invalid_probability_rows": 0,
        "cuda_errors": 0,
    }

    def code_predictor_forward(
        layer0_codes: torch.Tensor,
        hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None = None,
    ) -> None:
        assert layer0_codes.shape == (1, 1)
        assert hidden.shape == (1, 1, 2)
        assert semantic_positions is not None
        runner.model.code_predictor_spec_frame_ineligibility_reason = reason
        runner.model.output_codes[:1].fill_(7)

    runner = make_runner(code_predictor_forward, torch.device("cpu"))
    runner.codes_event_module = None
    runner.pending_p16_frame_telemetry = {}
    runner.model.code_predictor_p16_enabled = False
    runner.model.code_predictor_p16_telemetry = Telemetry()
    runner.model.code_predictor_spec_frame_ineligibility_reason = None
    runner.model.p16_telemetry_counters = lambda: counters.copy()

    runner.collect_codes(result, forward_batch, object(), requests)
    frame_telemetry = runner.pending_p16_frame_telemetry[requests[0].request_id]
    assert frame_telemetry.eligible is False
    assert frame_telemetry.native_reason == reason

    runner.post_process_outputs(
        result,
        SimpleNamespace(requests=requests),
        {requests[0].request_id: RequestOutput(requests[0].request_id, data=7)},
    )
    assert recorded_frames == [(requests[0].request_id, frame_telemetry)]


def test_a_middle_prefill_chunk_adds_no_frame_feedback_or_stream_chunk():
    ids = torch.tensor([7, 9], dtype=torch.long)
    result, forward_batch, requests = step(ids)
    requests[0].data.req.inflight_middle_chunks = 1

    def code_predictor_forward(layer0_codes, hidden, semantic_positions=None):
        runner.model.output_codes[:2] = layer0_codes + torch.arange(3)
        runner.model.output_embeds[:2] = layer0_codes.to(torch.float32)

    runner = make_runner(code_predictor_forward, torch.device("cpu"))
    runner.collect_codes(result, forward_batch, object(), requests)
    outputs = {
        req.request_id: RequestOutput(req.request_id, data=int(ids[row]))
        for row, req in enumerate(requests)
    }
    runner.post_process_outputs(result, SimpleNamespace(requests=requests), outputs)

    assert requests[0].data.output_codes == []
    assert len(requests[0].data.pending_feedback_queue) == 0
    assert requests[0].data.latest_stream_code_chunk is None
    assert [c.tolist() for c in requests[1].data.output_codes] == [[9, 10, 11]]
    assert requests[1].data.latest_stream_code_chunk is not None
    assert [request.data.speech_output_tokens for request in requests] == [0, 1]


def test_a_middle_prefill_chunk_does_not_advance_its_generation_step():
    _, _, requests = step(torch.tensor([7, 9], dtype=torch.long))
    requests[1].data.req.inflight_middle_chunks = 2
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)

    assert runner.finalize_skip_rids(SimpleNamespace(requests=requests)) == {"r1"}


def test_lookahead_is_never_eligible():
    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    history_free = SimpleNamespace(
        sampling_params=SimpleNamespace(
            repetition_penalty=1.0,
            frequency_penalty=0.0,
            presence_penalty=0.0,
            min_new_tokens=0,
        ),
        custom_logit_processor=None,
    )

    assert runner.lookahead_eligible(SimpleNamespace(reqs=[history_free])) is False
    assert runner.lookahead_eligible(SimpleNamespace(reqs=[])) is False


@pytest.mark.accelerator
def test_staged_ids_resolve_while_the_predictor_is_still_running():
    device = torch.device("cuda")
    ids = torch.tensor([7, 8], dtype=torch.long, device=device)
    result, forward_batch, requests = step(ids)

    def code_predictor_forward(layer0_codes, hidden, semantic_positions=None):
        torch.cuda._sleep(PREDICTOR_CYCLES)  # noqa: leading-underscore  # upstream name

    runner = make_runner(code_predictor_forward, device)
    stream = torch.cuda.current_stream(device)

    runner.collect_codes(result, forward_batch, object(), requests)
    host_ids = runner.resolve_host_token_ids(result)
    predictor_done = stream.query()
    torch.cuda.synchronize()

    assert host_ids.tolist() == [7, 8]
    assert predictor_done is False


@pytest.mark.accelerator
def test_staged_ids_keep_the_sampled_values_when_later_stream_work_overwrites_them():
    device = torch.device("cuda")
    ids = torch.tensor([7, 8], dtype=torch.long, device=device)
    result, forward_batch, requests = step(ids)

    def code_predictor_forward(layer0_codes, hidden, semantic_positions=None):
        layer0_codes.fill_(-1)

    runner = make_runner(code_predictor_forward, device)

    runner.collect_codes(result, forward_batch, object(), requests)

    assert runner.resolve_host_token_ids(result).tolist() == [7, 8]
    assert result.next_token_ids.tolist() == [-1, -1]
