# SPDX-License-Identifier: Apache-2.0
"""Contracts of the Qwen3-TTS decode step around the code predictor.

The layer 0 token id is the only value the host reads from a step, so its
pinned copy is enqueued before the predictor and the token finalize wait returns
while the predictor still runs. Code and feedback rows come from a snapshot
taken behind the predictor. The runner has no lookahead path, and conditional
frames resolve at output finalization.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Literal

import pytest
import torch

from sglang_omni.models.qwen3_tts.model_runner import Qwen3TTSModelRunner
from sglang_omni.models.qwen3_tts.request_builders import Qwen3TTSSGLangRequestData
from sglang_omni.models.qwen3_tts.speculative_execution import (
    ConditionalPendingSpeculativeFrame,
)
from sglang_omni.models.qwen3_tts.speculative_telemetry import P16FrameTelemetry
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
    runner.model = SimpleNamespace(
        config=SimpleNamespace(codec_eos_token_id=EOS),
        code_predictor_p16_enabled=False,
        code_predictor_p16_backend="host",
        code_predictor_forward=code_predictor_forward,
        output_codes=torch.zeros((4, 3), dtype=torch.long, device=device),
        output_embeds=torch.zeros((4, 2), device=device),
    )
    return runner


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
    pending_frame = ConditionalPendingSpeculativeFrame(
        output_codes=output_codes,
        summed_embeddings=output_embeds.unsqueeze(1),
        host_state=torch.zeros(3, dtype=torch.int32),
        host_ledger=torch.zeros((14, 9), dtype=torch.long),
        completion_event=FakeCompletionEvent(),
    )
    pending_frames = [
        pending_frame,
        ConditionalPendingSpeculativeFrame(
            output_codes=output_codes,
            summed_embeddings=output_embeds.unsqueeze(1),
            host_state=torch.zeros(3, dtype=torch.int32),
            host_ledger=torch.zeros((14, 9), dtype=torch.long),
            completion_event=FakeCompletionEvent(),
        ),
        ConditionalPendingSpeculativeFrame(
            output_codes=output_codes,
            summed_embeddings=output_embeds.unsqueeze(1),
            host_state=torch.zeros(3, dtype=torch.int32),
            host_ledger=torch.zeros((14, 9), dtype=torch.long),
            completion_event=FakeCompletionEvent(),
        ),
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

    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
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
    assert runner.pending_conditional_frame_publication is None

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
    pending_frame = ConditionalPendingSpeculativeFrame(
        output_codes=torch.tensor([[[7], [8], [9]]], dtype=torch.long),
        summed_embeddings=torch.tensor([[[0.7, 0.8]]]),
        host_state=torch.zeros(3, dtype=torch.int32),
        host_ledger=torch.zeros((14, 9), dtype=torch.long),
        completion_event=FakeCompletionEvent(),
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
    assert runner.pending_conditional_frame_publication is None


@pytest.mark.parametrize(
    ("completion", "token_id", "middle_chunks"),
    [("middle", 7, 1), ("eos", EOS, 0), ("cancel", 7, 0)],
)
def test_discarded_conditional_frames_resolve_without_publication(
    completion: Literal["middle", "eos", "cancel"],
    token_id: int,
    middle_chunks: int,
) -> None:
    result, forward_batch, requests = step(torch.tensor([token_id], dtype=torch.long))
    requests[0].data.req.inflight_middle_chunks = middle_chunks
    pending_frame = ConditionalPendingSpeculativeFrame(
        output_codes=torch.tensor([[[7], [8], [9]]], dtype=torch.long),
        summed_embeddings=torch.tensor([[[0.7, 0.8]]]),
        host_state=torch.zeros(3, dtype=torch.int32),
        host_ledger=torch.zeros((14, 9), dtype=torch.long),
        completion_event=FakeCompletionEvent(),
    )
    resolved_frames: list[ConditionalPendingSpeculativeFrame] = []

    def launch_async(
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None = None,
    ) -> ConditionalPendingSpeculativeFrame:
        assert layer0_codes.shape == (1, 1)
        assert talker_hidden.shape == (1, 1, 2)
        assert semantic_positions is not None
        return pending_frame

    def resolve_frame(frame: ConditionalPendingSpeculativeFrame) -> None:
        resolved_frames.append(frame)

    runner = Qwen3TTSModelRunner.__new__(Qwen3TTSModelRunner)
    runner.has_pending_code_step = False
    runner.token_id_host_bufs = None
    runner.token_id_host_slot = 0
    runner.token_id_events = []
    runner.token_id_event_slot = 0
    runner.codes_event_module = None
    runner.model = SimpleNamespace(
        config=SimpleNamespace(codec_eos_token_id=EOS),
        code_predictor_p16_enabled=True,
        code_predictor_p16_backend="conditional",
        code_predictor_p16_telemetry=None,
        code_predictor_forward_async=launch_async,
        resolve_code_predictor_conditional_frame=resolve_frame,
        output_codes=pending_frame.output_codes,
        output_embeds=pending_frame.summed_embeddings[:, 0],
    )

    runner.collect_codes(result, forward_batch, object(), requests)
    if completion == "cancel":
        runner.on_request_terminal(requests[0].request_id, succeeded=False)
    else:
        outputs = {
            requests[0].request_id: RequestOutput(requests[0].request_id, data=token_id)
        }
        runner.post_process_outputs(result, SimpleNamespace(requests=requests), outputs)

    assert resolved_frames == [pending_frame]
    assert requests[0].data.output_codes == []
    assert requests[0].data.pending_feedback_queue == []
    assert requests[0].data.latest_stream_code_chunk is None
    assert runner.pending_conditional_frame_publication is None
    assert runner.has_pending_code_step is False
    if completion == "middle" or completion == "cancel":
        assert requests[0].data.speech_output_tokens == 0
    else:
        assert requests[0].data.speech_output_tokens == 1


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
