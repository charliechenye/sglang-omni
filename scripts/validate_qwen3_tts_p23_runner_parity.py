#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare P21 and P23 through the production scheduler.

The deferred-completion screen requires max_running_requests=1.
"""

from __future__ import annotations

import argparse
import gc
import json
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

import torch
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

import validate_qwen3_tts_p16_integration as p16
from sglang_omni.models.qwen3_tts.request_builders import (
    Qwen3TTSSGLangRequestData,
    preprocess_qwen3_tts_payload,
)
from sglang_omni.proto.request import OmniRequest, StagePayload
from sglang_omni.scheduling.message import IncomingMessage, OutgoingMessage
from sglang_omni.scheduling.types import SchedulerRequest


@dataclass(frozen=True)
class RunnerTrace:
    codec_codes: torch.Tensor
    stream_codes: torch.Tensor
    semantic_tokens: torch.Tensor
    feedback_embeddings: torch.Tensor
    decode_input_history: torch.Tensor
    audit_frames: list[p16.CapturedFrame]
    p23_counters: dict[str, int]


@dataclass(frozen=True)
class ValidationArguments:
    model: Path
    draft: Path
    output: Path
    text: str
    seed: int
    max_new_tokens: int
    timeout_seconds: int


class RunnerParityReceipt(TypedDict):
    status: Literal["P23_RUNNER_PARITY_PASS", "P23_RUNNER_PARITY_FAIL"]
    model: str
    draft_sha256: str
    request: dict[str, str | int | float | bool]
    checks: dict[str, bool]
    p21_counters: dict[str, int]
    p23_counters: dict[str, int]
    semantic_token_count: int
    codec_frame_count: int
    p21_audited_predictor_frames: int
    p23_audited_predictor_frames: int
    gpu_validation: str


class RunnerAuditCapture(p16.P16AuditCapture):
    def __init__(self) -> None:
        super().__init__()
        self.active = False
        self.frames: list[p16.CapturedFrame] = []
        self.current: p16.CapturedFrame | None = None

    def __call__(
        self,
        event: Literal["opening", "round"],
        tensors: dict[str, torch.Tensor | int],
    ) -> None:
        if not self.active:
            return
        record: p16.AuditRecord = {
            name: value.detach().clone() if isinstance(value, torch.Tensor) else value
            for name, value in tensors.items()
        }
        if event == "opening":
            if self.current is not None:
                self.frames.append(self.current)
            self.current = p16.CapturedFrame(opening=record)
        else:
            if self.current is None or self.current.opening is None:
                raise RuntimeError("P23 round audit arrived before its opening event")
            self.current.rounds.append(record)

    def finish(self) -> list[p16.CapturedFrame]:
        if self.current is not None:
            self.frames.append(self.current)
            self.current = None
        return [
            p16.CapturedFrame(
                opening=(
                    cpu_record(frame.opening) if frame.opening is not None else None
                ),
                rounds=[cpu_record(round_record) for round_record in frame.rounds],
            )
            for frame in self.frames
        ]


def cpu_record(record: p16.AuditRecord) -> p16.AuditRecord:
    return {
        name: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
        for name, value in record.items()
    }


def parse_arguments() -> ValidationArguments:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--text",
        default="This is a frozen production runner parity check for Qwen speech.",
    )
    parser.add_argument("--seed", type=int, default=18473)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--timeout-seconds", type=int, default=900)
    values = parser.parse_args()
    if values.max_new_tokens < 3:
        parser.error("--max-new-tokens must be at least 3 to exercise lookahead")
    return ValidationArguments(
        model=values.model,
        draft=values.draft,
        output=values.out,
        text=values.text,
        seed=values.seed,
        max_new_tokens=values.max_new_tokens,
        timeout_seconds=values.timeout_seconds,
    )


def request_payload(arguments: ValidationArguments) -> StagePayload:
    request_id = "p23-production-runner-parity"
    return StagePayload(
        request_id=request_id,
        request=OmniRequest(
            inputs=arguments.text,
            params={
                "do_sample": True,
                "temperature": 0.9,
                "top_p": 1.0,
                "top_k": 50,
                "subtalker_dosample": True,
                "subtalker_temperature": 0.9,
                "subtalker_top_p": 1.0,
                "subtalker_top_k": 50,
                "max_new_tokens": arguments.max_new_tokens,
                "seed": arguments.seed,
                "stream": True,
            },
            metadata={
                "tts_params": {
                    "task_type": "CustomVoice",
                    "voice": "Vivian",
                    "seed": arguments.seed,
                }
            },
        ),
        data={},
    )


def capture_arm(
    arguments: ValidationArguments,
    device: torch.device,
    *,
    deferred_completion: bool,
) -> RunnerTrace:
    observer = RunnerAuditCapture()
    scheduler, talker = p16.build_talker(
        arguments.model,
        device,
        enabled=True,
        backend="conditional",
        draft_path=arguments.draft,
        max_running_requests=1,
        audit_observer=observer,
        deferred_completion_enabled=deferred_completion,
    )
    model_runner = scheduler.model_runner
    if model_runner is None:
        p16.close_runtime(scheduler)
        raise RuntimeError("production scheduler did not retain its model runner")

    semantic_tokens: list[torch.Tensor] = []
    feedback_embeddings: list[torch.Tensor] = []
    decode_input_history: list[torch.Tensor] = []
    original_collect_codes = model_runner.collect_codes
    original_before_sample = model_runner.before_sample_next_token_ids

    def collect_codes(
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        original_collect_codes(result, forward_batch, schedule_batch, requests)
        if result.next_token_ids is not None:
            semantic_tokens.append(result.next_token_ids.detach().clone())

    def before_sample_next_token_ids(
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        original_before_sample(forward_batch, schedule_batch, requests)
        if not requests:
            return
        feedback_embeddings.append(
            talker.decode_feedback_embedding.weight[: len(requests)].detach().clone()
        )
        for request in requests:
            request_data: Qwen3TTSSGLangRequestData = request.data
            if request_data.decode_input_embeds:
                decode_input_history.append(
                    request_data.decode_input_embeds[-1].detach().clone()
                )

    model_runner.collect_codes = collect_codes
    model_runner.before_sample_next_token_ids = before_sample_next_token_ids
    observer.active = True
    scheduler_thread_errors: list[BaseException] = []

    def run_scheduler() -> None:
        try:
            scheduler.start()
        except BaseException as error:
            scheduler_thread_errors.append(error)

    scheduler_thread = threading.Thread(target=run_scheduler, daemon=True)
    stream_chunks: list[torch.Tensor] = []
    semantic_result: StagePayload | None = None
    prepared_request: StagePayload | None = None
    try:
        prepared_request = preprocess_qwen3_tts_payload(request_payload(arguments))
        consumer_stream = torch.cuda.Stream(device=device)
        deadline = time.monotonic() + arguments.timeout_seconds
        scheduler_thread.start()
        scheduler.inbox.put(
            IncomingMessage(
                request_id=prepared_request.request_id,
                type="new_request",
                data=prepared_request,
            )
        )
        while time.monotonic() < deadline:
            try:
                message = scheduler.outbox.get(timeout=1.0)
            except queue.Empty:
                if scheduler_thread_errors:
                    raise RuntimeError("production scheduler failed") from (
                        scheduler_thread_errors[0]
                    )
                continue
            if message.request_id != prepared_request.request_id:
                continue
            if message.type == "stream":
                if not isinstance(message.data, torch.Tensor):
                    raise RuntimeError("production codec stream was not a tensor")
                metadata = message.metadata
                if metadata is None:
                    raise RuntimeError("production codec stream omitted metadata")
                ready_event = metadata.get("codes_ready_event")
                if not isinstance(ready_event, torch.Event):
                    raise RuntimeError("production codec stream omitted readiness")
                with torch.cuda.stream(consumer_stream):
                    consumer_stream.wait_event(ready_event)
                    stream_chunks.append(message.data.detach().clone())
            elif message.type == "result":
                if not isinstance(message.data, StagePayload):
                    raise RuntimeError(
                        "production scheduler returned an invalid result"
                    )
                semantic_result = message.data
                break
            elif message.type == "error":
                raise RuntimeError(f"production scheduler failed: {message.data}")
            else:
                continue
        if semantic_result is None:
            raise TimeoutError("production Qwen3-TTS request did not complete")
        assert prepared_request is not None
        scheduler.inbox.put(IncomingMessage(request_id="", type="stop"))
        scheduler_thread.join(timeout=arguments.timeout_seconds)
        if scheduler_thread.is_alive():
            raise TimeoutError("production scheduler thread did not shut down")
        if scheduler_thread_errors:
            raise RuntimeError(
                "production scheduler failed"
            ) from scheduler_thread_errors[0]
        torch.cuda.synchronize(device)
        observer_frames = observer.finish()
        if not isinstance(semantic_result.data, dict):
            raise RuntimeError("production result data is not a dictionary")
        codec_codes = semantic_result.data.get("audio_codes")
        if not isinstance(codec_codes, torch.Tensor):
            raise RuntimeError("production result omitted audio codec codes")
        if not stream_chunks:
            raise RuntimeError("streaming request produced no codec chunks")
        if not semantic_tokens:
            raise RuntimeError("production runner captured no semantic tokens")
        if not feedback_embeddings or not decode_input_history:
            raise RuntimeError("production runner captured no decode feedback history")
        if not observer_frames or any(
            frame.opening is None for frame in observer_frames
        ):
            raise RuntimeError("production Predictor audit omitted an opening record")
        counters = model_runner.p23_deferred_completion_counters
        p23_counters = {
            name: 0 if counters is None else int(counters[name])
            for name in (
                "deferred_frames",
                "early_talker_forwards",
                "resolved_deferred_frames",
                "conservative_drains",
                "receipt_failures",
                "receipt_ready_resolutions",
                "receipt_blocking_resolutions",
            )
        }
        return RunnerTrace(
            codec_codes=codec_codes.detach().cpu().clone(),
            stream_codes=torch.cat(stream_chunks, dim=0).detach().cpu().clone(),
            semantic_tokens=torch.cat(semantic_tokens, dim=0).reshape(-1).cpu(),
            feedback_embeddings=torch.cat(feedback_embeddings, dim=0).cpu(),
            decode_input_history=torch.stack(decode_input_history, dim=0).cpu(),
            audit_frames=observer_frames,
            p23_counters=p23_counters,
        )
    finally:
        if scheduler_thread.ident is None:
            scheduler.stop()
        elif scheduler_thread.is_alive():
            scheduler.inbox.put(IncomingMessage(request_id="", type="stop"))
            scheduler_thread.join(timeout=arguments.timeout_seconds)
        if scheduler_thread.is_alive():
            raise TimeoutError("production scheduler thread did not shut down")
        del (
            model_runner,
            talker,
            observer,
            scheduler,
            original_collect_codes,
            original_before_sample,
            collect_codes,
            before_sample_next_token_ids,
            run_scheduler,
            scheduler_thread,
            semantic_tokens,
            feedback_embeddings,
            decode_input_history,
            stream_chunks,
            semantic_result,
            prepared_request,
        )
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def audit_equal(
    actual: list[p16.CapturedFrame],
    expected: list[p16.CapturedFrame],
    *,
    request_id: str,
    seed: int,
    actual_codes: torch.Tensor,
    expected_codes: torch.Tensor,
    actual_feedback: torch.Tensor,
    expected_feedback: torch.Tensor,
) -> bool:
    if len(actual) != len(expected):
        return False
    for ordinal, (actual_frame, expected_frame) in enumerate(
        zip(actual, expected, strict=True)
    ):
        if actual_frame.opening is None or expected_frame.opening is None:
            return False
        actual_trace: p16.P19ABTraceFrame = {
            "uid": request_id,
            "ordinal": ordinal,
            "seed": seed,
            "codes": actual_codes,
            "feedback": actual_feedback,
            "opening": actual_frame.opening,
            "rounds": actual_frame.rounds,
        }
        expected_trace: p16.P19ABTraceFrame = {
            "uid": request_id,
            "ordinal": ordinal,
            "seed": seed,
            "codes": expected_codes,
            "feedback": expected_feedback,
            "opening": expected_frame.opening,
            "rounds": expected_frame.rounds,
        }
        if not p16.trace_frame_matches(actual_trace, expected_trace):
            return False
    return True


def validate(arguments: ValidationArguments) -> RunnerParityReceipt:
    device = p16.require_h200()
    p21_trace = capture_arm(arguments, device, deferred_completion=False)
    p23_trace = capture_arm(arguments, device, deferred_completion=True)
    checks = {
        "semantic_tokens_exact": torch.equal(
            p21_trace.semantic_tokens, p23_trace.semantic_tokens
        ),
        "codec_codes_exact": torch.equal(p21_trace.codec_codes, p23_trace.codec_codes),
        "stream_order_exact": torch.equal(p21_trace.codec_codes, p21_trace.stream_codes)
        and torch.equal(p23_trace.codec_codes, p23_trace.stream_codes),
        "feedback_embeddings_exact": torch.equal(
            p21_trace.feedback_embeddings, p23_trace.feedback_embeddings
        ),
        "decode_input_history_exact": torch.equal(
            p21_trace.decode_input_history, p23_trace.decode_input_history
        ),
        "acceptance_rng_and_round_ledger_exact": audit_equal(
            p21_trace.audit_frames,
            p23_trace.audit_frames,
            request_id="p23-production-runner-parity",
            seed=arguments.seed,
            actual_codes=p21_trace.codec_codes,
            expected_codes=p23_trace.codec_codes,
            actual_feedback=p21_trace.feedback_embeddings,
            expected_feedback=p23_trace.feedback_embeddings,
        ),
        "frames_committed_exact": p21_trace.codec_codes.shape
        == p23_trace.codec_codes.shape,
        "p21_has_no_early_talker_forward": p21_trace.p23_counters[
            "early_talker_forwards"
        ]
        == 0,
        "p23_early_talker_coverage": p23_trace.p23_counters["early_talker_forwards"] > 0
        and p23_trace.p23_counters["resolved_deferred_frames"]
        == p23_trace.p23_counters["deferred_frames"]
        and p23_trace.p23_counters["receipt_failures"] == 0,
    }
    receipt: RunnerParityReceipt = {
        "status": (
            "P23_RUNNER_PARITY_PASS"
            if all(checks.values())
            else "P23_RUNNER_PARITY_FAIL"
        ),
        "model": str(arguments.model.resolve()),
        "draft_sha256": p16.sha256_file(arguments.draft),
        "request": {
            "text": arguments.text,
            "seed": arguments.seed,
            "top_k": 50,
            "temperature": 0.9,
            "top_p": 1.0,
            "max_new_tokens": arguments.max_new_tokens,
            "max_running_requests": 1,
        },
        "checks": checks,
        "p21_counters": p21_trace.p23_counters,
        "p23_counters": p23_trace.p23_counters,
        "semantic_token_count": int(p21_trace.semantic_tokens.numel()),
        "codec_frame_count": int(p21_trace.codec_codes.shape[0]),
        "p21_audited_predictor_frames": len(p21_trace.audit_frames),
        "p23_audited_predictor_frames": len(p23_trace.audit_frames),
        "gpu_validation": "executed on H200 by this command",
    }
    return receipt


def main() -> int:
    arguments = parse_arguments()
    receipt = validate(arguments)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0 if receipt["status"] == "P23_RUNNER_PARITY_PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
