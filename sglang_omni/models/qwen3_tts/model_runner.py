# SPDX-License-Identifier: Apache-2.0
"""Qwen3-TTS model runner for the OmniScheduler AR stage."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING, TypedDict

import torch

from sglang_omni.model_runner.base import ModelRunner
from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.model_runner.prefill_inputs import (
    OmniPrefillInputs,
    attach_omni_prefill_inputs,
)
from sglang_omni.models.qwen3_omni.talker_model_runner import QwenTalkerModelRunner
from sglang_omni.models.qwen3_tts.request_builders import (
    QWEN3_TTS_TASK_CUSTOM_VOICE,
    Qwen3TTSSGLangRequestData,
)
from sglang_omni.models.qwen3_tts.speculative_execution import (
    ConditionalPendingSpeculativeFrame,
    PredictorSpeculativeStats,
)
from sglang_omni.models.qwen3_tts.speculative_telemetry import (
    P16FrameTelemetry,
    P16GraphDiagnostics,
)
from sglang_omni.scheduling.types import (
    RequestOutput,
    SchedulerOutput,
    SchedulerRequest,
)
from sglang_omni.utils.device import has_device_streams
from sglang_omni.utils.process import terminate_gpu_worker

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import GenerationBatchResult
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    from sglang_omni.models.qwen3_tts.sglang_model import (
        PredictorGraphStats,
        Qwen3TTSTalker,
    )
    from sglang_omni.scheduling.sglang_backend.output_processor import (
        SGLangOutputProcessor,
    )

# note (ratish): official qwen-tts generates the talker with min_new_tokens=2; an EOS on the first frame ended a request with no audio.
QWEN3_TTS_MIN_NEW_FRAMES = 2
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PendingConditionalFramePublication:
    owner_request_id: str
    owner_data: Qwen3TTSSGLangRequestData
    owner_generation_step: int
    speculative_frame: ConditionalPendingSpeculativeFrame
    eligibility_reason: str | None
    counters_before: dict[str, int] | None
    staged_decode_history: torch.Tensor | None = None
    staged_text_row: bool = False
    dispatch_submitted_at_ns: int | None = None


class Qwen3TTSModelInfo(TypedDict):
    predictor_cuda_graph: PredictorGraphStats
    predictor_speculative: PredictorSpeculativeStats


class P23DeferredCompletionStats(TypedDict):
    deferred_frames: int
    early_talker_forwards: int
    resolved_deferred_frames: int
    conservative_drains: int
    receipt_failures: int
    receipt_ready_resolutions: int
    receipt_blocking_resolutions: int


class P23DeferredCompletionDiagnostics(TypedDict):
    dispatch_to_resolve_ms_total: float
    receipt_wait_ms_total: float
    lookahead_forward_host_ms_total: float
    guard_snapshot_device_ms_total: float


class Qwen3TTSModelInfoWithP23(Qwen3TTSModelInfo):
    p23_deferred_completion: P23DeferredCompletionStats
    p23_deferred_completion_diagnostics: P23DeferredCompletionDiagnostics | None


class Qwen3TTSModelRunner(ModelRunner):
    """Runs Qwen3-TTS AR steps and stores generated codec frames per request."""

    model: Qwen3TTSTalker
    tp_worker: ModelWorker
    pending_conditional_frame_publication: PendingConditionalFramePublication | None = (
        None
    )
    p23_deferred_completion_enabled = False
    # Resolved in __init__: post_process_outputs records a readiness event per
    # decode step, and the device cannot change under the runner.
    codes_event_module: ModuleType | None = None
    p23_deferred_completion_counters: P23DeferredCompletionStats | None = None
    p23_deferred_completion_diagnostics: P23DeferredCompletionDiagnostics | None = None
    provisional_talker_owner: tuple[str, Qwen3TTSSGLangRequestData, int] | None = None
    p23_forward_started_at_ns: int | None = None

    def __init__(
        self,
        tp_worker: ModelWorker,
        output_processor: SGLangOutputProcessor,
        *,
        leading_silence_mask_frames: int,
        silence_codec_ids: torch.Tensor,
    ) -> None:
        super().__init__(tp_worker, output_processor)
        self.has_pending_code_step = False
        self.row_ids_cache: torch.Tensor | None = None
        self.leading_silence_mask_frames = leading_silence_mask_frames
        self.silence_codec_ids = silence_codec_ids
        self.pending_p16_frame_telemetry: dict[str, P16FrameTelemetry] = {}
        self.pending_p16_finish_reasons: dict[str, str | None] = {}
        self.pending_conditional_frame_publication: (
            PendingConditionalFramePublication | None
        ) = None
        self.p23_deferred_completion_enabled = (
            os.environ.get("SGLANG_OMNI_QTTS_P23_DEFERRED_COMPLETION") == "1"
        )
        self.p23_deferred_completion_counters = (
            {
                "deferred_frames": 0,
                "early_talker_forwards": 0,
                "resolved_deferred_frames": 0,
                "conservative_drains": 0,
                "receipt_failures": 0,
                "receipt_ready_resolutions": 0,
                "receipt_blocking_resolutions": 0,
            }
            if self.p23_deferred_completion_enabled
            else None
        )
        diagnostics_enabled = (
            self.p23_deferred_completion_enabled
            and os.environ.get("SGLANG_OMNI_QTTS_P23_DIAGNOSTICS") == "1"
        )
        self.p23_deferred_completion_diagnostics = (
            {
                "dispatch_to_resolve_ms_total": 0.0,
                "receipt_wait_ms_total": 0.0,
                "lookahead_forward_host_ms_total": 0.0,
                "guard_snapshot_device_ms_total": 0.0,
            }
            if diagnostics_enabled
            else None
        )
        self.codes_event_module = (
            torch.get_device_module(self.device)
            if has_device_streams(self.device)
            else None
        )

    def model_info(self) -> Qwen3TTSModelInfo | Qwen3TTSModelInfoWithP23:
        base_info: Qwen3TTSModelInfo = {
            "predictor_cuda_graph": self.model.predictor_graph_stats(),
            "predictor_speculative": self.model.predictor_speculative_stats(),
        }
        if not self.p23_deferred_completion_enabled:
            return base_info
        else:
            pass
        counters = self.p23_deferred_completion_counters
        assert counters is not None
        return {
            **base_info,
            "p23_deferred_completion": counters,
            "p23_deferred_completion_diagnostics": (
                self.p23_deferred_completion_diagnostics
            ),
        }

    def record_p16_failed_frame_counters(
        self, counters_before: dict[str, int] | None
    ) -> None:
        telemetry = self.model.code_predictor_p16_telemetry
        if telemetry is None or counters_before is None:
            return
        counters_after = self.model.p16_telemetry_counters()
        telemetry.note_worker_counters(
            {
                name: counters_after[name] - counters_before[name]
                for name in (
                    "conditional_graph_launches",
                    "graph_capture_failures",
                    "eager_spec_rounds",
                    "invalid_probability_rows",
                    "cuda_errors",
                )
            }
        )

    def make_p16_frame_telemetry(
        self,
        counters_before: dict[str, int] | None,
        eligibility_reason: str | None,
    ) -> P16FrameTelemetry | None:
        if counters_before is None:
            return None
        counters_after = self.model.p16_telemetry_counters()
        counter_delta = {
            name: counters_after[name] - value
            for name, value in counters_before.items()
        }
        if counter_delta["frames"] > 0:
            return P16FrameTelemetry(
                eligible=eligibility_reason is None,
                speculative=True,
                native_reason=None,
                spec_openings=counter_delta["spec_openings"],
                spec_rounds=counter_delta["rounds"],
                spec_graph_replays=counter_delta["spec_graph_replays"],
                conditional_graph_launches=counter_delta["conditional_graph_launches"],
                proposed=counter_delta["proposed"],
                accepted=counter_delta["accepted"],
                committed=counter_delta["committed"],
                graph_capture_failures=counter_delta["graph_capture_failures"],
                eager_spec_rounds=counter_delta["eager_spec_rounds"],
                invalid_probability_rows=counter_delta["invalid_probability_rows"],
                cuda_errors=counter_delta["cuda_errors"],
            )
        if not self.model.code_predictor_p16_enabled and eligibility_reason is None:
            native_reason = "feature_off"
        else:
            native_reason = (
                eligibility_reason
                or self.model.code_predictor_spec_fallback_reason
                or self.model.code_predictor_p16_static_fallback_reason
                or "unsupported_runtime"
            )
        return P16FrameTelemetry(
            eligible=eligibility_reason is None,
            speculative=False,
            native_reason=native_reason,
        )

    def attribute_p16_frame_telemetry(
        self,
        request_ids: list[str],
        counters_before: dict[str, int] | None,
        eligibility_reason: str | None,
    ) -> None:
        if counters_before is None:
            raise RuntimeError("P16 frame telemetry is missing its launch counters")
        frame_telemetry = self.make_p16_frame_telemetry(
            counters_before, eligibility_reason
        )
        if frame_telemetry is None:
            raise RuntimeError("P16 frame telemetry could not be attributed")
        for request_id in request_ids:
            self.pending_p16_frame_telemetry[request_id] = frame_telemetry

    def record_p16_frame_telemetry(self, request_id: str) -> None:
        telemetry = self.model.code_predictor_p16_telemetry
        if telemetry is None:
            return
        else:
            pass
        frame_telemetry = self.pending_p16_frame_telemetry.pop(request_id, None)
        if frame_telemetry is None:
            logger.error(
                f"Qwen3-TTS frame {request_id} has no P16 telemetry attribution"
            )
            try:
                telemetry.record_frame(
                    request_id,
                    P16FrameTelemetry(
                        eligible=False,
                        speculative=False,
                        native_reason="telemetry_attribution_missing",
                    ),
                )
            except Exception:
                logger.exception(
                    f"Failed to record missing P16 frame telemetry for request {request_id}"
                )
        else:
            try:
                telemetry.record_frame(request_id, frame_telemetry)
            except Exception:
                logger.exception(
                    f"Failed to record P16 frame telemetry for request {request_id}"
                )

    def before_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        del schedule_batch
        pending_frame = self.pending_conditional_frame_publication
        if pending_frame is not None:
            self.resolve_pending_frame(
                pending_frame,
                publish=True,
                queue_feedback=True,
            )
        else:
            pass
        self.model.prepare_decode_buffers(requests)
        attach_omni_prefill_inputs(
            forward_batch,
            OmniPrefillInputs(
                input_embeds=self.build_prefill_input_embeds(
                    forward_batch,
                    requests,
                ),
            ),
        )

    def before_decode(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
        *,
        is_lookahead: bool = False,
    ) -> None:
        del is_lookahead
        del schedule_batch
        pending_frame = self.pending_conditional_frame_publication
        stage_deferred = pending_frame is not None and self.can_stage_deferred_feedback(
            pending_frame, forward_batch, requests
        )
        if stage_deferred:
            assert pending_frame is not None
            self.provisional_talker_owner = (
                pending_frame.owner_request_id,
                pending_frame.owner_data,
                pending_frame.owner_generation_step + 1,
            )
            if self.p23_deferred_completion_diagnostics is not None:
                self.p23_forward_started_at_ns = time.perf_counter_ns()
            else:
                pass
            feedback_ready_event = pending_frame.speculative_frame.feedback_ready_event
            if feedback_ready_event is None:
                raise RuntimeError(
                    "deferred Predictor feedback readiness was not recorded"
                )
            else:
                pass
            feedback_device = (
                pending_frame.speculative_frame.receipt.device_packet.device
            )
            if has_device_streams(feedback_device):
                torch.get_device_module(feedback_device).current_stream(
                    feedback_device
                ).wait_event(feedback_ready_event)
            else:
                raise RuntimeError("deferred Predictor feedback must be CUDA resident")
        elif pending_frame is not None:
            counters = self.p23_deferred_completion_counters
            if pending_frame.speculative_frame.deferred_completion_requested:
                if counters is not None:
                    counters["conservative_drains"] += 1
                else:
                    pass
            else:
                pass
            self.resolve_pending_frame(
                pending_frame,
                publish=True,
                queue_feedback=True,
            )
        else:
            pass
        self.model.prepare_decode_buffers(requests)
        if stage_deferred:
            assert pending_frame is not None
            self.stage_deferred_feedback(pending_frame, forward_batch)
        else:
            self.write_feedback_buffers(forward_batch, requests)

    def before_sample_next_token_ids(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        del forward_batch, schedule_batch
        pending_frame = self.pending_conditional_frame_publication
        if self.provisional_talker_owner is None:
            if (
                pending_frame is not None
                and pending_frame.staged_decode_history is not None
            ):
                terminate_gpu_worker()
            else:
                pass
            return
        elif pending_frame is None or pending_frame.staged_decode_history is None:
            terminate_gpu_worker()
        else:
            pass
        if len(requests) != 1:
            terminate_gpu_worker()
        else:
            pass
        scheduled_request = requests[0]
        if (
            scheduled_request.request_id != pending_frame.owner_request_id
            or scheduled_request.data is not pending_frame.owner_data
            or scheduled_request.data.generation_steps
            != pending_frame.owner_generation_step + 1
            or self.provisional_talker_owner
            != (
                pending_frame.owner_request_id,
                pending_frame.owner_data,
                pending_frame.owner_generation_step + 1,
            )
        ):
            terminate_gpu_worker()
        else:
            pass
        diagnostics = self.p23_deferred_completion_diagnostics
        if diagnostics is not None and self.p23_forward_started_at_ns is not None:
            diagnostics["lookahead_forward_host_ms_total"] += (
                time.perf_counter_ns() - self.p23_forward_started_at_ns
            ) / 1_000_000
        else:
            pass
        self.resolve_pending_frame(
            pending_frame,
            publish=True,
            queue_feedback=False,
        )
        try:
            if pending_frame.staged_text_row:
                QwenTalkerModelRunner.pop_left(
                    pending_frame.owner_data.pending_text_queue
                )
            else:
                pass
            QwenTalkerModelRunner.append_decode_input_history(
                pending_frame.owner_data, pending_frame.staged_decode_history
            )
        except BaseException:
            terminate_gpu_worker()
        self.provisional_talker_owner = None
        self.p23_forward_started_at_ns = None
        counters = self.p23_deferred_completion_counters
        if counters is not None:
            counters["early_talker_forwards"] += 1
        else:
            pass

    def can_defer_conditional_completion(
        self,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> bool:
        if not self.p23_deferred_completion_enabled or len(requests) != 1:
            return False
        else:
            pass
        if (
            forward_batch is None
            or not forward_batch.forward_mode.is_decode()
            or forward_batch.input_ids is None
            or forward_batch.input_ids.numel() != 1
        ):
            return False
        else:
            pass
        request_data = requests[0].data
        if (
            request_data is None
            or request_data.req is None
            or request_data.stage_payload is None
        ):
            return False
        else:
            pass
        payload_data = request_data.stage_payload.data
        if not isinstance(payload_data, dict):
            return False
        else:
            pass
        if (
            payload_data.get("task_type") != QWEN3_TTS_TASK_CUSTOM_VOICE
            or request_data.ref_code is not None
            or request_data.ref_code_len != 0
            or request_data.req.inflight_middle_chunks != 0
            or self.model.predictor_device.type != "cuda"
            or not self.model.code_predictor_p16_enabled
            or self.model.code_predictor_p16_backend != "conditional"
            or self.model.code_predictor_spec_requested_width == 0
            or self.model.code_predictor_spec_effective_width == 0
            or self.model.code_predictor_spec_fallback_reason is not None
            or self.model.code_predictor_p16_static_fallback_reason is not None
            or self.model.code_predictor_p16_sampling_fallback_reason() is not None
        ):
            return False
        else:
            pass
        return True

    def can_stage_deferred_feedback(
        self,
        pending_frame: PendingConditionalFramePublication,
        forward_batch: ForwardBatch | None,
        requests: list[SchedulerRequest],
    ) -> bool:
        if (
            not pending_frame.speculative_frame.deferred_completion_requested
            or pending_frame.speculative_frame.feedback_ready_event is None
            or not pending_frame.speculative_frame.completion_recorded
            or pending_frame.staged_decode_history is not None
            or len(requests) != 1
            or not self.can_defer_conditional_completion(forward_batch, requests)
        ):
            return False
        else:
            pass
        scheduled_request = requests[0]
        request_data = scheduled_request.data
        if (
            scheduled_request.request_id != pending_frame.owner_request_id
            or request_data is not pending_frame.owner_data
            or request_data.generation_steps != pending_frame.owner_generation_step + 1
        ):
            return False
        else:
            pass
        next_text_embedding = QwenTalkerModelRunner.peek_left(
            request_data.pending_text_queue
        )
        if next_text_embedding is None:
            return (
                request_data.thinker_chunks_done
                and request_data.tts_pad_embed is not None
            )
        else:
            return isinstance(next_text_embedding, torch.Tensor)

    @torch.no_grad()
    def stage_deferred_feedback(
        self,
        pending_frame: PendingConditionalFramePublication,
        forward_batch: ForwardBatch | None,
    ) -> None:
        if forward_batch is None or forward_batch.input_ids is None:
            raise RuntimeError("Qwen3-TTS deferred decode requires input_ids")
        else:
            pass
        request_data = pending_frame.owner_data
        next_text_embedding = QwenTalkerModelRunner.peek_left(
            request_data.pending_text_queue
        )
        staged_text_row = next_text_embedding is not None
        if next_text_embedding is None:
            next_text_embedding = request_data.tts_pad_embed
        else:
            pass
        if next_text_embedding is None:
            raise RuntimeError("Qwen3-TTS deferred decode has no text embedding")
        else:
            pass
        speculative_frame = pending_frame.speculative_frame
        if (
            speculative_frame.feedback_ready_event is None
            or speculative_frame.summed_embeddings.shape[0] != 1
        ):
            raise RuntimeError("Qwen3-TTS guarded feedback snapshot is unavailable")
        else:
            pass
        feedback_embedding_weight = self.model.decode_feedback_embedding.weight
        feedback_row = feedback_embedding_weight[:1]
        feedback_row.copy_(
            QwenTalkerModelRunner.decode_row(
                speculative_frame.summed_embeddings[0, 0],
                device=feedback_embedding_weight.device,
                dtype=feedback_embedding_weight.dtype,
            )
        )
        feedback_row.add_(
            QwenTalkerModelRunner.decode_row(
                next_text_embedding,
                device=feedback_embedding_weight.device,
                dtype=feedback_embedding_weight.dtype,
            )
        )
        pending_frame.staged_decode_history = feedback_row.detach().clone()[0]
        pending_frame.staged_text_row = staged_text_row
        forward_batch.input_ids[:1].copy_(
            self.decode_row_ids(1, forward_batch.input_ids)
        )

    def resolve_pending_frame(
        self,
        pending_frame: PendingConditionalFramePublication,
        *,
        publish: bool,
        queue_feedback: bool,
    ) -> None:
        speculative_frame = pending_frame.speculative_frame
        diagnostics_enabled = self.p23_deferred_completion_diagnostics is not None
        try:
            if (
                speculative_frame.deferred_completion_requested
                and not speculative_frame.completion_recorded
            ):
                if diagnostics_enabled:
                    self.model.complete_code_predictor_conditional_frame(
                        speculative_frame,
                        guard_feedback=False,
                        diagnostics=True,
                    )
                else:
                    self.model.complete_code_predictor_conditional_frame(
                        speculative_frame,
                        guard_feedback=False,
                    )
            else:
                pass
            if diagnostics_enabled:
                self.model.resolve_code_predictor_conditional_frame(
                    speculative_frame,
                    diagnostics=True,
                )
            else:
                self.model.resolve_code_predictor_conditional_frame(speculative_frame)
            if not speculative_frame.resolved:
                raise RuntimeError(
                    "conditional Predictor resolution did not release its receipt"
                )
            else:
                pass
        except BaseException:
            counters = self.p23_deferred_completion_counters
            if counters is not None and speculative_frame.deferred_completion_requested:
                counters["receipt_failures"] += 1
            else:
                pass
            try:
                self.record_p16_failed_frame_counters(pending_frame.counters_before)
            except Exception:
                logger.exception(
                    "Failed to record Qwen3-TTS Predictor failure counters"
                )
            if speculative_frame.resolved:
                self.pending_conditional_frame_publication = None
                self.has_pending_code_step = False
            else:
                self.has_pending_code_step = True
            if self.provisional_talker_owner is not None:
                terminate_gpu_worker()
            else:
                pass
            raise
        try:
            if speculative_frame.deferred_completion_requested:
                counters = self.p23_deferred_completion_counters
                if counters is not None:
                    counters["resolved_deferred_frames"] += 1
                    if speculative_frame.completion_event_ready_at_resolve:
                        counters["receipt_ready_resolutions"] += 1
                    else:
                        counters["receipt_blocking_resolutions"] += 1
                else:
                    pass
                diagnostics = self.p23_deferred_completion_diagnostics
                if diagnostics is not None:
                    if pending_frame.dispatch_submitted_at_ns is not None:
                        diagnostics["dispatch_to_resolve_ms_total"] += (
                            time.perf_counter_ns()
                            - pending_frame.dispatch_submitted_at_ns
                        ) / 1_000_000
                    else:
                        pass
                    diagnostics[
                        "receipt_wait_ms_total"
                    ] += speculative_frame.completion_event_wait_ms
                    diagnostics[
                        "guard_snapshot_device_ms_total"
                    ] += speculative_frame.snapshot_guard_device_ms
                else:
                    pass
            if self.model.code_predictor_p16_telemetry is not None:
                self.attribute_p16_frame_telemetry(
                    [pending_frame.owner_request_id],
                    pending_frame.counters_before,
                    pending_frame.eligibility_reason,
                )
                if speculative_frame.deferred_completion_requested and publish:
                    self.record_p16_frame_telemetry(pending_frame.owner_request_id)
                else:
                    pass
            else:
                pass
            if publish:
                if speculative_frame.deferred_completion_requested:
                    codes_snapshot = speculative_frame.output_codes[:1]
                    codes_ready = speculative_frame.receipt.completion_event
                else:
                    codes_snapshot = speculative_frame.output_codes[:1].detach().clone()
                    if self.codes_event_module is None:
                        codes_ready = None
                    else:
                        codes_ready = self.codes_event_module.Event()
                        codes_ready.record()
                if codes_snapshot.ndim != 3 or codes_snapshot.shape[-1] != 1:
                    raise RuntimeError(
                        "conditional Predictor codec frame must have shape [Q, 1]"
                    )
                else:
                    pass
                codec_frame = codes_snapshot[0, :, 0]
                if codec_frame.ndim != 1:
                    raise RuntimeError(
                        "conditional Predictor codec frame must have shape [Q]"
                    )
                else:
                    pass
                pending_frame.owner_data.output_codes.append(codec_frame)
                pending_frame.owner_data.output_codes_ready_events.append(codes_ready)
                previous_stream_chunk = (
                    pending_frame.owner_data.latest_stream_code_chunk
                )
                if (
                    pending_frame.owner_data.stream_codec_output
                    and previous_stream_chunk is not None
                ):
                    if previous_stream_chunk.device != codec_frame.device:
                        raise RuntimeError(
                            "Qwen3-TTS pending stream codes are on different devices"
                        )
                    if previous_stream_chunk.ndim == 1:
                        previous_stream_rows = previous_stream_chunk.unsqueeze(0)
                    elif previous_stream_chunk.ndim == 2:
                        previous_stream_rows = previous_stream_chunk
                    else:
                        raise RuntimeError(
                            "Qwen3-TTS pending stream codes must have shape [Q] or [T, Q]"
                        )
                    if has_device_streams(codec_frame.device):
                        device_module = torch.get_device_module(codec_frame.device)
                        current_stream = device_module.current_stream(
                            codec_frame.device
                        )
                        if pending_frame.owner_data.codes_ready_event is not None:
                            current_stream.wait_event(
                                pending_frame.owner_data.codes_ready_event
                            )
                        else:
                            pass
                        if codes_ready is not None:
                            current_stream.wait_event(codes_ready)
                        else:
                            pass
                        previous_stream_chunk.record_stream(current_stream)
                        codec_frame.record_stream(current_stream)
                    else:
                        device_module = None
                    combined_stream_chunk = torch.cat(
                        (previous_stream_rows, codec_frame.unsqueeze(0)), dim=0
                    )
                    if device_module is None:
                        stream_codes_ready = None
                    else:
                        stream_codes_ready = device_module.Event()
                        stream_codes_ready.record(current_stream)
                    pending_frame.owner_data.latest_stream_code_chunk = (
                        combined_stream_chunk
                    )
                    pending_frame.owner_data.codes_ready_event = stream_codes_ready
                else:
                    pending_frame.owner_data.latest_stream_code_chunk = codec_frame
                    pending_frame.owner_data.codes_ready_event = codes_ready
                if queue_feedback:
                    embeddings_snapshot = (
                        speculative_frame.summed_embeddings[0, 0].detach().clone()
                    )
                    pending_frame.owner_data.pending_feedback_queue.append(
                        embeddings_snapshot
                    )
                else:
                    pass
            else:
                pass
        except BaseException:
            if speculative_frame.resolved:
                self.pending_conditional_frame_publication = None
                self.has_pending_code_step = False
            else:
                pass
            if self.provisional_talker_owner is not None:
                terminate_gpu_worker()
            else:
                raise
        self.pending_conditional_frame_publication = None
        self.has_pending_code_step = False

    def before_request_cleanup(self, request_id: str, succeeded: bool) -> None:
        if self.provisional_talker_owner is not None:
            terminate_gpu_worker()
        else:
            pass
        pending_frame = self.pending_conditional_frame_publication
        if pending_frame is not None and pending_frame.owner_request_id == request_id:
            self.resolve_pending_frame(
                pending_frame,
                publish=succeeded,
                queue_feedback=False,
            )
        else:
            pass
        if not succeeded:
            self.on_request_terminal(request_id, succeeded=False)
        else:
            pass

    def post_prefill(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        self.collect_codes(result, forward_batch, schedule_batch, requests)

    def post_decode(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        self.collect_codes(result, forward_batch, schedule_batch, requests)

    def sample_before_post_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> bool:
        del forward_batch, schedule_batch, requests
        return True

    def sample_before_post_decode(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> bool:
        del forward_batch, schedule_batch, requests
        return True

    def lookahead_eligible(self, batch: ScheduleBatch | None) -> bool:
        # note(ratish): the lookahead's launch and resolve hooks do not run the
        # codec collect, they would feed token embeddings back.
        del batch
        return False

    # ------------------------------------------------------------------
    # Qwen3-TTS logit shaping
    # ------------------------------------------------------------------

    def apply_codec_suppress_tokens(
        self, logits_output: LogitsProcessorOutput, requests: list[SchedulerRequest]
    ) -> None:
        logits = logits_output.next_token_logits
        if logits is None or logits.ndim != 2 or not requests:
            return

        # Qwen3-TTS reserves the final 1024 configured token IDs for codec
        # control and suppresses that range except for codec EOS.
        configured_vocab = int(self.model.config.vocab_size)
        suppress_start = max(0, configured_vocab - 1024)
        suppress_stop = min(configured_vocab, logits.shape[1])
        if suppress_start >= suppress_stop:
            return

        active_logits = logits[: len(requests)]
        codec_eos = int(self.model.config.codec_eos_token_id)
        if suppress_start <= codec_eos < suppress_stop:
            active_logits[:, suppress_start:codec_eos] = float("-inf")
            active_logits[:, codec_eos + 1 : suppress_stop] = float("-inf")
        else:
            active_logits[:, suppress_start:suppress_stop] = float("-inf")
        for row_index, scheduled_request in enumerate(requests):
            if len(scheduled_request.data.output_codes) < QWEN3_TTS_MIN_NEW_FRAMES:
                # note (ratish): a slice fills on the device; assigning one element copies a host scalar and waits for the stream.
                active_logits[row_index, codec_eos : codec_eos + 1] = float("-inf")

        # note (luojiaxuan): a cold-start clone that samples a silence id first
        # tends to stay silent for several frames, so silence ids are excluded
        # from its opening frames.
        if self.leading_silence_mask_frames > 0:
            for row_index, scheduled_request in enumerate(requests):
                if (
                    scheduled_request.data.mask_leading_silence
                    and len(scheduled_request.data.output_codes)
                    < self.leading_silence_mask_frames
                ):
                    active_logits[row_index].index_fill_(
                        0, self.silence_codec_ids, float("-inf")
                    )

    def install_sampling_seeds(
        self,
        forward_batch: ForwardBatch,
        requests: list[SchedulerRequest],
    ) -> None:
        """Install the staged semantic seeds when a request in the batch carries a
        seed, or deterministic inference has already seeded every row."""
        sampling_info = forward_batch.sampling_info
        if sampling_info.sampling_seed is None and all(
            scheduled_request.data.req.sampling_params.sampling_seed is None
            for scheduled_request in requests
        ):
            return
        self.validate_seeded_sampling_supported(sampling_info)
        sampling_info.sampling_seed = self.model.semantic_sampling_seed_tensor[
            : len(requests)
        ]

    def collect_codes(
        self,
        result: GenerationBatchResult,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        if self.pending_conditional_frame_publication is not None:
            raise RuntimeError("a conditional Predictor frame is still pending")
        self.has_pending_code_step = False
        if result.next_token_ids is None:
            return
        layer0_codes = result.next_token_ids
        if layer0_codes.ndim == 1:
            layer0_codes = layer0_codes.unsqueeze(1)
        # note(ratish): the layer 0 id is the step's only host read, staged ahead
        # of the predictor so the finalize wait covers the sample, not the predictor.
        self.stage_token_ids(result, result.next_token_ids)

        hidden = result.logits_output.hidden_states
        if isinstance(hidden, torch.Tensor) and hidden.ndim == 2:
            hidden = hidden.unsqueeze(1)
        semantic_positions = self.sample_positions(forward_batch, layer0_codes.device)
        telemetry = self.model.code_predictor_p16_telemetry
        if telemetry is None:
            counters_before = None
        else:
            counters_before = self.model.p16_telemetry_counters()
        defer_completion = self.can_defer_conditional_completion(
            forward_batch, requests
        )
        conditional_async = (
            self.model.code_predictor_p16_enabled
            and self.model.code_predictor_p16_backend == "conditional"
        )
        try:
            if conditional_async and defer_completion:
                predictor_result = self.model.code_predictor_forward_async(
                    layer0_codes,
                    hidden,
                    semantic_positions=semantic_positions,
                    defer_completion=True,
                )
            elif conditional_async:
                predictor_result = self.model.code_predictor_forward_async(
                    layer0_codes,
                    hidden,
                    semantic_positions=semantic_positions,
                )
            else:
                predictor_result = self.model.code_predictor_forward(
                    layer0_codes,
                    hidden,
                    semantic_positions=semantic_positions,
                )
        except Exception:
            self.record_p16_failed_frame_counters(counters_before)
            raise
        if isinstance(predictor_result, ConditionalPendingSpeculativeFrame):
            if len(requests) != 1:
                raise RuntimeError(
                    "conditional Predictor returned a pending multi-request frame"
                )
            owner_request = requests[0]
            owner_data = owner_request.data
            if owner_data is None:
                raise RuntimeError("conditional Predictor frame has no request data")
            else:
                pass
            deferred_completion_requested = (
                defer_completion and not predictor_result.completion_recorded
            )
            if deferred_completion_requested:
                counters = self.p23_deferred_completion_counters
                if counters is None:
                    raise RuntimeError(
                        "P23 deferred completion counters are unavailable"
                    )
                else:
                    pass
                counters["deferred_frames"] += 1
                diagnostics = self.p23_deferred_completion_diagnostics
                if diagnostics is not None:
                    dispatch_submitted_at_ns = time.perf_counter_ns()
                else:
                    dispatch_submitted_at_ns = None
            else:
                dispatch_submitted_at_ns = None
            self.pending_conditional_frame_publication = (
                PendingConditionalFramePublication(
                    owner_request_id=owner_request.request_id,
                    owner_data=owner_data,
                    owner_generation_step=int(owner_data.generation_steps),
                    speculative_frame=predictor_result,
                    eligibility_reason=(
                        self.model.code_predictor_spec_frame_ineligibility_reason
                    ),
                    counters_before=counters_before,
                    dispatch_submitted_at_ns=dispatch_submitted_at_ns,
                )
            )
            self.has_pending_code_step = True
            return
        if telemetry is not None:
            if len(requests) != layer0_codes.shape[0]:
                raise RuntimeError(
                    "Qwen3-TTS telemetry request rows do not match Predictor rows"
                )
            self.attribute_p16_frame_telemetry(
                [sched_req.request_id for sched_req in requests],
                counters_before,
                self.model.code_predictor_spec_frame_ineligibility_reason,
            )
        self.has_pending_code_step = True

    def post_process_outputs(
        self,
        result: GenerationBatchResult | None,
        scheduler_output: SchedulerOutput | None,
        outputs: dict[str, RequestOutput],
    ) -> None:
        del result
        if not self.has_pending_code_step:
            return
        self.has_pending_code_step = False
        pending_frame = self.pending_conditional_frame_publication
        if pending_frame is not None:
            if scheduler_output is None or len(scheduler_output.requests) != 1:
                self.resolve_pending_frame(
                    pending_frame,
                    publish=False,
                    queue_feedback=False,
                )
                self.record_p16_failed_frame_counters(pending_frame.counters_before)
                raise RuntimeError(
                    "conditional Predictor frame lost its one-request output owner"
                )
            sched_req = scheduler_output.requests[0]
            data = sched_req.data
            if (
                sched_req.request_id != pending_frame.owner_request_id
                or data is not pending_frame.owner_data
                or data.generation_steps != pending_frame.owner_generation_step
            ):
                self.resolve_pending_frame(
                    pending_frame,
                    publish=False,
                    queue_feedback=False,
                )
                self.record_p16_failed_frame_counters(pending_frame.counters_before)
                raise RuntimeError(
                    "conditional Predictor frame output owner changed before resolve"
                )
            req_output = outputs[sched_req.request_id]
            if pending_frame.speculative_frame.deferred_completion_requested:
                eos_id = int(self.model.config.codec_eos_token_id)
                reaches_length_limit = data.max_new_tokens is not None and len(
                    data.output_codes
                ) + 1 >= int(data.max_new_tokens)
                if (
                    req_output.data is not None
                    and int(req_output.data) != eos_id
                    and data.req.inflight_middle_chunks == 0
                    and not reaches_length_limit
                ):
                    diagnostics_enabled = (
                        self.p23_deferred_completion_diagnostics is not None
                    )
                    if diagnostics_enabled:
                        self.model.complete_code_predictor_conditional_frame(
                            pending_frame.speculative_frame,
                            guard_feedback=True,
                            diagnostics=True,
                        )
                    else:
                        self.model.complete_code_predictor_conditional_frame(
                            pending_frame.speculative_frame,
                            guard_feedback=True,
                        )
                    data.speech_output_tokens += 1
                    return
                else:
                    if self.p23_deferred_completion_diagnostics is not None:
                        self.model.complete_code_predictor_conditional_frame(
                            pending_frame.speculative_frame,
                            guard_feedback=False,
                            diagnostics=True,
                        )
                    else:
                        self.model.complete_code_predictor_conditional_frame(
                            pending_frame.speculative_frame,
                            guard_feedback=False,
                        )
            else:
                pass
            self.resolve_pending_frame(
                pending_frame,
                publish=False,
                queue_feedback=False,
            )
        eos_id = int(self.model.config.codec_eos_token_id)
        # Note: (Jiaxin Deng) per-row clones were a c32 decode-loop hot spot;
        # rows must stay views of a snapshot, never of the reused graph buffers.
        batch_size = len(scheduler_output.requests)
        codes_snap = self.model.output_codes[:batch_size].detach().clone()
        embeds_snap = self.model.output_embeds[:batch_size].detach().clone()
        codes_ready = None
        if self.codes_event_module is not None:
            codes_ready = self.codes_event_module.Event()
            codes_ready.record()
        telemetry = self.model.code_predictor_p16_telemetry
        for row_idx, sched_req in enumerate(scheduler_output.requests):
            req_output = outputs[sched_req.request_id]
            # note (ratish): a middle prefill chunk samples at a prompt row; SGLang drops
            # that token, so it gives no frame, feedback or stream chunk either.
            if sched_req.data.req.inflight_middle_chunks > 0 or req_output.data is None:
                continue
            sched_req.data.speech_output_tokens += 1
            if int(req_output.data) == eos_id:
                continue
            if telemetry is not None:
                self.record_p16_frame_telemetry(sched_req.request_id)
            code_chunk = codes_snap[row_idx]
            sched_req.data.output_codes.append(code_chunk)
            sched_req.data.output_codes_ready_events.append(codes_ready)
            previous_stream_chunk = sched_req.data.latest_stream_code_chunk
            if sched_req.data.stream_codec_output and previous_stream_chunk is not None:
                if previous_stream_chunk.device != code_chunk.device:
                    raise RuntimeError(
                        "Qwen3-TTS pending stream codes are on different devices"
                    )
                else:
                    pass
                if previous_stream_chunk.ndim == 1:
                    previous_stream_rows = previous_stream_chunk.unsqueeze(0)
                elif previous_stream_chunk.ndim == 2:
                    previous_stream_rows = previous_stream_chunk
                else:
                    raise RuntimeError(
                        "Qwen3-TTS pending stream codes must have shape [Q] or [T, Q]"
                    )
                if code_chunk.ndim != 1:
                    raise RuntimeError("Qwen3-TTS codec frame must have shape [Q]")
                else:
                    pass
                if has_device_streams(code_chunk.device):
                    device_module = torch.get_device_module(code_chunk.device)
                    current_stream = device_module.current_stream(code_chunk.device)
                    if sched_req.data.codes_ready_event is not None:
                        current_stream.wait_event(sched_req.data.codes_ready_event)
                    else:
                        pass
                    if codes_ready is not None:
                        current_stream.wait_event(codes_ready)
                    else:
                        pass
                    previous_stream_chunk.record_stream(current_stream)
                    code_chunk.record_stream(current_stream)
                else:
                    device_module = None
                combined_stream_chunk = torch.cat(
                    (previous_stream_rows, code_chunk.unsqueeze(0)), dim=0
                )
                if device_module is None:
                    sched_req.data.codes_ready_event = None
                else:
                    codes_ready = device_module.Event()
                    codes_ready.record(current_stream)
                    sched_req.data.codes_ready_event = codes_ready
                sched_req.data.latest_stream_code_chunk = combined_stream_chunk
            else:
                sched_req.data.latest_stream_code_chunk = code_chunk
                sched_req.data.codes_ready_event = codes_ready
            sched_req.data.pending_feedback_queue.append(embeds_snap[row_idx])

    def on_request_finished(
        self, request_id: str, req_data: Qwen3TTSSGLangRequestData
    ) -> None:
        if self.model.code_predictor_p16_telemetry is None:
            return
        self.pending_p16_frame_telemetry.pop(request_id, None)
        self.pending_p16_finish_reasons[request_id] = (
            None
            if req_data.finish_reason is None
            else str(req_data.finish_reason).lower()
        )

    def on_request_terminal(self, request_id: str, succeeded: bool) -> None:
        pending_frame = self.pending_conditional_frame_publication
        completion_error: Exception | None = None
        if pending_frame is not None and pending_frame.owner_request_id == request_id:
            try:
                self.resolve_pending_frame(
                    pending_frame,
                    publish=False,
                    queue_feedback=False,
                )
            except Exception as error:
                completion_error = error
        else:
            pass
        telemetry = self.model.code_predictor_p16_telemetry
        self.pending_p16_frame_telemetry.pop(request_id, None)
        finish_reason = self.pending_p16_finish_reasons.pop(request_id, None)
        if telemetry is None:
            pass
        elif (
            completion_error is None
            and succeeded
            and finish_reason not in ("abort", "error")
        ):
            try:
                graph_diagnostics: P16GraphDiagnostics = (
                    self.model.predictor_speculative_graph_diagnostics()
                )
                telemetry.complete_request(
                    request_id, graph_diagnostics=graph_diagnostics
                )
            except Exception:
                logger.exception(
                    f"Failed to complete P16 telemetry for request {request_id}"
                )
        else:
            try:
                telemetry.discard_request(request_id)
            except Exception:
                logger.exception(
                    f"Failed to discard P16 telemetry for request {request_id}"
                )
        if completion_error is not None:
            raise completion_error
        else:
            pass

    def finalize_skip_rids(self, scheduler_output: SchedulerOutput) -> set[str]:
        return {
            sched_req.request_id
            for sched_req in scheduler_output.requests
            if sched_req.data.req.inflight_middle_chunks > 0
        }

    def sample_positions(
        self, forward_batch: ForwardBatch, device: torch.device
    ) -> torch.Tensor:
        if forward_batch.forward_mode.is_decode():
            return forward_batch.positions.to(device=device, dtype=torch.long)
        else:
            seq_lens = forward_batch.seq_lens.to(device=device, dtype=torch.long)
            return (seq_lens - 1).clamp_min(0)

    def write_feedback_buffers(
        self, forward_batch: ForwardBatch | None, requests: list[SchedulerRequest]
    ) -> None:
        batch_size = len(requests)
        if batch_size == 0:
            return
        decode_feedback_embedding = self.model.decode_feedback_embedding
        input_ids = forward_batch.input_ids
        if input_ids.numel() < batch_size:
            raise RuntimeError(
                "Qwen3-TTS decode input_ids must contain one row id per request"
            )
        if batch_size > decode_feedback_embedding.num_embeddings:
            raise RuntimeError(
                "Qwen3-TTS decode batch exceeds staged feedback embedding rows"
            )
        row_ids = self.decode_row_ids(batch_size, input_ids)
        weight = decode_feedback_embedding.weight
        device = weight.device
        dtype = weight.dtype
        feedback_rows: list[torch.Tensor] = []
        text_rows: list[torch.Tensor] = []
        for sched_req in requests:
            data: Qwen3TTSSGLangRequestData = sched_req.data
            inputs = QwenTalkerModelRunner.peek_next_decode_inputs(data)
            if inputs is None:
                raise RuntimeError(
                    f"Qwen3-TTS decode for {sched_req.request_id} has no queued "
                    "feedback embedding"
                )
            feedback, text = inputs
            feedback_rows.append(
                QwenTalkerModelRunner.decode_row(feedback, device=device, dtype=dtype)
            )
            text_rows.append(
                QwenTalkerModelRunner.decode_row(text, device=device, dtype=dtype)
            )
            QwenTalkerModelRunner.pop_next_decode_inputs(data)

        with torch.no_grad():
            target = weight[:batch_size]
            torch.stack(feedback_rows, dim=0, out=target)
            target.add_(torch.stack(text_rows, dim=0))
            # note(ratish): the history outlives the buffer, a retracted request
            # replays it in its re-prefill.
            history = target.detach().clone()
        for row_idx, sched_req in enumerate(requests):
            QwenTalkerModelRunner.append_decode_input_history(
                sched_req.data, history[row_idx]
            )
        # During graph decode, input_ids carries staged embedding row ids.
        input_ids[:batch_size].copy_(row_ids)

    def decode_row_ids(self, batch_size: int, input_ids: torch.Tensor) -> torch.Tensor:
        cached = self.row_ids_cache
        if (
            cached is None
            or cached.numel() < batch_size
            or cached.dtype != input_ids.dtype
            or cached.device != input_ids.device
        ):
            cached = torch.arange(
                max(batch_size, 64),
                device=input_ids.device,
                dtype=input_ids.dtype,
            )
            self.row_ids_cache = cached
        return cached[:batch_size]

    def build_prefill_input_embeds(
        self,
        forward_batch: ForwardBatch,
        requests: list[SchedulerRequest],
    ) -> torch.Tensor:
        pieces: list[torch.Tensor] = []
        for sched_req in requests:
            data: Qwen3TTSSGLangRequestData = sched_req.data
            req = data.req
            req_len = req.extend_len
            prefix_len = req.prefix_len
            if data.prefill_input_embeds is None:
                data.prefill_input_embeds = data.prompt_input_embeds
            if data.prefill_input_embeds is None:
                raise RuntimeError("Qwen3-TTS prefill requires prompt_input_embeds")
            piece = QwenTalkerModelRunner.projected_prefill_slice(
                sched_req=sched_req,
                prefix_len=prefix_len,
                extend_len=req_len,
                device=forward_batch.input_ids.device,
            )
            if piece is None or int(piece.shape[0]) != req_len:
                have = 0 if piece is None else int(piece.shape[0])
                raise RuntimeError(
                    f"Qwen3-TTS prefill embed mismatch for {req.rid}: "
                    f"have {have} rows, need {req_len}"
                )
            pieces.append(piece)
        return torch.cat(pieces, dim=0).to(
            device=forward_batch.input_ids.device,
            dtype=next(self.model.parameters()).dtype,
        )
