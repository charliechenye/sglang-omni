# SPDX-License-Identifier: Apache-2.0
"""Qwen3-TTS model runner for the OmniScheduler AR stage."""

from __future__ import annotations

import logging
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

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler import GenerationBatchResult
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

    from sglang_omni.models.qwen3_tts.request_builders import Qwen3TTSSGLangRequestData
    from sglang_omni.models.qwen3_tts.sglang_model import (
        PredictorGraphStats,
        Qwen3TTSTalker,
    )
    from sglang_omni.scheduling.sglang_backend.output_processor import (
        SGLangOutputProcessor,
    )
else:
    pass

# note (ratish): official qwen-tts generates the talker with min_new_tokens=2; an EOS on the first frame ended a request with no audio.
QWEN3_TTS_MIN_NEW_FRAMES = 2
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class PendingConditionalFramePublication:
    owner_request: SchedulerRequest
    owner_request_id: str
    speculative_frame: ConditionalPendingSpeculativeFrame
    eligibility_reason: str | None
    counters_before: dict[str, int] | None


class Qwen3TTSModelInfo(TypedDict):
    predictor_cuda_graph: PredictorGraphStats
    predictor_speculative: PredictorSpeculativeStats


class Qwen3TTSModelRunner(ModelRunner):
    """Runs Qwen3-TTS AR steps and stores generated codec frames per request."""

    model: Qwen3TTSTalker
    tp_worker: ModelWorker
    pending_conditional_frame_publication: PendingConditionalFramePublication | None = (
        None
    )
    # Resolved in __init__: post_process_outputs records a readiness event per
    # decode step, and the device cannot change under the runner.
    codes_event_module: ModuleType | None = None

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
        self.codes_event_module = (
            torch.get_device_module(self.device)
            if has_device_streams(self.device)
            else None
        )

    def model_info(self) -> Qwen3TTSModelInfo:
        return {
            "predictor_cuda_graph": self.model.predictor_graph_stats(),
            "predictor_speculative": self.model.predictor_speculative_stats(),
        }

    def record_p16_failed_frame_counters(
        self, counters_before: dict[str, int] | None
    ) -> None:
        telemetry = self.model.code_predictor_p16_telemetry
        if telemetry is None or counters_before is None:
            return
        else:
            pass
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

    def before_prefill(
        self,
        forward_batch: ForwardBatch | None,
        schedule_batch: ScheduleBatch | None,
        requests: list[SchedulerRequest],
    ) -> None:
        del schedule_batch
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
        self.model.prepare_decode_buffers(requests)
        self.write_feedback_buffers(forward_batch, requests)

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
        else:
            pass

        # Qwen3-TTS reserves the final 1024 configured token IDs for codec
        # control and suppresses that range except for codec EOS.
        configured_vocab = int(self.model.config.vocab_size)
        suppress_start = max(0, configured_vocab - 1024)
        suppress_stop = min(configured_vocab, logits.shape[1])
        if suppress_start >= suppress_stop:
            return
        else:
            pass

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
            else:
                pass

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
                else:
                    pass
        else:
            pass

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
        else:
            pass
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
        self.has_pending_code_step = False
        if result.next_token_ids is None:
            return
        else:
            pass
        layer0_codes = result.next_token_ids
        if layer0_codes.ndim == 1:
            layer0_codes = layer0_codes.unsqueeze(1)
        else:
            pass
        # note(ratish): the layer 0 id is the step's only host read, staged ahead
        # of the predictor so the finalize wait covers the sample, not the predictor.
        self.stage_token_ids(result, result.next_token_ids)

        hidden = result.logits_output.hidden_states
        if isinstance(hidden, torch.Tensor) and hidden.ndim == 2:
            hidden = hidden.unsqueeze(1)
        else:
            pass
        semantic_positions = self.sample_positions(forward_batch, layer0_codes.device)
        telemetry = self.model.code_predictor_p16_telemetry
        if telemetry is None:
            eligibility_reason = None
            counters_before = None
        else:
            eligibility_reason = (
                self.model.code_predictor_p16_frame_ineligibility_reason(
                    layer0_codes,
                    hidden,
                    semantic_positions,
                )
            )
            counters_before = self.model.p16_telemetry_counters()
        if self.pending_conditional_frame_publication is not None:
            raise RuntimeError("a conditional Predictor frame is still pending")
        else:
            pass
        conditional_async = (
            self.model.code_predictor_p16_enabled
            and self.model.code_predictor_p16_backend == "conditional"
        )
        try:
            if conditional_async:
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
        else:
            pass
        if isinstance(predictor_result, ConditionalPendingSpeculativeFrame):
            if len(requests) != 1:
                raise RuntimeError(
                    "conditional Predictor returned a pending multi-request frame"
                )
            else:
                pass
            owner_request = requests[0]
            self.pending_conditional_frame_publication = (
                PendingConditionalFramePublication(
                    owner_request=owner_request,
                    owner_request_id=owner_request.request_id,
                    speculative_frame=predictor_result,
                    eligibility_reason=eligibility_reason,
                    counters_before=counters_before,
                )
            )
            self.has_pending_code_step = True
            return
        else:
            pass
        if telemetry is not None and counters_before is not None:
            counters_after = self.model.p16_telemetry_counters()
            counter_delta = {
                name: counters_after[name] - counters_before[name]
                for name in counters_before
            }
            speculative = counter_delta["frames"] > 0
            if speculative:
                frame_telemetry = P16FrameTelemetry(
                    eligible=eligibility_reason is None,
                    speculative=True,
                    native_reason=None,
                    spec_openings=counter_delta["spec_openings"],
                    spec_rounds=counter_delta["rounds"],
                    spec_graph_replays=counter_delta["spec_graph_replays"],
                    conditional_graph_launches=counter_delta[
                        "conditional_graph_launches"
                    ],
                    proposed=counter_delta["proposed"],
                    accepted=counter_delta["accepted"],
                    committed=counter_delta["committed"],
                    graph_capture_failures=counter_delta["graph_capture_failures"],
                    eager_spec_rounds=counter_delta["eager_spec_rounds"],
                    invalid_probability_rows=counter_delta["invalid_probability_rows"],
                    cuda_errors=counter_delta["cuda_errors"],
                )
            else:
                if (
                    not self.model.code_predictor_p16_enabled
                    and eligibility_reason is None
                ):
                    native_reason = "feature_off"
                else:
                    native_reason = (
                        eligibility_reason
                        or self.model.code_predictor_spec_fallback_reason
                        or self.model.code_predictor_p16_static_fallback_reason
                        or "unsupported_runtime"
                    )
                frame_telemetry = P16FrameTelemetry(
                    eligible=eligibility_reason is None,
                    speculative=False,
                    native_reason=native_reason,
                )
            if len(requests) != layer0_codes.shape[0]:
                raise RuntimeError(
                    "Qwen3-TTS telemetry request rows do not match Predictor rows"
                )
            else:
                pass
            for sched_req in requests:
                self.pending_p16_frame_telemetry[sched_req.request_id] = frame_telemetry
            else:
                pass
        else:
            pass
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
        else:
            pass
        self.has_pending_code_step = False
        pending_frame = self.pending_conditional_frame_publication
        if pending_frame is not None:
            try:
                self.model.resolve_code_predictor_conditional_frame(
                    pending_frame.speculative_frame
                )
            except Exception:
                self.record_p16_failed_frame_counters(pending_frame.counters_before)
                raise
            finally:
                self.pending_conditional_frame_publication = None
            if scheduler_output is None or len(scheduler_output.requests) != 1:
                self.record_p16_failed_frame_counters(pending_frame.counters_before)
                raise RuntimeError(
                    "conditional Predictor frame lost its one-request output owner"
                )
            else:
                pass
            if (
                scheduler_output.requests[0] is not pending_frame.owner_request
                or scheduler_output.requests[0].request_id
                != pending_frame.owner_request_id
            ):
                self.record_p16_failed_frame_counters(pending_frame.counters_before)
                raise RuntimeError(
                    "conditional Predictor frame output owner changed before resolve"
                )
            else:
                pass
            telemetry = self.model.code_predictor_p16_telemetry
            if telemetry is not None:
                counters_before = pending_frame.counters_before
                if counters_before is None:
                    raise RuntimeError(
                        "conditional Predictor telemetry lost its launch counters"
                    )
                else:
                    pass
                counters_after = self.model.p16_telemetry_counters()
                counter_delta = {
                    name: counters_after[name] - counters_before[name]
                    for name in counters_before
                }
                self.pending_p16_frame_telemetry[pending_frame.owner_request_id] = (
                    P16FrameTelemetry(
                        eligible=pending_frame.eligibility_reason is None,
                        speculative=True,
                        native_reason=None,
                        spec_openings=counter_delta["spec_openings"],
                        spec_rounds=counter_delta["rounds"],
                        spec_graph_replays=counter_delta["spec_graph_replays"],
                        conditional_graph_launches=counter_delta[
                            "conditional_graph_launches"
                        ],
                        proposed=counter_delta["proposed"],
                        accepted=counter_delta["accepted"],
                        committed=counter_delta["committed"],
                        graph_capture_failures=counter_delta["graph_capture_failures"],
                        eager_spec_rounds=counter_delta["eager_spec_rounds"],
                        invalid_probability_rows=counter_delta[
                            "invalid_probability_rows"
                        ],
                        cuda_errors=counter_delta["cuda_errors"],
                    )
                )
            else:
                pass
        else:
            pass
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
        else:
            pass
        telemetry = self.model.code_predictor_p16_telemetry
        for row_idx, sched_req in enumerate(scheduler_output.requests):
            req_output = outputs[sched_req.request_id]
            frame_telemetry = (
                self.pending_p16_frame_telemetry.pop(sched_req.request_id, None)
                if telemetry is not None
                else None
            )
            # note (ratish): a middle prefill chunk samples at a prompt row; SGLang drops
            # that token, so it gives no frame, feedback or stream chunk either.
            if sched_req.data.req.inflight_middle_chunks > 0 or req_output.data is None:
                continue
            else:
                pass
            sched_req.data.speech_output_tokens += 1
            if int(req_output.data) == eos_id:
                continue
            else:
                pass
            if telemetry is not None:
                if frame_telemetry is None:
                    logger.error(
                        f"Qwen3-TTS frame {sched_req.request_id} has no P16 telemetry attribution"
                    )
                    try:
                        telemetry.record_frame(
                            sched_req.request_id,
                            P16FrameTelemetry(
                                eligible=False,
                                speculative=False,
                                native_reason="telemetry_attribution_missing",
                            ),
                        )
                    except Exception:
                        logger.exception(
                            "Failed to record missing P16 frame telemetry for request %s",
                            sched_req.request_id,
                        )
                else:
                    try:
                        telemetry.record_frame(sched_req.request_id, frame_telemetry)
                    except Exception:
                        logger.exception(
                            f"Failed to record P16 frame telemetry for request {sched_req.request_id}"
                        )
            else:
                pass
            code_chunk = codes_snap[row_idx]
            sched_req.data.output_codes.append(code_chunk)
            sched_req.data.latest_stream_code_chunk = code_chunk
            sched_req.data.codes_ready_event = codes_ready
            sched_req.data.pending_feedback_queue.append(embeds_snap[row_idx])

    def on_request_finished(
        self, request_id: str, req_data: Qwen3TTSSGLangRequestData
    ) -> None:
        if self.model.code_predictor_p16_telemetry is None:
            return
        else:
            pass
        self.pending_p16_frame_telemetry.pop(request_id, None)
        self.pending_p16_finish_reasons[request_id] = (
            None
            if req_data.finish_reason is None
            else str(req_data.finish_reason).lower()
        )

    def on_request_terminal(self, request_id: str, succeeded: bool) -> None:
        pending_frame = self.pending_conditional_frame_publication
        if pending_frame is not None and pending_frame.owner_request_id == request_id:
            try:
                self.model.resolve_code_predictor_conditional_frame(
                    pending_frame.speculative_frame
                )
            finally:
                self.pending_conditional_frame_publication = None
        else:
            pass
        telemetry = self.model.code_predictor_p16_telemetry
        if telemetry is None:
            return
        else:
            pass
        self.pending_p16_frame_telemetry.pop(request_id, None)
        finish_reason = self.pending_p16_finish_reasons.pop(request_id, None)
        if succeeded and finish_reason not in ("abort", "error"):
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
            telemetry.discard_request(request_id)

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
        else:
            pass
        decode_feedback_embedding = self.model.decode_feedback_embedding
        input_ids = forward_batch.input_ids
        if input_ids.numel() < batch_size:
            raise RuntimeError(
                "Qwen3-TTS decode input_ids must contain one row id per request"
            )
        else:
            pass
        if batch_size > decode_feedback_embedding.num_embeddings:
            raise RuntimeError(
                "Qwen3-TTS decode batch exceeds staged feedback embedding rows"
            )
        else:
            pass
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
            else:
                pass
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
        else:
            pass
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
            else:
                pass
            if data.prefill_input_embeds is None:
                raise RuntimeError("Qwen3-TTS prefill requires prompt_input_embeds")
            else:
                pass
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
            else:
                pass
            pieces.append(piece)
        return torch.cat(pieces, dim=0).to(
            device=forward_batch.input_ids.device,
            dtype=next(self.model.parameters()).dtype,
        )
