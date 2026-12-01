# SPDX-License-Identifier: Apache-2.0
"""Fixed P16 full-round execution for the Qwen3-TTS CodePredictor."""

# P15A measured radix compact, while this production path intentionally keeps
# split Top-K for its simpler supported implementation. P15A latency does not
# transfer to P16; this path needs its own H200 performance measurement.

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Literal, TypeAlias, TypedDict

import torch
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils.common import is_pin_memory_available

from sglang_omni.models.qwen3_tts.conditional_graph import (
    ConditionalGraphController,
    load_conditional_graph_extension,
)
from sglang_omni.models.qwen3_tts.sampling_kernels import (
    TOP_K_CHUNKS,
    build_speculative_probability_candidates,
    fused_raw_logit_block_k,
    uses_split_top_k,
)
from sglang_omni.models.qwen3_tts.speculative_acceptance import (
    SpeculativeAcceptanceBatch,
    accept_speculative_candidates_compact,
    sample_compact_probability_rows_fused,
)
from sglang_omni.models.qwen3_tts.speculative_commit import (
    commit_speculative_codes,
    commit_speculative_state,
)
from sglang_omni.models.qwen3_tts.speculative_prepare import (
    SpeculativeVerifierInputs,
    prepare_speculative_round_metadata,
    prepare_speculative_verification_inputs,
)
from sglang_omni.models.qwen3_tts.speculative_rng import (
    gather_conditional_batch_uniforms,
    gather_conditional_round_uniforms,
    publish_conditional_batch_round,
    publish_conditional_round,
    speculative_uniforms_frame_pool,
)
from sglang_omni.models.qwen3_tts.speculative_runtime import (
    is_fatal_cuda_capture_error,
    speculative_sampling_fallback_reason,
)
from sglang_omni.models.qwen3_tts.speculative_telemetry import P16GraphDiagnostics
from sglang_omni.models.qwen3_tts.speculative_workspace import (
    MAX_SPECULATIVE_BATCH_SIZE,
    PredictorGraphSignature,
    PredictorSpeculativeWorkspace,
    compact_candidate_view,
    compact_scratch_view,
)
from sglang_omni.platforms import current_platform
from sglang_omni.platforms.device_graph import DeviceGraphPool, ReplayableGraph
from sglang_omni.utils.predictor_grouped_heads import (
    GroupedLMHeadGemm,
    grouped_lm_head_gemm_available,
    grouped_lm_head_warp_accumulate,
    grouped_lm_head_warp_accumulate_available,
)
from sglang_omni.utils.predictor_layers import (
    FullBatchPredictorGemm,
    FusedPredictorLayers,
    p16_fused_predictor_scratch_rows,
)
from sglang_omni.utils.process import terminate_gpu_worker

logger = logging.getLogger("sglang_omni.models.qwen3_tts.sglang_model")

_P16_VERIFY_WIDTH = 4
_P16_TOP_K = 50
_PREDICTOR_SPECULATIVE_GRAPH_MAX_KEYS = 14
_PREDICTOR_SPECULATIVE_GRAPH_MEMORY_BUDGET_BYTES = 512 * 1024 * 1024
_SPECULATIVE_WORKSPACE_MAX_TOP_K = _P16_TOP_K
_PREDICTOR_GRAPH_WARMUP_PASSES = 2
P16_CAPTURE_SEED = 1
_CONDITIONAL_RECEIPT_PACKET_WORDS = 128
P26Component: TypeAlias = Literal["verifier", "draft", "heads"]
P26_COMPONENT_NAMES = frozenset(("verifier", "draft", "heads"))


def conditional_receipt_packet_views(
    packet: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert packet.shape == (_CONDITIONAL_RECEIPT_PACKET_WORDS,)
    assert packet.dtype is torch.long
    return packet[:2].view(torch.int32)[:3], packet[2:].view(14, 9)


PredictorSpeculativeOpeningGraphKey: TypeAlias = tuple[int, PredictorGraphSignature]
SpeculativeGraphCaptureOutputs: TypeAlias = tuple[str | None, str, str] | None
PredictorSpeculativeAuditObserver: TypeAlias = Callable[
    [Literal["opening", "round"], dict[str, torch.Tensor | int]], None
]
SpeculativeGraphCaptureOperation: TypeAlias = Callable[
    [], SpeculativeGraphCaptureOutputs
]


class PredictorSpeculativeStats(TypedDict):
    requested_width: int
    effective_width: int
    graph_mode: Literal["disabled", "host", "conditional"]
    backend: Literal["native", "host", "conditional"]
    probability_backend: str
    probability_backend_execution_counts: dict[str, int]
    acceptance_backend: str
    acceptance_backend_execution_counts: dict[str, int]
    lm_head_backend: str
    rng_backend: str
    fused_predictor_scratch_rows: int
    effective_width_histogram: dict[str, int]
    fallback_reason: str | None
    frames: int
    output_code_frames: int
    rounds: int
    conditional_graph_launches: int
    proposed_draft_tokens: int
    accepted_draft_tokens: int
    committed_codes: int
    round_committed_codes: int
    bonus_tokens: int
    rejections: int
    average_codes_per_round: float
    packed_transformer_forwards: int
    packed_query_slots: int
    padded_query_slots: int
    draft_head_evaluations: int
    target_head_evaluations: int
    fused_predictor_forwards: int
    generic_predictor_forwards: int
    standalone_correction_forward_count: int
    full_round_graph_replays: int
    full_round_graph_replay_coverage: float
    full_round_graph_capture_time_ms: float
    opening_pair_graph_replays: int
    opening_pair_graph_replay_coverage: float
    opening_pair_graph_capture_time_ms: float
    graph_capture_failures: int
    graph_captures: int
    full_round_graph_captures: int
    full_round_graph_capture_failures: int
    opening_pair_graph_captures: int
    opening_pair_graph_capture_failures: int
    graph_capture_memory_delta_bytes: int
    graph_capture_memory_allocated_baseline_bytes: int
    graph_capture_memory_allocated_current_bytes: int
    graph_capture_memory_allocated_growth_bytes: int
    graph_capture_memory_reserved_baseline_bytes: int
    graph_capture_memory_reserved_current_bytes: int
    graph_capture_memory_reserved_growth_bytes: int
    graph_capture_memory_device_used_baseline_bytes: int
    graph_capture_memory_device_used_current_bytes: int
    graph_capture_memory_device_used_growth_bytes: int
    graph_capture_memory_budget_bytes: int
    graph_capture_memory_budget_exceeded: bool
    graph_capture_time_ms: float
    workspace_bytes: int
    workspace_allocations: int
    configuration_time_ms: float
    nvtx_enabled: bool
    native_fallback_count: int
    attempted_frames: int
    native_fallback_fraction: float


@dataclass(slots=True)
class ConditionalCompletionReceipt:
    device_packet: torch.Tensor
    host_packet: torch.Tensor
    device_state: torch.Tensor
    device_ledger: torch.Tensor
    host_state: torch.Tensor
    host_ledger: torch.Tensor
    completion_event: torch.cuda.Event
    batch_device_control: torch.Tensor | None = None
    batch_device_state: torch.Tensor | None = None
    batch_device_ledger: torch.Tensor | None = None
    batch_host_control: torch.Tensor | None = None
    batch_host_state: torch.Tensor | None = None
    batch_host_ledger: torch.Tensor | None = None


@dataclass(slots=True)
class ConditionalPendingSpeculativeFrame:
    output_codes: torch.Tensor
    summed_embeddings: torch.Tensor
    receipt: ConditionalCompletionReceipt
    deferred_completion_requested: bool = False
    snapshot_ready_event: torch.cuda.Event | None = None
    completion_recorded: bool = False
    completion_check_started: bool = False
    resolved: bool = False
    batch_size: int = 1
    bucket_size: int = 1
    row_statistics: list[dict[str, int]] | None = None


@dataclass(slots=True)
class ConditionalPredictorRuntime:
    opening_graph: PredictorSpeculativeOpeningGraph | None = None
    controller: ConditionalGraphController | None = None
    batch_graphs: dict[int, ConditionalBatchedGraph] = field(default_factory=dict)
    receipt: ConditionalCompletionReceipt | None = None
    pending_frame: ConditionalPendingSpeculativeFrame | None = None
    feedback_snapshot: torch.Tensor | None = None
    failed: bool = False
    opening_audit: dict[str, torch.Tensor | int] | None = None
    round_audits: dict[int, dict[str, torch.Tensor | int]] = field(default_factory=dict)


class PredictorSpeculativeOpeningGraph:
    """Persistent graph for the opening pair and frame-state initialization."""

    def __init__(
        self,
        batch_size: int,
        *,
        device: torch.device,
        hidden_size: int,
        hidden_dtype: torch.dtype,
    ) -> None:
        self.batch_size = batch_size
        self.device = device
        self.device_module = torch.get_device_module(device)
        self.layer0_codes = torch.empty(
            (batch_size, 1), device=device, dtype=torch.long
        )
        self.talker_hidden = torch.empty(
            (batch_size, 1, hidden_size), device=device, dtype=hidden_dtype
        )
        self.semantic_positions = torch.empty(
            (batch_size,), device=device, dtype=torch.long
        )
        self.graph: ReplayableGraph | None = None

    @torch.no_grad()
    def stage(
        self,
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor,
    ) -> None:
        if (
            layer0_codes.ndim != 2
            or layer0_codes.shape[1] != 1
            or layer0_codes.shape[0] <= 0
            or layer0_codes.shape[0] > self.batch_size
            or talker_hidden.shape[0] != layer0_codes.shape[0]
            or talker_hidden.shape[1] != 1
            or semantic_positions.shape != (layer0_codes.shape[0],)
        ):
            raise ValueError("opening-pair graph inputs do not match its key")
        else:
            pass
        if (
            layer0_codes.device != self.device
            or talker_hidden.device != self.device
            or semantic_positions.device != self.device
        ):
            raise ValueError("opening-pair graph inputs must share its device")
        else:
            pass
        with self.device_module.device(self.device):
            self.layer0_codes.zero_()
            self.talker_hidden.zero_()
            self.semantic_positions.zero_()
            self.layer0_codes[: layer0_codes.shape[0]].copy_(layer0_codes)
            self.talker_hidden[: talker_hidden.shape[0]].copy_(talker_hidden)
            self.semantic_positions[: semantic_positions.shape[0]].copy_(
                semantic_positions
            )

    def replay(
        self,
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor,
    ) -> None:
        self.stage(layer0_codes, talker_hidden, semantic_positions)
        with self.device_module.device(self.device):
            if self.graph is None:
                raise RuntimeError("opening-pair graph has not been captured")
            self.graph.replay()


class PredictorSpeculativeRoundGraph:
    """Persistent graph for one complete speculative verification round."""

    def __init__(
        self,
        graph: ReplayableGraph,
        *,
        proposal_probability_backend: str | None,
        target_probability_backend: str,
    ) -> None:
        self.graph = graph
        self.proposal_probability_backend = proposal_probability_backend
        self.target_probability_backend = target_probability_backend

    def replay(self) -> None:
        self.graph.replay()


@dataclass(slots=True)
class ConditionalBatchedGraph:
    batch_size: int
    opening_graph: PredictorSpeculativeOpeningGraph
    controller: ConditionalGraphController


class PredictorSpeculativeMixin:
    def configure_code_predictor_p26(self, components: frozenset[P26Component]) -> None:
        self.code_predictor_p26_components = components
        if components and (
            not self.code_predictor_p16_enabled
            or self.code_predictor_p16_backend != "conditional"
        ):
            raise RuntimeError("P26 components require enabled conditional P16")
        else:
            batch_capacity = min(
                self.predictor_max_batch_size, MAX_SPECULATIVE_BATCH_SIZE
            )
        full_batch_runtime: FullBatchPredictorGemm | None = None
        grouped_lm_head_runtime: GroupedLMHeadGemm | None = None
        for component in components:
            match component:
                case "verifier":
                    fused_layers = self.predictor_fused_layers
                    if fused_layers is None:
                        raise RuntimeError(
                            "P26 verifier requires fused Predictor layer shapes"
                        )
                    else:
                        full_batch_runtime = FullBatchPredictorGemm(
                            fused_layers.shape,
                            self.code_predictor.model.layers,
                            batch_capacity,
                            self.predictor_device,
                            self.predictor_k_cache.dtype,
                        )
                case "draft":
                    draft_runtime = self.code_predictor_p16_draft
                    if draft_runtime is None:
                        raise RuntimeError(
                            "P26 draft GEMM requires the P16 draft runtime"
                        )
                    else:
                        draft_runtime.reserve_batched_gemm(batch_capacity)
                case "heads":
                    packed_head_weights = self.code_predictor_spec_lm_head_weights
                    if packed_head_weights is None:
                        raise RuntimeError(
                            "P26 grouped LM-head GEMM requires packed Predictor heads"
                        )
                    elif not grouped_lm_head_gemm_available():
                        raise RuntimeError(
                            "P26 grouped LM-head GEMM requires FlashInfer "
                            "grouped_mm_bf16"
                        )
                    else:
                        grouped_lm_head_runtime = GroupedLMHeadGemm(
                            packed_head_weights.shape[0],
                            packed_head_weights.shape[1],
                            packed_head_weights.shape[2],
                            batch_capacity * _P16_VERIFY_WIDTH,
                            self.predictor_device,
                            packed_head_weights.dtype,
                        )
        self.code_predictor_p26_full_batch_runtime = full_batch_runtime
        self.code_predictor_p26_grouped_lm_head_runtime = grouped_lm_head_runtime

    def code_predictor_p26_enabled_for_batch(
        self, component: P26Component, batch_size: int
    ) -> bool:
        return (
            component in self.code_predictor_p26_components
            and self.code_predictor_p16_enabled
            and self.code_predictor_p16_backend == "conditional"
            and batch_size > 1
        )

    def code_predictor_p26_full_batch_forward(
        self,
        *,
        token_embeds: torch.Tensor,
        positions: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        runtime = self.code_predictor_p26_full_batch_runtime
        if runtime is None:
            raise RuntimeError("P26 full-batch Predictor GEMM was not reserved")
        else:
            return runtime.forward_packed(
                layers=self.code_predictor.model.layers,
                final_norm=self.code_predictor.model.norm,
                token_embeds=token_embeds,
                batch_size=batch_size,
                positions=positions,
                k_cache=self.predictor_k_cache,
                v_cache=self.predictor_v_cache,
            )

    def code_predictor_p16_runtime_fallback_reason(self) -> str | None:
        """Check model/device capabilities without requiring P16 to be enabled."""
        if not current_platform.is_cuda() or self.predictor_device.type != "cuda":
            return "cuda-unavailable"
        elif self.predictor_k_cache.dtype is not torch.bfloat16:
            return "unsupported-predictor-dtype"
        elif int(get_parallel().tp_size) != 1:
            return "unsupported-tensor-parallel-size"
        elif (
            bool(get_exec().graph.disable_cuda_graph)
            or current_platform.get_device_graph_backend(self.predictor_device) is None
        ):
            return "cuda-graph-unavailable"
        elif self.predictor_cutedsl_layers is not None:
            return "unsupported-predictor-backend"
        elif self.predictor_fused_layers is None:
            return "fused-predictor-unavailable"
        elif not grouped_lm_head_warp_accumulate_available():
            return "draft-head-kernel-unavailable"
        return self.code_predictor_p16_head_layout_fallback_reason

    def validate_code_predictor_p16_head_layout(self) -> str | None:
        vocab_size = int(self.config.code_predictor_config.vocab_size)
        hidden_size = int(self.code_predictor.model.norm.weight.shape[0])
        if not all(
            isinstance(lm_head.quant_method, UnquantizedLinearMethod)
            and lm_head.bias is None
            and lm_head.weight.device == self.predictor_device
            and lm_head.weight.dtype is torch.bfloat16
            and lm_head.weight.is_contiguous()
            and tuple(lm_head.weight.shape) == (vocab_size, hidden_size)
            for lm_head in self.code_predictor.lm_head
        ):
            return "unsupported-draft-head-layout"
        return None

    def ensure_code_predictor_p16_fused_capacity(self) -> None:
        """Reserve W4 rows before startup graph capture and KV pool sizing."""
        fused_layers = self.predictor_fused_layers
        if fused_layers is None:
            raise RuntimeError("P16 fused Predictor layers are unavailable")
        required_rows = p16_fused_predictor_scratch_rows(fused_layers.max_rows)
        if required_rows == fused_layers.max_rows:
            return
        if self.predictor_graphs or self.predictor_graph_capture_count:
            raise RuntimeError(
                "P16 cannot resize fused Predictor scratch after graph capture"
            )
        self.predictor_fused_layers = FusedPredictorLayers(
            fused_layers.shape,
            required_rows,
            self.predictor_device,
            self.predictor_k_cache.dtype,
        )

    def code_predictor_p16_graph_pool(self) -> DeviceGraphPool:
        """Share one bounded graph memory pool across the P16 graph set."""
        graph_pool = self.code_predictor_spec_graph_pool
        if graph_pool is None:
            graph_pool = self.predictor_device_module.graph_pool_handle()
            self.code_predictor_spec_graph_pool = graph_pool
        return graph_pool

    def prepare_code_predictor_speculative_workspace(self) -> None:
        """Reserve the supported P16 workspace after request sampling is staged."""
        if (
            self.code_predictor_spec_requested_width <= 0
            or self.code_predictor_spec_effective_width <= 0
        ):
            return
        sampling_fallback = speculative_sampling_fallback_reason(
            self.sub_request_ids,
            self.sub_sample_rows,
            has_unbounded_top_k=self.sub_sampled_has_unbounded_top_k,
        )
        if (
            sampling_fallback is None
            and fused_raw_logit_block_k(self.sub_sampled_max_top_k) is not None
            and self.sub_sampled_max_top_k <= _SPECULATIVE_WORKSPACE_MAX_TOP_K
        ):
            self.ensure_code_predictor_speculative_workspace()

    def code_predictor_p16_sampling_fallback_reason(self) -> str | None:
        if not self.sub_sampling_parameters or any(
            parameters != (0.9, 1.0, 50, True)
            for parameters in self.sub_sampling_parameters
        ):
            return "unsupported_sampling"
        elif self.sub_has_argmax_rows or not self.sub_has_sampled_rows:
            return "unsupported_sampling"
        else:
            pass
        sampling_reason = speculative_sampling_fallback_reason(
            self.sub_request_ids,
            self.sub_sample_rows,
            has_unbounded_top_k=self.sub_sampled_has_unbounded_top_k,
        )
        if sampling_reason is not None:
            return "unsupported_sampling"
        else:
            pass
        if (
            self.sub_sampled_max_top_k != _P16_TOP_K
            or fused_raw_logit_block_k(self.sub_sampled_max_top_k) is None
        ):
            return "unsupported_sampling"
        else:
            return None

    def code_predictor_p16_frame_ineligibility_reason(
        self,
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None,
    ) -> str | None:
        """Resolve P16 eligibility independently of the feature flag."""
        batch_size = int(layer0_codes.shape[0])
        static_reason = self.code_predictor_p16_static_fallback_reason
        if static_reason is not None:
            return static_reason
        elif batch_size <= 0 or batch_size > MAX_SPECULATIVE_BATCH_SIZE:
            return "unsupported_batch"
        elif batch_size > self.predictor_max_batch_size:
            return "unsupported_batch"
        elif layer0_codes.shape[1] != 1 or talker_hidden.shape[:2] != (batch_size, 1):
            return "unsupported_sequence_shape"
        elif self.code_predictor_p16_backend == "host" and batch_size != 1:
            return "unsupported_batch"
        elif self.code_predictor_p16_sampling_fallback_reason() is not None:
            return "unsupported_sampling"
        runtime_reason = self.code_predictor_p16_runtime_fallback_reason()
        if runtime_reason is not None:
            return runtime_reason
        if self.predictor_graph_signature(batch_size, semantic_positions) is None:
            return "unsupported_graph_signature"
        if self.code_predictor_p16_enabled:
            workspace = self.code_predictor_spec_workspaces.get(
                _SPECULATIVE_WORKSPACE_MAX_TOP_K
            )
            candidate_width = fused_raw_logit_block_k(_P16_TOP_K)
            workspace_ready = (
                workspace is not None
                and workspace.max_batch_size >= batch_size
                and workspace.max_verify_width >= _P16_VERIFY_WIDTH
                and candidate_width is not None
                and workspace.candidate_width >= candidate_width
            )
            if (
                self.code_predictor_p16_draft is None
                or self.code_predictor_spec_lm_head_weights is None
                or self.predictor_fused_layers is None
                or self.predictor_fused_layers.max_rows < _P16_VERIFY_WIDTH
                or self.sub_speculative_seed_tensor is None
                or self.sub_speculative_uniforms_tensor is None
                or self.sub_speculative_rng_pool_tensor is None
                or self.code_predictor_spec_active_workspace is None
                or not workspace_ready
                or self.code_predictor_spec_effective_width != _P16_VERIFY_WIDTH
            ):
                raise RuntimeError(
                    "P16 eligible frame is missing configured speculative resources"
                )
        else:
            pass
        return None

    def code_predictor_p16_semantic_positions(
        self, semantic_positions: torch.Tensor | None
    ) -> torch.Tensor:
        assert semantic_positions is not None
        normalized_positions = semantic_positions.to(
            device=self.predictor_device, dtype=torch.long
        )
        if normalized_positions.numel() == self.sub_batch_size:
            return normalized_positions.reshape(self.sub_batch_size)
        else:
            raise ValueError("P16 semantic positions must contain one value per row")

    def code_predictor_p16_target_logits(
        self, hidden_states: torch.Tensor, head_index: int
    ) -> torch.Tensor:
        """Apply the native target head to the native incremental input shape."""
        if hidden_states.ndim != 3 or hidden_states.shape[1] != 1:
            raise ValueError("P16 target projection expects one native query row")
        logits, _ = self.code_predictor.lm_head[head_index](hidden_states)
        return logits

    def set_code_predictor_speculative_audit_observer(
        self, observer: PredictorSpeculativeAuditObserver | None
    ) -> None:
        if observer is self.code_predictor_spec_audit_observer:
            return
        elif (
            self.code_predictor_conditional_runtime.controller is not None
            or self.code_predictor_conditional_runtime.batch_graphs
        ):
            raise RuntimeError(
                "the speculative audit observer cannot change after conditional capture"
            )
        elif observer is None:
            self.code_predictor_spec_audit_observer = None
            if (
                not self.code_predictor_spec_round_graphs
                and not self.code_predictor_spec_opening_graphs
            ):
                self.code_predictor_spec_audit_hidden_states = None
                self.code_predictor_spec_audit_opening_logits = None
        elif self.code_predictor_spec_effective_width < 1:
            raise RuntimeError(
                "speculative graph audit requires an enabled full-round graph"
            )
        elif (
            self.code_predictor_spec_round_graphs
            or self.code_predictor_spec_opening_graphs
        ):
            raise RuntimeError(
                "attach the speculative audit observer before graph capture"
            )
        else:
            self.code_predictor_spec_audit_observer = observer
            self.code_predictor_spec_audit_hidden_states = torch.empty(
                (
                    self.predictor_max_batch_size,
                    self.code_predictor_spec_requested_width,
                    int(self.predictor_fused_layers.shape.hidden_size),
                ),
                device=self.predictor_device,
                dtype=self.predictor_k_cache.dtype,
            )
            self.code_predictor_spec_audit_opening_logits = torch.empty(
                (
                    self.predictor_max_batch_size,
                    int(self.config.code_predictor_config.vocab_size),
                ),
                device=self.predictor_device,
                dtype=self.predictor_k_cache.dtype,
            )

    def p16_telemetry_counters(self) -> dict[str, int]:
        """Read host-maintained execution counters without touching CUDA state."""
        return {
            "frames": self.code_predictor_spec_frame_count,
            "rounds": self.code_predictor_spec_round_count,
            "proposed": self.code_predictor_spec_proposed_count,
            "accepted": self.code_predictor_spec_accepted_count,
            "committed": self.code_predictor_spec_committed_count,
            "spec_graph_replays": self.code_predictor_spec_full_round_graph_replay_count,
            "conditional_graph_launches": (
                self.code_predictor_spec_conditional_graph_launch_count
            ),
            "spec_openings": self.code_predictor_spec_opening_graph_replay_count,
            "graph_capture_failures": (
                self.code_predictor_spec_full_round_graph_capture_failure_count
                + self.code_predictor_spec_opening_graph_capture_failure_count
            ),
            "eager_spec_rounds": 0,
            "invalid_probability_rows": self.code_predictor_spec_invalid_probability_rows,
            "cuda_errors": self.code_predictor_spec_cuda_errors,
        }

    @contextmanager
    def code_predictor_spec_nvtx_range(self, label: str) -> Generator[None, None, None]:
        """Mark a speculative stage when optional CUDA NVTX ranges are enabled."""
        if (
            not self.code_predictor_spec_nvtx_enabled
            or self.predictor_device.type != "cuda"
        ):
            yield
        else:
            with torch.cuda.nvtx.range(f"Qwen3-TTS CodePredictor: {label}"):
                yield

    def reserve_code_predictor_speculative_workspace(self) -> None:
        """Reserve one bounded workspace before SGLang sizes its KV pool."""
        if self.code_predictor_spec_requested_width <= 0:
            return
        if self.code_predictor_spec_workspaces:
            return
        if (
            self.sub_speculative_seed_tensor is None
            or self.code_predictor_spec_metadata_device is None
            or self.code_predictor_spec_metadata_host is None
            or self.predictor_fused_layers is None
        ):
            raise RuntimeError("speculative workspace buffers were not configured")

        candidate_width = fused_raw_logit_block_k(_SPECULATIVE_WORKSPACE_MAX_TOP_K)
        if candidate_width is None:
            raise RuntimeError("bounded speculative workspace Top-K is unavailable")
        workspace = PredictorSpeculativeWorkspace(
            max_batch_size=min(
                self.predictor_max_batch_size, MAX_SPECULATIVE_BATCH_SIZE
            ),
            max_verify_width=_P16_VERIFY_WIDTH,
            vocab_size=int(self.config.code_predictor_config.vocab_size),
            hidden_size=int(self.predictor_fused_layers.shape.hidden_size),
            hidden_dtype=self.predictor_k_cache.dtype,
            device=self.predictor_device,
            max_top_k=_SPECULATIVE_WORKSPACE_MAX_TOP_K,
            candidate_width=candidate_width,
            split_top_k_chunks=TOP_K_CHUNKS,
            seed_rows=self.sub_speculative_seed_tensor,
            uniforms=self.sub_speculative_uniforms_tensor,
            rng_pool=self.sub_speculative_rng_pool_tensor,
            metadata_device=self.code_predictor_spec_metadata_device,
            metadata_host=self.code_predictor_spec_metadata_host,
            verifier_input_buffers=self.code_predictor_spec_input_buffers,
        )
        self.code_predictor_spec_workspaces[_SPECULATIVE_WORKSPACE_MAX_TOP_K] = (
            workspace
        )
        self.code_predictor_spec_workspace_allocation_count += 1

    def ensure_code_predictor_speculative_workspace(
        self,
    ) -> PredictorSpeculativeWorkspace:
        """Return the startup-reserved workspace for supported request signatures."""
        if self.code_predictor_spec_requested_width <= 0:
            raise RuntimeError("speculative workspace is disabled at width zero")
        candidate_width = fused_raw_logit_block_k(_SPECULATIVE_WORKSPACE_MAX_TOP_K)
        if candidate_width is None:
            raise RuntimeError("reserved speculative workspace Top-K is unavailable")
        workspace = self.code_predictor_spec_workspaces.get(
            _SPECULATIVE_WORKSPACE_MAX_TOP_K
        )
        if workspace is None:
            raise RuntimeError(
                "speculative workspace was not reserved before KV sizing"
            )
        elif (
            workspace.max_batch_size < self.sub_batch_size
            or workspace.max_verify_width < self.code_predictor_spec_requested_width
            or workspace.candidate_width < candidate_width
        ):
            raise RuntimeError(
                "reserved speculative workspace has insufficient capacity"
            )
        else:
            pass
        self.code_predictor_spec_active_workspace = workspace
        return workspace

    @contextmanager
    def preserve_speculative_capture_state(
        self,
        workspace: PredictorSpeculativeWorkspace,
        batch_size: int,
        *,
        extra_state_tensors: tuple[torch.Tensor, ...] = (),
    ) -> Generator[None, None, None]:
        """Restore live frame and KV state after a graph warmup pass."""
        state_tensors = (
            workspace.committed_depths[:batch_size],
            workspace.logical_kv_lengths[:batch_size],
            workspace.pending_tokens[:batch_size],
            workspace.semantic_positions[:batch_size],
            workspace.preceding_hidden[:batch_size],
            workspace.active_rows[:batch_size],
            workspace.live_rows[:batch_size],
            workspace.metadata_device[:batch_size],
            self.output_codes[:batch_size],
            self.output_embeds[:batch_size],
            *extra_state_tensors,
        )
        if workspace.uniforms is not None:
            state_tensors += (workspace.uniforms[:batch_size],)
        else:
            pass
        if workspace.rng_pool is not None:
            state_tensors += (workspace.rng_pool[:batch_size],)
        else:
            pass
        saved_state = tuple(tensor.clone() for tensor in state_tensors)
        saved_key_cache = self.predictor_k_cache.clone()
        saved_value_cache = self.predictor_v_cache.clone()
        saved_correction_watch = self.code_predictor_spec_correction_forward_watch
        saved_correction_count = (
            self.code_predictor_spec_standalone_correction_forward_count
        )
        try:
            yield
        finally:
            self.predictor_device_module.current_stream(
                self.predictor_device
            ).synchronize()
            for tensor, saved in zip(state_tensors, saved_state, strict=True):
                tensor.copy_(saved)
            self.predictor_k_cache.copy_(saved_key_cache)
            self.predictor_v_cache.copy_(saved_value_cache)
            self.code_predictor_spec_correction_forward_watch = saved_correction_watch
            self.code_predictor_spec_standalone_correction_forward_count = (
                saved_correction_count
            )

    def capture_code_predictor_spec_graph(
        self,
        run_once: SpeculativeGraphCaptureOperation,
        *,
        graph_pool: DeviceGraphPool | None = None,
    ) -> tuple[ReplayableGraph, SpeculativeGraphCaptureOutputs, float, int, int]:
        """Capture already-warmed operations on a persistent graph pool."""
        device = self.predictor_device
        module = self.predictor_device_module
        backend = current_platform.get_device_graph_backend(device)
        if backend is None:
            raise RuntimeError("the selected device has no CUDA graph backend")
        if self.predictor_capture_stream is None:
            self.predictor_capture_stream = module.Stream(device=device)
        capture_stream = self.predictor_capture_stream
        current_stream = module.current_stream(device)
        capture_stream.wait_stream(current_stream)
        memory_allocated_before = torch.cuda.memory_allocated(device)
        memory_reserved_before = torch.cuda.memory_reserved(device)
        memory_free_before, memory_total = torch.cuda.mem_get_info(device)
        memory_device_used_before = memory_total - memory_free_before
        if self.code_predictor_spec_graph_memory_allocated_baseline_bytes is None:
            self.code_predictor_spec_graph_memory_allocated_baseline_bytes = (
                memory_allocated_before
            )
            self.code_predictor_spec_graph_memory_reserved_baseline_bytes = (
                memory_reserved_before
            )
            self.code_predictor_spec_graph_memory_device_used_baseline_bytes = (
                memory_device_used_before
            )
        capture_started = time.perf_counter()
        captured: ReplayableGraph | None = None
        capture_outputs: SpeculativeGraphCaptureOutputs = None
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with (
                module.device(device),
                current_platform.graph_capture_attention(),
                module.stream(capture_stream),
            ):
                with backend.capture(
                    pool=(
                        self.predictor_graph_memory_pool()
                        if graph_pool is None
                        else graph_pool
                    ),
                    stream=capture_stream,
                    thread_local_errors=True,
                ) as captured:
                    capture_outputs = run_once()
        except Exception:
            if captured is not None:
                try:
                    captured.reset()
                except Exception:
                    pass
            raise
        finally:
            current_stream.wait_stream(capture_stream)
            if gc_was_enabled:
                gc.enable()
        if captured is None:
            raise RuntimeError("device graph capture returned no replayable graph")
        elapsed_ms = (time.perf_counter() - capture_started) * 1000.0
        memory_allocated_after = torch.cuda.memory_allocated(device)
        memory_reserved_after = torch.cuda.memory_reserved(device)
        memory_free_after, memory_total_after = torch.cuda.mem_get_info(device)
        memory_device_used_after = memory_total_after - memory_free_after
        allocated_delta = max(memory_allocated_after - memory_allocated_before, 0)
        reserved_delta = max(memory_reserved_after - memory_reserved_before, 0)
        device_used_delta = max(memory_device_used_after - memory_device_used_before, 0)
        self.code_predictor_spec_graph_memory_allocated_current_bytes = (
            memory_allocated_after
        )
        self.code_predictor_spec_graph_memory_reserved_current_bytes = (
            memory_reserved_after
        )
        self.code_predictor_spec_graph_memory_device_used_current_bytes = (
            memory_device_used_after
        )
        allocated_baseline = (
            self.code_predictor_spec_graph_memory_allocated_baseline_bytes
        )
        reserved_baseline = (
            self.code_predictor_spec_graph_memory_reserved_baseline_bytes
        )
        device_used_baseline = (
            self.code_predictor_spec_graph_memory_device_used_baseline_bytes
        )
        assert (
            allocated_baseline is not None
            and reserved_baseline is not None
            and device_used_baseline is not None
        )
        allocated_growth = max(memory_allocated_after - allocated_baseline, 0)
        reserved_growth = max(memory_reserved_after - reserved_baseline, 0)
        device_used_growth = max(memory_device_used_after - device_used_baseline, 0)
        self.code_predictor_spec_graph_memory_allocated_growth_bytes = max(
            self.code_predictor_spec_graph_memory_allocated_growth_bytes,
            allocated_growth,
        )
        self.code_predictor_spec_graph_memory_reserved_growth_bytes = max(
            self.code_predictor_spec_graph_memory_reserved_growth_bytes,
            reserved_growth,
        )
        self.code_predictor_spec_graph_memory_device_used_growth_bytes = max(
            self.code_predictor_spec_graph_memory_device_used_growth_bytes,
            device_used_growth,
        )
        if reserved_growth > _PREDICTOR_SPECULATIVE_GRAPH_MEMORY_BUDGET_BYTES:
            self.code_predictor_spec_graph_memory_budget_exceeded = True
            captured.reset()
            raise RuntimeError(
                "P16 speculative graph memory exceeded its 512 MiB reserved-memory budget "
                f"({reserved_growth} bytes)"
            )
        return (
            captured,
            capture_outputs,
            elapsed_ms,
            max(allocated_delta, reserved_delta, device_used_delta),
            reserved_delta,
        )

    def try_replay_full_round_graph(
        self,
        batch_size: int,
        round_depth: int,
        verify_width: int,
        workspace: PredictorSpeculativeWorkspace,
        run_once: SpeculativeGraphCaptureOperation,
    ) -> tuple[str | None, str, str] | None:
        """Lazily capture and replay one complete, compact-acceptance round."""
        signature = self.predictor_graph_signature(
            batch_size, workspace.semantic_positions[:batch_size]
        )
        if signature is None:
            raise RuntimeError("P16 full-round graph signature changed after opening")
        proposal_probability_backend: Literal["split_top_k"] | None = (
            None if verify_width == 1 else "split_top_k"
        )
        target_probability_backend: Literal["split_top_k"] = "split_top_k"
        expected_acceptance_backend: Literal["compact"] = "compact"
        key = (
            batch_size,
            round_depth,
            verify_width,
            signature,
            proposal_probability_backend,
            target_probability_backend,
            expected_acceptance_backend,
        )
        graph = self.code_predictor_spec_round_graphs.get(key)
        if graph is not None:
            graph.replay()
            self.code_predictor_spec_full_round_graph_replay_count += 1
            return (
                graph.proposal_probability_backend,
                graph.target_probability_backend,
                "compact",
            )
        if key in self.code_predictor_spec_round_graph_disabled:
            raise RuntimeError(f"P16 full-round graph is disabled for key={key}")
        if graph is None:
            if (
                len(self.code_predictor_spec_round_graphs)
                >= _PREDICTOR_SPECULATIVE_GRAPH_MAX_KEYS
                or current_platform.get_device_graph_backend(self.predictor_device)
                is None
                or bool(get_exec().graph.disable_cuda_graph)
            ):
                self.code_predictor_spec_round_graph_disabled.add(key)
                raise RuntimeError("P16 full-round graph cache capacity is exhausted")
            try:
                with self.preserve_speculative_capture_state(workspace, batch_size):
                    for _ in range(_PREDICTOR_GRAPH_WARMUP_PASSES):
                        run_once()
                with self.preserve_speculative_capture_state(workspace, batch_size):
                    graph_pool = self.code_predictor_p16_graph_pool()
                    captured_graph, captured_outputs, elapsed_ms, memory_delta, _ = (
                        self.capture_code_predictor_spec_graph(
                            run_once, graph_pool=graph_pool
                        )
                    )
            except Exception as error:
                self.code_predictor_spec_round_graph_disabled.add(key)
                self.code_predictor_spec_full_round_graph_capture_failure_count += 1
                if is_fatal_cuda_capture_error(error):
                    raise
                logger.warning(
                    f"Disabling CodePredictor full-round graph for key={key}",
                    exc_info=True,
                )
                raise RuntimeError(
                    f"P16 full-round graph capture failed for key={key}"
                ) from error
            if not isinstance(captured_outputs, tuple) or len(captured_outputs) != 3:
                captured_graph.reset()
                self.code_predictor_spec_round_graph_disabled.add(key)
                self.code_predictor_spec_full_round_graph_capture_failure_count += 1
                raise RuntimeError("P16 full-round graph capture metadata is invalid")
            proposal_backend, target_backend, captured_acceptance_backend = (
                captured_outputs
            )
            if captured_outputs != (
                proposal_probability_backend,
                target_probability_backend,
                expected_acceptance_backend,
            ):
                captured_graph.reset()
                self.code_predictor_spec_round_graph_disabled.add(key)
                self.code_predictor_spec_full_round_graph_capture_failure_count += 1
                raise RuntimeError(
                    "full-round graph capture selected unexpected kernel backends"
                )
            graph = PredictorSpeculativeRoundGraph(
                captured_graph,
                proposal_probability_backend=proposal_backend,
                target_probability_backend=target_backend,
            )
            self.code_predictor_spec_round_graphs[key] = graph
            self.code_predictor_spec_full_round_graph_capture_count += 1
            self.code_predictor_spec_full_round_graph_capture_time_ms += elapsed_ms
            self.code_predictor_spec_graph_capture_time_ms += elapsed_ms
            self.code_predictor_spec_graph_memory_delta_bytes += memory_delta
        graph.replay()
        self.code_predictor_spec_full_round_graph_replay_count += 1
        return (
            graph.proposal_probability_backend,
            graph.target_probability_backend,
            "compact",
        )

    def execute_speculative_opening_pair(
        self,
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor,
        workspace: PredictorSpeculativeWorkspace,
    ) -> None:
        """Run opening pair, codebook-1 sampling, and initial round staging."""
        batch_size = int(layer0_codes.shape[0])
        predictor_dtype = self.predictor_k_cache.dtype
        code_outputs = self.output_codes[:batch_size]
        summed_embeddings = self.output_embeds[:batch_size].unsqueeze(1)
        summed_embeddings.zero_()
        layer0_embed = self.get_input_embeddings()(layer0_codes).to(
            dtype=predictor_dtype
        )
        code_outputs[:, 0].copy_(layer0_codes[:, 0])
        summed_embeddings[:, 0, :].add_(layer0_embed[:, 0, :])
        pair_embeds = self.code_predictor.project_input(
            torch.cat(
                (talker_hidden.to(dtype=predictor_dtype), layer0_embed),
                dim=1,
            )
        )
        pair_hidden = self.predictor_forward_tokens(
            token_embeds=pair_embeds,
            batch_size=batch_size,
            cache_len=0,
        )
        code1_logits, _ = self.code_predictor.lm_head[0](pair_hidden[:, 1:, :])
        if self.code_predictor_spec_audit_observer is not None:
            audit_opening_logits = self.code_predictor_spec_audit_opening_logits
            if audit_opening_logits is None:
                raise RuntimeError("speculative opening audit logits are missing")
            audit_opening_logits[:batch_size].copy_(code1_logits[:, -1, :])
        sub_positions = self.sub_seed_positions(semantic_positions)[0]
        codec_tables = self.code_predictor.model.codec_embedding.weight
        projected_tables = self.predictor_projected_embeddings
        projected_table = None if projected_tables is None else projected_tables[0]
        self.sample_subtalker_embedding(
            code1_logits[:, -1, :],
            codec_tables[0],
            summed_embeddings[:, 0, :],
            code_outputs[:, 1],
            projected_table,
            self.predictor_embedding_buffer[:batch_size],
            (
                None
                if self.predictor_projected_buffer is None
                else self.predictor_projected_buffer[:batch_size]
            ),
            sub_positions,
        )
        workspace.committed_depths[:batch_size].fill_(1)
        workspace.logical_kv_lengths[:batch_size].fill_(2)
        workspace.pending_tokens[:batch_size].copy_(code_outputs[:, 1])
        workspace.preceding_hidden[:batch_size].copy_(pair_hidden[:, 1, :])
        workspace.active_rows[:batch_size].copy_(workspace.live_rows[:batch_size])

    def resolve_speculative_opening_graph_key(
        self,
        batch_size: int,
        semantic_positions: torch.Tensor,
    ) -> PredictorSpeculativeOpeningGraphKey | None:
        signature = self.predictor_graph_signature(batch_size, semantic_positions)
        if signature is None:
            return None
        return (
            batch_size,
            signature,
        )

    def try_replay_speculative_opening_graph(
        self,
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor,
        workspace: PredictorSpeculativeWorkspace,
    ) -> bool:
        """Capture lazily, then replay the independent opening-pair graph."""
        batch_size = int(layer0_codes.shape[0])
        key = self.resolve_speculative_opening_graph_key(batch_size, semantic_positions)
        if key is None:
            return False
        elif key in self.code_predictor_spec_opening_graph_disabled:
            return False
        graph = self.code_predictor_spec_opening_graphs.get(key)
        workspace.live_rows[:batch_size].fill_(True)
        if graph is None:
            if (
                len(self.code_predictor_spec_opening_graphs) >= 1
                or current_platform.get_device_graph_backend(self.predictor_device)
                is None
            ):
                self.code_predictor_spec_opening_graph_disabled.add(key)
                return False
            graph = PredictorSpeculativeOpeningGraph(
                batch_size,
                device=self.predictor_device,
                hidden_size=int(talker_hidden.shape[-1]),
                hidden_dtype=self.predictor_k_cache.dtype,
            )

            def run_once() -> None:
                self.execute_speculative_opening_pair(
                    graph.layer0_codes,
                    graph.talker_hidden,
                    graph.semantic_positions,
                    workspace,
                )

            try:
                with self.preserve_speculative_capture_state(workspace, batch_size):
                    graph.layer0_codes.copy_(layer0_codes)
                    graph.talker_hidden.copy_(talker_hidden)
                    graph.semantic_positions.copy_(semantic_positions)
                    for _ in range(_PREDICTOR_GRAPH_WARMUP_PASSES):
                        run_once()
                    graph_pool = self.code_predictor_p16_graph_pool()
                    captured_graph, _, elapsed_ms, memory_delta, _ = (
                        self.capture_code_predictor_spec_graph(
                            run_once, graph_pool=graph_pool
                        )
                    )
            except Exception as error:
                self.code_predictor_spec_opening_graph_disabled.add(key)
                self.code_predictor_spec_opening_graph_capture_failure_count += 1
                if is_fatal_cuda_capture_error(error):
                    raise
                logger.warning(
                    f"Disabling CodePredictor opening-pair graph for key={key}",
                    exc_info=True,
                )
                return False
            graph.graph = captured_graph
            self.code_predictor_spec_opening_graphs[key] = graph
            self.code_predictor_spec_opening_graph_capture_count += 1
            self.code_predictor_spec_opening_graph_capture_time_ms += elapsed_ms
            self.code_predictor_spec_graph_capture_time_ms += elapsed_ms
            self.code_predictor_spec_graph_memory_delta_bytes += memory_delta
        graph.replay(layer0_codes, talker_hidden, semantic_positions)
        self.code_predictor_spec_opening_graph_replay_count += 1
        return True

    def capture_code_predictor_conditional_child(
        self,
        operation: SpeculativeGraphCaptureOperation,
        capture_stream: torch.cuda.Stream,
        *,
        graph_pool: DeviceGraphPool | None = None,
    ) -> tuple[torch.cuda.CUDAGraph, SpeculativeGraphCaptureOutputs, float]:
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        current_stream = torch.cuda.current_stream(self.predictor_device)
        capture_stream.wait_stream(current_stream)
        capture_started = time.perf_counter()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            with (
                torch.cuda.device(self.predictor_device),
                current_platform.graph_capture_attention(),
                torch.cuda.stream(capture_stream),
            ):
                with torch.cuda.graph(graph, pool=graph_pool, stream=capture_stream):
                    capture_outputs = operation()
            graph.instantiate()
        except Exception:
            graph.reset()
            raise
        finally:
            current_stream.wait_stream(capture_stream)
            if gc_was_enabled:
                gc.enable()
        elapsed_ms = (time.perf_counter() - capture_started) * 1000.0
        return graph, capture_outputs, elapsed_ms

    def store_conditional_audit_snapshot(
        self,
        event: Literal["opening", "round"],
        round_depth: int | None,
        tensors: dict[str, torch.Tensor | int],
    ) -> None:
        if self.code_predictor_spec_audit_observer is None:
            return
        snapshot = {
            name: value.detach().clone() if isinstance(value, torch.Tensor) else value
            for name, value in tensors.items()
        }
        if event == "opening":
            self.code_predictor_conditional_runtime.opening_audit = snapshot
        else:
            if round_depth is None:
                raise RuntimeError("conditional round audit snapshot has no depth")
            self.code_predictor_conditional_runtime.round_audits[round_depth] = snapshot

    def publish_conditional_audit_snapshots(self, ledger_rows: list[list[int]]) -> None:
        observer = self.code_predictor_spec_audit_observer
        if observer is None:
            return
        opening_snapshot = self.code_predictor_conditional_runtime.opening_audit
        if opening_snapshot is None:
            raise RuntimeError("conditional opening audit snapshot is missing")
        observer("opening", opening_snapshot)
        current_depth = 1
        for ledger_row in ledger_rows:
            accepted_count = ledger_row[0]
            committed_count = ledger_row[3]
            if ledger_row == [-1] * 9:
                break
            round_snapshot = self.code_predictor_conditional_runtime.round_audits.get(
                current_depth
            )
            if round_snapshot is None:
                raise RuntimeError(
                    f"conditional round audit snapshot is missing at depth {current_depth}"
                )
            valid_kv_length = current_depth + 1 + committed_count
            key_cache = round_snapshot["key_cache"]
            value_cache = round_snapshot["value_cache"]
            if not isinstance(key_cache, torch.Tensor) or not isinstance(
                value_cache, torch.Tensor
            ):
                raise RuntimeError("conditional audit KV snapshots are malformed")
            audit_record = dict(round_snapshot)
            audit_record["valid_kv_length"] = valid_kv_length
            audit_record["key_cache"] = key_cache[:, :, :valid_kv_length]
            audit_record["value_cache"] = value_cache[:, :, :valid_kv_length]
            observer("round", audit_record)
            current_depth += accepted_count + 1

    @torch.no_grad()
    def capture_code_predictor_conditional_graphs(self) -> None:
        """Capture conditional graphs with safe startup sampling inputs."""
        capacity = min(self.predictor_max_batch_size, MAX_SPECULATIVE_BATCH_SIZE)
        signature: PredictorGraphSignature = (
            "sampled",
            _P16_TOP_K,
            False,
            False,
            False,
        )
        saved_sampling_parameters = self.sub_sampling_parameters
        self.sub_sampling_parameters = tuple(
            (0.9, 1.0, _P16_TOP_K, True) for _ in range(capacity)
        )
        try:
            with self.predictor_graph_capture_state(
                1,
                signature,
                sampling_state=(0.9, 1.0, _P16_TOP_K, True, P16_CAPTURE_SEED),
            ):
                self.capture_code_predictor_conditional_graphs_impl()
        finally:
            self.sub_sampling_parameters = saved_sampling_parameters

    @torch.no_grad()
    def capture_code_predictor_conditional_graphs_impl(self) -> None:
        """Capture the selected conditional child set before KV pool sizing."""
        if (
            not self.code_predictor_p16_enabled
            or self.code_predictor_p16_backend != "conditional"
            or self.code_predictor_spec_effective_width != _P16_VERIFY_WIDTH
        ):
            raise RuntimeError("conditional CodePredictor resources are not enabled")
        if (
            self.code_predictor_conditional_runtime.controller is not None
            or self.code_predictor_conditional_runtime.batch_graphs
        ):
            raise RuntimeError("conditional CodePredictor graphs are already captured")
        else:
            pass
        workspace = self.ensure_code_predictor_speculative_workspace()
        receipt = self.code_predictor_conditional_runtime.receipt
        if receipt is None:
            raise RuntimeError("conditional CodePredictor receipt storage is missing")
        if any(
            value is None
            for value in (
                receipt.batch_device_control,
                receipt.batch_device_state,
                receipt.batch_device_ledger,
                receipt.batch_host_control,
                receipt.batch_host_state,
                receipt.batch_host_ledger,
            )
        ):
            raise RuntimeError("batched conditional receipt storage is missing")
        else:
            pass
        conditional_state = receipt.device_state
        conditional_ledger = receipt.device_ledger
        self.code_predictor_spec_graph_memory_allocated_baseline_bytes = (
            torch.cuda.memory_allocated(self.predictor_device)
        )
        self.code_predictor_spec_graph_memory_reserved_baseline_bytes = (
            torch.cuda.memory_reserved(self.predictor_device)
        )
        memory_free_before, memory_total = torch.cuda.mem_get_info(
            self.predictor_device
        )
        self.code_predictor_spec_graph_memory_device_used_baseline_bytes = (
            memory_total - memory_free_before
        )
        opening_graph = PredictorSpeculativeOpeningGraph(
            1,
            device=self.predictor_device,
            hidden_size=int(self.output_embeds.shape[-1]),
            hidden_dtype=self.predictor_k_cache.dtype,
        )
        opening_graph.layer0_codes.zero_()
        opening_graph.talker_hidden.zero_()
        opening_graph.semantic_positions.zero_()
        self.code_predictor_conditional_runtime.opening_graph = opening_graph
        capture_stream = torch.cuda.Stream(device=self.predictor_device)
        current_stream = torch.cuda.current_stream(self.predictor_device)
        capture_stream.wait_stream(current_stream)
        rng_pool = workspace.rng_pool
        round_uniforms = workspace.uniforms
        if rng_pool is None or round_uniforms is None:
            raise RuntimeError("conditional CodePredictor RNG storage is missing")
        candidate_count = fused_raw_logit_block_k(_P16_TOP_K)
        if candidate_count is None:
            raise RuntimeError("conditional Top-K candidate width is unavailable")

        def opening_operation() -> None:
            conditional_state.zero_()
            conditional_state[0].fill_(1)
            conditional_ledger.fill_(-1)
            workspace.semantic_positions[:1].copy_(opening_graph.semantic_positions)
            self.execute_speculative_opening_pair(
                opening_graph.layer0_codes,
                opening_graph.talker_hidden,
                workspace.semantic_positions[:1],
                workspace,
            )
            speculative_uniforms_frame_pool(
                workspace.seed_rows[:1],
                workspace.semantic_positions[:1],
                int(self.config.num_code_groups),
                int(self.config.num_code_groups) - 2,
                int(rng_pool.shape[3]),
                rng_pool[:1],
            )
            audit_observer = self.code_predictor_spec_audit_observer
            if audit_observer is not None:
                audit_opening_logits = self.code_predictor_spec_audit_opening_logits
                if audit_opening_logits is None:
                    raise RuntimeError("speculative opening audit logits are missing")
                self.store_conditional_audit_snapshot(
                    "opening",
                    None,
                    {
                        "layer0_codes": opening_graph.layer0_codes,
                        "talker_hidden": opening_graph.talker_hidden,
                        "semantic_positions": workspace.semantic_positions[:1],
                        "opening_logits": audit_opening_logits[:1],
                        "opening_sampling_seeds": self.sub_sampling_seed_tensor[:1],
                        "opening_sampling_positions": self.sub_seed_positions(
                            workspace.semantic_positions[:1]
                        )[0],
                        "output_codes": self.output_codes[:1],
                        "pending_tokens": workspace.pending_tokens[:1],
                        "preceding_hidden": workspace.preceding_hidden[:1],
                        "key_cache": self.predictor_k_cache[:, :1, :2],
                        "value_cache": self.predictor_v_cache[:, :1, :2],
                    },
                )
            return None

        workspace.live_rows[:1].fill_(True)
        with self.preserve_speculative_capture_state(
            workspace,
            1,
            extra_state_tensors=(conditional_state, conditional_ledger),
        ):
            for _ in range(_PREDICTOR_GRAPH_WARMUP_PASSES):
                opening_operation()
        with self.preserve_speculative_capture_state(
            workspace,
            1,
            extra_state_tensors=(conditional_state, conditional_ledger),
        ):
            capture_stream.wait_stream(torch.cuda.current_stream(self.predictor_device))
            opening_cuda_graph, opening_outputs, opening_elapsed_ms = (
                self.capture_code_predictor_conditional_child(
                    opening_operation, capture_stream
                )
            )
        if opening_outputs is not None:
            raise RuntimeError("conditional opening graph returned round metadata")
        opening_graph.graph = opening_cuda_graph
        conditional_graphs: list[torch.cuda.CUDAGraph] = [opening_cuda_graph]
        total_capture_ms = opening_elapsed_ms
        for round_depth in range(1, int(self.config.num_code_groups) - 1):
            verify_width = min(_P16_VERIFY_WIDTH, 15 - round_depth)
            round_operation = self.prepare_speculative_round_operation(
                1,
                verify_width,
                round_depth,
                workspace,
                candidate_count,
                _P16_TOP_K,
                False,
            )

            def round_graph_operation(
                round_depth: int = round_depth,
                verify_width: int = verify_width,
                round_operation: SpeculativeGraphCaptureOperation = round_operation,
            ) -> SpeculativeGraphCaptureOutputs:
                gather_conditional_round_uniforms(
                    rng_pool[:1], conditional_state, round_uniforms[:1]
                )
                if self.code_predictor_spec_audit_observer is None:
                    audit_pending_tokens = None
                else:
                    audit_pending_tokens = workspace.pending_tokens[:1].clone()
                backends = round_operation()
                publish_conditional_round(
                    conditional_state,
                    workspace.metadata_device[:1],
                    conditional_ledger,
                    round_depth,
                    verify_width,
                )
                if audit_pending_tokens is not None:
                    self.record_conditional_round_audit(
                        round_depth,
                        verify_width,
                        int(self.config.code_predictor_config.vocab_size),
                        workspace,
                        audit_pending_tokens,
                    )
                return backends

            def prepare_round_capture_state(round_depth: int = round_depth) -> None:
                self.predictor_k_cache.zero_()
                self.predictor_v_cache.zero_()
                opening_graph.replay(
                    opening_graph.layer0_codes,
                    opening_graph.talker_hidden,
                    opening_graph.semantic_positions,
                )
                workspace.committed_depths[:1].fill_(round_depth)
                workspace.logical_kv_lengths[:1].fill_(round_depth + 1)
                workspace.uniforms[:1].fill_(0.5)
                rng_pool[:1].fill_(0.5)
                conditional_state[0].fill_(round_depth)

            with self.preserve_speculative_capture_state(
                workspace,
                1,
                extra_state_tensors=(conditional_state, conditional_ledger),
            ):
                capture_stream.wait_stream(
                    torch.cuda.current_stream(self.predictor_device)
                )
                with torch.cuda.stream(capture_stream):
                    for _ in range(_PREDICTOR_GRAPH_WARMUP_PASSES):
                        prepare_round_capture_state()
                        round_graph_operation()
                    prepare_round_capture_state()
                capture_stream.synchronize()
                captured_round_graph, capture_outputs, capture_elapsed_ms = (
                    self.capture_code_predictor_conditional_child(
                        round_graph_operation, capture_stream
                    )
                )
            expected_proposal_backend = None if verify_width == 1 else "split_top_k"
            if capture_outputs != (
                expected_proposal_backend,
                "split_top_k",
                "compact",
            ):
                captured_round_graph.reset()
                raise RuntimeError(
                    f"conditional round at depth {round_depth} selected an unexpected backend"
                )
            conditional_graphs.append(captured_round_graph)
            total_capture_ms += capture_elapsed_ms
        with torch.cuda.device(self.predictor_device):
            conditional_extension = load_conditional_graph_extension()
            controller = ConditionalGraphController(
                conditional_extension, conditional_graphs, conditional_state
            )
        self.code_predictor_conditional_runtime.controller = controller
        batch_device_control = receipt.batch_device_control
        batch_device_state = receipt.batch_device_state
        batch_device_ledger = receipt.batch_device_ledger
        if (
            batch_device_control is None
            or batch_device_state is None
            or batch_device_ledger is None
        ):
            raise RuntimeError("batched conditional receipt storage is incomplete")
        else:
            pass
        batch_full_round_capture_ms = 0.0
        batch_opening_capture_ms = 0.0
        graph_pool = self.code_predictor_p16_graph_pool()
        batch_bucket_sizes = {
            int(batch_bucket)
            for batch_bucket in self.predictor_graph_batch_sizes
            if 1 < int(batch_bucket) <= workspace.max_batch_size
        }
        if workspace.max_batch_size > 1:
            batch_bucket_sizes.add(workspace.max_batch_size)
        else:
            pass
        for batch_bucket in sorted(batch_bucket_sizes):
            row_state = batch_device_state[:batch_bucket]
            row_ledger = batch_device_ledger[:batch_bucket]
            control_state = batch_device_control
            batch_opening_graph = PredictorSpeculativeOpeningGraph(
                batch_bucket,
                device=self.predictor_device,
                hidden_size=int(self.output_embeds.shape[-1]),
                hidden_dtype=self.predictor_k_cache.dtype,
            )
            batch_opening_graph.layer0_codes.zero_()
            batch_opening_graph.talker_hidden.zero_()
            batch_opening_graph.semantic_positions.zero_()

            def batch_opening_operation(
                batch_bucket: int = batch_bucket,
                row_state: torch.Tensor = row_state,
                row_ledger: torch.Tensor = row_ledger,
                control_state: torch.Tensor = control_state,
                batch_opening_graph: PredictorSpeculativeOpeningGraph = batch_opening_graph,
            ) -> None:
                control_state.zero_()
                row_state.zero_()
                row_state[:, 0].fill_(1)
                row_ledger.fill_(-1)
                workspace.semantic_positions[:batch_bucket].copy_(
                    batch_opening_graph.semantic_positions
                )
                self.execute_speculative_opening_pair(
                    batch_opening_graph.layer0_codes,
                    batch_opening_graph.talker_hidden,
                    workspace.semantic_positions[:batch_bucket],
                    workspace,
                )
                speculative_uniforms_frame_pool(
                    workspace.seed_rows[:batch_bucket],
                    workspace.semantic_positions[:batch_bucket],
                    int(self.config.num_code_groups),
                    int(self.config.num_code_groups) - 2,
                    int(rng_pool.shape[3]),
                    rng_pool[:batch_bucket],
                )
                return None

            workspace.live_rows[:batch_bucket].fill_(True)
            with self.predictor_graph_capture_state(
                batch_bucket,
                ("sampled", _P16_TOP_K, False, False, False),
                sampling_state=(
                    0.9,
                    1.0,
                    _P16_TOP_K,
                    True,
                    P16_CAPTURE_SEED,
                ),
            ):
                with self.preserve_speculative_capture_state(
                    workspace,
                    batch_bucket,
                    extra_state_tensors=(control_state, row_state, row_ledger),
                ):
                    for _ in range(_PREDICTOR_GRAPH_WARMUP_PASSES):
                        batch_opening_operation()
                with self.preserve_speculative_capture_state(
                    workspace,
                    batch_bucket,
                    extra_state_tensors=(control_state, row_state, row_ledger),
                ):
                    capture_stream.wait_stream(
                        torch.cuda.current_stream(self.predictor_device)
                    )
                    batch_opening_cuda_graph, opening_outputs, opening_elapsed_ms = (
                        self.capture_code_predictor_conditional_child(
                            batch_opening_operation,
                            capture_stream,
                            graph_pool=graph_pool,
                        )
                    )
                if opening_outputs is not None:
                    batch_opening_cuda_graph.reset()
                    raise RuntimeError(
                        "batched conditional opening graph returned round metadata"
                    )
                else:
                    pass
                batch_opening_graph.graph = batch_opening_cuda_graph
                batch_round_operation = self.prepare_speculative_round_operation(
                    batch_bucket,
                    _P16_VERIFY_WIDTH,
                    1,
                    workspace,
                    candidate_count,
                    _P16_TOP_K,
                    False,
                )

                def prepare_batch_round_capture_state() -> None:
                    self.predictor_k_cache.zero_()
                    self.predictor_v_cache.zero_()
                    batch_opening_graph.replay(
                        batch_opening_graph.layer0_codes,
                        batch_opening_graph.talker_hidden,
                        batch_opening_graph.semantic_positions,
                    )
                    workspace.uniforms[:batch_bucket].fill_(0.5)
                    rng_pool[:batch_bucket].fill_(0.5)

                def batch_round_graph_operation() -> SpeculativeGraphCaptureOutputs:
                    gather_conditional_batch_uniforms(
                        rng_pool[:batch_bucket],
                        row_state,
                        workspace.active_rows[:batch_bucket],
                        round_uniforms[:batch_bucket],
                    )
                    backends = batch_round_operation()
                    publish_conditional_batch_round(
                        row_state,
                        workspace.live_rows[:batch_bucket],
                        control_state,
                        workspace.metadata_device[:batch_bucket],
                        row_ledger,
                    )
                    return backends

                with self.preserve_speculative_capture_state(
                    workspace,
                    batch_bucket,
                    extra_state_tensors=(control_state, row_state, row_ledger),
                ):
                    capture_stream.wait_stream(
                        torch.cuda.current_stream(self.predictor_device)
                    )
                    with torch.cuda.stream(capture_stream):
                        for _ in range(_PREDICTOR_GRAPH_WARMUP_PASSES):
                            prepare_batch_round_capture_state()
                            batch_round_graph_operation()
                        prepare_batch_round_capture_state()
                    capture_stream.synchronize()
                    (
                        batch_round_cuda_graph,
                        round_outputs,
                        round_elapsed_ms,
                    ) = self.capture_code_predictor_conditional_child(
                        batch_round_graph_operation,
                        capture_stream,
                        graph_pool=graph_pool,
                    )
                if round_outputs != ("split_top_k", "split_top_k", "compact"):
                    batch_round_cuda_graph.reset()
                    batch_opening_cuda_graph.reset()
                    raise RuntimeError(
                        "batched conditional round selected an unexpected backend"
                    )
                else:
                    pass
            batch_controller = ConditionalGraphController(
                conditional_extension,
                [batch_opening_cuda_graph, batch_round_cuda_graph],
                control_state,
                row_state=row_state,
                active_rows=workspace.active_rows[:batch_bucket],
            )
            self.code_predictor_conditional_runtime.batch_graphs[batch_bucket] = (
                ConditionalBatchedGraph(
                    batch_size=batch_bucket,
                    opening_graph=batch_opening_graph,
                    controller=batch_controller,
                )
            )
            batch_opening_capture_ms += opening_elapsed_ms
            batch_full_round_capture_ms += round_elapsed_ms
        capture_allocated_after = torch.cuda.memory_allocated(self.predictor_device)
        capture_reserved_after = torch.cuda.memory_reserved(self.predictor_device)
        memory_free_after, memory_total_after = torch.cuda.mem_get_info(
            self.predictor_device
        )
        capture_device_used_after = memory_total_after - memory_free_after
        allocated_baseline = (
            self.code_predictor_spec_graph_memory_allocated_baseline_bytes
        )
        reserved_baseline = (
            self.code_predictor_spec_graph_memory_reserved_baseline_bytes
        )
        device_used_baseline = (
            self.code_predictor_spec_graph_memory_device_used_baseline_bytes
        )
        assert (
            allocated_baseline is not None
            and reserved_baseline is not None
            and device_used_baseline is not None
        )
        allocated_growth = max(capture_allocated_after - allocated_baseline, 0)
        reserved_growth = max(capture_reserved_after - reserved_baseline, 0)
        device_used_growth = max(capture_device_used_after - device_used_baseline, 0)
        if reserved_growth > _PREDICTOR_SPECULATIVE_GRAPH_MEMORY_BUDGET_BYTES:
            self.code_predictor_spec_graph_memory_budget_exceeded = True
            controller.close()
            raise RuntimeError(
                "conditional CodePredictor graph set exceeded its 512 MiB memory budget"
            )
        self.code_predictor_conditional_runtime.controller = controller
        self.code_predictor_spec_full_round_graph_capture_count += (
            len(conditional_graphs)
            - 1
            + len(self.code_predictor_conditional_runtime.batch_graphs)
        )
        self.code_predictor_spec_opening_graph_capture_count += 1 + len(
            self.code_predictor_conditional_runtime.batch_graphs
        )
        self.code_predictor_spec_full_round_graph_capture_time_ms += (
            total_capture_ms - opening_elapsed_ms + batch_full_round_capture_ms
        )
        self.code_predictor_spec_opening_graph_capture_time_ms += (
            opening_elapsed_ms + batch_opening_capture_ms
        )
        self.code_predictor_spec_graph_capture_time_ms += (
            total_capture_ms + batch_opening_capture_ms + batch_full_round_capture_ms
        )
        self.code_predictor_spec_graph_memory_delta_bytes += max(
            allocated_growth,
            reserved_growth,
            device_used_growth,
        )
        self.code_predictor_spec_graph_memory_allocated_current_bytes = (
            capture_allocated_after
        )
        self.code_predictor_spec_graph_memory_reserved_current_bytes = (
            capture_reserved_after
        )
        self.code_predictor_spec_graph_memory_device_used_current_bytes = (
            capture_device_used_after
        )
        self.code_predictor_spec_graph_memory_allocated_growth_bytes = allocated_growth
        self.code_predictor_spec_graph_memory_reserved_growth_bytes = reserved_growth
        self.code_predictor_spec_graph_memory_device_used_growth_bytes = (
            device_used_growth
        )

    def record_conditional_round_audit(
        self,
        round_depth: int,
        verify_width: int,
        vocab_size: int,
        workspace: PredictorSpeculativeWorkspace,
        pending_tokens: torch.Tensor,
    ) -> None:
        audit_observer = self.code_predictor_spec_audit_observer
        if audit_observer is None:
            return
        round_workspace = workspace.rounds[verify_width]
        proposal_width = verify_width - 1
        proposal_rows = proposal_width
        target_rows = verify_width
        candidate_count = fused_raw_logit_block_k(_P16_TOP_K)
        audit_hidden_states = self.code_predictor_spec_audit_hidden_states
        if candidate_count is None or audit_hidden_states is None:
            raise RuntimeError("conditional speculative audit storage is incomplete")
        proposal_probabilities = compact_candidate_view(
            round_workspace.proposal_probabilities, proposal_rows, candidate_count
        )
        proposal_token_ids = compact_candidate_view(
            round_workspace.proposal_token_ids, proposal_rows, candidate_count
        )
        target_probabilities = compact_candidate_view(
            round_workspace.target_probabilities, target_rows, candidate_count
        )
        target_token_ids = compact_candidate_view(
            round_workspace.target_token_ids, target_rows, candidate_count
        )
        self.store_conditional_audit_snapshot(
            "round",
            round_depth,
            {
                "round_depth": round_depth,
                "verify_width": verify_width,
                "logical_kv_length": round_depth + 1,
                "proposal_count": proposal_width,
                "pending_tokens": pending_tokens,
                "proposal_tokens": round_workspace.proposal_tokens[:1, :proposal_width],
                "proposal_logits": round_workspace.proposal_logits[:proposal_rows].view(
                    proposal_width, 1, vocab_size
                )[:, 0],
                "proposal_probabilities": proposal_probabilities.view(
                    proposal_width, 1, candidate_count
                )[:, 0],
                "proposal_token_ids": proposal_token_ids.view(
                    proposal_width, 1, candidate_count
                )[:, 0],
                "target_logits": round_workspace.target_logits[:target_rows].view(
                    1, verify_width, vocab_size
                )[0],
                "target_hidden_states": audit_hidden_states[:1, :verify_width],
                "target_probabilities": target_probabilities.view(
                    1, verify_width, candidate_count
                )[0],
                "target_token_ids": target_token_ids.view(
                    1, verify_width, candidate_count
                )[0],
                "uniforms": workspace.uniforms[:1],
                "accepted_draft_counts": (
                    round_workspace.acceptance_outputs.accepted_draft_counts[:1]
                ),
                "committed_token_counts": (
                    round_workspace.acceptance_outputs.committed_token_counts[:1]
                ),
                "committed_tokens": (
                    round_workspace.acceptance_outputs.committed_tokens[:1]
                ),
                "rejected_rows": round_workspace.acceptance_outputs.rejected_rows[:1],
                "bonus_rows": round_workspace.acceptance_outputs.bonus_rows[:1],
                "invalid_rows": round_workspace.acceptance_outputs.invalid_rows[:1],
                "output_codes": self.output_codes[:1],
                "pending_after": workspace.pending_tokens[:1],
                "preceding_hidden": workspace.preceding_hidden[:1],
                "valid_kv_length": round_depth + 1 + verify_width,
                "key_cache": self.predictor_k_cache[
                    :, :1, : round_depth + 1 + verify_width
                ],
                "value_cache": self.predictor_v_cache[
                    :, :1, : round_depth + 1 + verify_width
                ],
            },
        )

    @torch.no_grad()
    def launch_code_predictor_conditional_frame(
        self,
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None,
        *,
        defer_completion: bool = False,
    ) -> ConditionalPendingSpeculativeFrame | None:
        batch_size = int(layer0_codes.shape[0])
        self.code_predictor_spec_frame_ineligibility_reason = None
        ineligibility_reason = self.code_predictor_p16_frame_ineligibility_reason(
            layer0_codes, talker_hidden, semantic_positions
        )
        self.code_predictor_spec_frame_ineligibility_reason = ineligibility_reason
        if ineligibility_reason is not None:
            return None
        elif self.code_predictor_p16_backend != "conditional":
            raise RuntimeError("conditional frame launch used by the host backend")
        runtime = self.code_predictor_conditional_runtime
        if runtime.pending_frame is not None:
            raise RuntimeError(
                "conditional CodePredictor cannot launch with an unresolved frame"
            )
        else:
            pass
        workspace = self.ensure_code_predictor_speculative_workspace()
        receipt = runtime.receipt
        if receipt is None or workspace.rng_pool is None:
            raise RuntimeError("conditional CodePredictor graph resources are missing")
        else:
            pass
        if batch_size == 1:
            bucket_size = 1
            opening_graph = runtime.opening_graph
            controller = runtime.controller
        else:
            bucket_size = min(
                (
                    candidate_bucket
                    for candidate_bucket in runtime.batch_graphs
                    if candidate_bucket >= batch_size
                ),
                default=None,
            )
            batch_graph = (
                None if bucket_size is None else runtime.batch_graphs.get(bucket_size)
            )
            opening_graph = None if batch_graph is None else batch_graph.opening_graph
            controller = None if batch_graph is None else batch_graph.controller
        if opening_graph is None or controller is None:
            raise RuntimeError(
                f"conditional CodePredictor graph bucket {batch_size} was not captured"
            )
        else:
            pass
        normalized_positions = self.code_predictor_p16_semantic_positions(
            semantic_positions
        )
        opening_graph.stage(layer0_codes, talker_hidden, normalized_positions)
        workspace.live_rows[:bucket_size].zero_()
        workspace.live_rows[:batch_size].fill_(True)
        if batch_size < bucket_size:
            self.sub_temperature_tensor[batch_size:bucket_size].fill_(0.9)
            self.sub_top_p_tensor[batch_size:bucket_size].fill_(1.0)
            self.sub_top_k_tensor[batch_size:bucket_size].fill_(_P16_TOP_K)
            self.sub_sampling_seed_tensor[batch_size:bucket_size].fill_(
                P16_CAPTURE_SEED
            )
            self.sub_do_sample_tensor[batch_size:bucket_size].fill_(True)
            self.sub_speculative_seed_tensor[batch_size:bucket_size].fill_(
                P16_CAPTURE_SEED
            )
        else:
            pass
        pending_frame = ConditionalPendingSpeculativeFrame(
            output_codes=self.output_codes[:batch_size].unsqueeze(-1),
            summed_embeddings=self.output_embeds[:batch_size].unsqueeze(1),
            receipt=receipt,
            deferred_completion_requested=defer_completion,
            batch_size=batch_size,
            bucket_size=bucket_size,
        )
        runtime.pending_frame = pending_frame
        try:
            controller.launch()
            self.code_predictor_spec_conditional_graph_launch_count += 1
            if defer_completion:
                # The graph output is persistent. Own this frame's codec result
                # on the producer stream before another Talker forward can run.
                pending_frame.output_codes = (
                    self.output_codes[:batch_size].unsqueeze(-1).detach().clone()
                )
            else:
                pass
            if not defer_completion:
                if batch_size == 1:
                    receipt.host_packet.copy_(receipt.device_packet, non_blocking=True)
                else:
                    assert receipt.batch_device_control is not None
                    assert receipt.batch_device_state is not None
                    assert receipt.batch_device_ledger is not None
                    assert receipt.batch_host_control is not None
                    assert receipt.batch_host_state is not None
                    assert receipt.batch_host_ledger is not None
                    receipt.batch_host_control.copy_(
                        receipt.batch_device_control, non_blocking=True
                    )
                    receipt.batch_host_state[:bucket_size].copy_(
                        receipt.batch_device_state[:bucket_size], non_blocking=True
                    )
                    receipt.batch_host_ledger[:bucket_size].copy_(
                        receipt.batch_device_ledger[:bucket_size], non_blocking=True
                    )
                receipt.completion_event.record()
                pending_frame.completion_recorded = True
            else:
                pass
        except Exception:
            runtime.failed = True
            # The graph may still be in flight and no completion event can
            # establish when its persistent buffers are safe to release.
            logger.exception(
                "Conditional CodePredictor launch or completion recording failed; terminating GPU worker"
            )
            terminate_gpu_worker()
        return pending_frame

    @torch.no_grad()
    def complete_code_predictor_conditional_frame(
        self,
        pending_frame: ConditionalPendingSpeculativeFrame,
        *,
        guard_feedback: bool,
    ) -> None:
        runtime = self.code_predictor_conditional_runtime
        if pending_frame.resolved or runtime.pending_frame is not pending_frame:
            raise RuntimeError("conditional CodePredictor frame ownership changed")
        elif pending_frame.completion_recorded:
            raise RuntimeError(
                "conditional CodePredictor completion was recorded twice"
            )
        else:
            pass
        receipt = pending_frame.receipt
        if receipt is not runtime.receipt:
            raise RuntimeError("conditional CodePredictor receipt ownership changed")
        try:
            with torch.cuda.device(self.predictor_device):
                current_stream = torch.cuda.current_stream(self.predictor_device)
                if guard_feedback:
                    if pending_frame.batch_size == 1:
                        controller = runtime.controller
                        if controller is None:
                            raise RuntimeError(
                                "conditional feedback guard resources are missing"
                            )
                        else:
                            pass
                        if runtime.feedback_snapshot is None:
                            runtime.feedback_snapshot = torch.empty_like(
                                self.output_embeds[:1]
                            )
                        else:
                            pass
                        feedback_snapshot = runtime.feedback_snapshot[:1]
                        controller.guard_feedback(
                            receipt.device_ledger,
                            self.output_embeds[:1],
                            feedback_snapshot,
                        )
                        pending_frame.summed_embeddings = feedback_snapshot.unsqueeze(1)
                    else:
                        batch_graph = runtime.batch_graphs.get(
                            pending_frame.bucket_size
                        )
                        if (
                            batch_graph is None
                            or receipt.batch_device_ledger is None
                            or self.code_predictor_spec_active_workspace is None
                        ):
                            raise RuntimeError(
                                "batched conditional feedback guard resources are missing"
                            )
                        else:
                            pass
                        workspace = self.code_predictor_spec_active_workspace
                        if (
                            runtime.feedback_snapshot is None
                            or runtime.feedback_snapshot.shape[0]
                            < pending_frame.bucket_size
                        ):
                            runtime.feedback_snapshot = torch.empty_like(
                                self.output_embeds[: workspace.max_batch_size]
                            )
                        else:
                            pass
                        feedback_snapshot = runtime.feedback_snapshot[
                            : pending_frame.bucket_size
                        ]
                        batch_graph.controller.guard_feedback(
                            receipt.batch_device_ledger[: pending_frame.bucket_size],
                            self.output_embeds[: pending_frame.bucket_size],
                            feedback_snapshot,
                            live_rows=workspace.live_rows[: pending_frame.bucket_size],
                        )
                        pending_frame.summed_embeddings = feedback_snapshot[
                            : pending_frame.batch_size
                        ].unsqueeze(1)
                else:
                    pass
                pending_frame.snapshot_ready_event = torch.cuda.Event()
                pending_frame.snapshot_ready_event.record(current_stream)
                if pending_frame.batch_size == 1:
                    receipt.host_packet.copy_(receipt.device_packet, non_blocking=True)
                else:
                    if (
                        receipt.batch_device_control is None
                        or receipt.batch_device_state is None
                        or receipt.batch_device_ledger is None
                        or receipt.batch_host_control is None
                        or receipt.batch_host_state is None
                        or receipt.batch_host_ledger is None
                    ):
                        raise RuntimeError(
                            "batched conditional receipt storage is incomplete"
                        )
                    else:
                        pass
                    receipt.batch_host_control.copy_(
                        receipt.batch_device_control, non_blocking=True
                    )
                    receipt.batch_host_state[: pending_frame.bucket_size].copy_(
                        receipt.batch_device_state[: pending_frame.bucket_size],
                        non_blocking=True,
                    )
                    receipt.batch_host_ledger[: pending_frame.bucket_size].copy_(
                        receipt.batch_device_ledger[: pending_frame.bucket_size],
                        non_blocking=True,
                    )
                receipt.completion_event.record(
                    torch.cuda.current_stream(self.predictor_device)
                )
            pending_frame.completion_recorded = True
        except Exception:
            runtime.failed = True
            logger.exception(
                "Conditional CodePredictor guard or completion recording failed; terminating GPU worker"
            )
            terminate_gpu_worker()

    @torch.no_grad()
    def resolve_code_predictor_conditional_frame(
        self,
        pending_frame: ConditionalPendingSpeculativeFrame,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        runtime = self.code_predictor_conditional_runtime
        if pending_frame.resolved:
            raise RuntimeError("conditional CodePredictor frame was already resolved")
        elif runtime.pending_frame is not pending_frame:
            raise RuntimeError("conditional CodePredictor frame ownership changed")
        elif not pending_frame.completion_recorded:
            raise RuntimeError(
                "conditional CodePredictor completion event was not recorded"
            )
        elif pending_frame.completion_check_started:
            raise RuntimeError(
                "conditional CodePredictor completion was already checked"
            )
        receipt = pending_frame.receipt
        if receipt is not runtime.receipt:
            raise RuntimeError("conditional CodePredictor receipt ownership changed")
        completion_ready = False
        pending_frame.completion_check_started = True
        try:
            completion_event_ready = receipt.completion_event.query()
            if not completion_event_ready:
                receipt.completion_event.synchronize()
            completion_ready = True
            if pending_frame.batch_size == 1:
                control_rounds, control_status = receipt.host_state.tolist()[1:]
                state_rows = [receipt.host_state.tolist()]
                ledger_rows_by_request = [receipt.host_ledger.tolist()]
            else:
                if (
                    receipt.batch_host_control is None
                    or receipt.batch_host_state is None
                    or receipt.batch_host_ledger is None
                ):
                    raise RuntimeError(
                        "batched conditional receipt storage is incomplete"
                    )
                else:
                    pass
                control_rounds, control_status = receipt.batch_host_control.tolist()
                state_rows = receipt.batch_host_state[
                    : pending_frame.batch_size
                ].tolist()
                ledger_rows_by_request = receipt.batch_host_ledger[
                    : pending_frame.batch_size
                ].tolist()
            if control_status != 0:
                if pending_frame.batch_size == 1:
                    invalid_probability_rows = int(receipt.host_state[2].item() == 7)
                else:
                    invalid_probability_rows = sum(
                        int(row[2] == 7) for row in state_rows
                    )
                self.code_predictor_spec_invalid_probability_rows += (
                    invalid_probability_rows
                )
                raise RuntimeError(
                    f"conditional CodePredictor device execution failed with status {control_status}"
                )
            else:
                pass
            accepted_total = 0
            proposed_total = 0
            committed_total = 0
            bonus_total = 0
            rejection_total = 0
            valid_target_total = 0
            round_total = 0
            invalid_probability_rows = 0
            padded_query_slots = 0
            width_histogram: dict[int, int] = {}
            row_statistics: list[dict[str, int]] = []
            packed_query_slots = 0
            for state_row, ledger_rows in zip(
                state_rows, ledger_rows_by_request, strict=True
            ):
                final_depth, round_count, status = state_row
                if status != 0:
                    raise RuntimeError(
                        f"conditional CodePredictor row failed with status {status}"
                    )
                elif final_depth != 15 or not 1 <= round_count <= 14:
                    raise RuntimeError(
                        "conditional CodePredictor receipt has an invalid row depth or round count"
                    )
                elif any(row != [-1] * 9 for row in ledger_rows[round_count:]):
                    raise RuntimeError(
                        "conditional CodePredictor receipt contains extra row records"
                    )
                else:
                    pass
                current_depth = 1
                row_accepted = 0
                row_proposed = 0
                row_committed = 0
                row_bonus = 0
                row_rejections = 0
                row_targets = 0
                row_padded_queries = 0
                for row in ledger_rows[:round_count]:
                    (
                        accepted_count,
                        active_count,
                        proposed_count,
                        committed_count,
                        bonus_count,
                        rejection_count,
                        valid_target_count,
                        next_depth,
                        invalid_rows,
                    ) = row
                    expected_proposals = min(_P16_VERIFY_WIDTH - 1, 14 - current_depth)
                    verify_width = expected_proposals + 1
                    if invalid_rows != 0:
                        invalid_probability_rows += invalid_rows
                    else:
                        pass
                    if (
                        invalid_rows != 0
                        or accepted_count > proposed_count
                        or proposed_count != expected_proposals
                        or valid_target_count != verify_width
                        or not 1 <= committed_count <= verify_width
                        or accepted_count + 1 != committed_count
                        or next_depth != current_depth + committed_count
                        or next_depth > 15
                        or active_count != int(next_depth < 15)
                        or bonus_count not in (0, 1)
                        or rejection_count not in (0, 1)
                        or rejection_count != int(accepted_count < proposed_count)
                        or bonus_count != int(rejection_count == 0)
                    ):
                        raise RuntimeError(
                            "conditional CodePredictor receipt violates row round invariants"
                        )
                    else:
                        pass
                    row_accepted += accepted_count
                    row_proposed += proposed_count
                    row_committed += committed_count
                    row_bonus += bonus_count
                    row_rejections += rejection_count
                    row_targets += valid_target_count
                    row_padded_queries += _P16_VERIFY_WIDTH - valid_target_count
                    width_histogram[verify_width] = (
                        width_histogram.get(verify_width, 0) + 1
                    )
                    current_depth = next_depth
                if (
                    current_depth != 15
                    or round_count + row_accepted != 14
                    or row_committed != 14
                ):
                    raise RuntimeError(
                        "conditional CodePredictor receipt does not commit a complete row"
                    )
                else:
                    pass
                round_total += round_count
                packed_query_slots += round_count * _P16_VERIFY_WIDTH
                accepted_total += row_accepted
                proposed_total += row_proposed
                committed_total += row_committed
                bonus_total += row_bonus
                rejection_total += row_rejections
                valid_target_total += row_targets
                padded_query_slots += row_padded_queries
                row_statistics.append(
                    {
                        "rounds": round_count,
                        "proposed": row_proposed,
                        "accepted": row_accepted,
                        "committed": row_committed,
                        "bonus": row_bonus,
                        "rejections": row_rejections,
                        "valid_targets": row_targets,
                    }
                )
            if control_rounds != max(row["rounds"] for row in row_statistics):
                raise RuntimeError(
                    "conditional CodePredictor batch round count does not match its rows"
                )
            else:
                pass
            self.code_predictor_spec_invalid_probability_rows += (
                invalid_probability_rows
            )
            pending_frame.row_statistics = row_statistics
            self.code_predictor_spec_round_count += round_total
            self.code_predictor_spec_full_round_graph_replay_count += control_rounds
            self.code_predictor_spec_opening_graph_replay_count += 1
            self.code_predictor_spec_proposed_count += proposed_total
            self.code_predictor_spec_accepted_count += accepted_total
            self.code_predictor_spec_committed_count += committed_total
            self.code_predictor_spec_bonus_count += bonus_total
            self.code_predictor_spec_rejection_count += rejection_total
            self.code_predictor_spec_packed_forward_count += control_rounds
            self.code_predictor_spec_fused_predictor_forward_count += control_rounds + 1
            self.code_predictor_spec_draft_head_evaluation_count += proposed_total
            self.code_predictor_spec_target_head_evaluation_count += valid_target_total
            self.code_predictor_spec_packed_query_slots += packed_query_slots
            self.code_predictor_spec_padded_query_slots += padded_query_slots
            for verify_width, count in width_histogram.items():
                self.code_predictor_spec_effective_width_histogram[verify_width] = (
                    self.code_predictor_spec_effective_width_histogram.get(
                        verify_width, 0
                    )
                    + count
                )
            self.code_predictor_spec_probability_backend_execution_counts[
                "split_top_k"
            ] += (valid_target_total + proposed_total)
            self.code_predictor_spec_acceptance_backend_execution_counts[
                "compact"
            ] += round_total
            self.code_predictor_spec_correction_forward_watch = False
            self.code_predictor_spec_frame_count += pending_frame.batch_size
            result = (pending_frame.output_codes, pending_frame.summed_embeddings)
        except Exception:
            runtime.failed = True
            self.code_predictor_spec_cuda_errors += 1
            if not completion_ready:
                # Do not return to the scheduler while graph completion and
                # persistent-buffer ownership are unknown.
                logger.exception(
                    "Conditional CodePredictor completion wait failed; terminating GPU worker"
                )
                terminate_gpu_worker()
            raise
        finally:
            if completion_ready:
                pending_frame.resolved = True
                runtime.pending_frame = None
        if pending_frame.batch_size == 1:
            self.publish_conditional_audit_snapshots(
                ledger_rows_by_request[0][: state_rows[0][1]]
            )
        else:
            pass
        return result

    def prepare_speculative_round_operation(
        self,
        batch_size: int,
        verify_width: int,
        round_depth: int,
        workspace: PredictorSpeculativeWorkspace,
        candidate_count: int,
        max_top_k: int,
        has_top_p: bool,
    ) -> SpeculativeGraphCaptureOperation:
        """Build the shared draft, verifier, acceptance, and commit round."""
        num_groups = int(self.config.num_code_groups)
        vocab_size = int(self.config.code_predictor_config.vocab_size)
        codec_tables = self.code_predictor.model.codec_embedding.weight
        projected_tables = self.predictor_projected_embeddings
        packed_head_weights = self.code_predictor_spec_lm_head_weights
        if packed_head_weights is None:
            raise RuntimeError("grouped Predictor head weights are unavailable")
        committed_depths = workspace.committed_depths[:batch_size]
        logical_kv_lengths = workspace.logical_kv_lengths[:batch_size]
        pending_tokens = workspace.pending_tokens[:batch_size]
        preceding_hidden = workspace.preceding_hidden[:batch_size]
        active_rows = workspace.active_rows[:batch_size]
        code_outputs = self.output_codes[:batch_size]
        summed_embeddings = self.output_embeds[:batch_size].unsqueeze(1)
        temperatures = self.sub_temperature_tensor[:batch_size]
        top_ks = self.sub_top_k_tensor[:batch_size]
        top_ps = self.sub_top_p_tensor[:batch_size]
        metadata_device_rows = workspace.metadata_device[:batch_size]
        round_uniforms = workspace.uniforms[:batch_size]
        audit_observer = self.code_predictor_spec_audit_observer
        proposal_width = verify_width - 1
        round_workspace = workspace.rounds[verify_width]
        proposal_rows = batch_size * proposal_width
        target_rows = batch_size * verify_width
        proposal_counts = round_workspace.proposal_counts[:batch_size]
        valid_query_counts = round_workspace.valid_query_counts[:batch_size]
        proposal_head_indices = round_workspace.proposal_head_indices[:proposal_rows]
        proposal_probability_buffer = compact_candidate_view(
            round_workspace.proposal_probabilities,
            proposal_rows,
            candidate_count,
        )
        proposal_token_id_buffer = compact_candidate_view(
            round_workspace.proposal_token_ids,
            proposal_rows,
            candidate_count,
        )
        if round_workspace.split_candidate_keys is None:
            proposal_split_keys = None
        else:
            proposal_split_keys = compact_scratch_view(
                round_workspace.split_candidate_keys,
                proposal_rows,
                TOP_K_CHUNKS * candidate_count,
            )
        if round_workspace.split_candidate_keys is None:
            target_split_keys = None
        else:
            split_key_rows = compact_scratch_view(
                round_workspace.split_candidate_keys,
                proposal_rows + target_rows,
                TOP_K_CHUNKS * candidate_count,
            )
            target_split_keys = split_key_rows[proposal_rows:]
        active_proposal_rows = round_workspace.proposal_active_rows[:proposal_rows]
        proposal_temperatures = round_workspace.proposal_temperatures[:proposal_rows]
        proposal_top_ks = round_workspace.proposal_top_ks[:proposal_rows]
        proposal_top_ps = round_workspace.proposal_top_ps[:proposal_rows]
        target_temperatures = round_workspace.target_temperatures[:target_rows]
        target_top_ks = round_workspace.target_top_ks[:target_rows]
        target_top_ps = round_workspace.target_top_ps[:target_rows]

        def run_round_device_ops() -> tuple[str | None, str, str]:
            with self.code_predictor_spec_nvtx_range("proposal preparation"):
                round_metadata_prepared = prepare_speculative_round_metadata(
                    committed_depths,
                    active_rows,
                    temperatures,
                    top_ks,
                    top_ps,
                    round_workspace.proposal_head_offsets[:proposal_rows],
                    proposal_head_indices,
                    active_proposal_rows,
                    proposal_counts,
                    valid_query_counts,
                    proposal_temperatures,
                    proposal_top_ks,
                    proposal_top_ps,
                    target_temperatures,
                    target_top_ks,
                    target_top_ps,
                    verify_width,
                    num_groups,
                    proposal_query_head_indices=round_workspace.proposal_query_head_indices,
                    proposal_query_active_rows=round_workspace.proposal_query_active_rows,
                    proposal_query_temperatures=round_workspace.proposal_query_temperatures,
                    proposal_query_top_ks=round_workspace.proposal_query_top_ks,
                    proposal_query_top_ps=round_workspace.proposal_query_top_ps,
                )
            if not round_metadata_prepared:
                raise RuntimeError("speculative round metadata kernel is unavailable")
            proposal_uniforms = round_uniforms[:, 0, :proposal_width]
            acceptance_uniforms = round_uniforms[:, 1, :proposal_width]
            correction_uniforms = round_uniforms[:, 2, :verify_width]
            bonus_uniforms = round_uniforms[:, 3, :verify_width]
            proposal_probability_backend: str | None = None
            if proposal_width > 0:
                draft_runtime = self.code_predictor_p16_draft
                if draft_runtime is None:
                    raise RuntimeError("P16 draft runtime was not loaded")
                round_workspace.proposal_tokens[:batch_size].zero_()
                draft_hidden = preceding_hidden
                for proposal_index in range(proposal_width):
                    if proposal_index == 0:
                        proposal_input_tokens = pending_tokens
                    else:
                        round_workspace.proposal_query_tokens[:batch_size, 0].copy_(
                            round_workspace.proposal_tokens[
                                :batch_size, proposal_index - 1
                            ]
                        )
                        proposal_input_tokens = round_workspace.proposal_query_tokens[
                            :batch_size, 0
                        ]
                    draft_hidden_output = (
                        draft_runtime.output
                        if proposal_index % 2 == 0
                        else draft_runtime.output_alternate
                    )
                    with self.code_predictor_spec_nvtx_range("draft MLP"):
                        draft_hidden = draft_runtime.step(
                            draft_hidden,
                            proposal_input_tokens,
                            round_workspace.proposal_query_head_indices[
                                proposal_index, :batch_size
                            ],
                            active_rows=round_workspace.proposal_query_active_rows[
                                proposal_index, :batch_size
                            ],
                            hidden_output=draft_hidden_output,
                            use_batched_gemm=self.code_predictor_p26_enabled_for_batch(
                                "draft", batch_size
                            ),
                        )
                    with self.code_predictor_spec_nvtx_range("draft LM head"):
                        if self.code_predictor_p26_enabled_for_batch(
                            "heads", batch_size
                        ):
                            grouped_lm_head_runtime = (
                                self.code_predictor_p26_grouped_lm_head_runtime
                            )
                            if grouped_lm_head_runtime is None:
                                raise RuntimeError(
                                    "P26 grouped LM-head GEMM was not reserved"
                                )
                            else:
                                proposal_logits = grouped_lm_head_runtime.project(
                                    draft_hidden,
                                    packed_head_weights,
                                    None,
                                    round_workspace.proposal_query_head_indices[
                                        proposal_index, :batch_size
                                    ],
                                    round_workspace.proposal_query_active_rows[
                                        proposal_index, :batch_size
                                    ],
                                    output=round_workspace.proposal_query_logits[
                                        :batch_size
                                    ],
                                )
                        else:
                            proposal_logits = grouped_lm_head_warp_accumulate(
                                draft_hidden,
                                packed_head_weights,
                                None,
                                round_workspace.proposal_query_head_indices[
                                    proposal_index, :batch_size
                                ],
                                round_workspace.proposal_query_active_rows[
                                    proposal_index, :batch_size
                                ],
                                output=round_workspace.proposal_query_logits[
                                    :batch_size
                                ],
                            )
                    proposal_logits_rows = round_workspace.proposal_logits[
                        :proposal_rows
                    ].view(batch_size, proposal_width, vocab_size)
                    proposal_logits_rows[:, proposal_index].copy_(proposal_logits)
                    with self.code_predictor_spec_nvtx_range("draft probabilities"):
                        proposal_candidates = build_speculative_probability_candidates(
                            proposal_logits,
                            round_workspace.proposal_query_temperatures[
                                proposal_index, :batch_size
                            ],
                            round_workspace.proposal_query_top_ks[
                                proposal_index, :batch_size
                            ],
                            round_workspace.proposal_query_top_ps[
                                proposal_index, :batch_size
                            ],
                            round_workspace.proposal_query_active_rows[
                                proposal_index, :batch_size
                            ],
                            max_top_k=max_top_k,
                            has_top_p=has_top_p,
                            has_unbounded_top_k=False,
                            probability_output=(
                                round_workspace.proposal_query_probabilities[
                                    :batch_size, :candidate_count
                                ]
                            ),
                            token_id_output=(
                                round_workspace.proposal_query_token_ids[
                                    :batch_size, :candidate_count
                                ]
                            ),
                            split_candidate_keys=(
                                None
                                if proposal_split_keys is None
                                else compact_scratch_view(
                                    round_workspace.split_candidate_keys,
                                    batch_size,
                                    TOP_K_CHUNKS * candidate_count,
                                )
                            ),
                        )
                    if proposal_candidates is None:
                        raise RuntimeError(
                            "P16 proposal probability kernel rejected a supported shape"
                        )
                    _, _ = proposal_candidates
                    if not uses_split_top_k(
                        proposal_logits, max_top_k, candidate_count
                    ):
                        raise RuntimeError(
                            "P16 probability builder did not execute split Top-K"
                        )
                    proposal_probability_backend = "split_top_k"
                    with self.code_predictor_spec_nvtx_range("proposal sampling"):
                        sample_compact_probability_rows_fused(
                            round_workspace.proposal_query_probabilities[
                                :batch_size, :candidate_count
                            ],
                            round_workspace.proposal_query_token_ids[
                                :batch_size, :candidate_count
                            ],
                            round_uniforms[
                                :batch_size,
                                0,
                                proposal_index : proposal_index + 1,
                            ],
                            round_workspace.proposal_query_active_rows[
                                proposal_index, :batch_size
                            ].view(batch_size, 1),
                            output=round_workspace.proposal_query_tokens[:batch_size],
                        )
                    round_workspace.proposal_tokens[:batch_size, proposal_index].copy_(
                        round_workspace.proposal_query_tokens[:batch_size, 0]
                    )
                    proposal_probability_buffer.view(
                        batch_size, proposal_width, candidate_count
                    )[:, proposal_index].copy_(
                        round_workspace.proposal_query_probabilities[
                            :batch_size, :candidate_count
                        ]
                    )
                    proposal_token_id_buffer.view(
                        batch_size, proposal_width, candidate_count
                    )[:, proposal_index].copy_(
                        round_workspace.proposal_query_token_ids[
                            :batch_size, :candidate_count
                        ]
                    )
                proposal_probabilities_compact = proposal_probability_buffer
                proposal_ids_compact = proposal_token_id_buffer
            else:
                round_workspace.proposal_tokens[:batch_size].zero_()
                proposal_probabilities_compact = proposal_probability_buffer
                proposal_ids_compact = proposal_token_id_buffer
            draft_tokens = round_workspace.proposal_tokens[:batch_size]
            input_buffer = round_workspace.verifier_inputs
            source_tables = (
                codec_tables if projected_tables is None else projected_tables
            )
            with self.code_predictor_spec_nvtx_range("verification input preparation"):
                inputs_prepared = prepare_speculative_verification_inputs(
                    pending_tokens,
                    draft_tokens,
                    committed_depths,
                    logical_kv_lengths,
                    active_rows,
                    proposal_counts,
                    source_tables,
                    input_buffer,
                )
            if not inputs_prepared:
                raise RuntimeError(
                    "speculative verifier preparation kernel is unavailable"
                )
            query_embeddings = input_buffer.token_embeddings[:batch_size]
            packed_positions = input_buffer.positions[: batch_size * verify_width]
            query_depths = input_buffer.target_head_indices[:batch_size]
            valid_queries = input_buffer.valid_queries[:batch_size]
            with self.code_predictor_spec_nvtx_range("packed verifier"):
                verified_hiddens = self.predictor_forward_packed_tokens(
                    token_embeds=query_embeddings,
                    positions=packed_positions,
                    batch_size=batch_size,
                    output=round_workspace.verified_hidden_states[
                        :batch_size, :verify_width
                    ],
                )
            target_logits = round_workspace.target_logits[:target_rows]
            with self.code_predictor_spec_nvtx_range("target heads"):
                if batch_size == 1:
                    for query_index in range(verify_width):
                        query_depth = round_depth + query_index
                        query_hidden = verified_hiddens[
                            :batch_size, query_index : query_index + 1, :
                        ].contiguous()
                        query_logits = self.code_predictor_p16_target_logits(
                            query_hidden, query_depth
                        )
                        target_logits[query_index : query_index + 1].copy_(
                            query_logits[:, 0, :]
                        )
                    else:
                        pass
                elif self.code_predictor_p26_enabled_for_batch("heads", batch_size):
                    grouped_lm_head_runtime = (
                        self.code_predictor_p26_grouped_lm_head_runtime
                    )
                    if grouped_lm_head_runtime is None:
                        raise RuntimeError("P26 grouped LM-head GEMM was not reserved")
                    else:
                        grouped_lm_head_runtime.project(
                            verified_hiddens.reshape(target_rows, -1),
                            packed_head_weights,
                            None,
                            query_depths.reshape(-1),
                            valid_queries.reshape(-1),
                            output=target_logits,
                        )
                else:
                    grouped_lm_head_warp_accumulate(
                        verified_hiddens.reshape(target_rows, -1),
                        packed_head_weights,
                        None,
                        query_depths.reshape(-1),
                        valid_queries.reshape(-1),
                        output=target_logits,
                    )
            audit_hidden_states = self.code_predictor_spec_audit_hidden_states
            if audit_observer is not None:
                if audit_hidden_states is None:
                    raise RuntimeError(
                        "speculative audit hidden-state storage is missing"
                    )
                audit_hidden_states[:batch_size, :verify_width].copy_(verified_hiddens)
            with self.code_predictor_spec_nvtx_range("target probabilities"):
                target_probability_buffer = compact_candidate_view(
                    round_workspace.target_probabilities,
                    target_rows,
                    candidate_count,
                )
                target_token_id_buffer = compact_candidate_view(
                    round_workspace.target_token_ids,
                    target_rows,
                    candidate_count,
                )
                target_candidates = build_speculative_probability_candidates(
                    target_logits,
                    target_temperatures,
                    target_top_ks,
                    target_top_ps,
                    valid_queries.reshape(-1),
                    max_top_k=max_top_k,
                    has_top_p=has_top_p,
                    has_unbounded_top_k=False,
                    probability_output=target_probability_buffer,
                    token_id_output=target_token_id_buffer,
                    split_candidate_keys=target_split_keys,
                )
            if target_candidates is None:
                raise RuntimeError(
                    "speculative target probability kernel rejected a preflighted shape"
                )
            target_probabilities_compact, target_ids_compact = target_candidates
            proposal_probabilities_compact = proposal_probability_buffer
            proposal_ids_compact = proposal_token_id_buffer
            target_probabilities_compact = target_probability_buffer
            target_ids_compact = target_token_id_buffer
            if not uses_split_top_k(target_logits, max_top_k, candidate_count):
                raise RuntimeError(
                    "P16 probability builder did not execute split Top-K"
                )
            target_probability_backend = "split_top_k"
            acceptance_outputs = round_workspace.acceptance_outputs
            live_acceptance_outputs = SpeculativeAcceptanceBatch(
                committed_tokens=acceptance_outputs.committed_tokens[:batch_size],
                accepted_draft_counts=acceptance_outputs.accepted_draft_counts[
                    :batch_size
                ],
                committed_token_counts=acceptance_outputs.committed_token_counts[
                    :batch_size
                ],
                rejected_rows=acceptance_outputs.rejected_rows[:batch_size],
                bonus_rows=acceptance_outputs.bonus_rows[:batch_size],
                invalid_rows=acceptance_outputs.invalid_rows[:batch_size],
            )
            with self.code_predictor_spec_nvtx_range("acceptance"):
                decision = accept_speculative_candidates_compact(
                    draft_tokens,
                    proposal_probabilities_compact,
                    proposal_ids_compact,
                    target_probabilities_compact,
                    target_ids_compact,
                    proposal_counts,
                    active_rows,
                    acceptance_uniforms,
                    correction_uniforms,
                    bonus_uniforms,
                    outputs=live_acceptance_outputs,
                )
                actual_acceptance_backend = "compact"

            with self.code_predictor_spec_nvtx_range("codec commit"):
                commit_speculative_codes(
                    decision.committed_tokens,
                    decision.committed_token_counts,
                    committed_depths,
                    codec_tables,
                    code_outputs,
                    summed_embeddings[:, 0, :],
                )
            with self.code_predictor_spec_nvtx_range("state transition"):
                commit_speculative_state(
                    decision.committed_tokens,
                    decision.accepted_draft_counts,
                    decision.committed_token_counts,
                    proposal_counts,
                    decision.bonus_rows,
                    decision.rejected_rows,
                    decision.invalid_rows,
                    valid_query_counts,
                    verified_hiddens,
                    pending_tokens,
                    preceding_hidden,
                    committed_depths,
                    logical_kv_lengths,
                    active_rows,
                    metadata_device_rows,
                    num_groups,
                )
            return (
                proposal_probability_backend,
                target_probability_backend,
                actual_acceptance_backend,
            )

        return run_round_device_ops

    @torch.no_grad()
    def code_predictor_forward_speculative(
        self,
        layer0_codes: torch.Tensor,
        talker_hidden: torch.Tensor,
        semantic_positions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Execute one complete Predictor frame with packed speculative rounds."""
        batch_size = int(layer0_codes.shape[0])
        self.code_predictor_spec_frame_ineligibility_reason = None
        ineligibility_reason = self.code_predictor_p16_frame_ineligibility_reason(
            layer0_codes, talker_hidden, semantic_positions
        )
        self.code_predictor_spec_frame_ineligibility_reason = ineligibility_reason
        if ineligibility_reason is not None:
            return None
        maximum_frame_width = _P16_VERIFY_WIDTH
        workspace = self.ensure_code_predictor_speculative_workspace()
        packed_head_weights = self.code_predictor_spec_lm_head_weights
        if packed_head_weights is None:
            raise RuntimeError("grouped Predictor head weights are unavailable")
        num_groups = int(self.config.num_code_groups)
        vocab_size = int(self.config.code_predictor_config.vocab_size)
        codec_tables = self.code_predictor.model.codec_embedding.weight
        projected_tables = self.predictor_projected_embeddings
        predictor_dtype = self.predictor_k_cache.dtype
        semantic_positions = self.code_predictor_p16_semantic_positions(
            semantic_positions
        )
        workspace.semantic_positions[:batch_size].copy_(semantic_positions)
        semantic_positions = workspace.semantic_positions[:batch_size]

        code_outputs = self.output_codes[:batch_size]
        result_codes = code_outputs.unsqueeze(-1)
        summed_embeddings = self.output_embeds[:batch_size].unsqueeze(1)
        committed_depths = workspace.committed_depths[:batch_size]
        logical_kv_lengths = workspace.logical_kv_lengths[:batch_size]
        pending_tokens = workspace.pending_tokens[:batch_size]
        preceding_hidden = workspace.preceding_hidden[:batch_size]
        active_rows = workspace.active_rows[:batch_size]
        opening_graph_replayed = False
        with self.code_predictor_spec_nvtx_range("opening pair graph"):
            opening_graph_replayed = self.try_replay_speculative_opening_graph(
                layer0_codes,
                talker_hidden,
                semantic_positions,
                workspace,
            )
        if not opening_graph_replayed:
            raise RuntimeError("P16 opening-pair graph did not replay")
        audit_observer = self.code_predictor_spec_audit_observer
        if audit_observer is not None:
            audit_observer(
                "opening",
                {
                    "layer0_codes": layer0_codes,
                    "talker_hidden": talker_hidden,
                    "semantic_positions": semantic_positions,
                    "opening_logits": (
                        self.code_predictor_spec_audit_opening_logits[:batch_size]
                    ),
                    "opening_sampling_seeds": self.sub_sampling_seed_tensor[
                        :batch_size
                    ],
                    "opening_sampling_positions": self.sub_seed_positions(
                        semantic_positions
                    )[0],
                    "output_codes": code_outputs,
                    "pending_tokens": pending_tokens,
                    "preceding_hidden": preceding_hidden,
                    "key_cache": self.predictor_k_cache[:, :batch_size, :2],
                    "value_cache": self.predictor_v_cache[:, :batch_size, :2],
                },
            )
        self.code_predictor_spec_fused_predictor_forward_count += 1
        metadata_device = workspace.metadata_device
        metadata_host = workspace.metadata_host
        metadata_device_rows = metadata_device[:batch_size]
        metadata_host_rows = metadata_host[:batch_size]
        metadata_host_is_pinned = metadata_host.is_pinned()
        current_stream = self.predictor_device_module.current_stream(
            self.predictor_device
        )
        temperatures = self.sub_temperature_tensor[:batch_size]
        top_ks = self.sub_top_k_tensor[:batch_size]
        top_ps = self.sub_top_p_tensor[:batch_size]
        speculative_seeds = workspace.seed_rows[:batch_size]
        if workspace.rng_pool is None or workspace.uniforms is None:
            raise RuntimeError("P16 persistent RNG buffers are unavailable")
        frame_rng_pool = speculative_uniforms_frame_pool(
            speculative_seeds,
            semantic_positions,
            num_groups,
            num_groups - 2,
            int(workspace.rng_pool.shape[3]),
            workspace.rng_pool[:batch_size],
        )
        max_top_k = int(self.sub_sampled_max_top_k)
        candidate_count = fused_raw_logit_block_k(max_top_k)
        if candidate_count is None:
            raise RuntimeError("speculative Top-K candidate width is unavailable")
        has_top_p = bool(self.sub_sampled_has_top_p)
        round_index = 0
        local_round_count = 0
        local_proposed_count = 0
        local_accepted_count = 0
        local_committed_count = 0
        local_bonus_count = 0
        local_rejection_count = 0
        local_packed_forward_count = 0
        local_fused_forward_count = 0
        local_draft_evaluation_count = 0
        local_target_evaluation_count = 0
        local_packed_query_slots = 0
        local_padded_query_slots = 0
        local_width_histogram: dict[int, int] = {}
        local_probability_backend_counts = {"split_top_k": 0}
        local_acceptance_backend_counts = {"compact": 0}

        round_uniforms = workspace.uniforms[:batch_size]

        staged_round_width = num_groups - 2
        round_depth = 1
        try:
            while staged_round_width > 0:
                requested_round_width = min(maximum_frame_width, staged_round_width)
                verify_width = requested_round_width
                proposal_width = verify_width - 1
                round_uniforms.copy_(frame_rng_pool[:, :, round_index, :])

                current_round_depth = round_depth

                current_round_operation: SpeculativeGraphCaptureOperation | None = None

                def run_current_round() -> SpeculativeGraphCaptureOutputs:
                    nonlocal current_round_operation
                    if current_round_operation is None:
                        current_round_operation = (
                            self.prepare_speculative_round_operation(
                                batch_size,
                                verify_width,
                                current_round_depth,
                                workspace,
                                candidate_count,
                                max_top_k,
                                has_top_p,
                            )
                        )
                    return current_round_operation()

                if audit_observer is None:
                    audit_pending_tokens = None
                else:
                    audit_pending_tokens = pending_tokens.clone()

                actual_backends = self.try_replay_full_round_graph(
                    batch_size,
                    round_depth,
                    verify_width,
                    workspace,
                    run_current_round,
                )
                if actual_backends is None:
                    raise RuntimeError("P16 full-round graph replay was unavailable")
                (
                    actual_proposal_backend,
                    actual_target_backend,
                    actual_acceptance_backend,
                ) = actual_backends
                if actual_proposal_backend is not None:
                    local_probability_backend_counts[
                        actual_proposal_backend
                    ] += proposal_width
                local_probability_backend_counts[actual_target_backend] += 1
                local_acceptance_backend_counts[actual_acceptance_backend] += 1
                with self.code_predictor_spec_nvtx_range("metadata D2H"):
                    metadata_host_rows.copy_(
                        metadata_device_rows,
                        non_blocking=metadata_host_is_pinned,
                    )
                with self.code_predictor_spec_nvtx_range("host synchronization"):
                    current_stream.synchronize()
                with self.code_predictor_spec_nvtx_range("CPU orchestration"):
                    (
                        accepted_count,
                        active_count,
                        proposed_count,
                        committed_count,
                        bonus_count,
                        rejection_count,
                        valid_target_count,
                        round_depth,
                        invalid_probability_row,
                    ) = metadata_host_rows.tolist()[0]
                    if invalid_probability_row:
                        self.code_predictor_spec_invalid_probability_rows += 1
                        raise RuntimeError(
                            "compact speculative acceptance produced invalid probability mass"
                        )
                self.code_predictor_spec_correction_forward_watch = rejection_count != 0
                local_round_count += 1
                local_proposed_count += proposed_count
                local_accepted_count += accepted_count
                local_committed_count += committed_count
                local_bonus_count += bonus_count
                local_rejection_count += rejection_count
                local_packed_forward_count += 1
                local_fused_forward_count += 1
                local_draft_evaluation_count += proposed_count
                local_target_evaluation_count += valid_target_count
                local_width_histogram[verify_width] = (
                    local_width_histogram.get(verify_width, 0) + 1
                )
                packed_query_slots = verify_width
                local_packed_query_slots += packed_query_slots
                local_padded_query_slots += packed_query_slots - valid_target_count
                round_index += 1
                if audit_observer is not None:
                    proposal_rows = batch_size * proposal_width
                    target_rows = batch_size * verify_width
                    proposal_round_workspace = workspace.rounds[verify_width]
                    proposal_probabilities = compact_candidate_view(
                        proposal_round_workspace.proposal_probabilities,
                        proposal_rows,
                        candidate_count,
                    )
                    proposal_token_ids = compact_candidate_view(
                        proposal_round_workspace.proposal_token_ids,
                        proposal_rows,
                        candidate_count,
                    )
                    target_probabilities = compact_candidate_view(
                        proposal_round_workspace.target_probabilities,
                        target_rows,
                        candidate_count,
                    )
                    target_token_ids = compact_candidate_view(
                        proposal_round_workspace.target_token_ids,
                        target_rows,
                        candidate_count,
                    )
                    audit_hidden_states = self.code_predictor_spec_audit_hidden_states
                    if audit_pending_tokens is None or audit_hidden_states is None:
                        raise RuntimeError(
                            "speculative audit frame state is incomplete"
                        )
                    audit_observer(
                        "round",
                        {
                            "round_depth": current_round_depth,
                            "verify_width": verify_width,
                            "logical_kv_length": current_round_depth + 1,
                            "proposal_count": proposed_count,
                            "pending_tokens": audit_pending_tokens,
                            "proposal_tokens": proposal_round_workspace.proposal_tokens[
                                :batch_size, :proposal_width
                            ],
                            "proposal_logits": proposal_round_workspace.proposal_logits[
                                :proposal_rows
                            ].view(proposal_width, batch_size, vocab_size)[:, 0],
                            "proposal_probabilities": proposal_probabilities.view(
                                proposal_width, batch_size, candidate_count
                            )[:, 0],
                            "proposal_token_ids": proposal_token_ids.view(
                                proposal_width, batch_size, candidate_count
                            )[:, 0],
                            "target_logits": proposal_round_workspace.target_logits[
                                :target_rows
                            ].view(batch_size, verify_width, vocab_size)[0],
                            "target_hidden_states": audit_hidden_states[
                                :batch_size, :verify_width
                            ],
                            "target_probabilities": target_probabilities.view(
                                batch_size, verify_width, candidate_count
                            )[0],
                            "target_token_ids": target_token_ids.view(
                                batch_size, verify_width, candidate_count
                            )[0],
                            "uniforms": round_uniforms[:batch_size],
                            "accepted_draft_counts": (
                                proposal_round_workspace.acceptance_outputs.accepted_draft_counts[
                                    :batch_size
                                ]
                            ),
                            "committed_token_counts": (
                                proposal_round_workspace.acceptance_outputs.committed_token_counts[
                                    :batch_size
                                ]
                            ),
                            "committed_tokens": (
                                proposal_round_workspace.acceptance_outputs.committed_tokens[
                                    :batch_size
                                ]
                            ),
                            "rejected_rows": (
                                proposal_round_workspace.acceptance_outputs.rejected_rows[
                                    :batch_size
                                ]
                            ),
                            "bonus_rows": (
                                proposal_round_workspace.acceptance_outputs.bonus_rows[
                                    :batch_size
                                ]
                            ),
                            "invalid_rows": (
                                proposal_round_workspace.acceptance_outputs.invalid_rows[
                                    :batch_size
                                ]
                            ),
                            "output_codes": code_outputs,
                            "pending_after": pending_tokens,
                            "preceding_hidden": preceding_hidden,
                            "valid_kv_length": current_round_depth
                            + 1
                            + committed_count,
                            "key_cache": self.predictor_k_cache[
                                :,
                                :batch_size,
                                : current_round_depth + 1 + committed_count,
                            ],
                            "value_cache": self.predictor_v_cache[
                                :,
                                :batch_size,
                                : current_round_depth + 1 + committed_count,
                            ],
                        },
                    )
                if active_count == 0:
                    break
                staged_round_width = max(0, num_groups - 1 - round_depth)
        finally:
            self.code_predictor_spec_round_count += local_round_count
            self.code_predictor_spec_proposed_count += local_proposed_count
            self.code_predictor_spec_accepted_count += local_accepted_count
            self.code_predictor_spec_committed_count += local_committed_count
            self.code_predictor_spec_bonus_count += local_bonus_count
            self.code_predictor_spec_rejection_count += local_rejection_count
            self.code_predictor_spec_packed_forward_count += local_packed_forward_count
            self.code_predictor_spec_fused_predictor_forward_count += (
                local_fused_forward_count
            )
            self.code_predictor_spec_draft_head_evaluation_count += (
                local_draft_evaluation_count
            )
            self.code_predictor_spec_target_head_evaluation_count += (
                local_target_evaluation_count
            )
            self.code_predictor_spec_packed_query_slots += local_packed_query_slots
            self.code_predictor_spec_padded_query_slots += local_padded_query_slots
            for width, count in local_width_histogram.items():
                self.code_predictor_spec_effective_width_histogram[width] = (
                    self.code_predictor_spec_effective_width_histogram.get(width, 0)
                    + count
                )
            for backend, count in local_probability_backend_counts.items():
                self.code_predictor_spec_probability_backend_execution_counts[
                    backend
                ] += count
            for backend, count in local_acceptance_backend_counts.items():
                self.code_predictor_spec_acceptance_backend_execution_counts[
                    backend
                ] += count

        self.code_predictor_spec_correction_forward_watch = False
        self.code_predictor_spec_frame_count += batch_size
        return result_codes, summed_embeddings

    def configure_code_predictor_p16(
        self, enabled: bool, backend: Literal["host", "conditional"] = "host"
    ) -> None:
        """Configure native, P19AB host, or P20B conditional execution."""
        if type(enabled) is not bool:
            raise TypeError("P16 enable flag must be boolean")
        elif backend not in ("host", "conditional"):
            raise ValueError("P16 backend must be host or conditional")
        configuration_started = time.perf_counter()
        self.close_code_predictor_speculative_backend()
        self.code_predictor_p16_backend = backend
        self.code_predictor_spec_requested_width = 4 if enabled else 0
        self.code_predictor_spec_effective_width = 0
        self.code_predictor_spec_fallback_reason = None
        self.code_predictor_spec_opening_graphs.clear()
        self.code_predictor_spec_opening_graph_disabled.clear()
        self.code_predictor_spec_round_graphs.clear()
        self.code_predictor_spec_round_graph_disabled.clear()
        self.code_predictor_spec_graph_pool = None
        self.code_predictor_spec_input_buffers.clear()
        self.code_predictor_spec_workspaces.clear()
        self.code_predictor_spec_active_workspace = None
        self.code_predictor_spec_lm_head_weights = None
        self.code_predictor_spec_metadata_device = None
        self.code_predictor_spec_metadata_host = None
        self.sub_speculative_seed_tensor = None
        self.sub_speculative_uniforms_tensor = None
        self.sub_speculative_rng_pool_tensor = None
        self.code_predictor_conditional_runtime.failed = False
        self.code_predictor_spec_frame_ineligibility_reason = None
        if not enabled:
            self.code_predictor_spec_configuration_time_ms = (
                time.perf_counter() - configuration_started
            ) * 1000.0
            return

        fallback_reason = self.code_predictor_p16_runtime_fallback_reason()
        if fallback_reason is not None:
            self.code_predictor_spec_fallback_reason = fallback_reason
            self.code_predictor_spec_configuration_time_ms = (
                time.perf_counter() - configuration_started
            ) * 1000.0
            if backend == "conditional":
                raise RuntimeError(
                    f"P16 conditional backend is unsupported: {fallback_reason}"
                )
            return

        self.ensure_code_predictor_p16_fused_capacity()

        speculative_batch_capacity = (
            1
            if backend == "host"
            else min(self.predictor_max_batch_size, MAX_SPECULATIVE_BATCH_SIZE)
        )
        self.sub_speculative_seed_tensor = torch.zeros(
            speculative_batch_capacity, device=self.predictor_device, dtype=torch.long
        )
        self.sub_speculative_uniforms_tensor = torch.empty(
            (speculative_batch_capacity, 4, _P16_VERIFY_WIDTH),
            device=self.predictor_device,
            dtype=torch.float32,
        )
        self.sub_speculative_rng_pool_tensor = torch.empty(
            (speculative_batch_capacity, 4, int(self.config.num_code_groups) - 2, 4),
            device=self.predictor_device,
            dtype=torch.float32,
        )
        head_count = int(self.config.num_code_groups) - 1
        vocab_size = int(self.config.code_predictor_config.vocab_size)
        head_weight = self.code_predictor.lm_head[0].weight
        self.code_predictor_spec_lm_head_weights = torch.empty(
            (head_count, vocab_size, int(head_weight.shape[1])),
            device=self.predictor_device,
            dtype=torch.bfloat16,
        )
        self.copy_code_predictor_spec_lm_head_weights()
        self.code_predictor_spec_metadata_device = torch.empty(
            (speculative_batch_capacity, 9),
            device=self.predictor_device,
            dtype=torch.long,
        )
        self.code_predictor_spec_metadata_host = torch.empty(
            (speculative_batch_capacity, 9),
            dtype=torch.long,
            pin_memory=is_pin_memory_available(self.predictor_device),
        )
        hidden_size = int(self.predictor_fused_layers.shape.hidden_size)
        for verify_width in range(1, _P16_VERIFY_WIDTH + 1):
            self.code_predictor_spec_input_buffers[verify_width] = (
                SpeculativeVerifierInputs(
                    token_embeddings=torch.empty(
                        (speculative_batch_capacity, verify_width, hidden_size),
                        device=self.predictor_device,
                        dtype=self.predictor_k_cache.dtype,
                    ),
                    positions=torch.empty(
                        speculative_batch_capacity * verify_width,
                        device=self.predictor_device,
                        dtype=torch.long,
                    ),
                    target_head_indices=torch.empty(
                        (speculative_batch_capacity, verify_width),
                        device=self.predictor_device,
                        dtype=torch.long,
                    ),
                    valid_queries=torch.empty(
                        (speculative_batch_capacity, verify_width),
                        device=self.predictor_device,
                        dtype=torch.bool,
                    ),
                )
            )
        self.code_predictor_spec_effective_width = 4
        self.reserve_code_predictor_speculative_workspace()
        if backend == "conditional":
            if not is_pin_memory_available(self.predictor_device):
                raise RuntimeError(
                    "P16 conditional backend requires pinned receipt memory"
                )
            device_packet = torch.zeros(
                _CONDITIONAL_RECEIPT_PACKET_WORDS,
                device=self.predictor_device,
                dtype=torch.long,
            )
            host_packet = torch.empty(
                _CONDITIONAL_RECEIPT_PACKET_WORDS,
                dtype=torch.long,
                pin_memory=True,
            )
            device_state, device_ledger = conditional_receipt_packet_views(
                device_packet
            )
            host_state, host_ledger = conditional_receipt_packet_views(host_packet)
            batch_device_control = torch.zeros(
                (2,), device=self.predictor_device, dtype=torch.int32
            )
            batch_device_state = torch.zeros(
                (speculative_batch_capacity, 3),
                device=self.predictor_device,
                dtype=torch.int32,
            )
            batch_device_ledger = torch.full(
                (speculative_batch_capacity, 14, 9),
                -1,
                device=self.predictor_device,
                dtype=torch.long,
            )
            batch_host_control = torch.empty((2,), dtype=torch.int32, pin_memory=True)
            batch_host_state = torch.empty(
                (speculative_batch_capacity, 3),
                dtype=torch.int32,
                pin_memory=True,
            )
            batch_host_ledger = torch.empty(
                (speculative_batch_capacity, 14, 9),
                dtype=torch.long,
                pin_memory=True,
            )
            self.code_predictor_conditional_runtime = ConditionalPredictorRuntime(
                receipt=ConditionalCompletionReceipt(
                    device_packet=device_packet,
                    host_packet=host_packet,
                    device_state=device_state,
                    device_ledger=device_ledger,
                    host_state=host_state,
                    host_ledger=host_ledger,
                    completion_event=torch.cuda.Event(),
                    batch_device_control=batch_device_control,
                    batch_device_state=batch_device_state,
                    batch_device_ledger=batch_device_ledger,
                    batch_host_control=batch_host_control,
                    batch_host_state=batch_host_state,
                    batch_host_ledger=batch_host_ledger,
                ),
            )
            self.ensure_code_predictor_speculative_workspace()
        else:
            pass
        self.code_predictor_spec_configuration_time_ms = (
            time.perf_counter() - configuration_started
        ) * 1000.0

    def close_code_predictor_speculative_backend(self) -> None:
        runtime = self.code_predictor_conditional_runtime
        pending_frame = runtime.pending_frame
        resolution_error: Exception | None = None
        if pending_frame is not None:
            if pending_frame.completion_check_started:
                raise RuntimeError(
                    "cannot close conditional CodePredictor with an unresolved receipt"
                )
            if not pending_frame.completion_recorded:
                self.complete_code_predictor_conditional_frame(
                    pending_frame,
                    guard_feedback=False,
                )
            else:
                pass
            try:
                self.resolve_code_predictor_conditional_frame(pending_frame)
            except Exception as error:
                if not pending_frame.resolved:
                    raise
                resolution_error = error
        if runtime.controller is not None:
            runtime.controller.close()
        for batch_graph in runtime.batch_graphs.values():
            batch_graph.controller.close()
        self.code_predictor_conditional_runtime = ConditionalPredictorRuntime()
        self.code_predictor_spec_conditional_graph_launch_count = 0
        if resolution_error is not None:
            raise resolution_error

    def copy_code_predictor_spec_lm_head_weights(self) -> None:
        """Refresh the persistent grouped-head layout after checkpoint loading."""
        self.code_predictor_p16_head_layout_fallback_reason = (
            self.validate_code_predictor_p16_head_layout()
        )
        packed_weights = self.code_predictor_spec_lm_head_weights
        if packed_weights is None:
            return
        for head_index, lm_head in enumerate(self.code_predictor.lm_head):
            packed_weights[head_index].copy_(lm_head.weight)

    def predictor_speculative_graph_diagnostics(self) -> P16GraphDiagnostics:
        graph_captures = (
            self.code_predictor_spec_full_round_graph_capture_count
            + self.code_predictor_spec_opening_graph_capture_count
        )
        return {
            "opening_pair_graph_captures": (
                self.code_predictor_spec_opening_graph_capture_count
            ),
            "full_round_graph_captures": (
                self.code_predictor_spec_full_round_graph_capture_count
            ),
            "graph_captures": graph_captures,
            "graph_capture_time_ms": self.code_predictor_spec_graph_capture_time_ms,
            "graph_capture_memory_allocated_baseline_bytes": (
                self.code_predictor_spec_graph_memory_allocated_baseline_bytes or 0
            ),
            "graph_capture_memory_allocated_current_bytes": (
                self.code_predictor_spec_graph_memory_allocated_current_bytes
            ),
            "graph_capture_memory_allocated_growth_bytes": (
                self.code_predictor_spec_graph_memory_allocated_growth_bytes
            ),
            "graph_capture_memory_reserved_baseline_bytes": (
                self.code_predictor_spec_graph_memory_reserved_baseline_bytes or 0
            ),
            "graph_capture_memory_reserved_current_bytes": (
                self.code_predictor_spec_graph_memory_reserved_current_bytes
            ),
            "graph_capture_memory_reserved_growth_bytes": (
                self.code_predictor_spec_graph_memory_reserved_growth_bytes
            ),
            "graph_capture_memory_device_used_baseline_bytes": (
                self.code_predictor_spec_graph_memory_device_used_baseline_bytes or 0
            ),
            "graph_capture_memory_device_used_current_bytes": (
                self.code_predictor_spec_graph_memory_device_used_current_bytes
            ),
            "graph_capture_memory_device_used_growth_bytes": (
                self.code_predictor_spec_graph_memory_device_used_growth_bytes
            ),
            "graph_capture_memory_budget_bytes": (
                _PREDICTOR_SPECULATIVE_GRAPH_MEMORY_BUDGET_BYTES
            ),
            "graph_capture_memory_budget_exceeded": (
                self.code_predictor_spec_graph_memory_budget_exceeded
            ),
        }

    def predictor_speculative_stats(self) -> PredictorSpeculativeStats:
        graph_diagnostics = self.predictor_speculative_graph_diagnostics()
        average_codes_per_round = (
            self.code_predictor_spec_committed_count
            / self.code_predictor_spec_round_count
            if self.code_predictor_spec_round_count > 0
            else 0.0
        )
        workspace_tensors: dict[int, torch.Tensor] = {}
        for workspace in self.code_predictor_spec_workspaces.values():
            for tensor in workspace.tensor_storage:
                if tensor.numel() > 0:
                    workspace_tensors[tensor.data_ptr()] = tensor
        for verifier_inputs in self.code_predictor_spec_input_buffers.values():
            for tensor in (
                verifier_inputs.token_embeddings,
                verifier_inputs.positions,
                verifier_inputs.target_head_indices,
                verifier_inputs.valid_queries,
            ):
                if tensor.numel() > 0:
                    workspace_tensors[tensor.data_ptr()] = tensor
        for opening_graph in self.code_predictor_spec_opening_graphs.values():
            for tensor in (
                opening_graph.layer0_codes,
                opening_graph.talker_hidden,
                opening_graph.semantic_positions,
            ):
                if tensor.numel() > 0:
                    workspace_tensors[tensor.data_ptr()] = tensor
        conditional_opening = self.code_predictor_conditional_runtime.opening_graph
        if conditional_opening is not None:
            for tensor in (
                conditional_opening.layer0_codes,
                conditional_opening.talker_hidden,
                conditional_opening.semantic_positions,
            ):
                if tensor.numel() > 0:
                    workspace_tensors[tensor.data_ptr()] = tensor
        conditional_receipt = self.code_predictor_conditional_runtime.receipt
        if conditional_receipt is None:
            conditional_receipt_tensors = ()
        else:
            conditional_receipt_tensors = (
                conditional_receipt.device_packet,
                conditional_receipt.host_packet,
            )
        for tensor in (
            self.sub_speculative_seed_tensor,
            self.sub_speculative_uniforms_tensor,
            self.sub_speculative_rng_pool_tensor,
            self.code_predictor_spec_metadata_device,
            self.code_predictor_spec_metadata_host,
            *conditional_receipt_tensors,
        ):
            if tensor is not None and tensor.numel() > 0:
                workspace_tensors[tensor.data_ptr()] = tensor
        audit_snapshots = [
            self.code_predictor_conditional_runtime.opening_audit,
            *self.code_predictor_conditional_runtime.round_audits.values(),
        ]
        for snapshot in audit_snapshots:
            if snapshot is not None:
                for value in snapshot.values():
                    if isinstance(value, torch.Tensor) and value.numel() > 0:
                        workspace_tensors[value.data_ptr()] = value
        workspace_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in workspace_tensors.values()
        )
        return {
            "requested_width": self.code_predictor_spec_requested_width,
            "effective_width": self.code_predictor_spec_effective_width,
            "graph_mode": (
                "disabled"
                if self.code_predictor_spec_requested_width == 0
                else self.code_predictor_p16_backend
            ),
            "backend": (
                "native"
                if self.code_predictor_spec_requested_width == 0
                else self.code_predictor_p16_backend
            ),
            "probability_backend": "split_top_k",
            "probability_backend_execution_counts": dict(
                self.code_predictor_spec_probability_backend_execution_counts
            ),
            "acceptance_backend": "compact",
            "acceptance_backend_execution_counts": dict(
                self.code_predictor_spec_acceptance_backend_execution_counts
            ),
            "lm_head_backend": "warp_accumulate",
            "rng_backend": "frame_pool",
            "fused_predictor_scratch_rows": (
                0
                if self.predictor_fused_layers is None
                else self.predictor_fused_layers.max_rows
            ),
            "effective_width_histogram": {
                str(width): count
                for width, count in self.code_predictor_spec_effective_width_histogram.items()
            },
            "fallback_reason": self.code_predictor_spec_fallback_reason,
            "frames": self.code_predictor_spec_frame_count,
            "output_code_frames": self.code_predictor_output_frame_count,
            "rounds": self.code_predictor_spec_round_count,
            "conditional_graph_launches": (
                self.code_predictor_spec_conditional_graph_launch_count
            ),
            "proposed_draft_tokens": self.code_predictor_spec_proposed_count,
            "accepted_draft_tokens": self.code_predictor_spec_accepted_count,
            "committed_codes": (
                self.code_predictor_spec_committed_count
                + self.code_predictor_spec_frame_count
            ),
            "round_committed_codes": self.code_predictor_spec_committed_count,
            "bonus_tokens": self.code_predictor_spec_bonus_count,
            "rejections": self.code_predictor_spec_rejection_count,
            "average_codes_per_round": average_codes_per_round,
            "packed_transformer_forwards": (
                self.code_predictor_spec_packed_forward_count
            ),
            "packed_query_slots": self.code_predictor_spec_packed_query_slots,
            "padded_query_slots": self.code_predictor_spec_padded_query_slots,
            "draft_head_evaluations": self.code_predictor_spec_draft_head_evaluation_count,
            "target_head_evaluations": self.code_predictor_spec_target_head_evaluation_count,
            "fused_predictor_forwards": self.code_predictor_spec_fused_predictor_forward_count,
            "generic_predictor_forwards": self.code_predictor_generic_forward_count,
            "standalone_correction_forward_count": (
                self.code_predictor_spec_standalone_correction_forward_count
            ),
            "full_round_graph_replays": (
                self.code_predictor_spec_full_round_graph_replay_count
            ),
            "full_round_graph_replay_coverage": (
                self.code_predictor_spec_full_round_graph_replay_count
                / self.code_predictor_spec_round_count
                if self.code_predictor_spec_round_count > 0
                else 0.0
            ),
            "full_round_graph_capture_time_ms": (
                self.code_predictor_spec_full_round_graph_capture_time_ms
            ),
            "opening_pair_graph_replays": (
                self.code_predictor_spec_opening_graph_replay_count
            ),
            "opening_pair_graph_replay_coverage": (
                self.code_predictor_spec_opening_graph_replay_count
                / self.code_predictor_spec_frame_count
                if self.code_predictor_spec_frame_count > 0
                else 0.0
            ),
            "opening_pair_graph_capture_time_ms": (
                self.code_predictor_spec_opening_graph_capture_time_ms
            ),
            "graph_capture_failures": (
                self.code_predictor_spec_full_round_graph_capture_failure_count
                + self.code_predictor_spec_opening_graph_capture_failure_count
            ),
            "full_round_graph_capture_failures": (
                self.code_predictor_spec_full_round_graph_capture_failure_count
            ),
            "opening_pair_graph_capture_failures": (
                self.code_predictor_spec_opening_graph_capture_failure_count
            ),
            "graph_capture_memory_delta_bytes": (
                self.code_predictor_spec_graph_memory_delta_bytes
            ),
            **graph_diagnostics,
            "workspace_bytes": workspace_bytes,
            "workspace_allocations": (
                self.code_predictor_spec_workspace_allocation_count
            ),
            "configuration_time_ms": self.code_predictor_spec_configuration_time_ms,
            "nvtx_enabled": self.code_predictor_spec_nvtx_enabled,
            "native_fallback_count": self.code_predictor_spec_native_fallback_count,
            "attempted_frames": (
                self.code_predictor_spec_frame_count
                + self.code_predictor_spec_native_fallback_count
            ),
            "native_fallback_fraction": (
                self.code_predictor_spec_native_fallback_count
                / (
                    self.code_predictor_spec_frame_count
                    + self.code_predictor_spec_native_fallback_count
                )
                if (
                    self.code_predictor_spec_frame_count
                    + self.code_predictor_spec_native_fallback_count
                )
                > 0
                else 0.0
            ),
        }
