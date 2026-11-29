# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the optional P16 request telemetry contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict

import pytest

from sglang_omni.models.qwen3_tts.speculative_telemetry import (
    P16FrameTelemetry,
    P16GraphDiagnostics,
    P16WorkerTelemetry,
)


class TelemetryCounters(TypedDict):
    completed_requests: int
    total_frames: int
    eligible_frames: int
    spec_frames: int
    native_frames: int
    eligible_native_fallbacks: int
    spec_openings: int
    spec_rounds: int
    spec_graph_replays: int
    conditional_graph_launches: int
    proposed: int
    accepted: int
    committed: int
    graph_capture_failures: int
    eager_spec_rounds: int
    invalid_probability_rows: int
    cuda_errors: int


class StartupRecord(TypedDict):
    schema: str
    kind: Literal["startup"]
    enabled: bool
    execution_backend: Literal["native", "host", "conditional"]
    draft_sha256: str | None
    draft_loaded: bool
    policy: str
    pid: int


class CompletionRecord(TypedDict):
    schema: str
    kind: Literal["request_complete"]
    enabled: bool
    pid: int
    seq: int
    native_reason_counts: dict[str, int]
    counters: TelemetryCounters
    graph_diagnostics: P16GraphDiagnostics | None


TelemetryRecord: TypeAlias = StartupRecord | CompletionRecord


def read_records(path: Path) -> list[TelemetryRecord]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_disabled_telemetry_counts_eligible_native_frames_and_owns_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "worker.jsonl"
    telemetry = P16WorkerTelemetry(
        path,
        enabled=False,
        draft_sha256=None,
        draft_loaded=False,
        execution_backend="native",
        pid=123,
    )
    with pytest.raises(FileExistsError):
        P16WorkerTelemetry(
            path,
            enabled=False,
            draft_sha256=None,
            draft_loaded=False,
            execution_backend="native",
            pid=456,
        )

    telemetry.record_frame(
        "request-1",
        P16FrameTelemetry(
            eligible=True,
            speculative=False,
            native_reason="feature_off",
        ),
    )
    telemetry.complete_request("request-1")
    telemetry.close()

    startup, completion = read_records(path)
    assert startup["kind"] == "startup"
    assert startup == {
        "schema": "qtts-p16-worker-v2",
        "kind": "startup",
        "enabled": False,
        "execution_backend": "native",
        "draft_sha256": None,
        "draft_loaded": False,
        "policy": "chained-k3-native-target",
        "pid": 123,
    }
    assert completion["kind"] == "request_complete"
    assert completion["native_reason_counts"] == {"feature_off": 1}
    assert completion["counters"]["eligible_frames"] == 1
    assert completion["counters"]["total_frames"] == 1
    assert completion["counters"]["native_frames"] == 1
    assert completion["counters"]["spec_frames"] == 0
    assert completion["counters"]["eligible_native_fallbacks"] == 0


def test_enabled_telemetry_requires_all_eligible_frames_to_run_speculation(
    tmp_path: Path,
) -> None:
    path = tmp_path / "enabled.jsonl"
    telemetry = P16WorkerTelemetry(
        path,
        enabled=True,
        draft_sha256="a" * 64,
        draft_loaded=True,
        execution_backend="host",
        pid=123,
    )
    telemetry.record_frame(
        "request-1",
        P16FrameTelemetry(
            eligible=True,
            speculative=True,
            native_reason=None,
            spec_openings=1,
            spec_rounds=13,
            spec_graph_replays=13,
            proposed=30,
            accepted=1,
            committed=14,
        ),
    )
    telemetry.complete_request("request-1")
    telemetry.close()

    _, completion = read_records(path)
    assert completion["kind"] == "request_complete"
    counters = completion["counters"]
    assert counters["eligible_frames"] == counters["spec_frames"] == 1
    assert counters["spec_openings"] == 1
    assert counters["spec_rounds"] == counters["spec_graph_replays"] == 13
    assert counters["proposed"] == 30
    assert counters["accepted"] == 1
    assert counters["committed"] == 14


def test_conditional_telemetry_separates_child_rounds_from_outer_launches(
    tmp_path: Path,
) -> None:
    path = tmp_path / "conditional.jsonl"
    telemetry = P16WorkerTelemetry(
        path,
        enabled=True,
        draft_sha256="d" * 64,
        draft_loaded=True,
        execution_backend="conditional",
        pid=123,
    )
    telemetry.record_frame(
        "request-conditional",
        P16FrameTelemetry(
            eligible=True,
            speculative=True,
            native_reason=None,
            spec_openings=1,
            spec_rounds=13,
            spec_graph_replays=13,
            conditional_graph_launches=1,
            proposed=30,
            accepted=1,
            committed=14,
        ),
    )
    telemetry.complete_request("request-conditional")
    telemetry.close()

    _, completion = read_records(path)
    counters = completion["counters"]
    assert counters["spec_rounds"] == counters["spec_graph_replays"] == 13
    assert counters["conditional_graph_launches"] == 1


def test_enabled_native_fallback_and_failed_requests_do_not_complete(
    tmp_path: Path,
) -> None:
    path = tmp_path / "failed.jsonl"
    telemetry = P16WorkerTelemetry(
        path,
        enabled=True,
        draft_sha256="b" * 64,
        draft_loaded=True,
        execution_backend="host",
        pid=123,
    )
    telemetry.record_frame(
        "request-1",
        P16FrameTelemetry(
            eligible=True,
            speculative=False,
            native_reason="unexpected-fallback",
        ),
    )
    with pytest.raises(RuntimeError, match="all run speculation"):
        telemetry.complete_request("request-1")
    telemetry.discard_request("request-cancelled")
    telemetry.close()

    assert [record["kind"] for record in read_records(path)] == ["startup"]


def test_telemetry_rejects_invalid_frame_counters(
    tmp_path: Path,
) -> None:
    telemetry = P16WorkerTelemetry(
        tmp_path / "invalid.jsonl",
        enabled=True,
        draft_sha256="c" * 64,
        draft_loaded=True,
        execution_backend="host",
        pid=123,
    )
    with pytest.raises(ValueError, match="frame counters"):
        telemetry.record_frame(
            "request-1",
            P16FrameTelemetry(
                eligible=True,
                speculative=True,
                native_reason=None,
                spec_openings=1,
                spec_rounds=13,
                spec_graph_replays=13,
                proposed=1,
                accepted=2,
                committed=14,
            ),
        )
    telemetry.close()


def test_graph_diagnostics_track_capture_deltas_without_changing_counter_schema(
    tmp_path: Path,
) -> None:
    path = tmp_path / "graph-diagnostics.jsonl"
    telemetry = P16WorkerTelemetry(
        path,
        enabled=False,
        draft_sha256=None,
        draft_loaded=False,
        execution_backend="native",
        pid=123,
    )
    diagnostics: P16GraphDiagnostics = {
        "opening_pair_graph_captures": 1,
        "full_round_graph_captures": 2,
        "graph_captures": 3,
        "graph_capture_time_ms": 18.5,
        "graph_capture_memory_allocated_baseline_bytes": 1024,
        "graph_capture_memory_allocated_current_bytes": 2048,
        "graph_capture_memory_allocated_growth_bytes": 1024,
        "graph_capture_memory_reserved_baseline_bytes": 4096,
        "graph_capture_memory_reserved_current_bytes": 8192,
        "graph_capture_memory_reserved_growth_bytes": 4096,
        "graph_capture_memory_device_used_baseline_bytes": 8192,
        "graph_capture_memory_device_used_current_bytes": 16384,
        "graph_capture_memory_device_used_growth_bytes": 8192,
        "graph_capture_memory_budget_bytes": 512 * 1024 * 1024,
        "graph_capture_memory_budget_exceeded": False,
    }
    for request_id in ("request-1", "request-2"):
        telemetry.record_frame(
            request_id,
            P16FrameTelemetry(
                eligible=True,
                speculative=False,
                native_reason="feature_off",
            ),
        )
        telemetry.complete_request(request_id, graph_diagnostics=diagnostics)
    telemetry.close()

    _, first, second = read_records(path)
    assert set(first["counters"]) == set(TelemetryCounters.__annotations__)
    assert first["graph_diagnostics"] is not None
    assert second["graph_diagnostics"] is not None
    assert first["graph_diagnostics"]["captures_since_previous_request"] == 3
    assert second["graph_diagnostics"]["captures_since_previous_request"] == 0
    assert (
        second["graph_diagnostics"]["graph_capture_memory_reserved_growth_bytes"]
        == 4096
    )
