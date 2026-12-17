# SPDX-License-Identifier: Apache-2.0
"""Metadata bounds, tensor safety, and writer failure tests."""

from __future__ import annotations

from collections import UserDict
from pathlib import Path

import pytest

from sglang_omni.profiler.event_recorder import RequestEventRecorder, json_default
from sglang_omni.profiler.event_recorder_types import (
    MAX_METADATA_SNAPSHOT_CHARACTERS,
    MAX_METADATA_SNAPSHOT_ITEMS,
    MAX_METADATA_STRING_LENGTH,
    RecorderRunState,
    snapshot_metadata,
)
from tests.unit_test.profiler.event_recorder_test_utils import read_events, read_status


def test_tensor_metadata_is_summarized_without_materializing(tmp_path: Path) -> None:
    class FakeTensor:
        shape = (32, 1024, 4096)
        dtype = "torch.float16"
        device = "cuda:0"

        def tolist(self) -> None:
            raise AssertionError("tensor contents must not be materialized")

    summary = json_default(FakeTensor())
    assert summary["__tensor_summary__"] is True
    assert summary["type"] == "FakeTensor"
    assert summary["shape"] == [32, 1024, 4096]

    class FakeHighRankTensor:
        shape = tuple(range(64))
        dtype = "float32"

    high_rank_summary = json_default(FakeHighRankTensor())
    assert len(high_rank_summary["shape"]) <= 31
    assert high_rank_summary["shape_truncated"] is True

    recorder = RequestEventRecorder(queue_capacity=8)
    path = recorder.start("tensor", str(tmp_path), "stage")
    recorder.emit(
        request_id="request",
        stage="stage",
        event_name="event",
        metadata={"tensor": FakeTensor()},
    )
    recorder.stop(wait=True)

    event = read_events(path)[0]
    assert event["metadata"]["tensor"]["shape"] == [32, 1024, 4096]


def test_cpu_scalar_is_copied_and_device_scalar_is_not_read() -> None:
    class CpuScalar:
        shape = ()
        dtype = "float32"

        def item(self) -> float:
            return 3.14

    class DeviceScalar:
        shape = ()
        dtype = "float32"
        device = "cuda:0"

        def item(self) -> float:
            raise AssertionError("device scalar was read on the producer")

    assert json_default(CpuScalar()) == 3.14
    assert json_default(DeviceScalar())["shape"] == []


def test_nested_metadata_is_owned_by_the_capture(tmp_path: Path) -> None:
    recorder = RequestEventRecorder(queue_capacity=8)
    path = recorder.start("metadata-copy", str(tmp_path), "stage")
    nested_metadata = {"values": [1, {"name": "before"}]}
    recorder.emit(
        request_id="request",
        stage="stage",
        event_name="event",
        metadata={"nested": nested_metadata},
    )
    nested_metadata["values"][0] = 2
    nested_metadata["values"][1]["name"] = "after"
    recorder.stop(wait=True)

    assert read_events(path)[0]["metadata"] == {
        "nested": {"values": [1, {"name": "before"}]}
    }


def test_metadata_item_and_character_limits_mark_status_incomplete(
    tmp_path: Path,
) -> None:
    recorder = RequestEventRecorder(queue_capacity=8)
    path = recorder.start("metadata-limit", str(tmp_path), "stage")
    recorder.emit(
        request_id="request",
        stage="stage",
        event_name="event",
        metadata={f"field-{index}": index for index in range(300)},
    )
    recorder.stop(wait=True)

    status = read_status(path)
    assert status["metadata_truncations"] == 1
    assert status["complete"] is False
    assert "metadata_truncated" in status["incomplete_reasons"]

    long_path = tmp_path / "long"
    long_recorder = RequestEventRecorder(queue_capacity=8)
    long_event_path = long_recorder.start("long-string", str(long_path), "stage")
    long_recorder.emit(
        request_id="request",
        stage="stage",
        event_name="event",
        metadata={"large": "x" * 10000},
    )
    long_recorder.stop(wait=True)

    event = read_events(long_event_path)[0]
    assert len(event["metadata"]["large"]["value"]) <= 512
    assert read_status(long_event_path)["complete"] is False

    integer_recorder = RequestEventRecorder(queue_capacity=8)
    integer_path = integer_recorder.start(
        "large-integer", str(tmp_path / "large-integer"), "stage"
    )
    integer_recorder.emit(
        request_id="request",
        stage="stage",
        event_name="event",
        metadata={"large": 1 << 1_000_000},
    )
    integer_recorder.stop(wait=True)

    integer_event = read_events(integer_path)[0]
    assert integer_event["metadata"]["large"]["reason"] == "integer_limit"
    assert read_status(integer_path)["metadata_truncations"] == 1


def test_unsupported_metadata_is_dropped_without_repr(tmp_path: Path) -> None:
    recorder = RequestEventRecorder(queue_capacity=8)
    path = recorder.start("bad-metadata", str(tmp_path), "stage")
    repr_called = False

    class UnsupportedMetadata:
        def __repr__(self) -> str:
            nonlocal repr_called
            repr_called = True
            raise RuntimeError("metadata repr must not run")

    recorder.emit(
        request_id="request",
        stage="stage",
        event_name="event",
        metadata={"broken": UnsupportedMetadata()},
    )
    recorder.stop(wait=True)

    assert repr_called is False
    assert read_events(path) == []
    status = read_status(path)
    assert status["metadata_snapshot_failures"] == 1
    assert status["dropped_events"] == 1
    assert status["complete"] is False


def test_bytes_metadata_is_rejected_without_copying(tmp_path: Path) -> None:
    recorder = RequestEventRecorder(queue_capacity=8)
    path = recorder.start("bytes", str(tmp_path), "stage")
    recorder.emit(
        request_id="request",
        stage="stage",
        event_name="event",
        metadata={"payload": b"x" * 100000},
    )
    recorder.stop(wait=True)

    assert read_events(path) == []
    status = read_status(path)
    assert status["metadata_snapshot_failures"] == 1
    assert status["complete"] is False


def test_file_write_failure_marks_status_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = RequestEventRecorder(queue_capacity=8)
    path = recorder.start("write-failure", str(tmp_path), "stage")

    class BrokenFile:
        closed = False

        def write(self, serialized_event: str) -> None:
            del serialized_event
            raise OSError("synthetic event write failure")

        def flush(self) -> None:
            pass

        def close(self) -> None:
            self.closed = True

    def open_broken_file(run_state: RecorderRunState) -> BrokenFile:
        del run_state
        return BrokenFile()

    monkeypatch.setattr(recorder, "open_event_file", open_broken_file)
    recorder.emit(request_id="request", stage="stage", event_name="event")
    recorder.stop(wait=True)

    status = read_status(path)
    assert status["write_failures"] >= 1
    assert status["complete"] is False
    assert "event_file_write_failure" in status["incomplete_reasons"]


@pytest.mark.parametrize(
    "metadata",
    [
        {"text": "hello", "count": -123, "ratio": 0.125, "flag": True, "missing": None},
        {"nested": {"values": [1, "two", None]}, "other": (False, 3.5)},
        {"integer": 1 << 2047, "negative": -(1 << 2048)},
        {"text": "x" * MAX_METADATA_STRING_LENGTH},
        {"text": "x" * (MAX_METADATA_STRING_LENGTH + 1)},
        {"k" * MAX_METADATA_STRING_LENGTH: "", "next": 12345},
        {"k" * (MAX_METADATA_STRING_LENGTH + 1): 1},
        {str(index): index for index in range(MAX_METADATA_SNAPSHOT_ITEMS)},
        {str(index): index for index in range(MAX_METADATA_SNAPSHOT_ITEMS + 1)},
        {"a": "x" * 255, "b": "y" * (MAX_METADATA_SNAPSHOT_CHARACTERS - 257)},
        {"a": "x" * 255, "b": "y" * (MAX_METADATA_SNAPSHOT_CHARACTERS - 256)},
        {"a": 1e-300, "b": -1.7976931348623157e308, "c": float("inf")},
    ],
)
def test_metadata_snapshot_matches_generic_mapping(metadata: dict[str, object]) -> None:
    assert snapshot_metadata(metadata) == snapshot_metadata(UserDict(metadata))


def test_flat_metadata_is_owned_without_generic_value_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*arguments: object, **keyword_arguments: object) -> None:
        raise AssertionError("flat scalars should use the fast path")

    monkeypatch.setattr(
        "sglang_omni.profiler.event_recorder_types.snapshot_metadata_value", fail
    )
    metadata = {"name": "before", "count": 12, "ratio": 1.5, "flag": True, "none": None}
    snapshot = snapshot_metadata(metadata)
    metadata["name"] = "after"
    assert snapshot == {
        "name": "before",
        "count": 12,
        "ratio": 1.5,
        "flag": True,
        "none": None,
    }
    assert snapshot is not metadata


def test_scalar_subclasses_and_unsupported_values_use_generic_snapshot() -> None:
    class CustomInteger(int):
        def __str__(self) -> str:
            return "custom"

    class Unsupported:
        def __repr__(self) -> str:
            raise AssertionError("unsupported value must not be formatted")

    value = CustomInteger(7)
    assert snapshot_metadata({"value": value}) == snapshot_metadata(
        UserDict({"value": value})
    )
    with pytest.raises(TypeError, match="unsupported metadata value Unsupported"):
        snapshot_metadata({"value": Unsupported()})
