# SPDX-License-Identifier: Apache-2.0
"""CPU streaming inference for p99lab turn-1-mini."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from onnxruntime import ExecutionMode, InferenceSession, SessionOptions

P99_MINI_MODEL_REPO = "p99lab/turn-1-mini"
P99_MINI_MODEL_REVISION = "d548240397d5449901559eb09f87cdfcad70420e"
P99_MINI_MODEL_FILENAME = "onnx/turn-1-mini.step.onnx"
P99_MINI_MODEL_SHA256 = (
    "e747b182d685c7db489a3ea2e12bdcd65bac506fcddec00ed3cd0bf9f209fd11"
)
P99_MINI_STEP_SAMPLES = 2560
P99_MINI_STEP_PROBABILITY_COUNT = 8
P99_MINI_END_OF_TURN_THRESHOLD = 0.36  # P12B Mini Latest threshold.
P99_MINI_STATE_SHAPES = {
    "state_audio": (1, 304),
    "state_conv1": (1, 80, 2),
    "state_conv2": (1, 256, 2),
    "state_k": (6, 4, 60, 64),
    "state_v": (6, 4, 60, 64),
    "state_k_valid": (60,),
    "state_h6": (60, 256),
}


class P99MiniModel:
    """One immutable CPU session that creates isolated recurrent streams."""

    def __init__(self, session: InferenceSession) -> None:
        self.session: InferenceSession = session
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        input_by_name = {
            input_argument.name: input_argument for input_argument in inputs
        }
        output_by_name = {
            output_argument.name: output_argument for output_argument in outputs
        }
        expected_input_names = {"audio", *P99_MINI_STATE_SHAPES}
        expected_output_names = {
            "probs",
            *(f"new_{state_name}" for state_name in P99_MINI_STATE_SHAPES),
        }
        if (
            len(input_by_name) != len(inputs)
            or set(input_by_name) != expected_input_names
            or len(output_by_name) != len(outputs)
            or set(output_by_name) != expected_output_names
        ):
            raise RuntimeError("Unexpected p99 Mini ONNX input or output names")
        else:
            pass
        if session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("p99 Mini must use CPUExecutionProvider")
        else:
            pass
        if input_by_name["audio"].shape != [1, P99_MINI_STEP_SAMPLES]:
            raise RuntimeError("Unexpected p99 Mini audio input shape")
        else:
            pass
        if input_by_name["audio"].type != "tensor(float)":
            raise RuntimeError("Unexpected p99 Mini audio input type")
        else:
            pass
        if output_by_name["probs"].shape != [P99_MINI_STEP_PROBABILITY_COUNT]:
            raise RuntimeError("Unexpected p99 Mini probability output shape")
        else:
            pass
        if output_by_name["probs"].type != "tensor(float)":
            raise RuntimeError("Unexpected p99 Mini probability output type")
        else:
            pass
        for state_name, expected_shape in P99_MINI_STATE_SHAPES.items():
            input_argument = input_by_name[state_name]
            output_argument = output_by_name[f"new_{state_name}"]
            if input_argument.shape != list(expected_shape):
                raise RuntimeError(f"Unexpected p99 Mini shape for {state_name}")
            else:
                pass
            if output_argument.shape != list(expected_shape):
                raise RuntimeError(f"Unexpected p99 Mini shape for new_{state_name}")
            else:
                pass
            if input_argument.type != "tensor(float)":
                raise RuntimeError(f"Unexpected p99 Mini type for {state_name}")
            else:
                pass
            if output_argument.type != "tensor(float)":
                raise RuntimeError(f"Unexpected p99 Mini type for new_{state_name}")
            else:
                pass
        self.state_shapes: dict[str, tuple[int, ...]] = {
            state_name: tuple(input_by_name[state_name].shape)
            for state_name in P99_MINI_STATE_SHAPES
        }
        self.output_names: list[str] = [
            output_argument.name for output_argument in outputs
        ]

    @classmethod
    def load(cls, model_path: str | None = None) -> P99MiniModel:
        resolved_path = resolve_model_path(model_path)
        verify_checksum(resolved_path)
        options = SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ExecutionMode.ORT_SEQUENTIAL
        session = InferenceSession(
            str(resolved_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        return cls(session)

    def new_stream(self, start_sample_index: int) -> P99MiniStream:
        return P99MiniStream(self, start_sample_index)


class P99MiniStream:
    """One turn's PCM buffer, recurrent state, and latest causal score."""

    def __init__(self, model: P99MiniModel, start_sample_index: int) -> None:
        self.model: P99MiniModel = model
        self.start_sample_index = start_sample_index
        self.cursor_sample_index = start_sample_index
        self.processed_audio_sample_count = 0
        self.pending_audio_samples = np.empty(0, dtype=np.float32)
        self.state_inputs: dict[str, np.ndarray] = {
            state_name: np.zeros(shape, dtype=np.float32)
            for state_name, shape in model.state_shapes.items()
        }
        self.score: float | None = None
        self.score_sample_index: int | None = None

    def push(self, start_sample_index: int, pcm16: bytes) -> None:
        if start_sample_index != self.cursor_sample_index:
            raise ValueError("p99 Mini PCM must be contiguous within a turn")
        else:
            pass
        if len(pcm16) % 2:
            raise ValueError("p99 Mini PCM must contain whole 16-bit samples")
        else:
            pass
        audio_samples = np.frombuffer(pcm16, dtype="<i2").astype(np.float32) / 32768.0
        self.cursor_sample_index += audio_samples.size
        input_sample_offset = 0
        if self.pending_audio_samples.size:
            samples_needed = P99_MINI_STEP_SAMPLES - self.pending_audio_samples.size
            if audio_samples.size < samples_needed:
                self.pending_audio_samples = np.concatenate(
                    (self.pending_audio_samples, audio_samples)
                )
                return
            else:
                pass
            audio_step_samples = np.concatenate(
                (
                    self.pending_audio_samples,
                    audio_samples[:samples_needed],
                )
            )
            self.pending_audio_samples = np.empty(0, dtype=np.float32)
            self.run_step(audio_step_samples)
            input_sample_offset = samples_needed
        else:
            pass
        while input_sample_offset + P99_MINI_STEP_SAMPLES <= audio_samples.size:
            audio_step_samples = audio_samples[
                input_sample_offset : input_sample_offset + P99_MINI_STEP_SAMPLES
            ]
            self.run_step(audio_step_samples)
            input_sample_offset += P99_MINI_STEP_SAMPLES
        self.pending_audio_samples = audio_samples[input_sample_offset:].copy()

    def run_step(self, audio_step_samples: np.ndarray) -> None:
        feed = {
            **self.state_inputs,
            "audio": audio_step_samples.reshape(1, P99_MINI_STEP_SAMPLES),
        }
        output_values = self.model.session.run(self.model.output_names, feed)
        outputs = dict(zip(self.model.output_names, output_values, strict=True))
        self.state_inputs = {
            state_name: outputs[f"new_{state_name}"] for state_name in self.state_inputs
        }
        probabilities = np.asarray(outputs["probs"], dtype=np.float32).reshape(-1)
        if probabilities.size != P99_MINI_STEP_PROBABILITY_COUNT:
            raise RuntimeError("Unexpected p99 Mini probability count")
        else:
            pass
        score = float(probabilities[-1])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise RuntimeError(f"p99 Mini returned invalid probability: {score}")
        else:
            pass
        self.processed_audio_sample_count += P99_MINI_STEP_SAMPLES
        self.score = score
        self.score_sample_index = (
            self.start_sample_index + self.processed_audio_sample_count
        )


def resolve_model_path(model_path: str | None) -> Path:
    """Resolve the pinned model, a local file or directory, or a Hub repository."""
    if model_path is None:
        return Path(
            hf_hub_download(
                repo_id=P99_MINI_MODEL_REPO,
                filename=P99_MINI_MODEL_FILENAME,
                revision=P99_MINI_MODEL_REVISION,
            )
        )
    else:
        pass
    candidate_path = Path(model_path).expanduser()
    if candidate_path.is_dir():
        candidate_path = candidate_path / P99_MINI_MODEL_FILENAME
    elif candidate_path.is_file():
        pass
    elif model_path.count("/") == 1:
        revision = (
            P99_MINI_MODEL_REVISION if model_path == P99_MINI_MODEL_REPO else None
        )
        candidate_path = Path(
            hf_hub_download(
                repo_id=model_path,
                filename=P99_MINI_MODEL_FILENAME,
                revision=revision,
            )
        )
    else:
        raise FileNotFoundError(f"p99 Mini model not found at {candidate_path}")
    if not candidate_path.is_file():
        raise FileNotFoundError(f"p99 Mini model not found at {candidate_path}")
    else:
        pass
    return candidate_path


def verify_checksum(model_path: Path) -> None:
    digest = hashlib.sha256()
    with model_path.open("rb") as model_file:
        for file_chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(file_chunk)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != P99_MINI_MODEL_SHA256:
        raise ValueError(
            f"p99 Mini checksum mismatch for {model_path}: expected "
            f"{P99_MINI_MODEL_SHA256}, got {actual_sha256}"
        )
    else:
        pass
