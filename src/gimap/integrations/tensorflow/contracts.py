"""What a TensorFlow model is asked and what it answers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


@dataclass(frozen=True)
class ModelRuntimeInfo:
    artifact_path: Path
    runtime_name: str
    runtime_version: str = ""
    input_names: tuple[str, ...] = ()
    output_names: tuple[str, ...] = ()
    input_shape: tuple[Any, ...] | None = None
    output_shape: tuple[Any, ...] | None = None


@dataclass(frozen=True)
class PredictionRequest:
    model_path: Path
    inputs: Any
    allow_unsafe_lambda: bool = False
    precision_policy: str | None = None
    timeout_seconds: float | None = None


@dataclass(frozen=True)
class PredictionResult:
    outputs: Any
    runtime: ModelRuntimeInfo | None = None


class Predictor(Protocol):
    def inspect(self, model_path: Path, allow_unsafe_lambda: bool = False) -> ModelRuntimeInfo: ...

    def predict(self, request: PredictionRequest) -> PredictionResult: ...


__all__ = ["ModelRuntimeInfo", "PredictionRequest", "PredictionResult", "Predictor"]
