"""JSON-safe XRR JobRunner payload conversion."""

from __future__ import annotations

import base64
from dataclasses import asdict
from pathlib import Path
import zlib

import numpy as np

from ..application import (
    XrrExtractionRequest,
    XrrExtractionResult,
    XrrExtractionSettings,
    XrrPoint,
    XrrSeriesLayout,
    XrrSeriesSpec,
)
from ..domain import SpecularGeometry


def request_to_payload(request: XrrExtractionRequest) -> dict:
    series = asdict(request.series)
    series["source_path"] = str(request.series.source_path)
    return {
        "series": series,
        "geometry": asdict(request.geometry),
        "extraction": asdict(request.extraction),
    }


def request_from_payload(payload: dict) -> XrrExtractionRequest:
    series_values = dict(payload["series"])
    series_values["source_path"] = Path(series_values["source_path"])
    return XrrExtractionRequest(
        series=XrrSeriesSpec(**series_values),
        geometry=SpecularGeometry(**payload["geometry"]),
        extraction=XrrExtractionSettings(**payload["extraction"]),
    )


def point_to_payload(point: XrrPoint) -> dict:
    return asdict(point)


def point_from_payload(payload: dict) -> XrrPoint:
    return XrrPoint(**payload)


def layout_to_payload(layout: XrrSeriesLayout | None) -> dict | None:
    """What a series is stored in, as plain data (templates and their values, file names)."""
    if layout is None:
        return None
    return {
        "files": int(layout.files),
        "frames": int(layout.frames),
        "summary": [layout.summary[0], dict(layout.summary[1])],
        "warnings": [[template, dict(values)] for template, values in layout.warnings],
        "members": [str(member) for member in layout.members],
        "angle_sources": [list(source) for source in layout.angle_sources],
    }


def layout_from_payload(payload: dict | None) -> XrrSeriesLayout | None:
    if not payload:
        return None
    return XrrSeriesLayout(
        files=int(payload["files"]),
        frames=int(payload["frames"]),
        summary=(payload["summary"][0], dict(payload["summary"][1])),
        warnings=tuple((template, dict(values)) for template, values in payload.get("warnings", ())),
        members=tuple(payload.get("members", ())),
        angle_sources=tuple((name, units) for name, units in payload.get("angle_sources", ())),
    )


def result_to_payload(result: XrrExtractionResult) -> dict:
    return {
        "points": [point_to_payload(point) for point in result.points],
        "layout": layout_to_payload(result.layout),
    }


def result_from_payload(payload: dict) -> XrrExtractionResult:
    return XrrExtractionResult(
        tuple(point_from_payload(value) for value in payload.get("points", ())),
        layout_from_payload(payload.get("layout")),
    )


def encode_preview(image: np.ndarray, max_side: int = 360) -> dict:
    values = np.asarray(image, dtype=np.float32)
    stride = max(1, int(np.ceil(max(values.shape) / max_side)))
    sampled = np.ascontiguousarray(values[::stride, ::stride], dtype=np.float32)
    compressed = zlib.compress(sampled.tobytes(), level=1)
    return {
        "shape": [int(value) for value in sampled.shape],
        "full_shape": [int(value) for value in values.shape],
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def decode_preview(payload: dict) -> tuple[np.ndarray, tuple[int, int]]:
    raw = zlib.decompress(base64.b64decode(payload["data"]))
    shape = tuple(int(value) for value in payload["shape"])
    full_shape = tuple(int(value) for value in payload["full_shape"])
    return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy(), full_shape


__all__ = [
    "decode_preview",
    "encode_preview",
    "layout_from_payload",
    "layout_to_payload",
    "point_from_payload",
    "point_to_payload",
    "request_from_payload",
    "request_to_payload",
    "result_from_payload",
    "result_to_payload",
]
