"""Streaming limits over corrected, unmasked detector pixels in acquisition order."""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import math

from src.gimap.shared.version import __version__ as RELEASE
from .record_values import plain

import numpy as np


@dataclass(frozen=True)
class Extreme:
    value: float
    number: int  # position in the selected frames or sums, starting at one


@dataclass(frozen=True)
class Incomplete:
    number: int
    reason: str = ""


@dataclass(frozen=True, slots=True)
class DetectorStats:
    dtype: str
    summed: bool
    minimum: float | None
    maximum: float | None
    negatives: int
    invalid: int
    hot: int | None
    analysis_valid: int


def _detector_stats(frame, analysis_count):
    data = getattr(frame, "raw_data", None)
    if data is None:
        data = frame.data
    mask = getattr(frame, "raw_valid", None)
    if mask is None:
        mask = frame.valid
    good = np.isfinite(data)
    if mask is not None:
        good &= mask
    values = data[good]
    metadata = getattr(frame, "metadata", None) or {}
    summed = bool(getattr(frame, "summed_frames", ()) or metadata.get("saved_detector_sum"))
    stored = metadata.get("stored_dtype")
    dtype = np.dtype(stored).name if stored and not summed else ""
    return DetectorStats(dtype, summed, float(values.min()) if values.size else None,
                         float(values.max()) if values.size else None, int(np.count_nonzero(values < 0)),
                         data.size - values.size, getattr(getattr(frame, "bad_pixels", None), "hot_count", None),
                         analysis_count)


def _limits(frame):
    good = np.isfinite(frame.data)
    if frame.valid is not None:
        good &= frame.valid
    pixels = frame.data[good]
    if pixels.size:
        # Hash the values actually ranked, while still in memory. A live file may change before export.
        digest = hashlib.sha256(np.asarray(good.shape, dtype="<i8"))
        digest.update(np.packbits(good, bitorder="big"))
        digest.update(np.ascontiguousarray(pixels, dtype=pixels.dtype.newbyteorder("<")))
        return (float(pixels.min()), float(pixels.max())), digest.hexdigest(), pixels.size
    return None


@dataclass(frozen=True, slots=True)
class PixelRow:
    minimum: float
    maximum: float
    exposure: float | None
    rate: float | None
    reason: str
    settings: int
    exposure_counts: tuple[int, int] | None
    pixels_sha256: str
    detector: DetectorStats


@dataclass(frozen=True)
class PixelScan:
    limits: tuple[Extreme, Extreme]
    rows: tuple[PixelRow, ...]
    settings: tuple[str, ...]
    fastest: Extreme | None

    def write(self, stream, requests, cancelled):
        """One row per displayed image. A sum includes the identity of every additional frame."""
        stream.write(f"# GIMaP {RELEASE} detector pixels after masks and corrections. Frame numbers start at 1. Scanned images: {len(self.rows)}.\n")
        stream.write("# Per second = maximum / header exposure in s. A sum uses total exposure. "
                     "No overall rate ranking if any rate is missing.\n")
        for index, value in enumerate(self.settings, 1):
            if cancelled():
                return False
            stream.write(f"# settings {index}: {value}\n")
        stream.write("# detector_*: valid input before analysis masks and corrections, excluding gaps, "
                     "file masks and missing values. A sum is one image. hot_pixels is blank when unchecked. "
                     "minimum, maximum, rates and pixels_sha256 use analysis pixels.\n")
        table = csv.writer(stream)
        table.writerow(["image", "source", "frame", "additional_frames", "settings", "minimum", "maximum",
                        "header_exposure_s", "maximum_per_s", "rate_unavailable", "detector_dtype",
                        "detector_is_sum", "detector_minimum", "detector_maximum", "detector_negatives",
                        "detector_invalid", "hot_pixels", "analysis_valid", "pixels_sha256"])
        for n, (row, req) in enumerate(zip(self.rows, requests, strict=True), 1):
            if cancelled():
                return False
            stats = row.detector
            extra = [(str(path), int(i) + 1) for path, i in req.summed_frames]
            table.writerow([n, str(req.path), req.frame_index + 1, json.dumps(extra), row.settings, row.minimum,
                            row.maximum, row.exposure, row.rate, row.reason, stats.dtype, int(stats.summed),
                            stats.minimum, stats.maximum, stats.negatives, stats.invalid, stats.hot,
                            stats.analysis_valid, row.pixels_sha256])
        return True


def _row(frame, limits, digest, valid_count, settings):
    metadata = getattr(frame, "metadata", None) or {}
    exposure = (getattr(frame, "header_values", None) or {}).get("exposure_time_s")
    normalisation = getattr(frame, "normalisation", None)
    counts = metadata.get("exposure_count_mismatch")
    config = dict(exposure_count_mismatch=counts, corrections=getattr(frame, "corrections", None), geometry=getattr(frame, "geometry", None),
                  technique=getattr(frame, "kind", None), normalisation=normalisation,
                  shape=frame.data.shape, pixel_dtype=frame.data.dtype.name, dataset=metadata.get("dataset_path"),
                  exposure_source=metadata.get("exposure_source"), exposure_unit=metadata.get("exposure_input_unit"),
                  additional_exposure_headers=metadata.get("additional_exposure_headers"),
                  exposure_unit_assumed=bool(metadata.get("exposure_unit_assumed")))
    key = json.dumps(plain(config), allow_nan=False, separators=(",", ":"))
    index = settings.setdefault(key, len(settings) + 1)
    rate = None
    reason = ""
    if normalisation is not None:
        reason = "normalisation_active"
    elif counts:
        reason = "exposure_count_mismatch"
    elif metadata.get("exposure_unit_assumed"):
        reason = "exposure_unit_missing"
    elif exposure is None or not math.isfinite(exposure) or exposure <= 0:
        reason = "exposure_missing_or_invalid"
    else:
        candidate = limits[1] / exposure
        if math.isfinite(candidate):
            rate = candidate
        else:
            reason = "nonfinite_rate"
    return PixelRow(*limits, exposure, rate, reason, index, counts, digest, _detector_stats(frame, valid_count))


def scan_range(requests, read, cancelled, progress):
    result = scan_pixels(requests, read, cancelled, progress)
    return result.limits if isinstance(result, PixelScan) else result


def scan_pixels(requests, read, cancelled, progress):
    """Reuse detector processing and release each frame before reading another. First tie wins."""
    low = high = fastest = None
    rows, settings = [], {}
    for number, request in enumerate(requests, 1):
        if cancelled():
            return None
        try:
            frame = read(request)
            measured = _limits(frame)
            if measured is not None:
                limits, digest, valid_count = measured
                row = _row(frame, limits, digest, valid_count, settings)
            del frame
        except (ValueError, OSError, RuntimeError, IndexError) as exc:
            return Incomplete(number, str(exc) or type(exc).__name__)
        if measured is None:
            return Incomplete(number)
        rows.append(row)
        if row.rate is not None and (fastest is None or row.rate > fastest.value):
            fastest = Extreme(row.rate, number)
        a, b = limits
        if low is None or a < low.value:
            low = Extreme(a, number)
        if high is None or b > high.value:
            high = Extreme(b, number)
        progress(number)
    if low is None or cancelled():
        return None
    if any(row.rate is None for row in rows):
        fastest = None
    return PixelScan((low, high), tuple(rows), tuple(settings), fastest)
