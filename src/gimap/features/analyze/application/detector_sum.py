"""Save the raw detector sum on screen with its sources, timing and readback record."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from src.gimap.shared.detector_io import load_detector_image, output_frame, write_frame
from src.gimap.shared.reproduction import file_reference

from .models import FrameAnalysis


def confirmed_exposure(analysis):
    meta = analysis.metadata
    if meta.get("exposure_unit_assumed") or meta.get("exposure_count_mismatch"):
        return None
    t = analysis.header_values.get("exposure_time_s")
    return t if t is not None and math.isfinite(t) and t > 0 else None


def _reserve(folder, stem):
    for i in range(1, 10001):
        base = stem if i == 1 else f"{stem}_{i}"
        image = folder / (base + ".tif")
        record = folder / (base + ".json")
        try:
            image.touch(exist_ok=False)
        except FileExistsError:
            continue
        try:
            stream = record.open("x", encoding="utf-8")
        except FileExistsError:
            image.unlink()
            continue
        except OSError:
            image.unlink()
            raise
        return image, record, stream
    raise FileExistsError("Choose another output folder.")


def missing_durations(analysis):
    """Count missing durations and locate the first one in the ordered inputs, starting at one."""
    if confirmed_exposure(analysis) is not None:
        return 0, None
    meta = analysis.metadata
    if meta.get("exposure_unit_assumed") or meta.get("exposure_count_mismatch"):
        return None, None
    times = meta.get("sum_exposures_s") or ()
    if len(times) != 1 + len(analysis.summed_frames):
        return None, None
    bad = [i for i, t in enumerate(times, 1) if t is None or t <= 0 or not math.isfinite(t)]
    return len(bad), bad[0] if bad else None


def sum_metadata(analysis: FrameAnalysis, data: np.ndarray) -> dict:
    """Bind the exposure and frame count to the pixels actually written to a TIFF."""
    n = 1 + len(analysis.summed_frames)
    missing, first = missing_durations(analysis)
    total = confirmed_exposure(analysis)
    digest = hashlib.sha256(np.ascontiguousarray(data, dtype=data.dtype.newbyteorder("<"))).hexdigest()
    return dict(schema=1, frames=n, shape=list(data.shape), dtype=data.dtype.name, pixels_sha256=digest,
                total_exposure_s=total, unconfirmed_exposures=missing, first_unconfirmed_input=first,
                contains_sums=bool(analysis.metadata.get("sum_contains_sums")))


def save_detector_sum(analysis: FrameAnalysis, folder: Path) -> Path:
    if not analysis.summed_frames:
        raise ValueError("Choose a sum of at least two frames.")
    raw = analysis.raw_data if analysis.raw_data is not None else analysis.data
    valid = analysis.raw_valid if analysis.raw_valid is not None else analysis.valid
    meta = analysis.metadata
    frame = output_frame(raw, "tiff", invalid=~valid, stored_dtype=meta.get("stored_dtype", ""))
    data = frame.data
    sources = [(analysis.path, analysis.frame_index), *analysis.summed_frames]
    times = meta.get("sum_exposures_s") or [None] * len(sources)
    total = confirmed_exposure(analysis)
    peak = meta.get("raw_sum_maximum")
    rate = peak / total if peak is not None and total else None
    info = sum_metadata(analysis, data)
    record = dict(gimap_raw_sum=info, pixel_values=frame.record,
                  operation="sum before user masks, corrections and normalization; valid in every source frame",
                  raw_maximum=peak, mean_per_s=rate if rate is not None and math.isfinite(rate) else None,
                  exposure_unit_assumed=bool(meta.get("exposure_unit_assumed")),
                  exposure_count_mismatch=meta.get("exposure_count_mismatch"),
                  exposure_source=meta.get("exposure_source"), dataset=meta.get("dataset_path"),
                  source_files=analysis.frame_files,
                  inputs=[dict(file=str(path), frame=int(idx) + 1, exposure_s=times[i])
                          for i, (path, idx) in enumerate(sources)])
    stem = f"{analysis.path.stem[:48]}_from{analysis.frame_index + 1}_sum{len(sources)}"
    image, sidecar, stream = _reserve(folder, stem)
    try:
        with stream:
            write_frame(image, data, "tiff", {"gimap_raw_sum": info, "record": sidecar.name})
            check = load_detector_image(image)
            if (check.metadata.get("saved_detector_sum") != len(sources)
                    or check.metadata.get("exposure_time_s") != total
                    or not np.array_equal(check.data[valid], data[valid])  # as written (``output_frame``)
                    or np.any(check.mask & valid) or not np.all(check.mask[~valid] | (check.data[~valid] < 0))):
                raise ValueError("Sum verification failed. Check the detector pixels and exposure.")
            record.update(output=file_reference(image), tiff_readback="verified")
            json.dump(record, stream, indent=2, allow_nan=False)
    except Exception:
        image.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)
        raise
    return image
