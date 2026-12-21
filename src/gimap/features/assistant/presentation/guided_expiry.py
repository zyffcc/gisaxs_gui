"""What changed since the automatic analysis ran, so that "Previous results expired" can say it.

The snapshot is the Analyze workbench's ``analysis_inputs()``: the request, the geometry and the calibration's
reference. A part named here is a field of the request that differs, or the geometry, or the calibration."""

from __future__ import annotations

import dataclasses
from typing import Any

PARTS = {
    "path": "the frame", "frame_index": "the frame", "summed_frames": "the frame",
    "mode": "the measurement type",
    "profile_name": "the calibration", "batch_poni": "the calibration", "calibration": "the calibration",
    "distance_m": "the geometry", "beam_center": "the geometry", "use_header_center": "the geometry",
    "beam_center_shape": "the geometry", "forced_shapes": "the geometry", "geometry": "the geometry",
    "incidence_deg": "αi", "incidence_from_names": "αi",
    "gisaxs": "the cuts", "giwaxs": "the cuts", "series_cut": "the cuts",
    "corrections": "Mask & corrections",
    "sample_roll_deg": "the sample roll", "sample_roll_measurement": "the sample roll",
    "yoneda_critical_deg": "the film's critical angle", "yoneda_material": "the film's critical angle",
    "log_monitor": "the normalisation",
}
"""The words for each part (English; ``zh_guided_inputs`` translates them)."""


def _differs(before: Any, after: Any) -> bool:
    try:
        return not bool(before == after)
    except (TypeError, ValueError):  # (arrays: no single truth value)
        return True


def changed_parts(before, after) -> list[str]:
    """The parts of the inputs that differ between two snapshots, in words, each once (empty: none named)."""
    if not (isinstance(before, tuple) and isinstance(after, tuple) and len(before) == len(after) == 3):
        return []
    (request, geometry, reference), (request_now, geometry_now, reference_now) = before, after
    names = []
    if dataclasses.is_dataclass(request) and type(request) is type(request_now):
        names += [field.name for field in dataclasses.fields(request)
                  if _differs(getattr(request, field.name), getattr(request_now, field.name))]
    if _differs(geometry, geometry_now):
        names.append("geometry")
    if _differs(reference, reference_now):
        names.append("calibration")
    return list(dict.fromkeys(PARTS[name] for name in names if name in PARTS))


__all__ = ["PARTS", "changed_parts"]
