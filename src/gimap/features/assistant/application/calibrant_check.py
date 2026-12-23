"""A frame of a calibration standard fitted as powder rings: its rings checked against the standard's lines.

A frame whose file name names a standard (AgBH, LaB₆, CeO₂, …: ``standard_from_name``) and whose rings the run fits
(``powder_procedure``) tells whether the geometry in use belongs to this image. The fitted positions are judged
against the standard's lines (from the Calibration feature: ``GeometryCalibrator.standard_lines``) at one common factor
(``shared/calibrant_offset``); a median offset beyond ``CALIBRANT_TOLERANCE`` is a point to check that names the
distance the rings ask for, since a geometry from another set-up most often differs in its distance (Physics and
Methods 6.13).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from src.gimap.shared.calibrant_offset import (CALIBRANT_TOLERANCE, MIN_RINGS, common_offset, judge_rings,
                                               matching_distance)

from ..domain import standard_from_name

CALIBRANT_ITEM = "calibrant check"

AGREES = "{count} fitted rings of {standard} within {spread} % of its lines (median {offset} %)"
AGREES_WHY = ("the file name names the standard, so its fitted rings check the geometry in use: a geometry made on "
              "this image puts them within about 0.1 % of their q")
OFF = ("The file name names {standard}. If this is an image of it, its rings lie {offset} % from the standard's lines "
       "with the geometry in use ({count} rings, each within {spread} % of that offset), so the geometry was not made "
       "on this image: its distance, {distance} mm, would be about {matching} mm for these rings.")
OFF_HINT = ("Calibrate on this image: Calibrate… in Analyze's Geometry step (or Tools ▸ Geometry Calibration), then "
            "run again. Keep the other geometry only if this image is not the standard its name says: a sample of the "
            "same material, such as nanoparticles or a film, can lie off the standard's lines.")
NOT_PAIRED = ("fewer than {count} fitted rings pair with the lines of {standard} at one common factor: the geometry is "
              "not checked against it")


def check_calibrant(pipeline, positions: Sequence[float]) -> Optional[dict]:
    """Check the geometry in use against the standard the frame's file name names (``None``: no standard named, or
    no line list): a decision when the rings sit on the lines, a point to check when they are offset; the record
    (``standard``, ``count``, ``offset``, ``spread``, ``ok``, ``matching_distance_mm``) for the report."""
    status = pipeline.catalog.results.status or {}
    frame = getattr(pipeline, "_start_path", None) or status.get("path") or ""
    key = standard_from_name(Path(str(frame)).name)
    calibrator = getattr(pipeline.catalog, "calibrator", None)
    lines_of = getattr(calibrator, "standard_lines", None)
    if key is None or lines_of is None:
        return None
    lines = [float(value) for value in lines_of(key) or ()]
    if not lines:
        return None
    standard = (calibrator.standards() or {}).get(key, key)
    geometry = status.get("geometry") or {}
    distance = float(geometry.get("distance_mm") or 0.0)
    record = {"standard": standard, **judge_rings(positions, lines, distance_mm=distance,
                                                   wavelength_a=geometry.get("wavelength_A"))}
    if record["ok"] is None:
        pipeline._decide(CALIBRANT_ITEM, "not checked", NOT_PAIRED.format(count=MIN_RINGS, standard=standard))
        return record
    percent = {"offset": f"{100 * record['offset']:+.2f}", "spread": f"{100 * record['spread']:.2f}"}
    if record["ok"]:
        pipeline._decide(CALIBRANT_ITEM, AGREES.format(count=record["count"], standard=standard,
                                                      spread=f"{100 * record['largest']:.2f}",
                                                      offset=percent["offset"]), AGREES_WHY)
        return record
    pipeline._attention(CALIBRANT_ITEM, OFF.format(
        standard=standard, count=record["count"], **percent, distance=f"{distance:.1f}",
        matching=f"{record.get('matching_distance_mm', distance):.1f}"), "calibration",
        OFF_HINT)
    return record


__all__ = ["AGREES", "CALIBRANT_ITEM", "CALIBRANT_TOLERANCE", "NOT_PAIRED", "OFF", "OFF_HINT", "check_calibrant",
           "common_offset", "matching_distance"]
