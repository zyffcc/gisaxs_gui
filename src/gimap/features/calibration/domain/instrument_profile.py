"""Turn a calibration result into a reusable instrument profile."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Optional

from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS, format_poni
from src.gimap.shared.geometry.conventions import (
    canonical_from_index_center,
    index_center_from_canonical,
)

from .manual_refinement import geometry_change_is_significant
from .models import CalibrationCandidate, CalibrationResult
from .standard_selection import standard_display_name
from src.gimap.shared.geometry.conventions import size_text
from src.gimap.shared.geometry.poni import POINT_OF_NORMAL_INCIDENCE


ROTATION_NOTE_LIMIT_DEG = 0.05
"""Detector tilt the flat, perpendicular DetectorGeometry cannot represent."""


def calibrated_shape(result: CalibrationResult) -> Optional[tuple[int, int]]:
    shape = (result.metadata or {}).get("image_shape")
    try:
        rows, columns = int(shape[0]), int(shape[1])
    except (TypeError, ValueError, IndexError):
        return None
    return (rows, columns) if rows > 0 and columns > 0 else None


def calibrated_geometry(result: CalibrationResult, *, incidence_deg: float = 0.0) -> DetectorGeometry:
    """Canonical geometry of the selected candidate (numpy index centre → +0.5 px), with its detector tilt."""
    candidate = result.selected_candidate
    center_x, center_y = canonical_from_index_center(candidate.center_x_px, candidate.center_y_px)
    return DetectorGeometry(
        pixel_size_x_m=float(result.pixel_size_x_m),
        pixel_size_y_m=float(result.pixel_size_y_m),
        distance_m=float(candidate.distance_mm) * 1e-3,
        beam_center_x_px=center_x,
        beam_center_y_px=center_y,
        wavelength_angstrom=float(result.wavelength_angstrom),
        incidence_deg=float(incidence_deg),
        rot1_rad=math.radians(candidate.rot1_deg),
        rot2_rad=math.radians(candidate.rot2_deg),
        rot3_rad=math.radians(candidate.rot3_deg),
    )


def profile_name_for(result: CalibrationResult) -> str:
    """Default profile name: detector name and frame size (width × height), e.g. ``PILATUS 2M 1475×1679``."""
    name = " ".join(str(result.detector_name or "").split()) or "Detector"
    shape = calibrated_shape(result)
    return f"{name} {size_text(shape)}" if shape else name


def calibration_source(result: CalibrationResult) -> str:
    candidate = result.selected_candidate
    source = (
        f"calibration {candidate.standard_key} · {result.calibration_timestamp} · "
        f"{result.source_image}"
    )
    if candidate.manually_adjusted:
        source += " · manual geometry, unverified"
    elif candidate.insufficient_support:
        source += " · unverified geometry, insufficient ring support"
    if candidate.distance_sigma_mm is not None and not candidate.insufficient_support:  # the 1σ of the calibration goes wherever the profile is recorded
        source += (f" · 1σ centre ({candidate.center_x_sigma_px:.2g}, {candidate.center_y_sigma_px:.2g}) px, "
                   f"distance {candidate.distance_sigma_mm:.2g} mm ({candidate.uncertainty_method})")
    if candidate.tilt_refined:
        source += f" · tilt rot1 {candidate.rot1_deg:.3f}°, rot2 {candidate.rot2_deg:.3f}°"
        if candidate.rot1_sigma_deg is not None and candidate.rot2_sigma_deg is not None:
            source += f" (1σ {candidate.rot1_sigma_deg:.2g}°, {candidate.rot2_sigma_deg:.2g}°)"
    energy_source = (result.metadata or {}).get("energy_source")
    if energy_source:
        source += f" · energy {energy_source}"
    if abs(float(candidate.detector_rotation_deg)) > ROTATION_NOTE_LIMIT_DEG:
        source += f" · detector rotation {candidate.detector_rotation_deg:.2f}° not modelled"
    return source


DETECTOR_MODEL = ("Detector model: {name} (written as pyFAI's generic Detector with the pixel sizes and frame shape "
                  "below)")
"""A comment of an exported ``.poni``: pyFAI would read a model name in ``Detector:`` with its own pixels and mask."""


UNCERTAINTY = "1σ ({method}): {values}"
"""A comment of an exported ``.poni`` (pyFAI's format has no place for them): the 1σ of the fitted geometry."""
ENERGY = "X-ray energy: {source}; not fitted by the calibration"


def _uncertainty_comment(record: dict) -> tuple:
    """The 1σ of a fitted geometry (``calibration_record``) as one comment; none for a manual or unverified one."""
    if record.get("distance_sigma_mm") is None:
        return ()
    values = [f"distance D {record['distance_sigma_mm']:.2g} mm"]
    centre = record.get("center_sigma_px") or [None, None]
    if None not in centre:
        values.append(f"beam centre x, y {centre[0]:.2g}, {centre[1]:.2g} px")
    tilt = record.get("tilt_sigma_deg") or [None, None]
    if None not in tilt:
        values.append(f"rot1, rot2 {tilt[0]:.2g}°, {tilt[1]:.2g}°")
    return (UNCERTAINTY.format(method=record.get("uncertainty_method") or "fit", values="; ".join(values)),)


def calibration_poni_text(result: CalibrationResult) -> str:
    """The selected geometry as a pyFAI ``.poni`` (``shared/geometry/poni.format_poni``): pixel sizes, frame shape,
    distance, PONI, rot1–rot3 and wavelength; the standard, the image, the 1σ and the energy's source as comments."""
    candidate = result.selected_candidate
    record = calibration_record(result)
    comments = (f"Written by GIMaP from a calibration on {standard_display_name(candidate.standard_key)} of "
                f"{result.source_image}",
                f"Calibration done on {result.calibration_timestamp}",
                POINT_OF_NORMAL_INCIDENCE.format(distance=f"{float(candidate.distance_mm):.2f}"),
                *_uncertainty_comment(record),
                *((ENERGY.format(source=record["energy_source"]),) if record.get("energy_source") else ()))
    name = " ".join(str(result.detector_name or "").split())
    if name and name != "Detector":  # pyFAI's generic detector below keeps the pixel sizes and shape of this frame
        comments += (DETECTOR_MODEL.format(name=name),)
    if candidate.manually_adjusted:
        comments += ("Manual geometry, unverified. The calibration image precedes the adjustment.",)
    elif candidate.insufficient_support:
        comments += (UNVERIFIED_RINGS,)
    return format_poni(calibrated_geometry(result), shape=calibrated_shape(result), comments=comments)


def calibration_record(result: CalibrationResult) -> dict:
    """The calibration a geometry was fitted by, in numbers (``InstrumentProfile.geometry_calibration``): the standard,
    the lines matched (1-based: the orders of silver behenate), the ring-point RMS (px) and the 1σ of the distance (mm),
    the centre (px) and the tilt angles (°), by ``uncertainty_method``; the 1σ and the RMS only for a fitted geometry
    with enough ring support (``None`` for a manual or unverified one, which ``status`` names). ``line_check``: how many
    lines the image integrated with this geometry placed, and their mean and largest |Δq/q| (fitted only);
    ``tilt_effect_relative``: the largest |Δq/q| the fitted tilt makes on the calibration image."""
    candidate = result.selected_candidate
    fitted = not candidate.manually_adjusted and not candidate.insufficient_support
    status = "manual" if candidate.manually_adjusted else "unverified" if candidate.insufficient_support else "fitted"

    def sigma(value):
        return float(value) if fitted and value is not None and math.isfinite(float(value)) else None

    rotations = ([sigma(candidate.rot1_sigma_deg), sigma(candidate.rot2_sigma_deg)] if candidate.tilt_refined
                 else None)
    return {
        "standard": candidate.standard_key, "standard_name": standard_display_name(candidate.standard_key),
        "status": status, "rings": int(candidate.matched_ring_count),
        "lines": sorted(int(ring.theoretical_index) + 1 for ring in candidate.matched_rings),
        "point_rms_px": sigma(candidate.point_rms_px),
        "distance_mm": float(candidate.distance_mm), "distance_sigma_mm": sigma(candidate.distance_sigma_mm),
        "center_sigma_px": [sigma(candidate.center_x_sigma_px), sigma(candidate.center_y_sigma_px)],
        "tilt_sigma_deg": rotations, "uncertainty_method": candidate.uncertainty_method or None if fitted else None,
        "wavelength_A": float(result.wavelength_angstrom),
        "energy_source": (result.metadata or {}).get("energy_source") or None,
        "line_check": _line_summary(candidate.line_check) if fitted else None,
        "tilt_effect_relative": sigma(candidate.tilt_effect) if candidate.tilt_refined else None,
        "date": result.calibration_timestamp, "image": Path(str(result.source_image)).name,
    }


def _line_summary(check: Optional[dict]) -> Optional[dict]:
    """How many lines the line check measured, their mean and largest |Δq/q|, and the q range they span (Å⁻¹): a
    peak beyond it lies where the check says nothing."""
    if not check or not check.get("lines_checked"):
        return None
    q = [float(line["q"]) for line in check.get("lines") or () if line.get("q") is not None]
    return {"lines": int(check["lines_checked"]), "mean_relative": float(check["mean_relative"]),
            "max_relative": float(check["max_relative"]),
            **({"q_min_A^-1": min(q), "q_max_A^-1": max(q)} if q else {})}


def profile_from_calibration(
    result: CalibrationResult, existing: Optional[InstrumentProfile] = None
) -> InstrumentProfile:
    """New profile, or ``existing`` updated in place keeping its sample angle.

    The grazing angle is a property of the measurement, not of the transmission
    calibration, so an updated profile keeps the αi it already had.
    """
    source = calibration_source(result)
    if existing is not None:
        geometry = calibrated_geometry(result, incidence_deg=existing.geometry.incidence_deg)
        updated = existing.updated(geometry.with_sample_roll(existing.geometry.sample_roll_deg), source=source)
        shape = calibrated_shape(result)
        if shape is not None and updated.detector_shape is None:
            updated = replace(updated, detector_shape=shape)
        return replace(updated, geometry_calibration=calibration_record(result))
    return InstrumentProfile(
        name=profile_name_for(result),
        geometry=calibrated_geometry(result),
        detector_name=result.detector_name,
        detector_shape=calibrated_shape(result),
        source=source,
        geometry_calibration=calibration_record(result),
    )


def profile_change_is_significant(
    profile: InstrumentProfile, candidate: CalibrationCandidate
) -> bool:
    """Whether ``candidate`` moves the profile's beam centre > 10 px or its distance > 5 %."""
    geometry = profile.geometry
    center_x, center_y = index_center_from_canonical(
        geometry.beam_center_x_px, geometry.beam_center_y_px
    )
    return geometry_change_is_significant(
        {
            "distance": geometry.distance_m * 1e3,
            "beam_center_x": center_x,
            "beam_center_y": center_y,
        },
        candidate,
    )


__all__ = [
    "calibration_poni_text",
    "calibration_record",
    "calibrated_geometry",
    "calibrated_shape",
    "profile_change_is_significant",
    "profile_from_calibration",
    "profile_name_for",
]
