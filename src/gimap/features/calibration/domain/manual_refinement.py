"""Pure/manual calibration candidate refinement rules."""

from __future__ import annotations

import copy

from .models import MANUAL_REFINEMENT_WARNING, CalibrationCandidate, CalibrationResult


def _adjust(candidate: CalibrationCandidate, x: float, y: float, distance: float) -> None:
    if (x, y, distance) == (candidate.center_x_px, candidate.center_y_px, candidate.distance_mm):
        return
    if not candidate.manually_adjusted:
        # Keep the fitted solution separate from the edited geometry in the exported record.
        candidate._prior_fit = candidate.to_dict()
        candidate._prior_fit["point_rms_px"] = candidate.point_rms_px
        candidate._prior_fit["initial_point_rms_px"] = candidate.initial_point_rms_px
        candidate.warnings = [MANUAL_REFINEMENT_WARNING, *candidate.warnings]
    candidate.center_x_px, candidate.center_y_px, candidate.distance_mm = x, y, distance
    candidate.invalidate_matches()


def preview_manual_candidate(
    candidate: CalibrationCandidate,
    *,
    enabled: bool,
    center_x_px: float,
    center_y_px: float,
    distance_mm: float,
) -> CalibrationCandidate:
    preview = copy.deepcopy(candidate)
    if enabled:
        _adjust(preview, center_x_px, center_y_px, distance_mm)
    return preview


def commit_manual_refinement(
    result: CalibrationResult,
    *,
    enabled: bool,
    center_x_px: float,
    center_y_px: float,
    distance_mm: float,
) -> CalibrationCandidate:
    candidate = result.selected_candidate
    if enabled:
        row = result.selected_index()
        if row is not None and result.candidates[row] is not candidate:
            _adjust(result.candidates[row], center_x_px, center_y_px, distance_mm)
        _adjust(candidate, center_x_px, center_y_px, distance_mm)
    return candidate


def select_calibration_candidate(
    result: CalibrationResult,
    index: int,
) -> CalibrationCandidate:
    candidate = result.candidates[index]
    result.selected_candidate = candidate
    return candidate


def geometry_change_is_significant(
    current_geometry: dict[str, float],
    candidate: CalibrationCandidate,
) -> bool:
    current_distance = current_geometry["distance"]
    current_x = current_geometry["beam_center_x"]
    current_y = current_geometry["beam_center_y"]
    return (
        abs(current_distance - candidate.distance_mm)
        / max(abs(current_distance), 1.0)
        > 0.05
        or abs(current_x - candidate.center_x_px) > 10.0
        or abs(current_y - candidate.center_y_px) > 10.0
    )
