"""Reduce the frames of an in-situ series with reference-peak corrections."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional

import numpy as np

from ..domain import (
    GIWAXS,
    SeriesCorrection,
    aligned_distance,
    fit_reference_peak,
    normalization_factor,
    q_from_two_theta,
)
from .models import AnalysisRequest, FrameAnalysis

FRAME_PEAKS_SHOWN = 6
"""At most this many peaks of the frame on screen are offered as the reference peak (the most significant)."""

ALIGN_ITERATIONS = 3
ALIGN_TOLERANCE = 1e-6


def _radial_q(analysis: FrameAnalysis) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """q, I and σ of the frame's I(q)."""
    radial = analysis.reduction.curve("radial") if analysis.reduction is not None else None
    if radial is None or radial.is_empty:
        raise ValueError("The frame has no I(q) to find the reference peak in.")
    x = radial.x
    if analysis.reduction is not None and radial.x_label.startswith("2θ"):
        x = q_from_two_theta(x, analysis.geometry.wavelength_angstrom)
    return x, radial.intensity, getattr(radial, "sigma", None)


def _reference(analysis: FrameAnalysis, series: SeriesCorrection):
    q, intensity, sigma = _radial_q(analysis)
    return fit_reference_peak(q, intensity, series.reference_q, series.half_width, sigma)


def scaled(analysis: FrameAnalysis, factor: float) -> FrameAnalysis:
    """Every intensity of the reduction multiplied by ``factor`` (q axes unchanged)."""
    reduction = analysis.reduction
    calibrated = analysis.calibrated_curve_unit is not None
    curves = tuple(
        replace(curve, intensity=curve.intensity * factor, sigma=curve.sigma * factor,
                y_label="I (relative)" if calibrated else curve.y_label)
        for curve in reduction.curves
    )
    rsm = reduction.reciprocal_space_map
    if rsm is not None:
        rsm = replace(rsm, image=rsm.image * np.float32(factor))
    return replace(analysis, reference_peak_scale=float(factor),
                   reduction=replace(reduction, curves=curves, reciprocal_space_map=rsm))


class CorrectSeriesFrame:
    """One frame of a series: align the distance, then normalise, as requested."""

    def __init__(self, analyze_frame):
        self.analyze = analyze_frame

    def __call__(
        self,
        request: AnalysisRequest,
        series: SeriesCorrection,
        *,
        factor: Optional[float] = None,
    ) -> tuple[FrameAnalysis, dict[str, Any]]:
        analysis = self.analyze(request)
        if series.is_identity:
            return analysis, {}
        if analysis.reduction is None or analysis.kind != GIWAXS:
            raise ValueError("Reference-peak corrections need a GIWAXS frame with a geometry.")
        info: dict[str, Any] = {"reference_q": series.reference_q}
        fit = None
        if series.align_distance:
            distance = analysis.geometry.distance_m
            wavelength = analysis.geometry.wavelength_angstrom
            for _ in range(ALIGN_ITERATIONS):
                fit = _reference(analysis, series)
                info.setdefault("reference_peak_q_found", fit.center)  # where it was before the alignment
                new_distance = aligned_distance(distance, fit.center, series.reference_q, wavelength)
                if abs(new_distance - distance) / distance < ALIGN_TOLERANCE:
                    break  # (the peak is there: the frame as reduced stands)
                distance = new_distance
                analysis = self.analyze(replace(request, distance_m=distance), loaded=analysis)
                fit = None
            fit = fit or _reference(analysis, series)
            info["aligned_distance_m"] = distance
        if series.normalize:
            if factor is None or series.per_frame:
                fit = fit or _reference(analysis, series)
                factor = normalization_factor(fit.height, series.target_intensity)
            analysis = scaled(analysis, factor)
            info["normalization_factor"] = factor
        if fit is not None:  # the peak as the corrected frame has it (before the factor)
            info.update(reference_peak_q=fit.center, reference_peak_q_err=fit.center_err,
                        reference_peak_fwhm=fit.fwhm, reference_peak_height=fit.height)
        return analysis, info


def reference_on_frame(
    analysis: Optional[FrameAnalysis], target: float, half_width: float, *, peaks: Optional[tuple] = None,
) -> tuple[Optional[float], tuple[float, ...]]:
    """Batch Export's check of the reference peak on the frame on screen: the fitted centre within ``target ±
    half_width`` (``None``: no significant peak there, so the corrections would stop at this frame) and the q of the
    frame's most significant peaks (to offer instead), ascending — ``peaks`` when given (an earlier call's). ``(None,
    ())`` without a GIWAXS I(q)."""
    from src.gimap.shared.profiles import Profile
    from src.gimap.shared.radial_peaks import find_peaks

    try:
        q, intensity, sigma = _radial_q(analysis) if analysis is not None and analysis.kind == GIWAXS else (None,) * 3
    except ValueError:
        return None, ()
    if q is None:
        return None, ()
    try:
        found: Optional[float] = fit_reference_peak(q, intensity, target, half_width, sigma).center
    except ValueError:
        found = None
    if peaks is not None:
        return found, tuple(peaks)
    try:
        listed = [peak for peak in find_peaks(Profile.of(q, intensity, sigma)).peaks  # (halos, spikes: no reference)
                  if not {"fit_failed", "spike", "broad", "at_edge"} & set(peak.flags)]
    except (ValueError, RuntimeError):
        listed = []
    strongest = sorted(listed, key=lambda peak: -peak.snr)[:FRAME_PEAKS_SHOWN]
    return found, tuple(sorted(float(peak.q) for peak in strongest))


__all__ = ["CorrectSeriesFrame", "FRAME_PEAKS_SHOWN", "reference_on_frame", "scaled"]
