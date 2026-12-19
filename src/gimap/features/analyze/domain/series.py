"""Corrections across an in-situ series, keyed to a reference diffraction peak.

During a heating or drying run the sample height (and therefore the
sample–detector distance) and the incident flux drift.  A peak that does not
change — a substrate or internal standard reflection — measures both: its q
position gives the distance, its height the flux.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .peak_fit import GAUSSIAN, PeakFit, fit_peak

NO_REFERENCE = "No reference peak within {q:.4g} ± {half:.4g} Å⁻¹: {why}."


@dataclass(frozen=True)
class SeriesCorrection:
    reference_q: float = 2.132
    """q of the reference peak (Å⁻¹)."""
    half_width: float = 0.035
    """The peak is searched within reference_q ± half_width."""
    align_distance: bool = False
    """Scale the detector distance of each frame so the peak sits at reference_q."""
    normalize: bool = False
    """Scale intensities so the peak has ``target_intensity``."""
    target_intensity: float = 1.0
    per_frame: bool = False
    """Normalise every frame to its own peak (``False``: the first frame's factor for all)."""

    @property
    def is_identity(self) -> bool:
        return not (self.align_distance or self.normalize)


def fit_reference_peak(
    q: np.ndarray, intensity: np.ndarray, target: float, half_width: float, sigma: Optional[np.ndarray] = None,
) -> PeakFit:
    """The reference peak: a Gaussian on a straight background fitted to the points within ``target ± half_width``
    (``fit_peak``, the points' σ as weights). Its centre, not the highest bin, is the position, so an aligned distance
    is not tied to the bin grid; its height above the background measures the flux, so a background that changes
    during the run (the film's diffuse scattering) does not enter it. ``ValueError`` when the window holds no data or
    no significant peak."""
    q = np.asarray(q, dtype=float)
    values = np.asarray(intensity, dtype=float)
    low, high = float(target) - float(half_width), float(target) + float(half_width)
    if not (np.isfinite(q) & np.isfinite(values) & (q >= low) & (q <= high)).any():
        raise ValueError(f"No data within {target:.4g} ± {half_width:.4g} Å⁻¹ for the reference peak.")
    fit = fit_peak(q, values, sigma, (low, high), profile=GAUSSIAN)
    if not fit.ok:
        raise ValueError(NO_REFERENCE.format(q=target, half=half_width, why=fit.message))
    return fit


def locate_reference_peak(
    q: np.ndarray, intensity: np.ndarray, target: float, half_width: float, sigma: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """``(q, height above the background)`` of the reference peak (``fit_reference_peak``)."""
    fit = fit_reference_peak(q, intensity, target, half_width, sigma)
    return fit.center, fit.height


def aligned_distance(
    distance_m: float, observed_q: float, target_q: float, wavelength_angstrom: Optional[float] = None,
) -> float:
    """Distance that moves a peak seen at ``observed_q`` to ``target_q``. On a flat detector at right angles to the
    beam the peak keeps its radius R = L tan 2θ, so L′ = L tan 2θ_obs / tan 2θ_ref with sin θ = qλ / 4π; without the
    wavelength (or beyond 2θ = 90°), the small-angle L′ = L q_obs / q_ref. A tilted detector makes either approximate:
    the caller re-reduces the frame and repeats."""
    if distance_m <= 0 or observed_q <= 0 or target_q <= 0:
        raise ValueError("Distance and peak positions must be positive.")
    if wavelength_angstrom is not None and wavelength_angstrom > 0:
        sines = [float(value) * float(wavelength_angstrom) / (4.0 * math.pi) for value in (observed_q, target_q)]
        if all(0.0 < value < math.sqrt(0.5) for value in sines):  # 2θ below 90°
            observed, target = (math.tan(2.0 * math.asin(value)) for value in sines)
            return float(distance_m) * observed / target
    return float(distance_m) * float(observed_q) / float(target_q)


def normalization_factor(peak_intensity: float, target_intensity: float = 1.0) -> float:
    if not (np.isfinite(peak_intensity) and peak_intensity > 0 and target_intensity > 0):
        raise ValueError("The reference peak must have a positive intensity to normalise.")
    return float(target_intensity) / float(peak_intensity)


__all__ = [
    "SeriesCorrection",
    "NO_REFERENCE",
    "aligned_distance",
    "fit_reference_peak",
    "locate_reference_peak",
    "normalization_factor",
]
