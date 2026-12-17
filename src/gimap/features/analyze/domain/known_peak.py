"""The sample–detector distance from one peak whose spacing is known.

A peak of the radial I(q) whose d-spacing is known — a reflection of the film or the substrate, or a calibrant on the
sample — fixes the distance when the beam centre, the detector tilt and the wavelength are right. Moving the detector
along the beam keeps every pixel at its place on the detector: for a pixel at the in-plane offset (x, y) from the
direct beam the laboratory ray is (D + a, r, u), with a, r and u fixed by the tilt and (x, y)
(``q_mapping.lab_rays``), so only D changes the pixel's q.

The pixels of the peak are those within one FWHM of its fitted centre q₀ that the radial curve averages (valid, above
the sample horizon in GIWAXS, not filled from the mirror side), each weighted by its net intensity above the fitted
local background. A textured ring is then weighted where it is bright, as the fit of I(q) is. The distance D' is the
one at which their weighted mean q moves by q_known − q₀ (the small offset between that mean and the fitted centre is
kept). q is computed as the reduction computes it (``grazing_q_region``: with the film's refraction when a critical
angle is set; ``transmission_q`` in transmission). The mean falls monotonically with D, so the root is unique (Brent).

σ(D') is the same solution for q₀ ± σ(q₀), half their difference: the precision of the peak position only. An error of
the beam centre, of the tilt or of the wavelength is not included; one ring cannot tell them from the distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import brentq

from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.q_mapping import lab_rays, scattering_vectors, transmission_q

from .models import GIWAXS, TRANSMISSION

WINDOW = 0.15
"""Relative q window around the known position in which a measured peak is taken as that reflection: the distance
would change by about this much (a nominal motor distance is seldom further off)."""
LARGE_CHANGE = 0.10
"""A distance change above this fraction is said as a warning: the wrong reflection or a unit typed wrong."""
OUT_OF_PLANE_CHI = 45.0
"""|χ| below which a pixel counts as out of the sample plane (GIWAXS χ: 0° along the surface normal)."""
MOSTLY_OUT_OF_PLANE = 0.7
"""Share of the peak's net intensity out of the plane above which the peak is called mostly out of plane: there,
refraction shifts q_z and a distance fitted to an uncorrected out-of-plane peak carries that shift."""


@dataclass(frozen=True)
class KnownPeakDistance:
    """The distance at which the measured peak lies at the known q."""

    distance_m: float
    sigma_m: Optional[float]
    """From σ(q₀) alone (centre, tilt and wavelength held fixed); ``None`` when σ(q₀) is not known."""
    previous_m: float
    q_measured: float
    q_measured_err: float
    q_known: float
    pixels: int
    out_of_plane_share: Optional[float] = None
    """Share of the peak's net intensity at |χ| < 45° (GIWAXS); ``None`` in other geometries."""

    @property
    def d_known(self) -> float:
        return 2.0 * math.pi / self.q_known

    @property
    def change(self) -> float:
        """(D' − D) / D."""
        return self.distance_m / self.previous_m - 1.0

    @property
    def large_change(self) -> bool:
        return abs(self.change) > LARGE_CHANGE

    @property
    def mostly_out_of_plane(self) -> bool:
        return self.out_of_plane_share is not None and self.out_of_plane_share > MOSTLY_OUT_OF_PLANE


def candidates(peaks: Sequence, q_known: float, window: float = WINDOW) -> list:
    """The measured peaks within ``window`` (relative) of ``q_known``, nearest first."""
    if not q_known or q_known <= 0:
        return []
    near = [peak for peak in peaks if abs(float(peak.q) / q_known - 1.0) <= window]
    return sorted(near, key=lambda peak: abs(float(peak.q) / q_known - 1.0))


def _pixel_q(geometry: DetectorGeometry, kind: str, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    along, right, up = lab_rays(geometry, x, y)
    if kind == TRANSMISSION:
        return transmission_q(along, right, up, geometry.wavevector_inv_angstrom)[0]
    return scattering_vectors(right, up, along, geometry.incidence_rad, geometry.wavevector_inv_angstrom,
                              critical_rad=geometry.critical_rad, sample_roll_rad=geometry.sample_roll_rad).q


def solve_distance(
    geometry: DetectorGeometry,
    kind: str,
    image: np.ndarray,
    usable: np.ndarray,
    peak,
    q_known: float,
    *,
    q: Optional[np.ndarray] = None,
    chi_deg: Optional[np.ndarray] = None,
) -> KnownPeakDistance:
    """The distance at which ``peak`` (a ``radial_peaks.Peak`` of the radial I(q)) lies at ``q_known`` (Å⁻¹).

    ``usable``: the pixels the radial curve averages; ``q`` and ``chi_deg``: the frame's q map and GIWAXS χ when
    already computed (else q is computed here). ``ValueError`` with the reason when no distance follows."""
    if not q_known or q_known <= 0 or not math.isfinite(q_known):
        raise ValueError("The known spacing must be a positive number.")
    q0, width = float(peak.q), float(peak.fwhm)
    if not (math.isfinite(q0) and math.isfinite(width) and width > 0):
        raise ValueError("The peak has no fitted position and width.")
    rows, columns = image.shape
    if q is None:
        x_all = (np.arange(columns) + 0.5 - geometry.beam_center_x_px) * geometry.pixel_size_x_m
        y_all = (geometry.beam_center_y_px - (np.arange(rows) + 0.5)) * geometry.pixel_size_y_m
        q = _pixel_q(geometry, kind, *np.meshgrid(x_all, y_all))
    inside = usable & np.isfinite(image) & (np.abs(q - q0) <= width)
    row, column = np.nonzero(inside)
    background = float(peak.background) + float(getattr(peak, "slope", 0.0)) * (q[inside] - q0)
    weight = np.clip(image[inside] - background, 0.0, None)
    total = float(weight.sum())
    if row.size == 0 or not total > 0:
        raise ValueError("No pixel of this peak rises above its background.")
    x = (column + 0.5 - geometry.beam_center_x_px) * geometry.pixel_size_x_m
    y = (geometry.beam_center_y_px - (row + 0.5)) * geometry.pixel_size_y_m

    def mean_q(distance: float) -> float:
        return float(np.dot(weight, _pixel_q(replace(geometry, distance_m=distance), kind, x, y)) / total)

    offset = mean_q(geometry.distance_m) - q0

    def distance_for(target: float) -> float:
        low, high = geometry.distance_m / 4.0, geometry.distance_m * 4.0
        goal = target + offset
        if not (mean_q(high) < goal < mean_q(low)):
            raise ValueError("No distance within a factor of four of the present one puts this peak at the known "
                             "spacing.")
        return float(brentq(lambda distance: mean_q(distance) - goal, low, high, xtol=1e-9, rtol=1e-12))

    distance = distance_for(float(q_known))
    error = float(peak.q_err)
    sigma = None
    if math.isfinite(error) and error > 0:
        # A centre at q₀ + e instead of q₀ puts the peak at the known q where the mean reaches q_known − e + offset.
        sigma = abs(distance_for(q_known - error) - distance_for(q_known + error)) / 2.0
    share = None
    if kind == GIWAXS and chi_deg is not None:
        share = float(weight[np.abs(chi_deg[inside]) < OUT_OF_PLANE_CHI].sum() / total)
    return KnownPeakDistance(distance, sigma, float(geometry.distance_m), q0, error, float(q_known), int(row.size),
                             share)


__all__ = ["KnownPeakDistance", "LARGE_CHANGE", "MOSTLY_OUT_OF_PLANE", "OUT_OF_PLANE_CHI", "WINDOW", "candidates",
           "solve_distance"]
