"""Crystallite size (coherence length) from a peak width with the Scherrer equation.

In q: L = 2πK / Δq, with Δq the FWHM in Å⁻¹ after removing the instrumental
width (Gaussian convolution: Δq² = FWHM² − FWHM_instr²).  Without an
instrumental width the result is a lower bound: in GIWAXS the beam footprint,
sample–detector distance and pixel size broaden every peak, and strain or
paracrystalline disorder broaden them too.

The footprint (Smilgies, 2009): a sample lit over a length along the beam is an extended source. A scatterer
x mm along the beam moves a ring by Δ(2θ) = x sin 2θ / R on the detector, R the sample–pixel distance, in every
direction around the ring; for a detector normal to the beam at distance D (R = D / cos 2θ) that is
Δq = k cos θ sin 2θ cos 2θ · x / D per mm. ``broadening_kernel`` gives the footprint (convolved with a
Gaussian instrument width) as a kernel in q: a peak fitted as its intrinsic shape convolved with it has the
intrinsic width (quadrature subtraction is wrong for a footprint cut by the sample's length, a box).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .radial_peaks import BROAD_RELATIVE_WIDTH

DEFAULT_SHAPE_FACTOR = 0.9
NO_WIDTH = "No peak width is available for this peak."
BROAD_HALO = ("The peak is a broad halo (FWHM {fwhm} Å⁻¹ = {share} of its q): amorphous or liquid-like order, not "
              "crystallites. Its correlation length 2π/FWHM ≈ {length} nm is not a crystal size.")
LATERAL_HALO = ("The peak is broad (FWHM {fwhm} Å⁻¹ = {share} of its q), as the correlation peak of particles or "
                "domains on a surface is: its width is the spread of their distances, not a size. 2π/FWHM ≈ {length} "
                "nm is about the length over which their positions stay correlated. A falling form factor moves so "
                "broad a peak to lower q, so 2π/q is an in-plane length scale, typically larger than their mean centre "
                "distance (a model fit in Fitting gives the distance).")
"""``BROAD_HALO`` on an in-plane cut of GISAXS (``lateral``): no crystallites there to speak of."""
NOT_RESOLVED = ("The peak (FWHM {fwhm} Å⁻¹) is not broader than the instrumental width {width} Å⁻¹, so its size "
                "cannot be resolved.")
SIZE_TEMPLATES = (BROAD_HALO, LATERAL_HALO, NOT_RESOLVED)


@dataclass(frozen=True)
class CrystalliteSize:
    q: float
    fwhm: Optional[float]
    corrected_fwhm: Optional[float]
    size: Optional[float]
    """Å."""
    size_err: Optional[float]
    lower_bound: bool
    shape_factor: float
    reason: str
    notes: tuple[str, ...]

    def record(self) -> dict:
        """The size as a record writes it: every length with its unit in the key (``size_A`` and ``size_nm``, as
        ``peaks[].size_nm`` of the report), never a bare ``size``."""
        values = {name: getattr(self, name) for name in self.__dataclass_fields__ if name not in ("size", "size_err")}
        for key, value in (("size", self.size), ("size_err", self.size_err)):
            values[f"{key}_A"] = value
            values[f"{key}_nm"] = None if value is None else value / 10.0
        return values


def scherrer_size(
    q: float,
    fwhm: Optional[float],
    fwhm_err: Optional[float] = None,
    *,
    shape_factor: float = DEFAULT_SHAPE_FACTOR,
    instrumental_fwhm: float = 0.0,
    bin_width: Optional[float] = None,
    convolved: str = "",
    lateral: bool = False,
) -> CrystalliteSize:
    """``convolved``: what the fit already convolved the peak with, so that ``fwhm`` is the intrinsic width —
    ``""`` (nothing: ``instrumental_fwhm`` is subtracted in quadrature), ``"footprint"`` or
    ``"footprint and instrument"`` (nothing is subtracted; without the instrument the size stays a lower bound).
    ``lateral``: a peak of an in-plane GISAXS cut, whose broad peak is said as a correlation peak (``LATERAL_HALO``)."""
    notes = [f"Scherrer with K = {shape_factor:g}; strain and disorder also broaden peaks."]
    if fwhm is None or not math.isfinite(fwhm) or fwhm <= 0:
        return CrystalliteSize(q, fwhm, None, None, None, False, shape_factor, NO_WIDTH, tuple(notes))
    if fwhm > BROAD_RELATIVE_WIDTH * abs(q):  # (a peak on the −qy side of a cut has q < 0)
        return CrystalliteSize(
            q, fwhm, None, None, None, False, shape_factor,
            (LATERAL_HALO if lateral else BROAD_HALO).format(
                fwhm=f"{fwhm:.3g}", share=f"{fwhm / abs(q):.0%}", length=f"{2.0 * math.pi / fwhm / 10.0:.2g}"),
            tuple(notes),
        )
    instrumental = 0.0 if convolved else max(0.0, float(instrumental_fwhm or 0.0))
    if instrumental >= fwhm:
        return CrystalliteSize(
            q, fwhm, None, None, None, False, shape_factor,
            NOT_RESOLVED.format(fwhm=f"{fwhm:.4g}", width=f"{instrumental:.4g}"),
            tuple(notes),
        )
    corrected = math.sqrt(fwhm ** 2 - instrumental ** 2)
    size = 2.0 * math.pi * shape_factor / corrected
    size_err = None
    if fwhm_err is not None and math.isfinite(fwhm_err) and fwhm_err > 0:
        size_err = size * (fwhm / corrected) * fwhm_err / corrected
    lower_bound = "instrument" not in convolved if convolved else instrumental == 0.0
    if convolved:
        notes.append(f"The peak was fitted convolved with the {convolved} width: its FWHM is the crystallites' own.")
    if lower_bound and convolved:
        notes.append("The instrument's width was not removed: the size is a lower bound of the coherence length.")
    elif lower_bound:
        notes.append(
            "No instrumental or geometric broadening was subtracted: the size is a lower bound "
            "of the coherence length."
        )
    if bin_width is not None and bin_width > 0 and fwhm < 3.0 * bin_width:
        lower_bound = True
        notes.append(
            f"The peak spans only {fwhm / bin_width:.1f} radial bins: its width is limited by the "
            "binning, so the true size can be larger."
        )
    return CrystalliteSize(q, fwhm, corrected, size, size_err, lower_bound, shape_factor, "", tuple(notes))


FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def broadening_per_mm(q: float, wavelength: float, distance_mm: float) -> float:
    """Δq (Å⁻¹) by which a ring at ``q`` moves for every mm a scatterer sits along the beam, on a detector normal to
    the beam ``distance_mm`` from the sample (Δq = k cos θ sin 2θ cos 2θ / D, k = 2π/λ)."""
    k = 2.0 * math.pi / float(wavelength)
    two_theta = 2.0 * math.asin(min(1.0, float(q) / (2.0 * k)))
    return k * math.cos(0.5 * two_theta) * math.sin(two_theta) * math.cos(two_theta) / float(distance_mm)


@dataclass(frozen=True)
class Footprint:
    """The length of sample the beam lights along its path: a Gaussian beam of FWHM ``beam_height_mm`` spreads
    over beam_height / sin αi, cut where the sample ends (``sample_length_mm``, the sample centred on the beam).
    Either may be ``None``: the height alone (a long sample), the length alone (the beam lights all of it)."""

    beam_height_mm: Optional[float] = None
    sample_length_mm: Optional[float] = None

    @property
    def given(self) -> bool:
        return bool(self.beam_height_mm) or bool(self.sample_length_mm)

    def spread_mm(self, alpha_deg: float) -> Optional[float]:
        """The Gaussian's FWHM along the sample (mm), or ``None`` without a beam height."""
        if not self.beam_height_mm:
            return None
        return float(self.beam_height_mm) / math.sin(math.radians(float(alpha_deg)))

    def fwhm_mm(self, alpha_deg: float) -> float:
        """The FWHM of the lit length (a Gaussian cut by the sample is as wide as the sample at half its top)."""
        spread, length = self.spread_mm(alpha_deg), self.sample_length_mm or None
        return min(value for value in (spread, length) if value)

    def scaled(self, factor: float) -> "Footprint":
        return Footprint(None if not self.beam_height_mm else self.beam_height_mm * factor,
                         None if not self.sample_length_mm else self.sample_length_mm * factor)

    def record(self, alpha_deg: Optional[float] = None) -> dict:
        record = {"beam_height_mm": self.beam_height_mm or None, "sample_length_mm": self.sample_length_mm or None}
        if alpha_deg and self.given:
            record["lit_length_fwhm_mm"] = self.fwhm_mm(alpha_deg)
        return record


def broadening_kernel(q: float, *, wavelength: float, distance_mm: float, alpha_deg: float, footprint: Footprint,
                      instrument_fwhm: float = 0.0, spacing: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
    """``(offsets, weights)``: the footprint at ``q`` as a kernel in q (Å⁻¹, weights summing to 1), convolved with a
    Gaussian ``instrument_fwhm``. A peak broadened by it is ``Σ weights · peak(q − offsets)``. ``spacing``: the
    kernel's step (default a 60th of its width)."""
    per_mm = broadening_per_mm(q, wavelength, distance_mm)
    spread = footprint.spread_mm(alpha_deg)
    half = 0.5 * footprint.sample_length_mm if footprint.sample_length_mm else math.inf
    reach = min(half, 1.5 * spread if spread else half)  # a Gaussian is < 2e-4 of its top beyond 1.5 FWHM
    sigma = max(0.0, float(instrument_fwhm or 0.0)) / FWHM_PER_SIGMA
    extent = reach * per_mm + 4.0 * sigma
    if not math.isfinite(extent) or extent <= 0:
        return np.zeros(1), np.ones(1)
    step = spacing if spacing and spacing > 0 else extent / 30.0
    count = int(min(801, max(21, 2 * math.ceil(extent / step) + 1)))
    offsets = np.linspace(-extent, extent, count)
    along = offsets / per_mm  # mm along the sample
    lit = np.abs(along) <= reach * (1.0 + 1e-9)
    weights = lit * (np.exp(-4.0 * math.log(2.0) * (along / spread) ** 2) if spread else 1.0)
    if sigma > 0:
        node = offsets[1] - offsets[0]
        reach_i = int(math.ceil(4.0 * sigma / node))
        gauss = np.exp(-0.5 * (np.arange(-reach_i, reach_i + 1) * node / sigma) ** 2)
        weights = np.convolve(weights, gauss, mode="same")
    weights = np.asarray(weights, dtype=float)
    return offsets, weights / weights.sum()


def kernel_fwhm(offsets: np.ndarray, weights: np.ndarray) -> float:
    """The width a kernel adds, as the FWHM of the Gaussian of the same variance (for starting values and flags)."""
    mean = float(np.sum(weights * offsets))
    return FWHM_PER_SIGMA * math.sqrt(max(float(np.sum(weights * (offsets - mean) ** 2)), 0.0))


__all__ = ["BROAD_HALO", "LATERAL_HALO", "NOT_RESOLVED", "NO_WIDTH", "SIZE_TEMPLATES", "CrystalliteSize",
           "DEFAULT_SHAPE_FACTOR", "FWHM_PER_SIGMA", "Footprint", "broadening_kernel", "broadening_per_mm",
           "kernel_fwhm", "scherrer_size"]
