"""The apparent crystallinity of a GIWAXS window out of plane and in plane (Physics and Methods 7.14).

The window's fit on the full ring fixes every shape: the peaks' centres, widths and η and the halo's centre and
width (or the measured amorphous curve). The out-of-plane and the in-plane sector I(q) are fitted over the same
window with those shapes and only their amplitudes and the straight background free, a weighted linear least
squares with the amplitudes of the peaks and the halo kept ≥ 0:

    I_s(q) = Σ_k a_k,s A_k S_k(q) + a_h,s H(q) + b_s(q),     C_s = Σ_k a_k,s C_k,   H_s = a_h,s H
    Xc,s = C_s / (C_s + H_s)

with C_k and H the areas inside the window of the ring's fit. The amorphous halo is the internal standard:
absorption, polarisation, footprint and solid angle scale the peaks and the halo of one sector alike, so they
cancel in Xc,s to first order, and crystallites without a preferred direction give Xc,op ≈ Xc,ip. When the two
differ, the Xc of the full ring weighs the crystallites by detector pixels and changes with the texture as well as
with the crystalline fraction.

Not determined in a sector (with the reason) when it covers less than ``MIN_COVERAGE`` of the window or holds too
few points, when its halo is below ``HALO_SIGMAS`` σ, or when its χ²ᵣ exceeds ``SHAPE_CHI2`` × max(1, χ²ᵣ of the
ring): its peaks then do not keep the ring's shapes (moved by refraction or strain, or broadened).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import lsq_linear

from .peak_fit import GAUSSIAN, shape

MIN_COVERAGE = 0.8
"""A sector's points span at least this share of the window, with no gap wider than ``MAX_GAP`` of it."""
MAX_GAP = 0.2
MIN_SPARE_POINTS = 5
"""A sector holds at least this many points more than the amplitudes and the background fitted."""
HALO_SIGMAS = 3.0
"""A sector's halo amplitude is at least this many σ: the internal standard must be measured."""
SHAPE_CHI2 = 3.0
"""A sector whose χ²ᵣ exceeds this × max(1, χ²ᵣ of the ring) does not keep the ring's shapes."""
TEXTURE_SIGMAS = 3.0
TEXTURE_DIFFERENCE = 0.10
TEXTURE_RATIO = 3.0
"""Textured: Xc,op and Xc,ip differ by ≥ ``TEXTURE_SIGMAS`` σ, and by ≥ ``TEXTURE_DIFFERENCE`` or by a factor
``TEXTURE_RATIO`` in C/H (a film of low Xc whose peaks lie in one direction)."""
SERIES_DIFFERENCE = 0.10
SERIES_RATIO = 2.0
"""A batch whose Xc,op − Xc,ip spans ≥ ``SERIES_DIFFERENCE``, or whose (C/H)op / (C/H)ip spans a factor
``SERIES_RATIO``, each by ≥ ``TEXTURE_SIGMAS`` σ, changes its texture from frame to frame."""

OUT_OF_PLANE, IN_PLANE = "out of plane", "in plane"
SECTORS = (OUT_OF_PLANE, IN_PLANE)

NARROW = "the sector covers {share} of the window (the missing wedge, the mask or the detector's edge)"
GAPPED = "the sector has a gap of {share} of the window"
FEW_POINTS = "the sector holds {points} points for {free} amplitudes"
NO_HALO = "no amorphous halo in the sector above {sigmas}σ (amplitude {value} times the ring's)"
OTHER_SHAPES = ("the sector's peaks do not keep the shapes of the full ring (χ²ᵣ {chi2} against {ring}): refraction "
                "or strain moves them, or they are broader")
NO_SHAPES = "the window fit keeps no shapes to fit the sectors with"
TEMPLATES = (NARROW, GAPPED, FEW_POINTS, NO_HALO, OTHER_SHAPES, NO_SHAPES)
"""The reasons with values (English: ``zh_peak_window`` translates them)."""


@dataclass(frozen=True)
class SectorXc:
    """The apparent crystallinity of one sector, with the ratio C/H it comes from."""

    name: str
    value: float = math.nan
    error: float = math.nan
    ratio: float = math.nan
    """C_s / H_s."""
    ratio_log_error: float = math.nan
    """σ of ln(C_s / H_s) (NaN when C_s is 0: the ratio is then at its lower end)."""
    chi2_red: float = math.nan
    points: int = 0
    reason: str = ""

    @property
    def determined(self) -> bool:
        return not self.reason and math.isfinite(self.value)

    def record(self) -> dict:
        record = {"Xc": _number(self.value), "Xc_err": _number(self.error), "C_over_H": _number(self.ratio),
                  "chi2_reduced": _number(self.chi2_red), "points": self.points}
        if self.reason:
            record["not_determined"] = self.reason
        return record


@dataclass(frozen=True)
class SectorTexture:
    """Xc out of plane and in plane of one window."""

    out_of_plane: SectorXc
    in_plane: SectorXc

    @property
    def determined(self) -> bool:
        return self.out_of_plane.determined and self.in_plane.determined

    @property
    def difference(self) -> float:
        """Xc,op − Xc,ip."""
        return self.out_of_plane.value - self.in_plane.value if self.determined else math.nan

    @property
    def difference_error(self) -> float:
        """The sectors hold different pixels: their errors add in quadrature."""
        return math.hypot(self.out_of_plane.error, self.in_plane.error) if self.determined else math.nan

    @property
    def log_ratio(self) -> float:
        """ln((C/H)op / (C/H)ip); NaN when a sector holds no peak (the ratio is then 0 or unbounded)."""
        if not self.determined or not (self.out_of_plane.ratio > 0 and self.in_plane.ratio > 0):
            return math.nan
        return math.log(self.out_of_plane.ratio / self.in_plane.ratio)

    @property
    def log_ratio_error(self) -> float:
        return math.hypot(self.out_of_plane.ratio_log_error, self.in_plane.ratio_log_error)

    @property
    def textured(self) -> bool:
        """Xc differs between the sectors beyond its error, by ≥ 0.10 or by a factor 3 in C/H (or one sector holds
        no peak)."""
        if not self.determined:
            return False
        difference, error = abs(self.difference), self.difference_error
        if not difference >= TEXTURE_SIGMAS * error:
            return False
        if difference >= TEXTURE_DIFFERENCE or min(self.out_of_plane.ratio, self.in_plane.ratio) <= 0:
            return True  # (a sector without a peak: the factor in C/H is unbounded)
        log_ratio, log_error = abs(self.log_ratio), self.log_ratio_error
        return (math.isfinite(log_ratio) and log_ratio >= math.log(TEXTURE_RATIO)
                and log_ratio >= TEXTURE_SIGMAS * log_error)

    @property
    def stronger(self) -> str:
        """The sector whose Xc is higher (empty when not determined)."""
        if not self.determined:
            return ""
        return OUT_OF_PLANE if self.difference > 0 else IN_PLANE

    def summary(self) -> dict:
        """What a batch keeps of each frame to see whether the texture changes (``texture_changes``)."""
        if not self.determined:
            return {}
        log_ratio, log_error = self.log_ratio, self.log_ratio_error
        return {"difference": self.difference, "difference_err": self.difference_error,
                "log_ratio": _number(log_ratio), "log_ratio_err": _number(log_error) if math.isfinite(log_ratio) else None}

    def record(self) -> dict:
        return {"out_of_plane": self.out_of_plane.record(), "in_plane": self.in_plane.record(),
                "difference": _number(self.difference), "difference_err": _number(self.difference_error),
                "textured": self.textured,
                "method": "each sector fitted with the shapes of the full ring's fit, only amplitudes and background "
                          "free; the halo is the internal standard (Physics and Methods 7.14)"}


def _number(value: float) -> Optional[float]:
    return float(value) if math.isfinite(value) else None


def window_parts(fit, q: np.ndarray) -> tuple[list[np.ndarray], Optional[np.ndarray]]:
    """The fitted peaks (each with its area) and the halo of ``fit`` drawn on ``q``."""
    shapes = fit.shapes or {}
    q = np.asarray(q, dtype=float)
    profile, eta = shapes.get("profile"), shapes.get("eta", 0.5)
    peaks = []
    for centre, width, area, kernel in shapes.get("peaks", ()):
        if kernel is None:
            unit = shape(q, centre, width, eta, profile)
        else:
            offsets, weights = kernel
            unit = weights @ shape(q[None, :] - np.asarray(offsets)[:, None], centre, width, eta, profile)
        peaks.append(area * unit)
    halo = shapes.get("halo")
    if halo is None:
        return peaks, None
    if halo[0] == "gaussian":
        _, centre, width, area = halo
        return peaks, area * shape(q, centre, width, 0.0, GAUSSIAN)
    _, points, values = halo
    return peaks, np.interp(q, points, values)


def sector_crystallinity(fit, name: str, q, intensity, sigma) -> SectorXc:
    """Xc of one sector's I(q) with the shapes of ``fit`` (the ring's); the reason when it is not determined."""
    low, high = fit.window
    span = high - low
    q, intensity = np.asarray(q, dtype=float), np.asarray(intensity, dtype=float)
    sigma = np.ones_like(q) if sigma is None else np.asarray(sigma, dtype=float)
    keep = (q >= low) & (q <= high) & np.isfinite(intensity) & np.isfinite(sigma) & (sigma > 0)
    q, intensity, sigma = q[keep], intensity[keep], sigma[keep]
    peaks, halo = window_parts(fit, q)
    if halo is None or not fit.shapes:
        return SectorXc(name, reason=NO_SHAPES)
    free = len(peaks) + 3
    if q.size < free + MIN_SPARE_POINTS:
        return SectorXc(name, points=int(q.size), reason=FEW_POINTS.format(points=q.size, free=free))
    covered = (q[-1] - q[0]) / span if span > 0 else 0.0
    if covered < MIN_COVERAGE:
        return SectorXc(name, points=int(q.size), reason=NARROW.format(share=f"{covered:.0%}"))
    gap = float(np.max(np.diff(q))) / span if q.size > 1 else 1.0
    if gap > MAX_GAP:
        return SectorXc(name, points=int(q.size), reason=GAPPED.format(share=f"{gap:.0%}"))
    position = (q - low) / span
    columns = [*peaks, halo, 1.0 - position, position]
    design = np.column_stack(columns) / sigma[:, None]
    target = intensity / sigma
    magnitudes = np.maximum(np.max(np.abs(design), axis=0), 1e-300)
    scaled = design / magnitudes
    lower = np.r_[np.zeros(len(peaks) + 1), -np.inf, -np.inf]
    solved = lsq_linear(scaled, target, bounds=(lower, np.full(free, np.inf)), method="bvls")
    amplitudes = solved.x / magnitudes
    residual = target - design @ amplitudes
    dof = max(1, q.size - free)
    chi2_red = float(residual @ residual) / dof
    ring = max(1.0, float(fit.chi2_red))
    if chi2_red > SHAPE_CHI2 * ring:
        return SectorXc(name, chi2_red=chi2_red, points=int(q.size),
                        reason=OTHER_SHAPES.format(chi2=f"{chi2_red:.3g}", ring=f"{fit.chi2_red:.3g}"))
    # Every column, an amplitude at its bound of 0 too: a sector without a peak keeps σ(C_s) > 0.
    try:
        inner = np.linalg.pinv(scaled.T @ scaled)
    except np.linalg.LinAlgError:
        inner = np.full((free, free), np.nan)
    covariance = inner / np.outer(magnitudes, magnitudes) * max(1.0, chi2_red)
    areas = np.array([peak.area_window for peak in fit.peaks] + [fit.halo.area_window], dtype=float)
    halo_amplitude, halo_error = amplitudes[len(peaks)], math.sqrt(max(covariance[len(peaks), len(peaks)], 0.0))
    if not halo_amplitude > HALO_SIGMAS * halo_error or not halo_amplitude > 0:
        value = f"{halo_amplitude:.2g} ± {halo_error:.2g}"
        return SectorXc(name, chi2_red=chi2_red, points=int(q.size),
                        reason=NO_HALO.format(sigmas=f"{HALO_SIGMAS:g}", value=value))
    crystalline = float(amplitudes[:len(peaks)] @ areas[:-1])
    amorphous = float(halo_amplitude * areas[-1])
    total = crystalline + amorphous
    value = crystalline / total
    gradient = np.zeros(free)
    gradient[:len(peaks)] = areas[:-1] * amorphous / total ** 2
    gradient[len(peaks)] = -areas[-1] * crystalline / total ** 2
    error = math.sqrt(max(float(gradient @ covariance @ gradient), 0.0))
    log_error = math.nan
    if crystalline > 0:
        log_gradient = np.zeros(free)
        log_gradient[:len(peaks)] = areas[:-1] / crystalline
        log_gradient[len(peaks)] = -1.0 / halo_amplitude
        log_error = math.sqrt(max(float(log_gradient @ covariance @ log_gradient), 0.0))
    return SectorXc(name, value=value, error=error, ratio=crystalline / amorphous, ratio_log_error=log_error,
                    chi2_red=chi2_red, points=int(q.size))


def window_texture(fit, sectors: dict) -> Optional[SectorTexture]:
    """Xc out of plane and in plane of a window fitted on the full ring with Xc determined; ``sectors`` maps
    ``OUT_OF_PLANE`` and ``IN_PLANE`` to (q, I, σ). ``None`` without both sectors or without Xc."""
    if fit is None or not fit.ok or fit.halo is None or not math.isfinite(fit.crystallinity):
        return None
    if not all(name in sectors for name in SECTORS):
        return None
    out, inside = (sector_crystallinity(fit, name, *sectors[name]) for name in SECTORS)
    return SectorTexture(out, inside)


def texture_changes(summaries: Sequence[Optional[dict]]) -> Optional[dict]:
    """How far the texture of a batch's frames spans, when it spans beyond the errors: the lowest and highest
    Xc,op − Xc,ip, or the factor in C/H when that is what spans. ``summaries``: ``SectorTexture.summary()`` of each
    frame (None or an empty one where it was not determined). ``None`` when it does not span."""
    known = [entry for entry in summaries if entry and entry.get("difference") is not None]
    if len(known) < 2:
        return None
    low = min(known, key=lambda entry: entry["difference"])
    high = max(known, key=lambda entry: entry["difference"])
    spread = high["difference"] - low["difference"]
    if spread >= SERIES_DIFFERENCE and spread >= TEXTURE_SIGMAS * math.hypot(low["difference_err"],
                                                                             high["difference_err"]):
        return {"by": "difference", "low": low["difference"], "high": high["difference"]}
    ratios = [entry for entry in known if entry.get("log_ratio") is not None and entry.get("log_ratio_err") is not None]
    if len(ratios) < 2:
        return None
    low = min(ratios, key=lambda entry: entry["log_ratio"])
    high = max(ratios, key=lambda entry: entry["log_ratio"])
    spread = high["log_ratio"] - low["log_ratio"]
    if spread >= math.log(SERIES_RATIO) and spread >= TEXTURE_SIGMAS * math.hypot(low["log_ratio_err"],
                                                                                 high["log_ratio_err"]):
        return {"by": "ratio", "low": math.exp(low["log_ratio"]), "high": math.exp(high["log_ratio"])}
    return None


__all__ = ["IN_PLANE", "OUT_OF_PLANE", "SECTORS", "SectorTexture", "SectorXc", "TEMPLATES", "sector_crystallinity",
           "texture_changes", "window_parts", "window_texture"]
