"""How much the frame-wide intensity corrections left off would change the curves (Physics and Methods 5.1).

Solid angle and polarisation are off by default. Peak positions, widths and the ring orientation do not need them
(the orientation divides out its own polarisation and the tilt's solid angle). Intensities compared across q, or
between the in-plane and out-of-plane curves, do: at 2θ = 30° the solid angle alone changes them by a factor 1/0.65.
``correction_spread`` bins 1/F of the missing corrections (what ``I / F`` does to each pixel) exactly as the curves
of a GIWAXS frame bin the intensities and gives the largest ratio between two of those bins. Only GIWAXS frames apply
these corrections.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import numpy as np

from src.gimap.shared.geometry import DetectorGeometry

from .intensity import assumed_polarization, intensity_factor

SPREAD_LIMIT = 0.10
"""The change (largest over smallest binned factor, less 1) from which the result says that corrections are off."""
THIN_BIN = 0.1
"""Bins with fewer pixels than this fraction of their curve's median count are not compared (edges, gaps)."""
PIXELS_BINNED = 1_000_000
"""About this many pixels are binned: the factor is smooth, so every n-th row and column of a larger frame do."""


def pixel_step(shape: tuple[int, int]) -> int:
    """n: every n-th row and column bin about ``PIXELS_BINNED`` pixels."""
    return max(1, int((int(shape[0]) * int(shape[1]) / PIXELS_BINNED) ** 0.5))


@dataclass(frozen=True)
class CorrectionSpread:
    """``missing``: the corrections that are off (``"solid_angle"``, ``"polarization"``); ``change``: the largest
    binned factor over the smallest, less 1; ``q_range``: the q (Å⁻¹) of the bins compared; ``polarization``, its
    ``source`` and ``line``: the f it assumed (``assumed_polarization``), when polarisation is off."""

    missing: tuple[str, ...]
    change: float
    q_range: tuple[float, float]
    polarization: Optional[float] = None
    source: str = ""
    line: Optional[str] = None
    radial: tuple[tuple[float, ...], tuple[float, ...]] = ((), ())
    """q (Å⁻¹) and the binned factor of the radial I(q), for the change between two q (``between``)."""

    def between(self, q_a: float, q_b: float) -> Optional[float]:
        """How much the missing corrections would change a ratio of the radial I(q) at ``q_a`` and ``q_b``: the
        larger of the two binned factors over the smaller, less 1 (``None`` without the radial curve or outside
        it)."""
        q, factor = (np.asarray(values, dtype=float) for values in self.radial)
        if q.size < 2 or not all(q[0] <= value <= q[-1] for value in (q_a, q_b)):
            return None
        a, b = (float(np.interp(value, q, factor)) for value in (q_a, q_b))
        return max(a, b) / min(a, b) - 1.0 if min(a, b) > 0 else None

    def profile(self) -> dict:
        """The radial factor as plain lists (``between`` of a record: ``spread_between``)."""
        return {"q": list(self.radial[0]), "factor": list(self.radial[1])}

    @property
    def shown(self) -> bool:
        """Whether the change is large enough for the result to say so."""
        return bool(self.missing) and np.isfinite(self.change) and self.change >= SPREAD_LIMIT

    def record(self) -> dict:
        return {"missing": list(self.missing), "change": float(self.change), "q_range": list(self.q_range),
                "polarization": self.polarization, "polarization_source": self.source or None,
                "laboratory_line": self.line, "limit": SPREAD_LIMIT}


def missing_corrections(corrections) -> tuple[str, ...]:
    """The frame-wide corrections that are off: solid angle and polarisation."""
    missing = () if getattr(corrections, "solid_angle", False) else ("solid_angle",)
    return missing + (() if getattr(corrections, "polarization", None) is not None else ("polarization",))


def _kept_bins(curves: Iterable) -> tuple[np.ndarray, np.ndarray]:
    values, q = [], []
    for curve in curves:
        pixels = np.asarray(curve.pixels, dtype=float)
        level = np.asarray(curve.intensity, dtype=float)
        counted = pixels[np.isfinite(pixels) & (pixels > 0)]
        if not counted.size:
            continue
        keep = np.isfinite(level) & (level > 0) & (pixels >= THIN_BIN * float(np.median(counted)))
        values.append(level[keep])
        q.append(np.asarray(curve.x, dtype=float)[keep])
    if not values:
        return np.empty(0), np.empty(0)
    return np.concatenate(values), np.concatenate(q)


def correction_spread(geometry: DetectorGeometry, corrections, valid: np.ndarray, maps,
                      q_curves: Callable[..., Iterable]) -> Optional[CorrectionSpread]:
    """The spread of the missing corrections over the curves against q, or ``None`` when none is missing or no bin
    is left. ``q_curves(image, valid, maps)`` reduces a pixel image to the curves against q the frame reports, with
    their bins (``giwaxs.q_curves`` with the frame's settings: the radial I(q), the in-plane and out-of-plane sectors
    and the regions drawn). It is given every ``pixel_step``-th row and column of 1/F, of ``valid`` and of ``maps``
    (``GiwaxsMaps.every``: the bins stay those of the full frame)."""
    missing = missing_corrections(corrections)
    if not missing:
        return None
    polarization, source, line = (None, "", None)
    if "polarization" in missing:
        polarization, source, line = assumed_polarization(geometry.wavelength_angstrom)
    shape = (int(valid.shape[0]), int(valid.shape[1]))
    step = pixel_step(shape)
    factor = intensity_factor(shape, geometry, solid_angle="solid_angle" in missing, polarization=polarization)
    with np.errstate(divide="ignore", invalid="ignore"):
        applied = np.where(factor > 0, 1.0 / factor, np.nan)[::step, ::step]  # what I / F does to each pixel
    coarse = np.asarray(valid, dtype=bool)[::step, ::step] & np.isfinite(applied)
    curves = list(q_curves(applied, coarse, maps.every(step)))
    values, q = _kept_bins(curves)
    if not values.size:
        return None
    radial_factor, radial_q = _kept_bins(curves[:1])
    order = np.argsort(radial_q)
    return CorrectionSpread(missing, float(values.max() / values.min() - 1.0), (float(q.min()), float(q.max())),
                            polarization, source, line,
                            (tuple(float(v) for v in radial_q[order]), tuple(float(v) for v in radial_factor[order])))


def spread_between(profile: Optional[dict], q_a: float, q_b: float) -> Optional[float]:
    """``CorrectionSpread.between`` of a ``profile()`` (``None`` without one)."""
    if not profile:
        return None
    return CorrectionSpread((), 0.0, (0.0, 0.0), radial=(tuple(profile.get("q") or ()),
                                                         tuple(profile.get("factor") or ()))).between(q_a, q_b)


__all__ = ["PIXELS_BINNED", "SPREAD_LIMIT", "THIN_BIN", "CorrectionSpread", "correction_spread", "missing_corrections",
           "pixel_step", "spread_between"]
