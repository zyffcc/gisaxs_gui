"""The spacing of one peak along its ring: its centre in sectors of χ, and d against sin²ψ (Physics and Methods 7.15).

On a GIWAXS frame χ = atan2(q_∥, q_z) is the polar angle ψ of q from the surface normal. The window's peaks are fitted
again in sectors of ``SECTOR_DEG`` of signed χ, with the full ring's fit as the start: η and the halo's shape stay,
the halo's amplitude (≥ 0), each peak's centre (between the midpoints to its neighbours, inside the window, and
within max(2 FWHM, 3 % of q) of the ring's), FWHM
(``WIDTHS`` × the ring's) and area (≥ 0) and the straight background are free. For a film under an in-plane stress
the same in every in-plane direction (biaxial), the spacing of one reflection is linear in sin²ψ:

    d(ψ) = d⊥ + (d∥ − d⊥) sin²ψ                                                     (7.63)

so a weighted straight line through the sectors gives d⊥ (ψ = 0, normal to the substrate), d∥ (ψ = 90°, in the
plane) and their relative difference (d∥ − d⊥)/d⊥, with errors from the covariance of the line (scaled by √χ²ᵣ when
the scatter is larger than the errors say). Matching sectors at +χ and −χ are averaged with equal weights: a
horizontal beam-centre error or a sample roll moves them in opposite directions (a stress does not), which the mean
cancels to first order. When the two sides differ by more than ``SIDES_SIGMAS`` errors and more than ``SIDES_SHARE``
of |d∥ − d⊥| (at least ``SIDES_FLOOR`` of d), a note says so and only the directions measured on both sides are used.

Not determined, with the reason: fewer than ``LEAST_SECTORS`` sectors of |χ| with the peak, a sin²ψ range narrower
than ``LEAST_SPAN`` (the line would be extrapolated), a line with χ²ᵣ above ``LINE_CHI2`` (d is not linear in
sin²ψ: refraction near the horizon, a neighbour in some sectors, a stress that is not biaxial), two sides differing by
more than ``SIDES_LIMIT``, or two sides that differ with too few directions measured on both. A sector is left out
when it holds too few points or covers too little of the window, when its fit does not converge or leaves χ²ᵣ above
``SECTOR_CHI2`` (a peak not in the window's fit, an artefact), when the peak's area is below ``STANDS`` errors there
(texture leaves it empty) or its centre ends on a bound.

``changes`` gives, for shifts of every sector's centre in q that a geometry error would cause (computed on the
peak's pixels), how far the relative difference moves: the line fitted again with the shifted centres.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import least_squares, lsq_linear

from src.gimap.shared.numbers import format_number

from .peak_fit import shape
from .peak_window_sectors import MAX_GAP, MIN_COVERAGE, MIN_SPARE_POINTS, window_parts

SECTOR_DEG = 10.0
LEAST_SECTORS = 4
"""Sectors of |χ| with the peak (the two sides of one |χ| count once)."""
LEAST_SPAN = 0.4
"""The sectors used span at least this much of sin²ψ."""
STANDS = 5.0
"""The peak's area is at least this many errors in a sector used."""
WIDTHS = (0.5, 2.0)
"""Each peak's FWHM in a sector, in units of the full ring's."""
LINE_CHI2 = 4.0
SIDES_SIGMAS = 3.0
SIDES_SHARE = 0.3
SIDES_FLOOR = 0.0005
AT_BOUND = 1e-6
"""A centre this close to a bound (as a share of the bound's range) ended on it."""
START_STEPS = 41
"""Trial centres of each peak across its range, for the start of a sector's fit."""
CENTRE_ROOM = (2.0, 0.03)
"""A peak's centre in a sector stays within max(2 FWHM, 3 % of q) of the full ring's (and between the midpoints to its
neighbours): it cannot wander onto another reflection where the peak itself is absent."""
SECTOR_CHI2 = (10.0, 5.0)
"""A sector whose fit leaves χ²ᵣ above max(10, 5 × the full ring's χ²ᵣ (at least 1)) is left out."""
SIDES_LIMIT = 0.02
"""Two sides differing by more than this (2 %) are refused: the geometry is too far off to trust the first-order
cancellation."""

FEW_POINTS = "{points} points for {free} values"
NARROW = "covers {share} of the window"
GAPPED = "a gap of {share} of the window"
NOT_CONVERGED = "the fit did not converge"
WEAK = "the peak stands {ratio} × its error above the background (texture)"
POOR_FIT = "the fit is poor here (χ²ᵣ = {chi2}): a peak not in the window's fit, or an artefact"
ON_BOUND = "the centre ended on the edge of its range"
NO_SHAPES = "the window fit keeps no shapes"
TOO_FEW = "the peak stands out in {count} sectors of |χ|, {least} needed (texture, the missing wedge or the mask)"
SPAN = "the sectors span sin²ψ {low}–{high}, less than {least}: d⊥ and d∥ would be extrapolated"
NOT_LINEAR = ("d is not linear in sin²ψ (χ²ᵣ = {chi2}): refraction near the horizon, a neighbouring peak in some "
              "sectors, or a stress that is not the same in every in-plane direction")
SIDES = ("d on the two sides of the beam differs by {difference} % on average (d(+χ)/d(−χ) − 1): a horizontal "
         "beam-centre error or a sample roll. The line uses the mean of the two sides of each direction, which cancels it to first order (directions "
         "measured on one side only are left out). It also widens the full ring's peak: correct Beam centre x or the "
         "sample roll in Geometry before quoting that peak's FWHM or L.")
SIDES_FAR = ("the two sides of the beam differ by {difference} % on average, too much to correct: the beam centre's "
             "x or the sample roll is far off; correct them in Geometry")
SIDES_UNPAIRED = ("the two sides of the beam differ by {difference} % on average, and only {count} directions "
                  "are measured on both sides, {least} needed: check the beam centre's x and the sample roll in "
                  "Geometry")
TEMPLATES = (TOO_FEW, SPAN, NOT_LINEAR, SIDES, SIDES_FAR, SIDES_UNPAIRED)
"""The reasons and notes the window shows, with values (``zh_ring_spacing`` translates them); a sector's own reason
is in the table only."""


@dataclass(frozen=True)
class SectorSpacing:
    """The peak's centre in one sector of χ."""

    chi_low: float
    chi_high: float
    sin2_psi: float = math.nan
    """Mean sin²ψ of the sector's pixels on the ring (``sin²`` of the middle when not measured)."""
    center: float = math.nan
    center_err: float = math.nan
    fwhm: float = math.nan
    area: float = math.nan
    area_err: float = math.nan
    chi2_red: float = math.nan
    points: int = 0
    reason: str = ""
    values: dict = field(default_factory=dict)

    @property
    def chi_mid(self) -> float:
        return 0.5 * (self.chi_low + self.chi_high)

    @property
    def used(self) -> bool:
        return not self.reason and math.isfinite(self.center) and self.center > 0

    @property
    def d(self) -> float:
        return 2 * math.pi / self.center if self.used else math.nan

    @property
    def d_err(self) -> float:
        return self.d * self.center_err / self.center if self.used else math.nan

    def record(self) -> dict:
        record = {"chi_low_deg": self.chi_low, "chi_high_deg": self.chi_high, "sin2_psi": _number(self.sin2_psi),
                  "q_inv_A": _number(self.center), "q_err_inv_A": _number(self.center_err),
                  "d_A": _number(self.d), "d_err_A": _number(self.d_err), "fwhm_inv_A": _number(self.fwhm),
                  "chi2_reduced": _number(self.chi2_red), "points": self.points}
        if self.reason:
            record["left_out"] = self.reason.format(**self.values)
        return record


@dataclass(frozen=True)
class RingSpacing:
    """d of one peak against sin²ψ (``reason`` empty when determined)."""

    peak: int
    sectors: tuple[SectorSpacing, ...]
    d_perp: float = math.nan
    d_perp_err: float = math.nan
    d_par: float = math.nan
    d_par_err: float = math.nan
    relative: float = math.nan
    """(d∥ − d⊥)/d⊥."""
    relative_err: float = math.nan
    chi2_red: float = math.nan
    used: int = 0
    """Sectors of |χ| in the line."""
    span: tuple[float, float] = (math.nan, math.nan)
    sides: float = math.nan
    """Mean relative difference d(+χ)/d(−χ) − 1 over the pairs with both sides; NaN without a pair."""
    sides_err: float = math.nan
    changes: dict = field(default_factory=dict)
    """Name → change of ``relative`` for that geometry shift (``changes`` of ``along_ring``)."""
    side_changes: dict = field(default_factory=dict)
    """Name → change of ``sides`` for that geometry shift (a horizontal beam-centre shift moves it most)."""
    notes: tuple[str, ...] = ()
    reason: str = ""
    values: dict = field(default_factory=dict)

    @property
    def determined(self) -> bool:
        return not self.reason

    def line(self, sin2) -> np.ndarray:
        """d on the fitted line at ``sin2``."""
        return self.d_perp + (self.d_par - self.d_perp) * np.asarray(sin2, dtype=float)

    def record(self) -> dict:
        record = {"peak": self.peak + 1, "d_perp_A": _number(self.d_perp), "d_perp_err_A": _number(self.d_perp_err),
                  "d_par_A": _number(self.d_par), "d_par_err_A": _number(self.d_par_err),
                  "relative_difference_pct": _number(100 * self.relative),
                  "relative_difference_err_pct": _number(100 * self.relative_err),
                  "line_chi2_reduced": _number(self.chi2_red), "sectors_used": self.used,
                  "sin2_psi_range": [_number(value) for value in self.span],
                  "left_right_difference_pct": _number(100 * self.sides),
                  "left_right_difference_err_pct": _number(100 * self.sides_err),
                  "sector_deg": SECTOR_DEG,
                  "changes_pct": {name: _number(100 * value) for name, value in self.changes.items()},
                  "notes": [note.format(**self.values) for note in self.notes],
                  "errors_are": "statistical: from the sectors' fits and the scatter about the line",
                  "sectors": [sector.record() for sector in self.sectors]}
        if self.reason:
            record["not_determined"] = self.reason.format(**self.values)
        return record


def _number(value) -> Optional[float]:
    return float(value) if value is not None and math.isfinite(value) else None


def _unit(q: np.ndarray, centre: float, width: float, eta: float, profile: str, kernel) -> np.ndarray:
    if kernel is None:
        return shape(q, centre, width, eta, profile)
    offsets, weights = kernel
    return np.asarray(weights) @ shape(q[None, :] - np.asarray(offsets)[:, None], centre, width, eta, profile)


def fit_sector(fit, index: int, chi: tuple[float, float], q, intensity, sigma, sin2_psi: float = math.nan,
               ) -> SectorSpacing:
    """The centre of peak ``index`` of ``fit`` (the ring's ``WindowFit``) in one sector's I(q) (see the module
    docstring); the reason when the sector is left out."""
    low, high = fit.window
    span = high - low
    shapes = fit.shapes or {}
    if math.isnan(sin2_psi):
        sin2_psi = math.sin(math.radians(0.5 * (chi[0] + chi[1]))) ** 2
    base = {"chi_low": float(chi[0]), "chi_high": float(chi[1]), "sin2_psi": float(sin2_psi)}
    peaks = list(shapes.get("peaks", ()))
    if not peaks or not 0 <= index < len(peaks):
        return SectorSpacing(**base, reason=NO_SHAPES)
    q, intensity = np.asarray(q, dtype=float), np.asarray(intensity, dtype=float)
    sigma = np.ones_like(q) if sigma is None else np.asarray(sigma, dtype=float)
    keep = (q >= low) & (q <= high) & np.isfinite(intensity) & np.isfinite(sigma) & (sigma > 0)
    q, intensity, sigma = q[keep], intensity[keep], sigma[keep]
    order = np.argsort(q)
    q, intensity, sigma = q[order], intensity[order], sigma[order]
    halo = window_parts(fit, q)[1]
    free = 3 * len(peaks) + (halo is not None) + 2
    if q.size < free + MIN_SPARE_POINTS:
        return SectorSpacing(**base, points=int(q.size), reason=FEW_POINTS,
                             values={"points": int(q.size), "free": free})
    covered = (q[-1] - q[0]) / span if span > 0 else 0.0
    if covered < MIN_COVERAGE:
        return SectorSpacing(**base, points=int(q.size), reason=NARROW, values={"share": f"{covered:.0%}"})
    gap = float(np.max(np.diff(q))) / span
    if gap > MAX_GAP:
        return SectorSpacing(**base, points=int(q.size), reason=GAPPED, values={"share": f"{gap:.0%}"})
    profile, eta = shapes.get("profile"), float(shapes.get("eta", 0.5))
    centres = [float(peak[0]) for peak in peaks]
    widths = [float(peak[1]) for peak in peaks]
    kernels = [peak[3] for peak in peaks]
    position = (q - low) / span
    order = sorted(range(len(centres)), key=centres.__getitem__)
    ranks = {k: rank for rank, k in enumerate(order)}
    ordered = [centres[k] for k in order]
    middles = [low] + [0.5 * (a + b) for a, b in zip(ordered, ordered[1:])] + [high]
    bounds = []
    for k, (c, w) in enumerate(zip(centres, widths)):
        room = max(CENTRE_ROOM[0] * w, CENTRE_ROOM[1] * c)
        bounds.append((max(middles[ranks[k]], c - room), min(middles[ranks[k] + 1], c + room)))
    lower = np.r_[np.zeros(len(peaks) + (halo is not None)), -np.inf, -np.inf]

    def linear(at: Sequence[float]) -> tuple[np.ndarray, float]:
        """The amplitudes (≥ 0 but the background's) with the peaks at ``at``, and the χ² they leave."""
        units = [_unit(q, c, w, eta, profile, k) for c, w, k in zip(at, widths, kernels)]
        design = np.column_stack([*units, *([halo] if halo is not None else []), 1.0 - position, position])
        design = design / sigma[:, None]
        scale = np.maximum(np.max(np.abs(design), axis=0), 1e-300)
        solved = lsq_linear(design / scale, intensity / sigma, bounds=(lower, np.full(design.shape[1], np.inf)),
                            method="bvls")
        return solved.x / scale, float(2.0 * solved.cost)

    # Start: each peak's centre where a linear fit of the ring's shapes fits this sector best within its range (a
    # centre a FWHM or more from the ring's is then still found), with the amplitudes there.
    centres = list(centres)
    for k in order:
        trials = np.linspace(bounds[k][0], bounds[k][1], START_STEPS)
        costs = [linear([*centres[:k], float(c), *centres[k + 1:]])[1] for c in trials]
        centres[k] = float(trials[int(np.argmin(costs))])
    start = linear(centres)[0]
    x0, lo, hi = [], [], []
    for k, (c, w) in enumerate(zip(centres, widths)):
        area = max(float(start[k]), 1e-12 * max(1.0, float(np.max(np.abs(intensity)))) * w)
        x0 += [c, w, area]
        lo += [bounds[k][0], WIDTHS[0] * w, 0.0]
        hi += [bounds[k][1], WIDTHS[1] * w, np.inf]
    if halo is not None:
        x0.append(max(float(start[len(peaks)]), 0.0))
        lo.append(0.0)
        hi.append(np.inf)
    x0 += [float(start[-2]), float(start[-1])]
    lo += [-np.inf, -np.inf]
    hi += [np.inf, np.inf]
    x0 = [min(max(value, a + 1e-12 * (abs(a) + 1) if np.isfinite(a) else value),
              b - 1e-12 * (abs(b) + 1) if np.isfinite(b) else value) for value, a, b in zip(x0, lo, hi)]

    def model(values: np.ndarray) -> np.ndarray:
        total = values[-2] * (1.0 - position) + values[-1] * position
        for k in range(len(peaks)):
            c, w, a = values[3 * k:3 * k + 3]
            total = total + a * _unit(q, c, w, eta, profile, kernels[k])
        if halo is not None:
            total = total + values[3 * len(peaks)] * halo
        return total

    try:
        solved = least_squares(lambda values: (model(values) - intensity) / sigma, x0, bounds=(lo, hi),
                               x_scale="jac")
    except (ValueError, np.linalg.LinAlgError):
        return SectorSpacing(**base, points=int(q.size), reason=NOT_CONVERGED)
    if not solved.success:
        return SectorSpacing(**base, points=int(q.size), reason=NOT_CONVERGED)
    dof = max(1, q.size - free)
    chi2_red = float(solved.fun @ solved.fun) / dof
    try:
        covariance = np.linalg.pinv(solved.jac.T @ solved.jac) * max(1.0, chi2_red)
    except np.linalg.LinAlgError:
        return SectorSpacing(**base, points=int(q.size), reason=NOT_CONVERGED)
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    c, w, a = (float(value) for value in solved.x[3 * index:3 * index + 3])
    c_err, a_err = float(errors[3 * index]), float(errors[3 * index + 2])
    found = {**base, "center": c, "center_err": c_err, "fwhm": w, "area": a, "area_err": a_err,
             "chi2_red": chi2_red, "points": int(q.size)}
    ring_chi2 = float(getattr(fit, "chi2_red", 1.0))
    if chi2_red > max(SECTOR_CHI2[0], SECTOR_CHI2[1] * max(1.0, ring_chi2 if math.isfinite(ring_chi2) else 1.0)):
        return SectorSpacing(**found, reason=POOR_FIT, values={"chi2": f"{chi2_red:.3g}"})
    if not (a_err > 0 and a >= STANDS * a_err):
        ratio = a / a_err if a_err > 0 else 0.0
        return SectorSpacing(**found, reason=WEAK, values={"ratio": f"{ratio:.1f}"})
    left, right = bounds[index]
    if min(c - left, right - c) <= AT_BOUND * (right - left) or not c_err > 0:
        return SectorSpacing(**found, reason=ON_BOUND)
    return SectorSpacing(**found)


def _line(x: np.ndarray, d: np.ndarray, error: np.ndarray):
    """A weighted straight line d = a + b x: (a, b, covariance, χ²ᵣ); the covariance scaled by χ²ᵣ when above 1."""
    weights = 1.0 / error ** 2
    design = np.column_stack([np.ones_like(x), x])
    normal = design.T @ (design * weights[:, None])
    covariance = np.linalg.inv(normal)
    a, b = covariance @ (design.T @ (weights * d))
    residual = (d - a - b * x) / error
    chi2_red = float(residual @ residual) / max(1, x.size - 2)
    return float(a), float(b), covariance * max(1.0, chi2_red), chi2_red


def _folded(sectors: Sequence[SectorSpacing], centres: Optional[Sequence[float]] = None, paired: bool = False):
    """(sin²ψ, d, σ_d) per |χ|, the two sides of one |χ| averaged with equal weights, so that a shift in opposite
    directions on the two sides cancels (``centres`` replaces each sector's centre; ``paired``: only the |χ| measured
    on both sides)."""
    groups: dict = {}
    for number, sector in enumerate(sectors):
        if not sector.used:
            continue
        centre = sector.center if centres is None else centres[number]
        if not (math.isfinite(centre) and centre > 0):
            continue
        d = 2 * math.pi / centre
        groups.setdefault(round(abs(sector.chi_mid), 6), []).append((sector.sin2_psi, d, d * sector.center_err / centre))
    x, d, error = [], [], []
    for key in sorted(groups):
        if paired and len(groups[key]) < 2:
            continue
        rows = np.array(groups[key], dtype=float)
        x.append(float(np.mean(rows[:, 0])))
        d.append(float(np.mean(rows[:, 1])))
        error.append(float(math.sqrt(np.sum(rows[:, 2] ** 2)) / len(rows)))
    return np.array(x), np.array(d), np.array(error)


def _sides(sectors: Sequence[SectorSpacing], centres: Optional[Sequence[float]] = None) -> tuple[float, float]:
    """The weighted mean of d(+χ)/d(−χ) − 1 over the |χ| with both sides, and its error (``centres`` replaces each
    sector's centre; a sector without a finite one is left out)."""
    centres = [s.center for s in sectors] if centres is None else list(centres)
    plus = {round(s.chi_mid, 6): number for number, s in enumerate(sectors) if s.used and s.chi_mid > 0}
    differences, errors = [], []
    for number, s in enumerate(sectors):
        other = plus.get(round(-s.chi_mid, 6))
        if not (s.used and s.chi_mid < 0 and other is not None):
            continue
        q_plus, q_minus = centres[other], centres[number]
        if not (math.isfinite(q_plus) and math.isfinite(q_minus) and q_plus > 0 and q_minus > 0):
            continue
        differences.append(q_minus / q_plus - 1.0)  # d(+χ)/d(−χ) = q(−χ)/q(+χ)
        errors.append(math.hypot(sectors[other].center_err / q_plus, s.center_err / q_minus))
    if not differences:
        return math.nan, math.nan
    weights = 1.0 / np.asarray(errors) ** 2
    return float(np.sum(weights * np.asarray(differences)) / np.sum(weights)), float(1.0 / math.sqrt(np.sum(weights)))


def along_ring(index: int, sectors: Sequence[SectorSpacing], shifts: Optional[dict] = None) -> RingSpacing:
    """d of the peak against sin²ψ from its ``sectors`` (see the module docstring). ``shifts``: name → the change of
    each sector's centre (Å⁻¹, in the order of ``sectors``) that a geometry error would cause."""
    sectors = tuple(sectors)
    sides, sides_err = _sides(sectors)
    side_changes = {name: _side_change(sectors, shift) for name, shift in (shifts or {}).items()}
    x, d, error = _folded(sectors)
    rough = _line(x, d, error)[:2] if x.size >= 2 else (1.0, 0.0)
    paired = bool(math.isfinite(sides) and abs(sides) > SIDES_SIGMAS * sides_err
                  and abs(sides) > max(SIDES_SHARE * abs(rough[1] / rough[0]), SIDES_FLOOR))
    side_values = {"difference": format_number(100 * sides, 100 * sides_err)}
    if math.isfinite(sides) and abs(sides) > SIDES_LIMIT:
        return RingSpacing(index, sectors, used=int(x.size), sides=sides, sides_err=sides_err,
                           side_changes=side_changes, reason=SIDES_FAR, values=side_values)
    if paired:
        x, d, error = _folded(sectors, paired=True)
        if x.size < LEAST_SECTORS:
            return RingSpacing(index, sectors, used=int(x.size), sides=sides, sides_err=sides_err,
                               side_changes=side_changes, reason=SIDES_UNPAIRED,
                               values={**side_values, "count": int(x.size), "least": LEAST_SECTORS})
    if x.size < LEAST_SECTORS:
        return RingSpacing(index, sectors, used=int(x.size), reason=TOO_FEW,
                           values={"count": int(x.size), "least": LEAST_SECTORS})
    span = (float(x.min()), float(x.max()))
    if span[1] - span[0] < LEAST_SPAN:
        return RingSpacing(index, sectors, used=int(x.size), span=span, reason=SPAN,
                           values={"low": f"{span[0]:.2f}", "high": f"{span[1]:.2f}", "least": f"{LEAST_SPAN:g}"})
    a, b, covariance, chi2_red = _line(x, d, error)
    d_perp, d_par = a, a + b
    relative = b / a
    gradient = np.array([-b / a ** 2, 1.0 / a])
    found = {"d_perp": d_perp, "d_perp_err": math.sqrt(covariance[0, 0]), "d_par": d_par,
             "d_par_err": math.sqrt(max(covariance[0, 0] + covariance[1, 1] + 2 * covariance[0, 1], 0.0)),
             "relative": relative, "relative_err": math.sqrt(max(float(gradient @ covariance @ gradient), 0.0)),
             "chi2_red": chi2_red, "used": int(x.size), "span": span}
    found.update(sides=sides, sides_err=sides_err, notes=(SIDES,) if paired else ())
    changes = {name: _change(sectors, shift, paired) for name, shift in (shifts or {}).items()}
    found["side_changes"] = side_changes
    found["changes"] = changes
    values = side_values if paired else {}
    if chi2_red > LINE_CHI2:
        return RingSpacing(index, sectors, **found, reason=NOT_LINEAR, values={**values, "chi2": f"{chi2_red:.2g}"})
    return RingSpacing(index, sectors, **found, values=values)


def _change(sectors: Sequence[SectorSpacing], shift: Sequence[float], paired: bool) -> float:
    """How far (d∥ − d⊥)/d⊥ moves when each sector's centre moves by ``shift`` (Å⁻¹): both lines through the sectors
    whose shift is known, so that a sector without one does not move the answer by itself; NaN when too few."""
    known = [sector.center if sector.used and math.isfinite(float(delta)) else math.nan
             for sector, delta in zip(sectors, shift)]
    moved = [centre + float(delta) for centre, delta in zip(known, shift)]
    try:
        before, after = _folded(sectors, known, paired), _folded(sectors, moved, paired)
        if before[0].size < 2 or after[0].size != before[0].size:
            return math.nan
        a1, b1, *_ = _line(*before)
        a2, b2, *_ = _line(*after)
    except (np.linalg.LinAlgError, ZeroDivisionError, ValueError):
        return math.nan
    return b2 / a2 - b1 / a1


def _side_change(sectors: Sequence[SectorSpacing], shift: Sequence[float]) -> float:
    """How far the mean difference of the two sides moves when each sector's centre moves by ``shift``."""
    known = [sector.center if sector.used and math.isfinite(float(delta)) else math.nan
             for sector, delta in zip(sectors, shift)]
    before = _sides(sectors, known)[0]
    after = _sides(sectors, [centre + float(delta) for centre, delta in zip(known, shift)])[0]
    return after - before


def sectors_of_chi(width: float = SECTOR_DEG) -> list[tuple[float, float]]:
    """Sectors of signed χ from −90° to 90°, ``width`` wide (symmetric about 0)."""
    count = int(round(180.0 / width))
    edges = np.linspace(-90.0, 90.0, count + 1)
    return [(float(lo), float(hi)) for lo, hi in zip(edges[:-1], edges[1:])]


__all__ = [
    "FEW_POINTS", "GAPPED", "LEAST_SECTORS", "LEAST_SPAN", "LINE_CHI2", "NARROW", "NOT_CONVERGED", "NOT_LINEAR",
    "NO_SHAPES", "ON_BOUND", "POOR_FIT", "RingSpacing", "SECTOR_DEG", "SIDES", "SIDES_FAR", "SIDES_UNPAIRED", "SPAN", "STANDS", "SectorSpacing", "TEMPLATES",
    "TOO_FEW", "WEAK", "along_ring", "fit_sector", "sectors_of_chi",
]
