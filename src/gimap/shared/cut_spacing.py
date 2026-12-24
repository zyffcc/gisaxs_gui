"""The length 2π/q* of a horizontal GISAXS cut I(qy) and the ordered structure its maxima name (Physics and Methods 8.4).

Run Automatic Analysis and Analyze's numbers without a model read the cut the same way: the half (or the mean of both
halves) a fit would take (``signed_cut``), the peak search of ``radial_peaks`` with a background window of 0.02 Å⁻¹,
maxima at least ten bins from qy = 0. The strongest resolved side maximum (SNR ≥ 5) gives 2π/q*, unless the innermost
maximum of the cut itself (``broad_maximum``) lies inside it: the correlation peak of particles is broad, and the
search, which looks at the cut minus a background, can take it for background or for a change of slope (or fail to
fit it over a gap), and keep only a weak maximum far out; the interference maximum of particles that do not overlap
lies inside the first side maximum of their form factor, so the innermost maximum is the one 2π/q* is about, and a
more significant one farther out is named beside it (``Spacing.outer``); without either, the
strongest shoulder (SNR ≥ 5) where the log-log slope of the cut flattens between two steeper stretches
(``slope_flattening``): a change of slope, a hint rather than a measurement. The search finds a "shoulder" on the
bend of any central peak too (a third of its width out, wherever the cut starts); there the slope only steepens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from .mesophase import LATTICES, Structure, structure
from .profiles import Profile
from .radial_peaks import BROAD_RELATIVE_WIDTH, find_peaks
from .signed_cut import choose_halves, prepare_cut

SPACING_MIN_POINTS = 10
"""Maxima closer to qy = 0 than this many bins belong to the central peak."""
SPACING_WINDOW = 0.02
"""Background window of the peak search, Å⁻¹."""
SHOULDER_MIN_SNR = 5.0
MAXIMUM_Z = 5.0
"""A broad maximum: the cut at the maximum lies this many standard errors above its lowest mean on either side. The
dips are the lowest points either side, chosen on the same noisy cut, and a cut has many local maxima: 5, as for a
shoulder, keeps cuts of noise alone from giving one."""
MAXIMUM_DEPTH = 0.03
"""… and this fraction of the peak's intensity: a dip of a few per mille in strong counts is no maximum to read."""
SLOPE_WINDOW = 1.15
"""The local log-log slope at q is that of a weighted line through ln I against ln q over q/1.15 to 1.15 q."""
FLATTENING_Z = 5.0
"""A shoulder: the slope there is this many standard errors less steep than the steepest slope inside it and than
the steepest slope outside it …"""
FLATTENING_MIN = 0.25
"""… and by at least this much: in strong counts a ripple of a few hundredths in the slope is no change of slope."""
OUTER_RATIO = 1.15
"""A maximum farther out than this × q* is another maximum of the cut, not the one 2π/q* is read at."""
NOT_REFLECTIONS = frozenset({"spike", "broad", "fit_failed"})
GAP_STEPS = 3.0
"""Measured points of a cut more than this many median steps apart leave a gap (a module gap, the beam stop)."""
"""Maxima that are no Bragg reflection of an ordered film: a spike, a halo (wider than ``BROAD_RELATIVE_WIDTH`` of its
q: the correlation peak of particles, a form factor), a maximum whose fit failed."""


@dataclass(frozen=True)
class Spacing:
    q: float
    """|qy| of the side maximum (Å⁻¹)."""
    distance_nm: float
    """2π / q* in nm: a length scale of the cut, not necessarily the particle spacing (a form factor or the beam
    tail makes a shoulder too; BornAgain simulations without interference show one). The name is kept for the
    records that store it."""
    snr: float
    kind: str = "maximum"
    """``maximum`` (a resolved side peak), ``broad_maximum`` (a maximum of the cut itself that the peak search does
    not resolve, as a rule wider than 15 % of its q: the correlation peak of particles or a maximum of their form
    factor, whose position the form factor and the background under it move by more than its statistical error) or
    ``shoulder`` (a change of slope only: a hint, not a measurement)."""
    q_err: float = math.nan
    """The standard error of ``q`` from the fit of a resolved maximum (Å⁻¹); NaN for the other kinds."""
    outer: Optional[tuple[float, float]] = None
    """``(|qy| in Å⁻¹, significance)`` of the most significant maximum of the cut (``broad_maxima``) farther out than
    ``OUTER_RATIO`` × ``q``, when it is more significant than every maximum at or inside ``q``: a maximum of the form
    factor or a second order, which a model fit tells apart; ``None`` otherwise."""

    @property
    def distance_err_nm(self) -> float:
        """The standard error of ``distance_nm`` (NaN without ``q_err``)."""
        return 2.0 * math.pi * self.q_err / self.q ** 2 / 10.0


def reflections(peaks, q_min: float) -> list:
    """The maxima of ``peaks`` that can be reflections: beyond ``q_min``, sharp, not a spike and fitted."""
    return [peak for peak in peaks if abs(peak.q) >= q_min and not NOT_REFLECTIONS.intersection(peak.flags)]


def ordered_structure(peaks, *, q_min: float, step: float) -> Optional[Structure]:
    """The ordered structure the sharp side maxima of I(qy) beyond ``q_min`` are consistent with (``shared.mesophase``:
    the ratios of their positions, δ half a bin), or None when they name none. When not all of them fit one
    structure, its prominent maxima are judged (their significance as their strength): a weak maximum between the
    reflections, such as a lobe of the particles' form factor, then does not hide the lattice."""
    kept = sorted((abs(float(peak.q)), float(peak.snr)) for peak in reflections(peaks, q_min))
    positions, delta = [q for q, _snr in kept], 0.5 * float(step or 0.0)
    found = structure(positions, delta)
    if not found.ok:
        found = structure(positions, delta, [snr for _q, snr in kept])
    return found if found.ok else None


def ring_structure(found, qz: float) -> Optional[Structure]:
    """The ordered structure the side maxima of a cut along q_y at ``qz`` (Å⁻¹) name as rings: their ratios in
    |q| = (q_y² + q_z²)^½ (Physics and Methods 8.4), the structure's q in |q|; None when they name none."""
    if not (math.isfinite(qz) and qz >= 0) or not getattr(found, "peaks", None):
        return None
    lifted = []
    for peak in found.peaks:
        if abs(float(peak.q)) < found.q_min:
            continue
        q = math.hypot(float(peak.q), qz)
        width = float(peak.fwhm) * abs(float(peak.q)) / q  # (a ring crosses the band aslant: its q_y width is wider)
        flags = tuple(flag for flag in peak.flags if flag != "broad")
        if not (math.isfinite(width) and width <= BROAD_RELATIVE_WIDTH * q):
            flags += ("broad",)
        lifted.append(replace(peak, q=q, fwhm=width, flags=flags))
    return ordered_structure(lifted, q_min=0.0, step=float(getattr(found, "step", 0.0) or 0.0))


FITTED_MIN = 4
"""Maxima a lattice must take as rings with q′_z fitted (one free parameter more than at a known q′_z)…"""
FITTED_MIN_CUBIC = 6
"""… and a cubic one, whose reflections lie so close that five maxima at random in q fall on them in about 3 % of
cases with q′_z free, six in under 2 % (fewer than at a known q′_z with four)."""
FITTED_PAIRS = 6
"""The lowest reflections of a lattice the first maxima are tried as, for the q′_z a pair of them gives."""


@dataclass(frozen=True)
class FittedRings:
    """Rings with q′_z fitted: the lattice in |q| at that q′_z, and q′_z with its standard error (Å⁻¹)."""

    structure: Structure
    qz: float
    qz_err: float


def ring_structure_fitted(found, low: float, high: float) -> Optional[FittedRings]:
    """The ordered structure the side maxima of a cut along q_y name as rings crossed at one q′_z between ``low`` and
    ``high`` (Å⁻¹), with q′_z free (Physics and Methods 8.4): q_y,j² = Q₁² m_j/m₁ − q′_z², so that q′_z drops out
    of the differences of q_y². Each pair of the first maxima, taken as a pair of a lattice's lowest reflections,
    gives a q′_z; the maxima are indexed in |q| there (``ring_structure``), q′_z is refitted by weighted least squares
    over the maxima matched, and they are indexed again. At least ``FITTED_MIN`` maxima matched (``FITTED_MIN_CUBIC``
    for a cubic lattice); the most matched, then the fewest reflections unseen, then the smallest relative error of
    Q₁, wins, and another lattice that takes as many at another q′_z joins its ``also``. None when none indexes."""
    if not getattr(found, "peaks", None) or not (0.0 <= low < high):
        return None
    half_bin = 0.5 * float(getattr(found, "step", 0.0) or 0.0)
    errors = {}  # (σ of each maximum's q_y: its own, at least half a bin)
    for peak in found.peaks:
        q, error = abs(float(peak.q)), float(getattr(peak, "q_err", 0.0) or 0.0)
        if q >= found.q_min and math.isfinite(q) and not (set(peak.flags) - {"broad"}) & NOT_REFLECTIONS:
            errors[q] = max(error if math.isfinite(error) else 0.0, half_bin, 1e-6)
    q = sorted(errors)
    candidates = set()
    for lattice in LATTICES:
        squares = lattice.squares[:FITTED_PAIRS]
        for i in range(min(3, len(q))):
            for j in range(i + 1, min(i + 4, len(q))):
                for a in range(len(squares)):
                    for b in range(a + 1, len(squares)):
                        c = (q[j] ** 2 - q[i] ** 2) / (squares[b] - squares[a])
                        z2 = c * squares[a] - q[i] ** 2
                        if c > 0 and z2 >= 0 and low <= math.sqrt(z2) <= high:
                            candidates.add(round(math.sqrt(z2), 7))
    best = {}
    for qz in sorted(candidates):
        refitted = _refit(found, ring_structure(found, qz), qz, errors, low, high)
        if refitted is None:
            continue
        found_here = refitted.structure
        rank = (len(found_here.matched), -len(found_here.missing), -found_here.q1_err / found_here.q1)
        key = found_here.lattice.key
        if key not in best or rank > best[key][0]:
            best[key] = (rank, refitted)
    if not best:
        return None
    ranked = sorted(best.values(), key=lambda item: item[0], reverse=True)
    winner = ranked[0][1]
    named = {name for name, _unseen in winner.structure.also}
    others = [(item.structure.lattice.name, ":".join(item.structure.lattice.label(m) for m in item.structure.missing))
              for rank, item in ranked[1:] if rank[0] >= ranked[0][0][0] and item.structure.lattice.name not in named]
    if not others:
        return winner
    return FittedRings(replace(winner.structure, also=(*winner.structure.also, *others)), winner.qz, winner.qz_err)


def _enough(found: Optional[Structure]) -> bool:
    return found is not None and len(found.matched) >= (FITTED_MIN_CUBIC if found.lattice.cubic else FITTED_MIN)


def _refit(found, indexed: Optional[Structure], qz: float, errors: dict, low: float, high: float):
    """``FittedRings`` of the maxima ``indexed`` at ``qz``: q_y² = c·m − q′_z² by least squares weighted with
    σ(q_y²) = 2 q_y σ(q_y), indexed again at the q′_z found (and fitted again when that matches other maxima); Q₁ =
    (c·m₁)^½ with the fit's error, at least the indexing's. None when q′_z leaves the bracket or the lattice changes."""
    if not _enough(indexed):
        return None
    for _round in range(2):
        fitted = _least_squares(indexed, qz, errors)
        if fitted is None or not low <= fitted[1] <= high:
            return None
        again = ring_structure(found, fitted[1])
        if not _enough(again) or again.lattice.key != indexed.lattice.key:
            return None
        if again.matched == indexed.matched:
            (c, qz, c_err, qz_err), m1 = fitted[:4], again.lattice.squares[0]
            q1 = math.sqrt(c * m1)
            q1_err = 0.5 * c_err * m1 / q1  # (Q₁ = (c·m₁)^½)
            return FittedRings(replace(again, q1=q1, q1_err=max(float(again.q1_err), q1_err)), qz, qz_err)
        indexed, qz = again, fitted[1]
    return None


def _least_squares(indexed: Structure, qz: float, errors: dict):
    """``(c, q′_z, σ(c), σ(q′_z))`` of q_y,j² = c·m_j − q′_z² over the maxima ``indexed`` at ``qz``; the covariance
    scaled by the reduced χ² when it exceeds 1. None when the fit is singular or q′_z² ≤ 0."""
    squares = np.array(indexed.matched, dtype=float)
    q_y = np.array([math.sqrt(max(p * p - qz * qz, 0.0)) for p in indexed.positions])
    sigma = np.array([2.0 * value * _error_of(errors, value) for value in q_y])
    if len(squares) < 3 or not np.all(sigma > 0):
        return None
    design = np.vstack([squares, -np.ones_like(squares)]).T / sigma[:, None]
    try:
        (c, z2), *_rest = np.linalg.lstsq(design, q_y ** 2 / sigma, rcond=None)
        covariance = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return None
    if not (c > 0 and z2 > 0):
        return None
    residual = (q_y ** 2 - (c * squares - z2)) / sigma
    covariance = covariance * max(1.0, float(np.sum(residual ** 2)) / max(len(squares) - 2, 1))
    qz = math.sqrt(z2)
    return c, qz, math.sqrt(max(covariance[0, 0], 0.0)), 0.5 * math.sqrt(max(covariance[1, 1], 0.0)) / qz


def _error_of(errors: dict, q_y: float) -> float:
    """σ of the maximum nearest ``q_y`` (the q_y of a matched |q|)."""
    return errors[min(errors, key=lambda value: abs(value - q_y))]


def ring_q1(found: Structure, qz_from: float, qz_to: float) -> float:
    """Q₁ of rings indexed at ``qz_from`` refitted with the same reflections at ``qz_to``: the q_y of each stays."""
    ratios = [math.sqrt(m / found.lattice.squares[0]) for m in found.matched]
    lifted = [math.hypot(math.sqrt(max(q * q - qz_from * qz_from, 0.0)), qz_to) for q in found.positions]
    return sum(r * q for r, q in zip(ratios, lifted)) / sum(r * r for r in ratios)


def first_reflection(found) -> Optional[tuple[float, float]]:
    """``(|q_y|, FWHM)`` in Å⁻¹ of the maximum whose rod a frame is searched for: the first reflection of the ordered
    structure a ``CutSpacing`` names (its first maximum matched), else its side maximum, resolved or broad (not a
    shoulder or a bound), when a resolved peak on it is no wider than ``NARROW`` of its q: a broad hump of particles
    is left out, since a background fitted under it takes the hump itself. The FWHM is that of the resolved peak on
    the maximum (``BROAD_WIDTH`` of q for a structure's reflection without one); None otherwise."""
    structure = getattr(found, "structure", None)
    spacing = getattr(found, "spacing", None)
    if structure is not None:
        first = float(structure.positions[0]) if structure.positions else float(structure.q1)
    elif spacing is not None and spacing.kind in ("maximum", "broad_maximum"):
        first = float(spacing.q)
    else:
        return None
    if not (math.isfinite(first) and first > 0):
        return None
    if found.peaks:
        peak = min(found.peaks, key=lambda item: abs(abs(float(item.q)) - first))
        width = float(peak.fwhm)
        if _same_maximum(peak, first) and math.isfinite(width) and 0 < width <= NARROW * first:
            return first, width
    return (first, BROAD_WIDTH * first) if structure is not None else None


BROAD_WIDTH = 0.15
"""The FWHM assumed, as a share of q, for a structure's reflection without a resolved peak on it."""
NARROW = 0.25
"""A side maximum is looked for up the frame when its resolved peak is no wider than this share of its q."""


def _strongest(peaks):
    """The highest SNR, among the peaks not cut off by the end of the searched range when there are any: the tail of
    the central peak where the search starts is strong in counts but has no position of its own (``at_edge``)."""
    inside = [peak for peak in peaks if "at_edge" not in peak.flags]
    return max(inside or peaks, key=lambda peak: peak.snr)


def first_reflection_error(found) -> float:
    """The standard error (Å⁻¹) of ``first_reflection``'s q: that of the resolved peak on it, else half the cut's
    q step; 0 when neither is known."""
    first = first_reflection(found)
    step = 0.5 * float(getattr(found, "step", 0.0) or 0.0)
    if first is None or not getattr(found, "peaks", None):
        return step
    peak = min(found.peaks, key=lambda item: abs(abs(float(item.q)) - first[0]))
    error = float(getattr(peak, "q_err", math.nan))
    return error if _same_maximum(peak, first[0]) and math.isfinite(error) and error > 0 else step


def _same_maximum(peak, q_found: float) -> bool:
    """Whether the cut's own maximum at ``q_found`` lies on ``peak`` (within its FWHM, or 2 % of q without one)."""
    width = float(getattr(peak, "fwhm", math.nan))
    reach = width if math.isfinite(width) and width > 0 else 0.02 * abs(float(peak.q))
    return abs(abs(float(peak.q)) - abs(float(q_found))) <= reach


def broad_maximum(q, intensity, error, q_min: float) -> Optional[tuple[float, float]]:
    """The innermost maximum of the measured cut beyond ``q_min`` (``broad_maxima``): (|qy| in Å⁻¹, its
    significance), or None."""
    found = broad_maxima(q, intensity, error, q_min)
    return found[0] if found else None


def broad_maxima(q, intensity, error, q_min: float) -> list[tuple[float, float]]:
    """The maxima of the measured cut beyond ``q_min``: (|qy| in Å⁻¹, its significance) of each, inside out.

    The peak search finds peaks in the cut minus a background, where a change of slope looks like a peak too and a
    broad peak can be taken for background; this asks the cut itself. A local maximum of the cut (smoothed over two
    bins to find it) counts when its mean over ``h`` either side lies ``MAXIMUM_Z`` standard errors and
    ``MAXIMUM_DEPTH`` above the mean at the lowest point between ``q_min`` and it, and above that at the lowest point
    within twice that distance beyond it (or up to the end of the cut); both dips at least four bins away. ``h`` is a
    quarter of the distance to the nearer dip, at least two bins and at most 0.45 of it, so that the means of the
    maximum and of its dips never share a bin. Its position is the vertex of a parabola through the smoothed cut at the
    maximum and its neighbours, when they are evenly spaced (else the maximum's bin). The significance is the smaller
    of the two drops in standard errors."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks as local_maxima

    q = np.abs(np.asarray(q, dtype=float))
    intensity, error = np.asarray(intensity, dtype=float), np.asarray(error, dtype=float)
    keep = np.isfinite(q) & np.isfinite(intensity) & np.isfinite(error) & (error > 0)
    if keep.sum() < 2 * SPACING_MIN_POINTS:
        return []
    order = np.argsort(q[keep])
    q, intensity, error = q[keep][order], intensity[keep][order], error[keep][order]
    step = float(np.median(np.diff(q)))
    if not step > 0:
        return []
    smooth = gaussian_filter1d(intensity, 2.0)  # only to find the maxima: the test uses the cut and its errors
    first = int(np.searchsorted(q, q_min))

    def mean(at: float, half: float):
        near = np.abs(q - at) <= half
        count = int(near.sum())
        return (float(intensity[near].mean()), float(np.sqrt(np.sum(error[near] ** 2)) / count)) if count else None

    found = []
    for index in local_maxima(smooth)[0]:
        if index <= first or index >= len(q) - 1:
            continue
        inner = first + int(np.argmin(smooth[first:index]))
        width = q[index] - q[inner]
        outer_end = min(len(q) - 1, int(np.searchsorted(q, q[index] + 2.0 * width)))
        if width < 4.0 * step or outer_end <= index:  # a maximum needs the cut on both sides
            continue
        outer = index + 1 + int(np.argmin(smooth[index + 1:outer_end + 1]))
        nearer = min(width, q[outer] - q[index])
        if nearer < 4.0 * step:
            continue
        half = min(max(0.25 * nearer, 2.0 * step), 0.45 * nearer)
        top = mean(q[index], half)
        if top is None or top[0] <= 0:
            continue
        drops = []
        for dip in (inner, outer):
            low = mean(q[dip], half)
            if low is None:
                break
            drop = top[0] - low[0]
            if drop < MAXIMUM_DEPTH * top[0]:
                break
            drops.append(drop / math.hypot(top[1], low[1]))
        if len(drops) < 2 or min(drops) < MAXIMUM_Z:
            continue
        position = float(q[index])
        spacings = (q[index] - q[index - 1], q[index + 1] - q[index])
        if max(spacings) <= 1.5 * step:  # no gap beside it: the vertex of the parabola
            left, centre, right = smooth[index - 1:index + 2]
            curvature = left - 2.0 * centre + right
            if curvature < 0:
                position += float(np.clip(0.5 * (left - right) / curvature, -1.0, 1.0)) * 0.5 * sum(spacings)
        if position <= 0:
            continue
        found.append((position, float(min(drops))))
    return found


def rise_to_end(q, intensity, error, q_min: float) -> Optional[tuple[float, float, float, float]]:
    """A cut that rises to the end of its range: ``(|qy| of its lowest point, |qy| from which it is highest, |qy| of
    its end, significance)``, or None. Beyond ``q_min`` the cut (smoothed over two bins to find them) falls to its
    lowest point, at least four bins past ``q_min``, and rises from it to the end, its highest point in the last
    stretch ``h`` (as in ``broad_maximum``: a quarter of the distance from the lowest point to the end, at least two
    bins and at most 0.45 of it); the mean over that stretch lies ``MAXIMUM_Z`` standard errors and
    ``MAXIMUM_DEPTH`` above the mean over ``h`` either side of the lowest point. Each mean takes at least three
    points, and the last stretch half its bins (not one bin beyond a gap of the detector). A side maximum the end of the
    detector cuts off (the correlation peak of particles early in growth, before it moves inside the range): it lies
    beyond the start of that stretch."""
    from scipy.ndimage import gaussian_filter1d

    q = np.abs(np.asarray(q, dtype=float))
    intensity, error = np.asarray(intensity, dtype=float), np.asarray(error, dtype=float)
    keep = np.isfinite(q) & np.isfinite(intensity) & np.isfinite(error) & (error > 0)
    if keep.sum() < 2 * SPACING_MIN_POINTS:
        return None
    order = np.argsort(q[keep])
    q, intensity, error = q[keep][order], intensity[keep][order], error[keep][order]
    step = float(np.median(np.diff(q)))
    if not step > 0:
        return None
    smooth = gaussian_filter1d(intensity, 2.0)
    first = int(np.searchsorted(q, q_min))
    if first >= q.size - 8:
        return None
    dip = first + int(np.argmin(smooth[first:]))
    distance = float(q[-1] - q[dip])
    if dip < first + 4 or distance < 8.0 * step:
        return None
    half = min(max(0.25 * distance, 2.0 * step), 0.45 * distance)
    end = q >= q[-1] - half
    if q[dip + int(np.argmax(smooth[dip:]))] < q[-1] - half:  # (a maximum inside: not a rise to the end)
        return None
    low = np.abs(q - q[dip]) <= half
    if int(low.sum()) < 3 or int(end.sum()) < max(3, int(0.5 * half / step)):
        return None
    top, bottom = float(intensity[end].mean()), float(intensity[low].mean())
    spread = math.hypot(float(np.sqrt(np.sum(error[end] ** 2))) / int(end.sum()),
                        float(np.sqrt(np.sum(error[low] ** 2))) / int(low.sum()))
    rise = top - bottom
    if top <= 0 or rise < MAXIMUM_DEPTH * top or not spread > 0 or rise / spread < MAXIMUM_Z:
        return None
    return float(q[dip]), float(q[end][0]), float(q[-1]), float(rise / spread)


def _local_slopes(q, intensity, error):
    """d ln I / d ln q and its standard error at every point of the cut (``SLOPE_WINDOW``, at least five points), and
    the first and last point of each window (wider than the window near the start or beside a gap)."""
    lq, ly, weight = np.log(q), np.log(intensity), (intensity / error) ** 2
    half = math.log(SLOPE_WINDOW)
    slopes, errors = np.full(q.size, np.nan), np.full(q.size, np.nan)
    first, last = np.arange(q.size), np.arange(q.size)
    for index in range(q.size):
        near = np.flatnonzero(np.abs(lq - lq[index]) <= half)
        if near.size < 5:
            near = np.sort(np.argsort(np.abs(lq - lq[index]))[:5])
        first[index], last[index] = near[0], near[-1]
        w, x = weight[near], lq[near]
        x = x - np.average(x, weights=w)
        sxx = float(np.sum(w * x * x))
        if sxx > 0:
            slopes[index], errors[index] = float(np.sum(w * x * ly[near])) / sxx, 1.0 / math.sqrt(sxx)
    return slopes, errors, first, last


def slope_flattening(q, intensity, error, q_shoulder: float, q_min: float) -> Optional[float]:
    """The significance of a change of slope at ``q_shoulder``: None unless the log-log slope somewhere within 0.65–1.35
    of it is ``FLATTENING_Z`` standard errors and ``FLATTENING_MIN`` less steep than the steepest slope between
    ``q_min`` and 1/1.15² of that point, and than the steepest between 1.15² and 2.5 times it (the slope windows of
    the three share no point). A side peak or a shoulder of particles flattens the slope of the falling cut; the bend
    of a central peak or a Guinier knee only steepens it, and a power law falling into a flat background flattens it
    for good."""
    q = np.abs(np.asarray(q, dtype=float))
    intensity, error = np.asarray(intensity, dtype=float), np.asarray(error, dtype=float)
    keep = (q > 0) & np.isfinite(q) & np.isfinite(intensity) & (intensity > 0) & np.isfinite(error) & (error > 0)
    if keep.sum() < 2 * SPACING_MIN_POINTS:
        return None
    order = np.argsort(q[keep])
    q, intensity, error = q[keep][order], intensity[keep][order], error[keep][order]
    slopes, errors, first, last = _local_slopes(q, intensity, error)
    apart = SLOPE_WINDOW ** 2
    best = None
    for index in np.flatnonzero((q >= 0.65 * q_shoulder) & (q <= 1.35 * q_shoulder)):
        at, at_err = slopes[index], errors[index]
        if not np.isfinite(at):
            continue
        zs = []
        inside, outside = last < first[index], first > last[index]  # windows that share no point with this one
        for lo, hi, apart_from in ((q_min, q[index] / apart, inside), (q[index] * apart, 2.5 * q[index], outside)):
            near = np.flatnonzero((q >= lo) & (q <= hi) & np.isfinite(slopes) & apart_from)
            if near.size == 0:
                break
            steepest = near[np.argmin(slopes[near])]
            drop = at - slopes[steepest]
            if drop < FLATTENING_MIN:
                break
            zs.append(drop / math.hypot(at_err, errors[steepest]))
        if len(zs) == 2 and min(zs) >= FLATTENING_Z and (best is None or min(zs) > best):
            best = float(min(zs))
    return best


def _outer(maxima, q: float, snr: float) -> Optional[tuple[float, float]]:
    """``Spacing.outer`` of a 2π/q* read at ``q`` with significance ``snr`` among the cut's ``maxima``
    (``broad_maxima``): more significant than it and than every maximum at or inside it."""
    beyond = [item for item in maxima if item[0] > OUTER_RATIO * q]
    inside = [item[1] for item in maxima if item[0] <= OUTER_RATIO * q]
    top = max(beyond, key=lambda item: item[1]) if beyond else None
    return top if top is not None and top[1] > max([snr, *inside]) else None


def spacing_from_peaks(peaks, *, q_min: float, cut=None) -> Optional[Spacing]:
    """The strongest resolved side maximum (SNR ≥ 5) away from qy = 0 as a length 2π/q*, unless the innermost maximum
    of the cut itself lies inside it and not on it; else that maximum; else the strongest shoulder where the slope of
    the cut flattens (``cut``: its q, intensity and standard errors; without it no broad maximum is looked for and
    shoulders are not checked). A broad maximum's ``snr`` is its significance (``broad_maxima``); a more significant
    maximum farther out is ``Spacing.outer``."""
    side = [peak for peak in peaks if abs(peak.q) >= q_min and "spike" not in peak.flags]
    resolved = [peak for peak in side if "broad" not in peak.flags and "fit_failed" not in peak.flags
                and peak.snr >= SHOULDER_MIN_SNR]  # the search keeps maxima from 3 σ ("weak"): one in many is noise
    maxima = [] if cut is None else broad_maxima(*cut, q_min)
    found = maxima[0] if maxima else None
    best = _strongest(resolved) if resolved else None
    if best is not None and found is not None and found[0] < abs(float(best.q)) and not _same_maximum(best, found[0]):
        inner = [peak for peak in resolved if _same_maximum(peak, found[0])]  # (resolved too: its q and ±)
        best = _strongest(inner) if inner else None  # the cut's innermost maximum is the correlation peak
    if best is not None:
        kind = "maximum"
    elif found is not None:
        return Spacing(found[0], 2.0 * math.pi / found[0] / 10.0, found[1], "broad_maximum",
                       outer=_outer(maxima, found[0], found[1]))
    else:
        shoulders = [peak for peak in side if peak.snr >= SHOULDER_MIN_SNR]
        if cut is not None:
            shoulders = [peak for peak in shoulders if slope_flattening(*cut, abs(float(peak.q)), q_min) is not None]
        if not shoulders:
            return None
        best, kind = _strongest(shoulders), "shoulder"
    q = abs(float(best.q))
    q_err = float(getattr(best, "q_err", math.nan)) if kind == "maximum" else math.nan
    return Spacing(q, 2.0 * math.pi / q / 10.0, float(best.snr), kind, q_err if math.isfinite(q_err) else math.nan,
                   outer=_outer(maxima, q, float(best.snr)) if kind == "maximum" else None)


@dataclass(frozen=True)
class CutSpacing:
    spacing: Optional[Spacing]
    structure: Optional[Structure]
    peaks: tuple
    side: str
    note: str
    q_min: float
    rise: Optional[tuple[float, float, float, float]] = None
    """Without a side maximum: the cut rising to the end of its range (``rise_to_end``), else None."""
    step: float = 0.0
    """The cut's median q step (Å⁻¹): a maximum's position is uncertain by half of it."""
    gaps: tuple[tuple[float, float], ...] = ()
    """The |q_y| ranges (Å⁻¹) between measured points more than ``GAP_STEPS`` steps apart: no maximum is seen there."""
    q_end: float = math.nan
    """The largest measured |q_y| (Å⁻¹) of the half or mean taken."""


def cut_spacing(q, intensity, sigma, pixels, side: Optional[str] = None, *, min_points: int = SPACING_MIN_POINTS,
                background_window: Optional[float] = None) -> CutSpacing:
    """2π/q* and the ordered structure of the signed cut (``side``: the half a fit takes, ``choose_halves`` when
    ``None``)."""
    if side is None:
        side = choose_halves(q, intensity, pixels, sigma=sigma).fit_side
    prepared = prepare_cut(q, intensity, sigma, pixels, side)
    _marginal, error = prepared.errors_or_estimate()
    search = find_peaks(Profile.of(prepared.q, prepared.intensity, error),
                        background_window=background_window or SPACING_WINDOW)
    step = float(search.step or 0.0)
    q_min = max(1, int(min_points)) * step
    spacing = spacing_from_peaks(search.peaks, q_min=q_min, cut=(prepared.q, prepared.intensity, error))
    structure = ordered_structure(search.peaks, q_min=q_min, step=step)
    rise = (rise_to_end(prepared.q, prepared.intensity, error, q_min)
            if structure is None and (spacing is None or spacing.kind == "shoulder") else None)
    if rise is not None and spacing is not None:
        if spacing.q >= rise[0]:  # (a “shoulder” on the flank of a peak the end cuts off: the bound says more)
            spacing = None
        else:
            rise = None
    measured = np.sort(np.asarray(prepared.q, dtype=float)[np.isfinite(prepared.q)])
    gaps = tuple((float(low), float(high)) for low, high in zip(measured[:-1], measured[1:])
                 if step > 0 and high - low > GAP_STEPS * step)
    return CutSpacing(spacing, structure, tuple(search.peaks), side, prepared.note, q_min, rise, step, gaps,
                      float(measured[-1]) if measured.size else math.nan)


__all__ = ["CutSpacing", "FLATTENING_MIN", "GAP_STEPS", "reflections", "FLATTENING_Z", "MAXIMUM_DEPTH", "MAXIMUM_Z",
           "NOT_REFLECTIONS",
           "OUTER_RATIO", "SHOULDER_MIN_SNR", "SLOPE_WINDOW", "SPACING_MIN_POINTS", "SPACING_WINDOW", "Spacing",
           "broad_maxima", "broad_maximum", "cut_spacing", "first_reflection", "first_reflection_error",
           "ordered_structure", "ring_q1", "FITTED_MIN", "FITTED_MIN_CUBIC", "FittedRings", "ring_structure_fitted",
           "ring_structure", "rise_to_end", "slope_flattening", "spacing_from_peaks"]
