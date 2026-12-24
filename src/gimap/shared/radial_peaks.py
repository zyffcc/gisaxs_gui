"""Bragg peaks of an I(q) profile: position, d-spacing, width, height and significance.

The background under the peaks is a SNIP baseline; each candidate is then
fitted with a Gaussian on a local linear background, weighted by the bins' own
errors (Poisson for photon counts as measured, else the scatter of each bin's
pixels); a single peak whose tails the Gaussian misses is refitted as a
pseudo-Voigt.  At most ``max_peaks`` candidates (``MAX_PEAKS``), the most prominent, are
fitted; the search records how many qualified (``PeakSearch.candidates``), so a
report can say when the list was cut.  A peak must rise ``min_snr`` standard errors *and* ``min_relative_height``
above the background (many pixels per bin make tiny ripples statistically
"significant").  When nothing qualifies, the search says why, with the
strongest feature it saw.

Detector artefacts are flagged ``spike`` (``caveat``): a resolution-limited peak far above its
background (hot pixels, a zinger), and — flag ``step_edges`` — a flat-topped box with an edge within one
bin (a detector row or column segment, a module edge, a gap), wider than a pair of sharp peaks can look.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Optional

import numpy as np

from .profiles import Profile, estimate_background

DEFAULT_BACKGROUND_WINDOW = 0.15
"""Å⁻¹: half width of the widest SNIP step; broader features count as background."""
MIN_POINTS = 12
MAX_PEAKS = 12
"""Candidates fitted by default, the most prominent first: each fit takes time, and a run fits them all."""
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))
GAUSS_AREA = math.sqrt(math.pi / (4.0 * math.log(2.0)))
"""Gaussian area = height × FWHM × GAUSS_AREA."""


def _area_error(height: float, fwhm: float, covariance, first: int, scale: float) -> float:
    """σ of the Gaussian area A = GAUSS_AREA·h·w from the covariance of h (index ``first``) and w (``first`` + 2),
    their correlation included, times ``scale`` (√χ²ᵣ when above 1)."""
    c_hh, c_ww, c_hw = covariance[first, first], covariance[first + 2, first + 2], covariance[first, first + 2]
    variance = fwhm * fwhm * c_hh + height * height * c_ww + 2.0 * height * fwhm * c_hw
    return float(GAUSS_AREA * math.sqrt(max(variance, 0.0)) * scale)

SERIES = {
    "hexagonal": (("1", 1.0), ("√3", math.sqrt(3.0)), ("2", 2.0), ("√7", math.sqrt(7.0)), ("3", 3.0)),
}
"""Ratio series hinted at from a low-q peak. The orders 1 : 2 : 3 … of one spacing are not among them: they are the
layer period (``shared/layer_orders``), found from a spacing fitted to all orders with their errors, which a check of
ratios within 2 % of the lowest peak would contradict."""
SERIES_TOLERANCE = 0.02
SERIES_BELOW = 0.5
"""Series hints start only from a peak below this q (Å⁻¹; d above 12.6 Å): a lamellar stack or a mesophase. The orders
of an atomic lattice (h00 of a perovskite at 1:2:3) are its reflections, which the phases index."""
POOR_FIT_CHI2 = 10.0
"""A peak fit with a reduced χ² above this is flagged ``poor_fit``: the points lie much further from the fitted shape
than their σ (an asymmetric peak, a shoulder, a sloping halo). Its errors are scaled by √χ²_r, as for every fit with
χ²_r above 1 (``_fit_peak``), but the shape they belong to does not describe the points."""
PSEUDO_VOIGT_GAIN = 0.5
"""A single peak a Gaussian leaves above ``POOR_FIT_CHI2`` is refitted as a pseudo-Voigt, which is kept when its χ²_red
is at most this share of the Gaussian's: the tails of a peak broadened by small or strained crystallites, which a
Gaussian widens to take in (its FWHM then exceeds the half-maximum width)."""
BROAD_RELATIVE_WIDTH = 0.15
"""A peak wider than this fraction of its q is a halo (amorphous or liquid-like order)."""
SPIKE_HEIGHT_OVER_BACKGROUND = 5.0
"""A resolution-limited peak this far above its background is a spike, not diffraction."""
STEP_EDGE_RATIO = 3.0
"""A feature whose half-maximum width is this many times the width of its edges (20 → 80 % of its top)
is a box: flat-topped, with edges sharper than any peak shape. A Gaussian's edges take about 40 % of its
FWHM (ratio ≈ 2.4 at most), a Lorentzian's longer; a hard-edged set of pixels — one detector row or column
crossing the rings at a slant (a stuck segment), a module edge, a gap — rises within the binning, however
wide it is and whatever its height above the background. Measured on the profile averaged over three
bins: the row's pixels fall one or two to a bin and make the top a comb."""
STEP_EDGE_SIGNIFICANCE = 10.0
"""The box's top must be this many standard errors (of the three-bin average) above the background."""
STEP_EDGE_BINS = 3
"""At least one edge of a box rises within one bin: 20 → 80 % over at most three bins of the three-bin average.
A pair of overlapping reflections can look flat-topped too, but its edges are those of its peaks: as wide as
they are (two peaks 20 bins wide have edges of about ten)."""
STEP_EDGE_MIN_WIDTH = 15
"""Bins (half-maximum width of the three-bin average) a box needs. Peaks with an edge within one bin are at most
about six bins wide, and a pair of them stays one flat-topped maximum up to about 1.4 widths apart: up to ~15 bins
a box cannot be told from two sharp reflections side by side, and is left a peak."""


@dataclass(frozen=True)
class Peak:
    q: float
    q_err: float
    d: float
    """Lattice spacing 2π/q in Å."""
    d_err: float
    fwhm: float
    fwhm_err: float
    height: float
    """Counts per pixel above the local background."""
    area: float
    background: float
    snr: float
    reduced_chi2: Optional[float]
    flags: tuple[str, ...] = ()
    window: tuple = ()
    """``(q_low, q_high)`` of the points the Gaussian was fitted to (empty when the fit failed)."""
    slope: float = 0.0
    """Slope of the local linear background (per Å⁻¹, about the centre)."""
    joint_with: tuple[float, ...] = ()
    """Centres (Å⁻¹) of the neighbours this peak was fitted together with (``_fit_neighbours_together``); ``window``
    stays the peak's own."""
    area_err: float = math.nan
    """σ of ``area``, from the fit's covariance of height and FWHM (scaled like the other errors)."""
    eta: Optional[float] = None
    """The Lorentzian share η of a pseudo-Voigt (``_refit_pseudo_voigt``); ``None``: the peak is a Gaussian."""
    eta_err: float = math.nan
    gaussian_chi2: Optional[float] = None
    """χ²_red the Gaussian left, for a peak refitted as a pseudo-Voigt."""


GROUP_MAX = 4
"""At most this many neighbouring peaks are fitted together; the next one starts a new group."""
GROUP_SPACING = 3.0
"""Neighbours are fitted together only when their centres lie within this many times the sum of their FWHM."""
GROUP_WIDTH_CHANGE = 2.0
"""A joint fit that changes a peak's FWHM by more than this factor (or makes it a halo) is not kept: it describes the
curve differently (a curved background taken up by a broad Gaussian), not the same peaks better."""


@dataclass(frozen=True)
class PeakSearch:
    peaks: tuple[Peak, ...]
    x_range: tuple[float, float]
    points: int
    step: float
    background_window: float
    min_snr: float
    min_relative_height: float
    strongest: Optional[dict]
    """The most significant bump seen, qualifying or not: q, snr, relative_height."""
    reason: str
    """Why no peak was reported ("" when there are peaks)."""
    series: tuple[str, ...]
    baseline_x: np.ndarray
    baseline_y: np.ndarray
    data_y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    data_sigma: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """The measured profile on ``baseline_x`` (to draw a fit)."""
    candidates: int = 0
    """Maxima that passed the thresholds (SNR, relative height, width), before the cap."""
    max_peaks: int = MAX_PEAKS
    """The cap: at most this many candidates, the most prominent, were fitted."""
    unfitted: tuple[tuple[float, float], ...] = ()
    """The candidates beyond the cap, not fitted: their q and full width at half prominence (Å⁻¹)."""

    @property
    def truncated(self) -> bool:
        """More candidates qualified than were fitted: the peak list (and its series hints) is the
        ``max_peaks`` most prominent of ``candidates``."""
        return self.candidates > self.max_peaks

    def background_at(self, q: float) -> Optional[float]:
        if self.baseline_x.size == 0:
            return None
        return float(np.interp(q, self.baseline_x, self.baseline_y))


def orientation_half_width(peak: Peak, step: float) -> float:
    """Half width in q of the azimuthal extraction around a fitted radial peak."""
    half = max(0.75 * peak.fwhm, 2.0 * step)
    return min(half, 0.04 * peak.q) if "broad" in peak.flags else half


def orientation_peak_rows(search: PeakSearch) -> list[dict]:
    """Radial peak assignments use the fitted width; texture uses the actual integration window."""
    rows = []
    for peak in search.peaks:
        half = orientation_half_width(peak, search.step)
        rows.append({"q": peak.q, "q_err": peak.q_err if math.isfinite(peak.q_err) else None,
                     "fwhm": peak.fwhm, "q_window": [peak.q - half, peak.q + half]})
    return rows


def _gaussian_line(x, height, center, fwhm, b0, b1):
    width = fwhm / FWHM_PER_SIGMA
    return height * np.exp(-0.5 * ((x - center) / width) ** 2) + b0 + b1 * (x - center)


def _local_snr(residual: np.ndarray, sigma: np.ndarray, index: int, half_points: int = 1) -> float:
    """Mean residual over ±``half_points`` bins divided by its standard error."""
    half_points = max(1, int(half_points))
    start, stop = max(0, index - half_points), min(residual.size, index + half_points + 1)
    center = float(residual[start:stop].mean())
    error = float(np.sqrt((sigma[start:stop] ** 2).sum()) / (stop - start))
    return center / error if error > 0 else 0.0


def _fit_peak(data: Profile, index: int, width_points: float, baseline: np.ndarray):
    """Gaussian + linear background around ``index``; ``None`` when the fit is not usable."""
    from scipy.optimize import curve_fit

    step = data.step()
    guess_fwhm = max(width_points * step, 2.0 * step)
    half = max(3.0 * guess_fwhm, 5.0 * step)
    x0 = float(data.x[index])
    window = (data.x >= x0 - half) & (data.x <= x0 + half)
    if int(window.sum()) < 7:
        return None
    x, y, sigma = data.x[window], data.y[window], data.sigma[window]
    start = [max(float(data.y[index] - baseline[index]), 1e-12), x0, guess_fwhm, float(baseline[index]), 0.0]
    bounds = ([0.0, x0 - half, 0.5 * step, -np.inf, -np.inf], [np.inf, x0 + half, 2.0 * half, np.inf, np.inf])
    try:
        params, covariance = curve_fit(
            _gaussian_line, x, y, p0=start, sigma=sigma, absolute_sigma=True, bounds=bounds, maxfev=5000
        )
    except (RuntimeError, ValueError):
        return None
    if not np.all(np.isfinite(params)) or not np.all(np.isfinite(covariance)):
        return None
    height, center, fwhm, b0, b1 = (float(value) for value in params)
    if not (x[0] < center < x[-1]) or fwhm >= 2.0 * half * 0.999 or height <= 0:
        return None
    dof = max(1, x.size - 5)
    chi2 = float((((y - _gaussian_line(x, *params)) / sigma) ** 2).sum() / dof)
    scale = max(1.0, math.sqrt(chi2))
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None)) * scale
    errors = np.append(errors, _area_error(height, fwhm, covariance, 0, scale))  # [5]: σ of the area
    return height, center, fwhm, b0, errors, chi2, b1, (float(x[0]), float(x[-1]))


def _pseudo_voigt_line(x, height, center, fwhm, eta, b0, b1):
    u = (x - center) / fwhm
    shape = eta / (1.0 + 4.0 * u * u) + (1.0 - eta) * np.exp(-4.0 * math.log(2.0) * u * u)
    return height * shape + b0 + b1 * (x - center)


def pseudo_voigt_area(height: float, fwhm: float, eta: float) -> float:
    """Area of η L + (1 − η) G of one height and FWHM: h w (η π/2 + (1 − η) √(π / (4 ln 2)))."""
    return height * fwhm * (eta * 0.5 * math.pi + (1.0 - eta) * GAUSS_AREA)


def _refit_pseudo_voigt(data: Profile, peak: Peak, step: float) -> Peak:
    """``peak`` refitted as η L + (1 − η) G of one FWHM on its line, over its window, when that describes the points
    clearly better (``PSEUDO_VOIGT_GAIN``); else ``peak`` as it was."""
    from scipy.optimize import curve_fit

    low, high = peak.window
    inside = (data.x >= low) & (data.x <= high) & np.isfinite(data.y) & np.isfinite(data.sigma) & (data.sigma > 0)
    x, y, sigma = data.x[inside], data.y[inside], data.sigma[inside]
    if x.size < 9:
        return peak
    lower = [0.0, low, 0.5 * step, 0.0, -np.inf, -np.inf]
    upper = [np.inf, high, high - low, 1.0, np.inf, np.inf]
    start = np.clip([peak.height, peak.q, peak.fwhm, 0.5, peak.background, peak.slope], np.add(lower, 1e-12),
                    np.subtract(upper, 1e-12))
    try:
        params, covariance = curve_fit(_pseudo_voigt_line, x, y, p0=start, sigma=sigma, absolute_sigma=True,
                                       bounds=(lower, upper), maxfev=10000)
    except (RuntimeError, ValueError):
        return peak
    if not np.all(np.isfinite(params)) or not np.all(np.isfinite(covariance)):
        return peak
    height, center, fwhm, eta, b0, b1 = (float(value) for value in params)
    chi2 = float((((y - _pseudo_voigt_line(x, *params)) / sigma) ** 2).sum() / max(1, x.size - 6))
    edge = 1e-6 * (high - low)
    if (height <= 0 or not low + edge < center < high - edge or fwhm >= 0.999 * (high - low)
            or fwhm <= 1.01 * lower[2] or not chi2 <= PSEUDO_VOIGT_GAIN * peak.reduced_chi2):  # (at a width bound)
        return peak
    scale = max(1.0, math.sqrt(chi2))
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None)) * scale
    shape = eta * 0.5 * math.pi + (1.0 - eta) * GAUSS_AREA
    gradient = np.array([fwhm * shape, height * shape, height * fwhm * (0.5 * math.pi - GAUSS_AREA)])
    area_err = float(math.sqrt(max(gradient @ covariance[np.ix_((0, 2, 3), (0, 2, 3))] @ gradient, 0.0)) * scale)
    return replace(peak, q=center, q_err=float(errors[1]), d=2.0 * math.pi / center,
                   d_err=float(2.0 * math.pi * errors[1] / center ** 2), fwhm=fwhm, fwhm_err=float(errors[2]),
                   height=height, area=pseudo_voigt_area(height, fwhm, eta), area_err=area_err, background=b0,
                   slope=b1, snr=float(height / errors[0]) if errors[0] > 0 else peak.snr, reduced_chi2=chi2,
                   eta=eta, eta_err=float(errors[3]), gaussian_chi2=peak.reduced_chi2)


def _apart_from_groups(peak: "Peak", data: Profile, residual: np.ndarray, step: float) -> bool:
    """Whether a fitted peak stays out of a joint fit: its fit failed, or it is a halo, a spike or a box (flags of
    ``find_peaks``) — not a Gaussian that a neighbour's fit could share."""
    if peak.reduced_chi2 is None or not peak.window or peak.fwhm > BROAD_RELATIVE_WIDTH * peak.q:
        return True
    if peak.fwhm < 3.0 * step:
        return peak.height > SPIKE_HEIGHT_OVER_BACKGROUND * max(abs(peak.background), 1e-12)
    return _step_edges(data, residual, peak.q, peak.fwhm, step)


def _neighbour_groups(peaks: list["Peak"]) -> list[list["Peak"]]:
    """Chains (sorted by q) of peaks whose fit windows overlap and whose centres lie within ``GROUP_SPACING`` × the sum
    of their FWHM, at most ``GROUP_MAX`` long; only chains of two or more."""
    groups, current = [], []
    for peak in sorted(peaks, key=lambda item: item.q):
        last = current[-1] if current else None
        if (last is not None and len(current) < GROUP_MAX and peak.window[0] <= max(p.window[1] for p in current)
                and peak.q - last.q <= GROUP_SPACING * (peak.fwhm + last.fwhm)):
            current.append(peak)
            continue
        if len(current) > 1:
            groups.append(current)
        current = [peak]
    if len(current) > 1:
        groups.append(current)
    return groups


def _fit_group(data: Profile, group: list["Peak"], step: float):
    """Σ_k Gaussians + one line over the union of the group's windows; ``(params, errors, chi2, reference)`` or ``None``.

    Each centre stays between the midpoints to its neighbours' single-fit centres (two peaks cannot swap or merge)
    and inside its own window; each FWHM between half a bin and its own window's width. The line is b0 + b1 (q − q_1)
    with q_1 the first single-fit centre."""
    from scipy.optimize import curve_fit

    low, high = min(p.window[0] for p in group), max(p.window[1] for p in group)
    inside = (data.x >= low) & (data.x <= high)
    x, y, sigma = data.x[inside], data.y[inside], data.sigma[inside]
    count, reference = len(group), group[0].q
    if x.size - (3 * count + 2) < 1:
        return None

    def model(q, *values):
        total = values[-2] + values[-1] * (q - reference)
        for index in range(count):
            height, center, fwhm = values[3 * index:3 * index + 3]
            total = total + height * np.exp(-0.5 * ((q - center) * FWHM_PER_SIGMA / fwhm) ** 2)
        return total

    start, lower, upper = [], [], []
    for index, peak in enumerate(group):
        low_q = max(peak.window[0], 0.5 * (group[index - 1].q + peak.q)) if index else peak.window[0]
        high_q = min(peak.window[1], 0.5 * (peak.q + group[index + 1].q)) if index < count - 1 else peak.window[1]
        widest = peak.window[1] - peak.window[0]
        start += [peak.height, peak.q, peak.fwhm]
        lower += [0.0, low_q, 0.5 * step]
        upper += [np.inf, high_q, widest]
    slope = (group[-1].background - group[0].background) / max(group[-1].q - reference, 1e-12)
    start += [group[0].background, slope]
    lower += [-np.inf, -np.inf]
    upper += [np.inf, np.inf]
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    room = 1e-9 * np.where(np.isfinite(upper - lower), upper - lower, 1.0)
    start = np.clip(np.asarray(start, float), lower + room, upper - room)
    try:
        params, covariance = curve_fit(model, x, y, p0=start, sigma=sigma, absolute_sigma=True,
                                       bounds=(lower, upper), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    if not np.all(np.isfinite(params)) or not np.all(np.isfinite(covariance)):
        return None
    for index in range(count):
        height, center, fwhm = params[3 * index:3 * index + 3]
        low_q, high_q, widest = lower[3 * index + 1], upper[3 * index + 1], upper[3 * index + 2]
        edge = 1e-6 * (high_q - low_q)
        if height <= 0 or not low_q + edge < center < high_q - edge or fwhm >= 0.999 * widest:
            return None
    chi2 = float((((y - model(x, *params)) / sigma) ** 2).sum() / (x.size - params.size))
    scale = max(1.0, math.sqrt(chi2))
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None)) * scale
    areas = [_area_error(float(params[3 * k]), float(params[3 * k + 2]), covariance, 3 * k, scale)
             for k in range(count)]
    return params, errors, chi2, reference, areas


def _fit_neighbours_together(
    data: Profile, peaks: list["Peak"], residual: np.ndarray, step: float, min_snr: float, min_relative_height: float,
) -> list["Peak"]:
    """Peaks whose fit windows overlap, fitted together (``_fit_group``) instead of one by one.

    Alone, a peak's window can take in the flank of a resolved neighbour, which its linear background cannot follow:
    χ²_red grows and the errors with it. The joint fit is kept when its χ²_red is below the worst single one and it
    does not make a peak that fitted well alone a poor fit (χ²_red above ``POOR_FIT_CHI2``). A peak that is then no
    longer significant (the keep rule of the search) was a part of its neighbour's flank: it is left out and the
    others are fitted again. Nor is it kept when it changes a peak's FWHM by more than ``GROUP_WIDTH_CHANGE`` or turns
    a peak into a halo."""
    keep = [peak for peak in peaks if not _apart_from_groups(peak, data, residual, step)]
    result = {id(peak): peak for peak in peaks}
    order = list(peaks)
    groups = _neighbour_groups(keep)
    while groups:
        group = groups.pop(0)
        fitted = _fit_group(data, group, step)
        if fitted is None:
            continue
        params, errors, chi2, reference, area_errors = fitted
        singles = [peak.reduced_chi2 for peak in group]
        if not (chi2 < max(singles) and (chi2 <= POOR_FIT_CHI2 or all(c > POOR_FIT_CHI2 for c in singles))):
            continue
        widths = [(float(params[3 * index + 2]), float(params[3 * index + 1]), peak) for index, peak in enumerate(group)]
        if any(not 1.0 / GROUP_WIDTH_CHANGE <= fwhm / peak.fwhm <= GROUP_WIDTH_CHANGE
               or fwhm > BROAD_RELATIVE_WIDTH * center for fwhm, center, peak in widths):
            continue
        joint, gone = [], []
        for index, peak in enumerate(group):
            height, center, fwhm = (float(value) for value in params[3 * index:3 * index + 3])
            height_err, center_err, fwhm_err = (float(value) for value in errors[3 * index:3 * index + 3])
            background = float(params[-2] + params[-1] * (center - reference))
            snr = height / height_err if height_err > 0 else peak.snr
            if snr < min_snr or height < min_relative_height * max(abs(background), 1e-12):
                gone.append(peak)
                continue
            joint.append(replace(
                peak, q=center, q_err=center_err, d=2.0 * math.pi / center,
                d_err=2.0 * math.pi * center_err / center ** 2, fwhm=fwhm, fwhm_err=fwhm_err, height=height,
                area=height * fwhm * GAUSS_AREA, area_err=area_errors[index], background=background,
                snr=float(snr), reduced_chi2=chi2, slope=float(params[-1]),
            ))
        if gone:
            for peak in gone:
                order.remove(peak)
                result.pop(id(peak))
            rest = [peak for peak in group if peak not in gone]
            groups[0:0] = _neighbour_groups(rest)  # (two peaks chained only through the one dropped stay apart)
            continue
        for peak, new in zip(group, joint):
            result[id(peak)] = replace(new, joint_with=tuple(other.q for other in joint if other is not new))
    return sorted((result[id(peak)] for peak in order), key=lambda peak: peak.q)


def _fit_candidate(
    data: Profile, index: int, width_points: float, span: tuple[float, float], baseline: np.ndarray, min_snr: float,
):
    """``_fit_peak``, refitted on the candidate's cleaner flank when the fit left its half-maximum ``span``.

    A bump whose half maximum runs into a shoulder or a neighbour on one side looks wider than it is;
    a Gaussian started that wide, in a window three times that size, can settle on a broad sum of
    several features elsewhere, and the candidate's own peak is lost. Its own width is that of the
    other flank. The refit is kept when it stays on the candidate and is significant (``min_snr``);
    else the first fit stands. ``span``: the half-maximum crossings as fractional indices of ``data``.
    """
    fitted = _fit_peak(data, index, width_points, baseline)
    if fitted is None:
        return None
    low, high = np.interp(span, np.arange(data.size), data.x)
    if low <= fitted[1] <= high:
        return fitted
    flank = min(index - span[0], span[1] - index)
    refitted = _fit_peak(data, index, 2.0 * flank, baseline) if flank >= 1.0 else None
    if refitted is None or not low <= refitted[1] <= high or not refitted[0] >= min_snr * refitted[4][0]:
        return fitted
    return refitted


def _step_edges(data: Profile, residual: np.ndarray, center: float, fwhm: float, step: float) -> bool:
    """Whether the feature at ``center`` is a box (``STEP_EDGE_RATIO``); a window with a gap in q is not judged."""
    inside = np.flatnonzero(np.abs(data.x - center) <= max(1.5 * fwhm, 8.0 * step))
    if inside.size < 12 or np.any(np.diff(data.x[inside]) > 1.5 * step):
        return False
    kernel = np.full(3, 1.0 / 3.0)
    level = np.convolve(residual[inside], kernel, mode="valid")
    noise = np.sqrt(np.convolve(data.sigma[inside] ** 2, kernel / 3.0, mode="valid"))
    middle = int(np.argmin(np.abs(data.x[inside][1:-1] - center)))
    above = level >= 0.5 * float(level.max())
    if not above[middle]:
        return False
    left = right = middle
    while left > 0 and above[left - 1]:
        left -= 1
    while right < level.size - 1 and above[right + 1]:
        right += 1
    top = float(np.median(level[left : right + 1]))
    if top <= STEP_EDGE_SIGNIFICANCE * float(np.median(noise[left : right + 1])):
        return False
    low, high = (np.flatnonzero(level[: left + 1] < 0.2 * top), np.flatnonzero(level[right:] < 0.2 * top))
    if low.size == 0 or high.size == 0:
        return False  # the feature runs out of the window: not a box seen whole
    start, stop = int(low[-1]), right + int(high[0])
    rise = int(np.flatnonzero(level[start:] >= 0.8 * top)[0])
    fall = stop - int(np.flatnonzero(level[: stop + 1] >= 0.8 * top)[-1])
    if min(rise, fall) > STEP_EDGE_BINS or right - left < STEP_EDGE_MIN_WIDTH:
        return False  # no edge within a bin, or too narrow to tell from two sharp peaks side by side
    return right - left >= STEP_EDGE_RATIO * max(rise, fall)


def _same_peak(center: float, fwhm: float, snr: float, other: "Peak") -> bool:
    """Whether a new fit converged on ``other``: close, and not a significant sharp peak on a halo."""
    if abs(center - other.q) >= 0.5 * max(fwhm, other.fwhm):
        return False
    # Crystalline reflections sit on amorphous halos: much narrower (or wider) and significant is another peak.
    distinct_width = max(fwhm, other.fwhm) > 3.0 * min(fwhm, other.fwhm)
    return not (distinct_width and snr >= 5.0 and other.snr >= 5.0)


def caveat(peak: "Peak") -> str:
    """Why a peak should not be analysed as a crystalline reflection ("" when it can be)."""
    if "step_edges" in peak.flags:
        return (
            "a spike-like artefact (flat top, edges sharper than one bin): one detector row or column, a "
            "module edge or a gap among the averaged pixels rather than diffraction (look at the image at this q)"
        )
    if "spike" in peak.flags:
        return (
            "a spike one or two bins wide far above the background: hot pixels, a module edge or a "
            "zinger rather than diffraction (check whether the calibration image shows it too)"
        )
    if "fit_failed" in peak.flags:
        return ("its shape could not be fitted: look at the image at this q (module gap, detector edge, a shadow, "
                "overlap)")
    if "weak" in peak.flags:
        return "weak (3–5σ): tentative, may be noise"
    if "broad" in peak.flags:
        return "a broad halo (amorphous or liquid-like order), not a crystalline reflection"
    return ""


AT_EDGE = "at the end of the data: check"
"""What a report says of a peak flagged ``at_edge`` (within 1.5 widths of the end of the searched q range): its shape,
position and width may be cut off."""


def reliable(peak: "Peak") -> bool:
    """A peak the analysis builds on (rings, sizes, series hints): no caveat, and not cut off at the end of the
    data (``at_edge``, ``AT_EDGE``)."""
    return not caveat(peak) and "at_edge" not in peak.flags


def _series_hints(qs: list[float]) -> tuple[str, ...]:
    hints: list[str] = []
    for base in [q for q in qs[:3] if q < SERIES_BELOW]:
        for name, ratios in SERIES.items():
            orders, own = [base], False
            matched = [ratios[0][0]]
            for label, ratio in ratios[1:]:
                target = base * ratio
                match = [q for q in qs if abs(q - target) <= SERIES_TOLERANCE * target]
                if match:
                    matched.append(label)
                    orders.append(min(match, key=lambda q: abs(q - target)))
                    own = own or abs(ratio - round(ratio)) > 1e-6  # √3 or √7: what tells it from 1:2:3
            if len(orders) >= 3 and own:
                listed = ", ".join(f"{q:.4g}" for q in orders)
                hints.append(
                    f"q = {listed} Å⁻¹ match {name} ({':'.join(matched)}) within 2 % of the expected positions "
                    f"from {base:.4g} Å⁻¹. Peak ratios alone do not identify a phase."
                )
    return tuple(dict.fromkeys(hints))


def find_peaks(
    profile: Profile,
    *,
    x_range: Optional[tuple[float, float]] = None,
    min_snr: float = 3.0,
    min_relative_height: float = 0.02,
    background_window: Optional[float] = None,
    max_peaks: int = MAX_PEAKS,
) -> PeakSearch:
    """Peaks of ``profile`` (x = q in Å⁻¹) inside ``x_range``, sorted by q; at most ``max_peaks`` candidates,
    the most prominent, are fitted."""
    max_peaks = max(1, int(max_peaks))
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks as scipy_peaks

    data = profile.measured(x_range)
    window_q = float(background_window) if background_window else DEFAULT_BACKGROUND_WINDOW
    if x_range is not None:
        span = tuple(sorted(float(value) for value in x_range))
    elif data.size:
        span = (float(data.x[0]), float(data.x[-1]))
    else:
        span = (float("nan"), float("nan"))
    empty = np.zeros(0)
    if data.size < MIN_POINTS:
        return PeakSearch(
            (), span, data.size, data.step(), window_q, min_snr, min_relative_height, None,
            f"Only {data.size} measured bins in q = {span[0]:.4g}–{span[1]:.4g} Å⁻¹; "
            f"at least {MIN_POINTS} are needed.",
            (), empty, empty, max_peaks=max_peaks,
        )
    step = data.step()
    window_points = int(np.clip(round(window_q / step), 3, max(3, data.size // 3)))
    baseline = estimate_background(data.y, data.sigma, window_points)
    residual = data.y - baseline
    smooth = gaussian_filter1d(residual, 1.0)
    indices, properties = scipy_peaks(smooth, prominence=0.0, width=1.0)
    candidates, strongest = [], None
    for position, index in enumerate(indices):
        width_points = float(properties["widths"][position])
        snr = _local_snr(residual, data.sigma, int(index), round(width_points / 2))
        relative = float(smooth[index] / max(abs(baseline[index]), 1e-12))
        feature = {"q": float(data.x[index]), "snr": snr, "relative_height": relative}
        if strongest is None or snr > strongest["snr"]:
            strongest = feature
        if snr >= min_snr and relative >= min_relative_height and width_points >= 2.0:
            half_maximum = (float(properties["left_ips"][position]), float(properties["right_ips"][position]))
            candidates.append((float(properties["prominences"][position]), int(index), width_points, snr, half_maximum))
    candidates.sort(reverse=True)
    peaks: list[Peak] = []
    for _prominence, index, width_points, candidate_snr, half_maximum in candidates[:max_peaks]:
        fitted = _fit_candidate(data, index, width_points, half_maximum, baseline, min_snr)
        flags: list[str] = []
        if fitted is None:
            if candidate_snr < 2.0 * min_snr:
                continue  # an unfittable, marginal bump is not reported as a peak
            height, center, fwhm = float(residual[index]), float(data.x[index]), width_points * step
            background, chi2 = float(baseline[index]), None
            errors = np.full(6, np.nan)
            slope, window = 0.0, ()
            snr = candidate_snr
            flags.append("fit_failed")
        else:
            height, center, fwhm, background, errors, chi2, slope, window = fitted
            snr = height / errors[0] if errors[0] > 0 else candidate_snr
            if snr < min_snr or height < min_relative_height * max(abs(background), 1e-12):
                continue
        if any(_same_peak(center, fwhm, snr, other) for other in peaks):
            continue
        d = 2.0 * math.pi / center
        peaks.append(Peak(
            q=center, q_err=float(errors[1]), d=d, d_err=float(2.0 * math.pi * errors[1] / center ** 2),
            fwhm=fwhm, fwhm_err=float(errors[2]), height=height, area=height * fwhm * GAUSS_AREA,
            area_err=float(errors[5]), background=background, snr=float(snr), reduced_chi2=chi2, flags=tuple(flags),
            window=window, slope=slope,
        ))
    peaks.sort(key=lambda peak: peak.q)
    peaks = _fit_neighbours_together(data, peaks, residual, step, min_snr, min_relative_height)
    peaks = [_refit_pseudo_voigt(data, peak, step)
             if (peak.window and not peak.joint_with and peak.reduced_chi2 is not None
                 and peak.reduced_chi2 > POOR_FIT_CHI2 and 3.0 * step <= peak.fwhm <= BROAD_RELATIVE_WIDTH * peak.q)
             else peak for peak in peaks]
    finished: list[Peak] = []
    for peak in peaks:
        flags = list(peak.flags)
        if peak.snr < 5.0:
            flags.append("weak")
        if peak.q - 1.5 * peak.fwhm < span[0] or peak.q + 1.5 * peak.fwhm > span[1]:
            flags.append("at_edge")
        if peak.fwhm < 3.0 * step:
            flags.append("resolution_limited")
            if peak.height > SPIKE_HEIGHT_OVER_BACKGROUND * max(abs(peak.background), 1e-12):
                flags.append("spike")
        elif peak.window and _step_edges(data, residual, peak.q, peak.fwhm, step):
            flags += ["step_edges", "spike"]
        if peak.fwhm > BROAD_RELATIVE_WIDTH * peak.q:
            flags.append("broad")
        if peak.reduced_chi2 is not None and peak.reduced_chi2 > POOR_FIT_CHI2:
            flags.append("poor_fit")
        if any(other is not peak and abs(peak.q - other.q) < 0.75 * (peak.fwhm + other.fwhm) for other in peaks):
            flags.append("overlap")
        finished.append(Peak(**{**peak.__dict__, "flags": tuple(flags)}))
    reason = ""
    if not finished:
        if strongest is None:
            reason = f"The profile has no local maximum in q = {span[0]:.4g}–{span[1]:.4g} Å⁻¹."
        else:
            reason = (
                f"No peak rises {min_snr:g}σ and {min_relative_height:.0%} above the background in "
                f"q = {span[0]:.4g}–{span[1]:.4g} Å⁻¹ (strongest feature: {strongest['snr']:.1f}σ, "
                f"{strongest['relative_height']:.1%} at q = {strongest['q']:.4g} Å⁻¹)."
            )
    return PeakSearch(
        tuple(finished), span, data.size, step, window_q, min_snr, min_relative_height,
        # Series from halos, spikes or failed fits would suggest an order the data do not show.
        strongest, reason, _series_hints([peak.q for peak in finished if reliable(peak)]), data.x, baseline,
        data_y=data.y, data_sigma=data.sigma, candidates=len(candidates), max_peaks=max_peaks,
        unfitted=tuple((float(data.x[index]), float(width_points * step))
                       for _prominence, index, width_points, _snr, _half in candidates[max_peaks:]),
    )


def rings_not_spikes(search: PeakSearch, runs_round: Callable[[Peak], bool]) -> PeakSearch:
    """``search`` without the ``spike`` flag on the resolution-limited peaks that ``runs_round`` finds present all
    round their ring (a powder or calibrant at a short distance gives rings narrower than three bins, far above the
    background; hot pixels and zingers lie in one place), with its series hints from the peaks it then relies on. A
    box (``step_edges``) stays a spike."""
    peaks = tuple(
        replace(peak, flags=tuple(flag for flag in peak.flags if flag != "spike"))
        if "spike" in peak.flags and "step_edges" not in peak.flags and runs_round(peak) else peak
        for peak in search.peaks
    )
    if peaks == search.peaks:
        return search
    return replace(search, peaks=peaks, series=_series_hints([peak.q for peak in peaks if reliable(peak)]))


__all__ = ["AT_EDGE", "BROAD_RELATIVE_WIDTH", "DEFAULT_BACKGROUND_WINDOW", "GAUSS_AREA", "GROUP_MAX", "GROUP_SPACING", "GROUP_WIDTH_CHANGE",
           "MAX_PEAKS", "POOR_FIT_CHI2", "Peak", "PeakSearch", "caveat", "find_peaks", "reliable", "rings_not_spikes"]
