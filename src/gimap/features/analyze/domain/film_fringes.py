"""Thickness or height d⊥ from evenly spaced fringes along the vertical GISAXS cut (Physics and Methods 8.8).

At a fixed incidence angle a film whose interfaces are correlated (conformal roughness), and a layer of upright
objects of one height, both modulate I(qz) with extrema evenly spaced in the exit part of the wavevector inside the
film,

    k′z = k √(sin²αf − sin²αc),        Δk′z = 2π / d⊥        (one period: a maximum to the next).

Only αi is fixed, so the period holds the thickness once, not twice as the fringes of a reflectivity curve.

The extrema are found on log I against k′z with its smooth decay (a cubic in log k′z) removed: a Fourier transform
gives the period and decides whether there is one (``FALSE_ALARM``); alternating maxima and minima, each standing out of the noise,
then get the orders 0, ½, 1, … and a straight line k′z = a + b·m gives d⊥ = 2π / b. Its standard error adds, to that
of the slope, half the difference between the lower and the upper half of the extrema fitted alone. Below twice the critical angle and
up to 0.1° above the Yoneda band the transmission function moves the extrema, so the window starts above both.

Without the film's critical angle the result is a range: d⊥ falls as the αc assumed rises, so the extrema are fitted
at αc = 0 (the upper end) and at ``critical_high`` (the lower end, the exit angle of the Yoneda band or the largest αc
of common films, whichever is smaller).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_coeffs, savgol_filter

MIN_POINTS = 20
"""Points of the vertical cut the window needs."""
MIN_EXTREMA = 6
"""Alternating maxima and minima: three of each, three periods."""
FALSE_ALARM = 0.01
"""The chance that noise alone gives a peak of the power spectrum as high as the one accepted as a period: with N
independent frequencies the peak must exceed log₂(N / FALSE_ALARM) times the median power away from it (the power of
noise is exponentially distributed, half of it above the median)."""
AMPLITUDE_SIGMAS = 3.0
"""An extremum stands this many combined standard errors above (or below) its neighbours."""
IRREGULAR_PERIODS = 0.15
"""The extrema scatter about the straight line by at most this fraction of a period (RMS)."""
FFT_AGREEMENT = 0.25
"""The line's period and the Fourier transform's agree within this fraction."""
HALVES_AGREEMENT = 0.20
"""With at most ``FEW_HALVES_FRINGES`` fringes, the thicknesses of the lower and the upper half of the extrema agree
within this fraction of d⊥: a few maxima that happen to stand almost evenly (where the cut crosses rings, say) are
not fringes of one thickness."""
FEW_HALVES_FRINGES = 5
YONEDA_CLEARANCE_DEG = 0.1
PIXELS_PER_FRINGE = 4
SNR_POINTS = 15
"""The window ends where the median I/σ over this many points falls to 3."""
GAP_STEPS = 3.0
"""A gap of more than this many median steps (a detector gap) ends a stretch. Each stretch of at least ``MIN_POINTS``
points is analysed alone and, of those that give d⊥, the one with the most fringes is used: the fringes fade with αf,
so the longest stretch, often the module farthest out, can hold the fewest. When none gives d⊥, the longest one says
why."""
CRITICAL_STEP_DEG = 0.01
"""The change of αc for which the change of d⊥ is given (``Fringes.critical_shift_nm``)."""

TOO_FEW_POINTS = "{points} points of the vertical cut above αf = {low}°, at least 20 needed"
NO_FRINGES = "no evenly spaced fringes along the vertical cut above αf = {low}°"
FEW_FRINGES = ("fewer than three fringes along the vertical cut above αf = {low}° ({extrema} maxima and minima, "
               "at least 3 of each needed)")
IRREGULAR = "the oscillations of the vertical cut above αf = {low}° are not evenly spaced in k′z"
REASONS = (TOO_FEW_POINTS, NO_FRINGES, FEW_FRINGES, IRREGULAR)


def exit_kz(alpha_f_deg, wavelength: float, critical_deg: float = 0.0) -> np.ndarray:
    """k′z = k √(sin²αf − sin²αc) in Å⁻¹ (0 below αc)."""
    k = 2.0 * math.pi / float(wavelength)
    sine = np.sin(np.radians(np.asarray(alpha_f_deg, dtype=float)))
    critical = math.sin(math.radians(float(critical_deg or 0.0)))
    return k * np.sqrt(np.clip(sine * sine - critical * critical, 0.0, None))


def _exit_angle(kz, wavelength: float, critical_deg: float) -> np.ndarray:
    k = 2.0 * math.pi / float(wavelength)
    critical = math.sin(math.radians(float(critical_deg or 0.0)))
    return np.degrees(np.arcsin(np.clip(np.sqrt((np.asarray(kz) / k) ** 2 + critical * critical), 0.0, 1.0)))


@dataclass(frozen=True)
class Extremum:
    alpha_f_deg: float
    kind: str
    """``max`` or ``min``."""
    order: float
    """0, ½, 1, … along increasing αf."""


@dataclass(frozen=True)
class LineFit:
    critical_deg: float
    thickness_nm: float
    error_nm: float
    intercept: float
    slope: float
    """2π / d⊥ in Å⁻¹ per order."""
    rms_periods: float


@dataclass(frozen=True)
class Fringes:
    ok: bool
    reason: str = ""
    reason_values: dict = field(default_factory=dict)
    window_deg: tuple = (math.nan, math.nan)
    points: int = 0
    critical_deg: Optional[float] = None
    """The film's αc the fit used; ``None`` when none was given (``fits`` then holds αc = 0 and ``critical_high``)."""
    critical_high_deg: float = math.nan
    fits: tuple = ()
    """``LineFit`` at ``critical_deg``, or at 0 and at ``critical_high_deg`` (the range's upper and lower end)."""
    extrema: tuple = ()
    fft_thickness_nm: float = math.nan
    halves_nm: tuple = ()
    """d⊥ of the lower and of the upper half of the extrema (at the αc of the detection)."""
    critical_shift_nm: float = math.nan
    """How much d⊥ falls when the αc given is 0.01° higher (``CRITICAL_STEP_DEG``): the ± leaves out αc's own error."""

    @property
    def is_range(self) -> bool:
        return self.ok and self.critical_deg is None and len(self.fits) == 2

    @property
    def thickness(self) -> tuple[float, float]:
        """d⊥ and its standard error in nm (the upper end, at αc = 0, for a range)."""
        if not self.fits:
            return math.nan, math.nan
        return self.fits[0].thickness_nm, self.fits[0].error_nm

    @property
    def lower(self) -> tuple[float, float]:
        """The lower end of a range in nm and its standard error (the thickness itself otherwise)."""
        if not self.fits:
            return math.nan, math.nan
        return self.fits[-1].thickness_nm, self.fits[-1].error_nm

    def record(self) -> dict:
        return {
            "determined": self.ok, "reason": self.reason.format(**self.reason_values) if self.reason else "",
            "window_alpha_f_deg": list(self.window_deg), "points": self.points,
            "critical_angle_deg": self.critical_deg, "critical_angle_upper_deg": self.critical_high_deg,
            "fits": [{"critical_angle_deg": fit.critical_deg, "thickness_nm": fit.thickness_nm,
                      "thickness_error_nm": fit.error_nm, "rms_periods": fit.rms_periods} for fit in self.fits],
            "extrema": [{"alpha_f_deg": e.alpha_f_deg, "kind": e.kind, "order": e.order} for e in self.extrema],
            "fourier_thickness_nm": self.fft_thickness_nm, "halves_thickness_nm": list(self.halves_nm),
            "thickness_change_per_0.01deg_critical_nm": self.critical_shift_nm,
        }


def _stretches(kz: np.ndarray) -> list[slice]:
    """The stretches of ``kz`` between gaps (``GAP_STEPS``), longest first."""
    steps = np.diff(kz)
    if steps.size == 0:
        return [slice(0, kz.size)]
    limit = GAP_STEPS * float(np.median(steps))
    breaks = np.flatnonzero(steps > limit) + 1
    edges = np.concatenate(([0], breaks, [kz.size]))
    parts = [slice(int(start), int(end)) for start, end in zip(edges[:-1], edges[1:])]
    return sorted(parts, key=lambda part: part.start - part.stop)


def _period(y: np.ndarray, step: float, span: float) -> tuple[float, bool]:
    """The fringe period in k′z from the power spectrum, and whether it stands out (``FALSE_ALARM``)."""
    n = y.size
    pad = 8 * (1 << int(math.ceil(math.log2(max(n, 2)))))
    power = np.abs(np.fft.rfft(y * np.hanning(n), pad)) ** 2
    thickness = 2.0 * math.pi * np.fft.rfftfreq(pad, d=step)  # Å
    allowed = np.flatnonzero((thickness >= 6.0 * math.pi / span) & (thickness <= math.pi / (PIXELS_PER_FRINGE / 2 * step)))
    if allowed.size < 3:
        return math.nan, False
    best = allowed[int(np.argmax(power[allowed]))]
    guard = 2 * pad // n + 1
    away = allowed[np.abs(allowed - best) > guard]
    if away.size == 0:
        return math.nan, False
    contrast = power[best] / max(float(np.median(power[away])), 1e-300)
    if best in (allowed[0], allowed[-1]):  # an edge of the allowed range is a trend or noise, not a period
        return 2.0 * math.pi / thickness[best], False
    independent = max(1.0, allowed.size * n / pad)
    return 2.0 * math.pi / thickness[best], contrast >= math.log2(independent / FALSE_ALARM)


def _extrema(y: np.ndarray, sigma: np.ndarray, period_steps: float) -> list[tuple[float, str]]:
    """Alternating maxima and minima (sub-sample positions, in samples) that stand out of the noise; the longest run."""
    width = int(round(period_steps / 4.0)) | 1
    if width >= 5 and width < y.size:
        smooth = savgol_filter(y, width, 2)
        noise = float(np.sqrt(np.sum(savgol_coeffs(width, 2) ** 2)))
    else:
        smooth, noise = y, 1.0
    spacing = max(1, int(0.6 * period_steps))
    found = [(int(i), "max") for i in find_peaks(smooth, distance=spacing)[0]]
    found += [(int(i), "min") for i in find_peaks(-smooth, distance=spacing)[0]]
    found.sort()
    alternating: list[tuple[int, str]] = []
    for index, kind in found:  # two of a kind in a row: keep the more extreme
        if alternating and alternating[-1][1] == kind:
            previous = alternating[-1][0]
            better = smooth[index] > smooth[previous] if kind == "max" else smooth[index] < smooth[previous]
            if better:
                alternating[-1] = (index, kind)
            continue
        alternating.append((index, kind))
    error = sigma * noise
    passing = []
    for j, (index, kind) in enumerate(alternating):
        neighbours = [alternating[i][0] for i in (j - 1, j + 1) if 0 <= i < len(alternating)]
        contrast = [abs(smooth[index] - smooth[i]) / math.hypot(error[index], error[i]) for i in neighbours]
        passing.append(bool(contrast) and min(contrast) >= AMPLITUDE_SIGMAS)
    best_start, best_length, start = 0, 0, None
    for j, ok in enumerate([*passing, False]):
        if ok and start is None:
            start = j
        elif not ok and start is not None:
            if j - start > best_length:
                best_start, best_length = start, j - start
            start = None
    run = alternating[best_start:best_start + best_length]
    positions = []
    for index, kind in run:
        offset = 0.0
        if 0 < index < smooth.size - 1:  # the vertex of the parabola through three samples
            left, middle, right = smooth[index - 1], smooth[index], smooth[index + 1]
            curvature = left - 2.0 * middle + right
            if curvature != 0.0:
                offset = float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))
        positions.append((index + offset, kind))
    return positions


def _line(alpha_f: np.ndarray, orders: np.ndarray, wavelength: float, critical: float, step: float) -> LineFit:
    kz = exit_kz(alpha_f, wavelength, critical)
    slope, intercept = np.polyfit(orders, kz, 1)
    residual = kz - (intercept + slope * orders)
    dof = max(1, orders.size - 2)
    variance = max(float(np.sum(residual ** 2)) / dof, step * step / 12.0)
    slope_error = math.sqrt(variance / float(np.sum((orders - orders.mean()) ** 2)))
    thickness = 2.0 * math.pi / slope / 10.0
    rms = float(np.sqrt(np.mean(residual ** 2))) / slope
    return LineFit(float(critical), thickness, thickness * slope_error / slope, float(intercept), float(slope), rms)


def _with_spread(fit: LineFit, relative: float) -> LineFit:
    return LineFit(fit.critical_deg, fit.thickness_nm, math.hypot(fit.error_nm, relative * fit.thickness_nm),
                   fit.intercept, fit.slope, fit.rms_periods)


def film_fringes(alpha_f_deg, intensity, sigma, wavelength: float, *, critical_deg: Optional[float] = None,
                 critical_high_deg: float, yoneda_deg: Optional[float] = None) -> Fringes:
    """d⊥ from the vertical cut: ``alpha_f_deg`` the exit angle of each point, ``intensity`` and ``sigma`` its mean
    and standard error; ``critical_deg`` the film's αc when known, else the range over 0 … ``critical_high_deg``;
    ``yoneda_deg`` the exit angle of the Yoneda band (the window starts 0.1° above it)."""
    alpha = np.asarray(alpha_f_deg, dtype=float)
    value = np.asarray(intensity, dtype=float)
    error = np.asarray(sigma, dtype=float)
    keep = np.isfinite(alpha) & np.isfinite(value) & np.isfinite(error) & (value > 0) & (error > 0)
    alpha, value, error = alpha[keep], value[keep], error[keep]
    order = np.argsort(alpha)
    alpha, value, error = alpha[order], value[order], error[order]
    given = float(critical_deg) if critical_deg and critical_deg > 0 else None
    reference = given if given is not None else float(critical_high_deg)
    low = 2.0 * reference
    if yoneda_deg is not None and math.isfinite(yoneda_deg):
        low = max(low, float(yoneda_deg) + YONEDA_CLEARANCE_DEG)
    common = {"critical_deg": given, "critical_high_deg": float(critical_high_deg)}
    inside = np.flatnonzero(alpha >= low)
    start = int(inside[0]) if inside.size else alpha.size
    # Up to where the signal fades into the noise: the median I/σ over SNR_POINTS points stays above 3 (a deep
    # minimum of a fringe does not end the window).
    ratio = median_filter(value / error, size=SNR_POINTS, mode="nearest") if alpha.size else value
    stop = start
    while stop < alpha.size and ratio[stop] > 3.0:
        stop += 1
    window = slice(start, stop)
    alpha, value, error = alpha[window], value[window], error[window]
    detect = given if given is not None else 0.5 * float(critical_high_deg)
    kz = exit_kz(alpha, wavelength, detect)
    tried = [_fringes_of(alpha[part], value[part], error[part], kz[part], wavelength, low, detect, given, common)
             for part in _stretches(kz) if part.stop - part.start >= MIN_POINTS]
    if not tried:  # (the longest stretch says how many points there are)
        part = _stretches(kz)[0]
        return _fringes_of(alpha[part], value[part], error[part], kz[part], wavelength, low, detect, given, common)
    determined = [found for found in tried if found.ok and math.isfinite(found.thickness[1]) and found.thickness[0] > 0]
    if not determined:  # (the longest stretch's answer, as without gaps: a stray extremum elsewhere is no fringe)
        return tried[0]
    return max(determined, key=lambda found: (len(found.extrema), -found.thickness[1] / found.thickness[0]))


def _fringes_of(alpha, value, error, kz, wavelength: float, low: float, detect: float, given: Optional[float],
                common: dict) -> Fringes:
    """The fringes of one stretch of the window (``film_fringes``)."""
    low_text = f"{low:.2f}"
    span_deg = (float(alpha[0]), float(alpha[-1])) if alpha.size else (low, math.nan)
    if alpha.size < MIN_POINTS:
        return Fringes(False, TOO_FEW_POINTS, {"points": int(alpha.size), "low": low_text}, span_deg, int(alpha.size),
                       **common)
    step = float(np.median(np.diff(kz)))
    if not (math.isfinite(step) and step > 0):  # repeated exit angles: no grid
        return Fringes(False, TOO_FEW_POINTS, {"points": 0, "low": low_text}, span_deg, int(alpha.size), **common)
    grid = np.arange(kz[0], kz[-1] + 0.5 * step, step)
    y = np.interp(grid, kz, np.log(value))
    y_error = np.interp(grid, kz, error / value)
    u = np.log(grid)
    detrended = y - np.polyval(np.polyfit(u, y, 3), u)
    period, standing = _period(detrended, step, float(grid[-1] - grid[0]))
    values = {"low": low_text}
    if not standing:
        return Fringes(False, NO_FRINGES, values, span_deg, int(alpha.size), **common)
    # The decay again, fitted together with a sinusoid of that period so that the cubic takes none of the fringes.
    phase = 2.0 * math.pi * (grid - grid[0]) / period
    design = np.column_stack([u ** 3, u ** 2, u, np.ones_like(u), np.cos(phase), np.sin(phase)])
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    detrended = y - design[:, :4] @ coefficients[:4]
    found = _extrema(detrended, y_error, period / step)
    if len(found) < MIN_EXTREMA:
        return Fringes(False, FEW_FRINGES, {**values, "extrema": len(found)}, span_deg, int(alpha.size), **common,
                       fft_thickness_nm=2.0 * math.pi / period / 10.0)
    positions = np.interp([index for index, _kind in found], np.arange(grid.size), grid)
    angles = _exit_angle(positions, wavelength, detect)
    orders = 0.5 * np.arange(len(found))
    fourier = 2.0 * math.pi / period / 10.0
    central = _line(angles, orders, wavelength, detect, step)
    # The lower and the upper half of the extrema on their own: half their difference joins the error, since a
    # spacing that changes along the cut (objects of several heights) is not seen in the scatter about one line.
    half = len(found) // 2
    halves = tuple(_line(angles[part], orders[part], wavelength, detect, step).thickness_nm
                   for part in (slice(0, half + 1), slice(half, None)))
    spread = 0.5 * abs(halves[0] - halves[1])
    criticals = (given,) if given is not None else (0.0, float(common["critical_high_deg"]))
    fits = tuple(_with_spread(_line(angles, orders, wavelength, critical, step), spread / central.thickness_nm)
                 for critical in criticals)
    extrema = tuple(Extremum(float(a), kind, float(m)) for a, (_i, kind), m in zip(angles, found, orders))
    uneven = len(found) <= 2 * FEW_HALVES_FRINGES + 1 and 2.0 * spread > HALVES_AGREEMENT * central.thickness_nm
    if (central.rms_periods > IRREGULAR_PERIODS or abs(central.thickness_nm / fourier - 1.0) > FFT_AGREEMENT
            or uneven):
        return Fringes(False, IRREGULAR, values, span_deg, int(alpha.size), **common, extrema=extrema,
                       fft_thickness_nm=fourier)
    shift = math.nan
    if given is not None and given > 0:  # toward a lower αc, where k′z stays real over the whole window
        lower = max(0.0, given - CRITICAL_STEP_DEG)
        shift = ((_line(angles, orders, wavelength, lower, step).thickness_nm - fits[0].thickness_nm)
                 * CRITICAL_STEP_DEG / (given - lower))
    return Fringes(True, "", {}, span_deg, int(alpha.size), **common, fits=fits, extrema=extrema,
                   fft_thickness_nm=fourier, halves_nm=halves, critical_shift_nm=shift)


__all__ = ["Extremum", "FEW_FRINGES", "Fringes", "IRREGULAR", "LineFit", "NO_FRINGES", "REASONS", "TOO_FEW_POINTS",
           "exit_kz", "film_fringes"]
