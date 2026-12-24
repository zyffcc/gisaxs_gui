"""Several peaks, and optionally an amorphous halo, fitted together in one q window.

Model, on the points of the window [q₁, q₂]:

    I(q) = Σₖ Aₖ · shape(q; cₖ, wₖ, η) + halo(q) + b(q)

* peaks — the unit-area shapes of ``peak_fit`` (so Aₖ is the peak's integrated intensity), one shape for every
  peak of the window and, for the pseudo-Voigt, one η; each centre stays between the midpoints to its neighbours'
  starting positions (two peaks cannot swap) and inside the window, each FWHM between half a point step and half
  the window;
* halo — none; a broad Gaussian A_h · G(q; c_h, w_h) (then every peak's FWHM is at most 0.6 × the halo's lower
  limit, so that a peak cannot become the halo), its centre in the window and its FWHM from
  ``halo_min_fwhm`` (and at least 3 × the widest starting peak width, the starts measured above the curve's
  lower envelope, which follows the halo) up to 2 × the window; or a measured
  amorphous curve scaled, s · I_ref(q), interpolated linearly onto the points, not shifted;
* b(q) — a straight background given by its values at the window's two ends. With a halo both are ≥ 0, so the
  background is ≥ 0 everywhere (a broad halo and a background falling below zero would otherwise trade off).

With ``kernel_at`` (a beam footprint and an instrument width, ``crystallite_size.broadening_kernel``) each peak
is its shape convolved with the kernel at its starting centre, Σⱼ vⱼ · shape(q − oⱼ; cₖ, wₖ, η): wₖ is then the
peak's own width, and may go down to a tenth of a point step.

Weighted least squares as in ``peak_fit`` (``curve_fit`` with absolute σ; the errors scaled by √χ²ᵣ when the
scatter is larger than σ says). A Gaussian halo is started from three centres (the window's middle and its
quarters), and the best fit is kept.

Areas are counted inside the window: Cₖ is the part of peak k between q₁ and q₂, H the part of the halo.
The crystallinity index is apparent, of the 1D curve and not corrected for orientation:

    Xc = C / (C + H),   C = Σₖ Cₖ

with σ(Xc) from the whole covariance (numerical gradient). It is not determined, with the reason, when the halo's
width ended at a limit, when more than ``HALO_OUTSIDE`` of a Gaussian halo lies outside the window, or when the
halo area trades off with the background area, the crystalline area or one peak's area (|ρ| > ``TRADE_OFF``).
Two neighbouring peaks closer than half their mean FWHM, or whose areas trade off (ρ < −``TRADE_OFF``), are
unresolved: their sum is kept, their single areas are not determined.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter1d, grey_opening

from .peak_fit import GAUSSIAN, LORENTZIAN, PROFILES, PSEUDO_VOIGT, SIGNIFICANCE, shape

HALO_NONE, HALO_GAUSSIAN, HALO_REFERENCE = "none", "gaussian", "reference"
HALOS = (HALO_NONE, HALO_GAUSSIAN, HALO_REFERENCE)
HALO_WIDER = 3.0
PEAK_UNDER_HALO = 0.6
"""With a Gaussian halo, a peak's FWHM is at most this share of the halo's narrowest (a pi-stacking peak of a
polymer, 0.1-0.2 A^-1 wide, fits under the default 0.25 A^-1; a peak cannot widen into the halo)."""
"""A Gaussian halo is at least this many times as wide as the widest starting peak."""
HALO_OUTSIDE = 0.2
"""Xc is not determined when more than this fraction of a Gaussian halo lies outside the window."""
TRADE_OFF = 0.95
"""|ρ| above which two areas trade off (cannot be told apart by the data)."""
UNRESOLVED = 0.5
"""Two peaks closer than this many times their mean FWHM are unresolved."""
AT_LIMIT = 0.005
"""A width within this fraction of its range from a limit has ended at it."""
_SIGMA_OF_FWHM = 1.0 / (2.0 * math.sqrt(2.0 * math.log(2.0)))

NO_PEAKS = "no peaks to fit: add at least one"
TOO_FEW_POINTS = ("only {points} points of the curve lie in the window, fewer than the {values} values to fit: widen "
                  "the window, or move it onto the curve")
NO_REFERENCE = "no amorphous curve given"
REFERENCE_SHORT = "the amorphous curve does not cover the window"
REFERENCE_EMPTY = "the amorphous curve has no intensity in the window"
TOO_NARROW = "the window is too narrow for a halo at least {width} wide: widen it to more than {half}"
NOT_CONVERGED = "the fit did not converge ({reason})"
UNRESOLVED_NOTE = "unresolved from peak {others}: only their sum is determined"
NOT_SIGNIFICANT = f"not significant (area < {SIGNIFICANCE:g} × its error)"
AS_WIDE = "as wide as half the window"
AT_EDGE = "the centre stopped at an edge of the window: no peak there, or the window cuts it"
WIDTH_BY_WINDOW = "the window decides the width"
"""A peak whose FWHM changes by more than 15 % when it is fitted again in a narrower window
(``application.peak_window_narrow``): its width and size are not determined by this fit."""
POSITION_FIELDS = ("q", "q_err", "d", "d_err", "fwhm", "fwhm_err")
WIDTH_FIELDS = ("fwhm", "fwhm_err")


def not_determined(note: str) -> tuple[str, ...]:
    """The values of a fitted peak its fit does not determine, by its ``note`` (parts joined by "; "): position, d and
    width of a centre that stopped at an edge of the window (``AT_EDGE``) or of a peak that is not significant (no
    peak there: ``NOT_SIGNIFICANT``), the width at its limit (``AS_WIDE``) or decided by the window
    (``WIDTH_BY_WINDOW``). The tables leave them empty and the reflections and structures leave such a position out;
    the area and its error stay (a peak absent from a frame)."""
    parts = str(note or "").split("; ")
    if AT_EDGE in parts or NOT_SIGNIFICANT in parts:
        return POSITION_FIELDS
    return WIDTH_FIELDS if AS_WIDE in parts or WIDTH_BY_WINDOW in parts else ()
AT_GAP = "a gap of the curve (bins without pixels) lies under the peak: its width and area rest on fewer points"
GAP_REACH = 1.5
"""A gap of the curve within GAP_REACH × FWHM of a peak's centre lies under the peak (``AT_GAP``)."""
AT_NARROWEST = "as narrow as the fit allows: the broadening hides the peak's own width"
HALO_LOW = "the halo's width ended at its lower limit"
HALO_HIGH = "the halo's width ended at its upper limit: widen the window"
HALO_OUT = "{share} of the halo lies outside the window: widen it"
TRADES_BACKGROUND = ("the halo trades off with the background (ρ = {rho}): widen the window or give a measured "
                     "amorphous curve")
TRADES_PEAKS = "the halo trades off with the peaks (ρ = {rho})"
TRADES_PEAK = "the halo trades off with peak {number} (ρ = {rho})"
NO_CRYSTALLINE_PEAK = "no crystalline peak detected (Xc < {bound} at 95 %)"
MERGED = ("starting peaks at {values} Å⁻¹ lie within one point of the curve of another and were fitted as one: two "
          "peaks there cannot be told apart")
TEMPLATES = (TOO_FEW_POINTS, TOO_NARROW, NOT_CONVERGED, UNRESOLVED_NOTE, HALO_OUT, TRADES_BACKGROUND, TRADES_PEAKS,
             TRADES_PEAK, NO_CRYSTALLINE_PEAK, MERGED)
"""The messages and notes with values (each note of a peak, or reason of Xc, is one of these or a fixed one;
several are joined by "; ")."""


@dataclass(frozen=True)
class WindowPeak:
    center: float
    center_err: float
    fwhm: float
    fwhm_err: float
    area: float
    """The whole peak's integrated intensity (the shape's area)."""
    area_err: float
    area_window: float
    """The part of it inside the window (what Xc counts)."""
    height: float
    note: str = ""
    """Empty, or why a value of this peak is not to be used alone (unresolved, not significant, at a limit)."""
    unresolved_with: tuple[int, ...] = ()
    """The other peaks (0-based) it is unresolved from: report their sum."""
    broadening: float = 0.0
    """The FWHM the kernel adds at this peak (Å⁻¹, of the Gaussian of the kernel's variance); 0 without one."""

    def as_start(self) -> dict:
        return {"center": self.center, "fwhm": self.fwhm, "area": self.area}


@dataclass(frozen=True)
class Halo:
    mode: str
    center: float = math.nan
    center_err: float = math.nan
    fwhm: float = math.nan
    fwhm_err: float = math.nan
    scale: float = math.nan
    """The fitted factor of a measured amorphous curve; the Gaussian's whole area otherwise."""
    scale_err: float = math.nan
    area_window: float = math.nan
    area_window_err: float = math.nan
    outside: float = 0.0
    """The fraction of a Gaussian halo outside the window."""


@dataclass(frozen=True)
class WindowFit:
    ok: bool
    message: str = ""
    window: tuple[float, float] = (math.nan, math.nan)
    profile: str = PSEUDO_VOIGT
    eta: float = math.nan
    eta_err: float = math.nan
    peaks: tuple[WindowPeak, ...] = ()
    halo: Optional[Halo] = None
    background: tuple[float, float] = (math.nan, math.nan)
    """The straight background's values at the window's two ends."""
    background_err: tuple[float, float] = (math.nan, math.nan)
    crystallinity: float = math.nan
    """Xc (none without a halo, or when not determined)."""
    crystallinity_err: float = math.nan
    crystallinity_note: str = ""
    """Why Xc is not determined (empty when it is, or when there is no halo)."""
    crystallinity_bound: float = math.nan
    """When no peak is significant: Xc is below this at 95 % (max(0, Xc) + 1.96 sigma); NaN otherwise."""
    crystalline_area: float = math.nan
    """C: the peaks' area inside the window."""
    chi2_red: float = math.nan
    points: int = 0
    weighted: bool = True
    """Weighted by the points' σ; ``False``: the curve has none, the fit is unweighted and χ²ᵣ is the residual
    variance, which scales the covariance."""
    x: np.ndarray = field(default_factory=lambda: np.empty(0))
    y: np.ndarray = field(default_factory=lambda: np.empty(0))
    fitted: np.ndarray = field(default_factory=lambda: np.empty(0))
    parts: dict = field(default_factory=dict)
    """The fitted parts on ``x``: ``peak 1``, ``peak 2``…, ``halo``, ``background``."""
    shapes: dict = field(default_factory=dict)
    """The fitted peaks and halo as numbers, so their shapes can be drawn on any q (``peak_window_sectors``):
    ``profile``, ``eta``, ``peaks`` ((centre, FWHM, area, kernel or None) each) and ``halo`` (None,
    ``("gaussian", centre, FWHM, area)`` or ``("reference", q, values)``)."""

    def as_start(self) -> dict:
        """Starting values for the next frame of a series."""
        start: dict = {"peaks": [peak.as_start() for peak in self.peaks], "eta": self.eta}
        if self.halo is not None and self.halo.mode == HALO_GAUSSIAN:
            start["halo"] = {"center": self.halo.center, "fwhm": self.halo.fwhm, "area": self.halo.scale}
        elif self.halo is not None:
            start["halo"] = {"scale": self.halo.scale}
        start["background"] = self.background
        return start


def _inside(center: float, fwhm: float, eta: float, profile: str, low: float, high: float) -> float:
    """The fraction of a unit-area shape between ``low`` and ``high``."""
    sigma = fwhm * _SIGMA_OF_FWHM
    gauss = 0.5 * (math.erf((high - center) / (sigma * math.sqrt(2.0))) - math.erf((low - center) / (sigma * math.sqrt(2.0))))
    lorentz = (math.atan(2.0 * (high - center) / fwhm) - math.atan(2.0 * (low - center) / fwhm)) / math.pi
    if profile == GAUSSIAN:
        return gauss
    if profile == LORENTZIAN:
        return lorentz
    return eta * lorentz + (1.0 - eta) * gauss


def _kernel_width(kernel) -> float:
    """The FWHM a kernel ``(offsets, weights)`` adds, as a Gaussian of the same variance; 0 for none."""
    if kernel is None:
        return 0.0
    offsets, weights = (np.asarray(part, dtype=float) for part in kernel)
    mean = float(np.sum(weights * offsets))
    return math.sqrt(max(float(np.sum(weights * (offsets - mean) ** 2)), 0.0)) / _SIGMA_OF_FWHM


def _start_peak(x: np.ndarray, net: np.ndarray, center: float, left: float, right: float, step: float, span: float) -> dict:
    """A seed's width and area from the curve above a straight line, within its neighbours' midpoints."""
    near = (x >= left) & (x <= right)
    if near.sum() < 3:
        return {"center": center, "fwhm": 3.0 * step, "area": 0.0}
    xs, ys = x[near], net[near]
    top = int(np.argmin(np.abs(xs - center)))
    floor = float(np.min(ys))
    height = max(float(ys[top]) - floor, 0.0)
    half = floor + 0.5 * height
    lo = top
    while lo > 0 and ys[lo - 1] > half:
        lo -= 1
    hi = top
    while hi < ys.size - 1 and ys[hi + 1] > half:
        hi += 1
    fwhm = float(np.clip(xs[hi] - xs[lo] + step, 2.0 * step, 0.5 * span))
    return {"center": center, "fwhm": fwhm, "area": height * fwhm * 1.064}


def _gradient(function, values: np.ndarray, scales: np.ndarray) -> np.ndarray:
    gradient = np.zeros(values.size)
    for index in range(values.size):
        delta = 1e-6 * max(abs(values[index]), scales[index], 1e-300)
        up, down = values.copy(), values.copy()
        up[index] += delta
        down[index] -= delta
        gradient[index] = (function(up) - function(down)) / (2.0 * delta)
    return gradient


def _distinct(seeds: list, step: float) -> tuple[list, str]:
    """The seeds (sorted) without those within one point of the curve of the one before: two peaks there have the
    same bounds and cannot be told apart. The note names those left out (empty when none is)."""
    kept: list = []
    dropped = []
    for seed in seeds:
        if kept and float(seed["center"]) - float(kept[-1]["center"]) < max(step, 1e-12):  # (step 0: equal x)
            dropped.append(float(seed["center"]))
        else:
            kept.append(seed)
    return kept, MERGED.format(values=", ".join(f"{value:.4g}" for value in dropped)) if dropped else ""


def fit_window(
    x, y, sigma=None, window: Optional[tuple[float, float]] = None, seeds: Sequence = (), *,
    profile: str = PSEUDO_VOIGT, halo: str = HALO_NONE, reference: Optional[tuple] = None,
    halo_min_fwhm: float = 0.0, start: Optional[dict] = None,
    kernel_at: Optional[Callable[[float], tuple]] = None,
) -> WindowFit:
    """Fit the peaks at ``seeds`` (centres, or dicts with ``center`` and optional ``fwhm`` and ``area``) and the
    ``halo`` in ``window`` (see the module docstring). ``reference``: ``(q, I)`` of a measured amorphous curve
    for ``halo="reference"``. ``start``: a previous ``WindowFit.as_start()`` (a series that changes slowly)."""
    from scipy.optimize import curve_fit

    if profile not in PROFILES:
        raise ValueError(f"Unknown peak shape {profile!r}.")
    if halo not in HALOS:
        raise ValueError(f"Unknown halo {halo!r}.")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    weighted = sigma is not None
    s = np.ones_like(y) if sigma is None else np.asarray(sigma, dtype=float)
    low, high = sorted(window) if window is not None else (float(np.nanmin(x)), float(np.nanmax(x)))
    keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(s) & (x >= low) & (x <= high)
    order = np.argsort(x[keep])
    x, y, s = x[keep][order], y[keep][order], s[keep][order]
    s = np.where(s > 0, s, np.nanmedian(s[s > 0]) if (s > 0).any() else 1.0)
    fail = {"window": (low, high), "profile": profile, "points": int(x.size)}
    seeds = [dict(seed) if isinstance(seed, dict) else {"center": float(seed)} for seed in seeds]
    seeds = sorted((seed for seed in seeds if low <= float(seed["center"]) <= high), key=lambda seed: seed["center"])
    if start and start.get("peaks") and len(start["peaks"]) == len(seeds):
        seeds = [{**seed, **{key: value for key, value in previous.items() if np.isfinite(value)}}
                 for seed, previous in zip(seeds, start["peaks"])]
    if not seeds and halo == HALO_NONE:
        return WindowFit(False, NO_PEAKS, **fail)
    seeds, merged = _distinct(seeds, float(np.median(np.diff(x))) if x.size > 1 else 0.0)
    eta_free = profile == PSEUDO_VOIGT and bool(seeds)
    count = 3 * len(seeds) + int(eta_free) + {HALO_NONE: 0, HALO_GAUSSIAN: 3, HALO_REFERENCE: 1}[halo] + 2
    if x.size < count + 3:
        return WindowFit(False, TOO_FEW_POINTS.format(points=x.size, values=count), **fail)
    step = float(np.median(np.diff(x)))
    span = float(x[-1] - x[0])
    edge = max(1, min(3, x.size // 8))
    y_low, y_high = float(np.mean(y[:edge])), float(np.mean(y[-edge:]))
    line = y_low + (y_high - y_low) * (x - x[0]) / span
    net = y - line
    peak_net = net
    if halo != HALO_NONE:  # the peaks' starts above the lower envelope of the curve, which follows a halo
        size = int(max(7, min(x.size // 3, round(0.5 * max(float(halo_min_fwhm or 0.0), 8.0 * step) / step))))
        envelope = gaussian_filter1d(grey_opening(y, size=size), size / 3.0)
        peak_net = y - np.minimum(envelope, y)

    ref = None
    if halo == HALO_REFERENCE:
        if reference is None:
            return WindowFit(False, NO_REFERENCE, **fail)
        ref_x, ref_y = (np.asarray(part, dtype=float) for part in reference)
        good = np.isfinite(ref_x) & np.isfinite(ref_y)
        ref_order = np.argsort(ref_x[good])
        ref_x, ref_y = ref_x[good][ref_order], ref_y[good][ref_order]
        if ref_x.size < 2 or ref_x[0] > x[0] or ref_x[-1] < x[-1]:
            return WindowFit(False, REFERENCE_SHORT, **fail)
        ref = np.interp(x, ref_x, ref_y)
        if not np.any(ref > 0):
            return WindowFit(False, REFERENCE_EMPTY, **fail)
        fine = np.linspace(low, high, 2001)
        ref_area = float(np.trapz(np.interp(fine, ref_x, ref_y), fine))

    # The peaks' starts and ranges.
    centres = [float(seed["center"]) for seed in seeds]
    middles = [low] + [0.5 * (a + b) for a, b in zip(centres, centres[1:])] + [high]
    p0: list = []
    lower: list = []
    upper: list = []
    scale: list = []
    peak_starts = []
    kernels = [kernel_at(centre) for centre in centres] if kernel_at is not None else [None] * len(centres)
    added = [_kernel_width(kernel) for kernel in kernels]
    narrowest = 0.5 * step if kernel_at is None else 0.1 * step
    for index, seed in enumerate(seeds):
        guess = _start_peak(x, peak_net, centres[index], middles[index], middles[index + 1], step, span)
        if added[index] > 0:  # the start's own width: what the curve shows less what the kernel adds
            guess["fwhm"] = math.sqrt(max(guess["fwhm"] ** 2 - added[index] ** 2, step ** 2))
        for key in ("fwhm", "area"):
            if seed.get(key) is not None and np.isfinite(seed[key]):
                guess[key] = float(seed[key])
        guess["fwhm"] = float(np.clip(guess["fwhm"], narrowest if kernel_at is not None else step, 0.5 * span))
        guess["area"] = max(guess["area"], 1e-12)
        peak_starts.append(guess)
        p0 += [centres[index], guess["fwhm"], guess["area"]]
        lower += [middles[index], narrowest, 0.0]
        upper += [middles[index + 1], 0.5 * span, np.inf]
        scale += [step, step, guess["area"]]
    if eta_free:
        eta0 = float(np.clip((start or {}).get("eta", 0.5) if np.isfinite((start or {}).get("eta", 0.5)) else 0.5, 0.0, 1.0))
        p0.append(eta0)
        lower.append(0.0)
        upper.append(1.0)
        scale.append(1.0)
    fixed_eta = {GAUSSIAN: 0.0, LORENTZIAN: 1.0}.get(profile, 0.5)
    widest = max((guess["fwhm"] for guess in peak_starts), default=0.0)
    halo_low = max(float(halo_min_fwhm or 0.0), HALO_WIDER * widest, 4.0 * step)
    halo_high = 2.0 * span
    if halo == HALO_GAUSSIAN and halo_low >= halo_high:
        return WindowFit(False, TOO_NARROW.format(width=f"{halo_low:.3g}", half=f"{0.5 * halo_low:.3g}"), **fail)
    if halo == HALO_GAUSSIAN:  # a peak stays narrower than the narrowest halo: the two cannot swap
        for index in range(len(peak_starts)):
            at = 3 * index + 1
            upper[at] = min(upper[at], PEAK_UNDER_HALO * halo_low)
            p0[at] = min(p0[at], upper[at])
    n_peaks = len(seeds)
    halo_at = len(p0)
    halo_start = (start or {}).get("halo") or {}

    def peak_unit(xs, k, c, w, e):
        """Peak k's unit-area shape on ``xs``, convolved with its kernel when there is one."""
        if kernels[k] is None:
            return shape(xs, c, w, e, profile)
        offsets, weights = kernels[k]
        return weights @ shape(np.asarray(xs, dtype=float)[None, :] - offsets[:, None], c, w, e, profile)

    def peaks_part(values, xs):
        eta = values[3 * n_peaks] if eta_free else fixed_eta
        total = np.zeros_like(xs)
        for k in range(n_peaks):
            total = total + values[3 * k + 2] * peak_unit(xs, k, values[3 * k], values[3 * k + 1], eta)
        return total

    def halo_part(values, xs):
        if halo == HALO_GAUSSIAN:
            c, w, a = values[halo_at:halo_at + 3]
            return a * shape(xs, c, w, 0.0, GAUSSIAN)
        if halo == HALO_REFERENCE:
            return values[halo_at] * (ref if xs is x else np.interp(xs, x, ref))
        return np.zeros_like(xs)

    def background_part(values, xs):
        b_low, b_high = values[-2], values[-1]
        return b_low + (b_high - b_low) * (xs - low) / (high - low)

    def model(xs, *values):
        return peaks_part(values, xs) + halo_part(values, xs) + background_part(values, xs)

    peaks_start = sum(guess["area"] * peak_unit(x, k, guess["center"], guess["fwhm"], fixed_eta if not eta_free else 0.5)
                      for k, guess in enumerate(peak_starts)) if peak_starts else np.zeros_like(x)
    starts = []
    if halo == HALO_GAUSSIAN:
        rest = y - peaks_start
        width = float(np.clip(halo_start.get("fwhm", max(halo_low, 0.6 * span)), halo_low, halo_high))
        centres_h = [halo_start["center"]] if np.isfinite(halo_start.get("center", np.nan)) else [
            low + fraction * (high - low) for fraction in (0.5, 0.25, 0.75)]
        for centre in centres_h:
            unit = shape(x, centre, width, 0.0, GAUSSIAN)
            top = float(np.max(unit))
            height = max(float(np.median(rest[np.abs(x - centre) <= 0.25 * span])) - min(y_low, y_high) * 0.5, 0.0)
            area = float(halo_start.get("area", height / top if top > 0 else 0.0))
            hal = area * unit
            b = [max(0.0, float(np.mean((rest - hal)[:edge]))), max(0.0, float(np.mean((rest - hal)[-edge:])))]
            starts.append([centre, width, max(area, 1e-12)] + b)
        lower_h, upper_h = [low, halo_low, 0.0], [high, halo_high, np.inf]
    elif halo == HALO_REFERENCE:
        rest = y - peaks_start
        positive = ref > 0
        factor = float(halo_start.get("scale", 0.8 * max(0.0, float(np.min(rest[positive] / ref[positive])))))
        b = [max(0.0, float(np.mean((rest - factor * ref)[:edge]))), max(0.0, float(np.mean((rest - factor * ref)[-edge:])))]
        starts.append([max(factor, 0.0)] + b)
        lower_h, upper_h = [0.0], [np.inf]
    else:
        starts.append([y_low, y_high])
        lower_h, upper_h = [], []
    floor = 0.0 if halo != HALO_NONE else -np.inf
    background = tuple((start or {}).get("background") or ())
    magnitude = max(float(np.nanmax(np.abs(y))), 1e-12)

    best = None
    for extra in starts:
        if len(background) == 2 and all(np.isfinite(background)):
            extra = extra[:-2] + [max(floor, float(value)) for value in background]
        values0 = p0 + list(extra)
        bounds = (lower + lower_h + [floor, floor], upper + upper_h + [np.inf, np.inf])
        scales = scale + ([step, step, max(extra[2], 1e-12)] if halo == HALO_GAUSSIAN else
                          [max(extra[0], 1e-12)] if halo == HALO_REFERENCE else []) + [magnitude, magnitude]
        values0 = list(np.clip(values0, bounds[0], bounds[1]))
        try:
            popt, pcov = curve_fit(model, x, y, p0=values0, sigma=s, absolute_sigma=True, bounds=bounds,
                                   maxfev=40000, x_scale=scales)
        except (RuntimeError, ValueError) as exc:
            best = best or exc
            continue
        chi2 = float(np.sum(((y - model(x, *popt)) / s) ** 2))
        if not isinstance(best, tuple) or chi2 < best[2]:
            best = (popt, pcov, chi2, np.asarray(scales, dtype=float), bounds)
    if not isinstance(best, tuple):
        return WindowFit(False, NOT_CONVERGED.format(reason=best), **fail)
    popt, pcov, chi2, scales, bounds = best
    dof = max(1, x.size - popt.size)
    chi2_red = chi2 / dof
    inflate = max(1.0, chi2_red) if weighted else chi2_red  # (unit weights: χ²ᵣ is the residual variance, σ²)
    pcov = np.where(np.isfinite(pcov), pcov, 0.0) * inflate
    errors = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    eta = float(popt[3 * n_peaks]) if eta_free else (fixed_eta if seeds else math.nan)
    eta_err = float(errors[3 * n_peaks]) if eta_free else (0.0 if seeds else math.nan)

    def variance(gradient_a, gradient_b=None):
        gradient_b = gradient_a if gradient_b is None else gradient_b
        return float(gradient_a @ pcov @ gradient_b)

    def eta_of(values):
        return values[3 * n_peaks] if eta_free else fixed_eta

    def peak_window_area(values, k):
        if kernels[k] is None:
            return values[3 * k + 2] * _inside(values[3 * k], values[3 * k + 1], eta_of(values), profile, low, high)
        offsets, weights = kernels[k]
        return values[3 * k + 2] * sum(weight * _inside(values[3 * k] + offset, values[3 * k + 1], eta_of(values),
                                                         profile, low, high) for offset, weight in zip(offsets, weights))

    def crystalline(values):
        return sum(peak_window_area(values, k) for k in range(n_peaks))

    def halo_window_area(values):
        if halo == HALO_GAUSSIAN:
            c, w, a = values[halo_at:halo_at + 3]
            return a * _inside(c, w, 0.0, GAUSSIAN, low, high)
        if halo == HALO_REFERENCE:
            return values[halo_at] * ref_area
        return 0.0

    def background_area(values):
        return 0.5 * (values[-2] + values[-1]) * (high - low)

    def crystallinity(values):
        c, h = crystalline(values), halo_window_area(values)
        return c / (c + h) if c + h > 0 else math.nan

    grad = {name: _gradient(function, popt, scales) for name, function in (
        ("C", crystalline), ("H", halo_window_area), ("B", background_area), ("Xc", crystallinity))}
    peak_grads = [_gradient(lambda values, k=k: values[3 * k + 2], popt, scales) for k in range(n_peaks)]

    def rho(a, b):
        denominator = math.sqrt(max(variance(a), 0.0) * max(variance(b), 0.0))
        return variance(a, b) / denominator if denominator > 0 else 0.0

    # The gaps of the curve: steps of more than 1.5 bins between the points left (bins without pixels).
    gaps = [(float(x[i]), float(x[i + 1])) for i in np.flatnonzero(np.diff(x) > 1.5 * step)] if step > 0 else []
    # The peaks, and which of them cannot be told apart.
    unresolved: dict[int, set] = {k: set() for k in range(n_peaks)}
    for k in range(n_peaks - 1):
        gap = popt[3 * (k + 1)] - popt[3 * k]
        mean_width = 0.5 * (math.hypot(popt[3 * k + 1], added[k]) + math.hypot(popt[3 * (k + 1) + 1], added[k + 1]))
        if gap < UNRESOLVED * mean_width or rho(peak_grads[k], peak_grads[k + 1]) < -TRADE_OFF:
            unresolved[k].add(k + 1)
            unresolved[k + 1].add(k)
    peaks = []
    for k in range(n_peaks):
        c, w, a = (float(value) for value in popt[3 * k:3 * k + 3])
        notes = []
        if unresolved[k]:
            others = ", ".join(str(other + 1) for other in sorted(unresolved[k]))
            notes.append(UNRESOLVED_NOTE.format(others=others))
        if np.isfinite(errors[3 * k + 2]) and a < SIGNIFICANCE * errors[3 * k + 2]:
            notes.append(NOT_SIGNIFICANT)
        if w >= (1.0 - AT_LIMIT) * bounds[1][3 * k + 1]:
            notes.append(AS_WIDE)
        elif kernels[k] is not None and w <= (1.0 + 0.1) * bounds[0][3 * k + 1]:
            notes.append(AT_NARROWEST)
        if min(c - bounds[0][3 * k], bounds[1][3 * k] - c) <= AT_LIMIT * span:  # (overlapping or not: no position)
            notes.append(AT_EDGE)
        reach = GAP_REACH * math.hypot(w, added[k])
        if any(right > c - reach and left < c + reach for left, right in gaps):
            notes.append(AT_GAP)
        peaks.append(WindowPeak(
            center=c, center_err=float(errors[3 * k]), fwhm=w, fwhm_err=float(errors[3 * k + 1]), area=a,
            area_err=float(errors[3 * k + 2]), area_window=float(peak_window_area(popt, k)),
            height=float(a * peak_unit(np.array([c]), k, c, w, eta)[0]), note="; ".join(notes),
            unresolved_with=tuple(sorted(unresolved[k])), broadening=float(added[k]),
        ))

    halo_fit = None
    xc, xc_err, xc_note, xc_bound = math.nan, math.nan, "", math.nan
    if halo != HALO_NONE:
        h_area = float(halo_window_area(popt))
        h_err = math.sqrt(max(variance(grad["H"]), 0.0))
        if halo == HALO_GAUSSIAN:
            c, w, a = (float(value) for value in popt[halo_at:halo_at + 3])
            outside = 1.0 - _inside(c, w, 0.0, GAUSSIAN, low, high)
            halo_fit = Halo(halo, c, float(errors[halo_at]), w, float(errors[halo_at + 1]), a, float(errors[halo_at + 2]),
                            h_area, h_err, outside)
        else:
            outside = 0.0
            halo_fit = Halo(halo, scale=float(popt[halo_at]), scale_err=float(errors[halo_at]), area_window=h_area,
                            area_window_err=h_err)
        reasons = []
        if halo == HALO_GAUSSIAN:
            width_range = halo_high - halo_low
            if popt[halo_at + 1] <= halo_low + AT_LIMIT * width_range:
                reasons.append(HALO_LOW)
            elif popt[halo_at + 1] >= halo_high - AT_LIMIT * width_range:
                reasons.append(HALO_HIGH)
            if outside > HALO_OUTSIDE:
                reasons.append(HALO_OUT.format(share=f"{outside:.0%}"))
        if abs(rho(grad["H"], grad["B"])) > TRADE_OFF:
            reasons.append(TRADES_BACKGROUND.format(rho=f"{rho(grad['H'], grad['B']):.2f}"))
        if n_peaks and abs(rho(grad["H"], grad["C"])) > TRADE_OFF:
            reasons.append(TRADES_PEAKS.format(rho=f"{rho(grad['H'], grad['C']):.2f}"))
        else:
            for k in range(n_peaks):
                value = rho(grad["H"], peak_grads[k])
                if abs(value) > TRADE_OFF:
                    reasons.append(TRADES_PEAK.format(number=k + 1, rho=f"{value:.2f}"))
                    break
        if reasons:
            xc_note = "; ".join(reasons)
        else:
            xc = float(crystallinity(popt))
            xc_err = math.sqrt(max(variance(grad["Xc"]), 0.0))
            if peaks and all(NOT_SIGNIFICANT in peak.note for peak in peaks):  # an amorphous frame: Xc near 0
                xc_bound = max(0.0, xc) + 1.96 * xc_err

    parts = {f"peak {k + 1}": popt[3 * k + 2] * peak_unit(x, k, popt[3 * k], popt[3 * k + 1], eta if seeds else 0.5)
             for k in range(n_peaks)}
    if halo != HALO_NONE:
        parts["halo"] = halo_part(popt, x)
    parts["background"] = background_part(popt, x)
    halo_shape = None
    if halo == HALO_GAUSSIAN:
        halo_shape = ("gaussian", *(float(value) for value in popt[halo_at:halo_at + 3]))
    elif halo == HALO_REFERENCE:
        halo_shape = ("reference", x.copy(), parts["halo"].copy())
    shapes = {"profile": profile, "eta": float(eta if seeds else 0.5), "halo": halo_shape,
              "peaks": tuple((float(popt[3 * k]), float(popt[3 * k + 1]), float(popt[3 * k + 2]), kernels[k])
                             for k in range(n_peaks))}
    return WindowFit(
        ok=True, message=merged, window=(low, high), profile=profile, eta=eta, eta_err=eta_err, peaks=tuple(peaks),
        halo=halo_fit,
        background=(float(popt[-2]), float(popt[-1])), background_err=(float(errors[-2]), float(errors[-1])),
        crystallinity=xc, crystallinity_err=xc_err, crystallinity_note=xc_note, crystallinity_bound=xc_bound,
        crystalline_area=float(crystalline(popt)), chi2_red=float(chi2_red), points=int(x.size), weighted=weighted,
        x=x, y=y,
        fitted=model(x, *popt), parts=parts, shapes=shapes,
    )


__all__ = ["POSITION_FIELDS", "WIDTH_FIELDS", "not_determined",
           "TEMPLATES", "HALOS", "HALO_GAUSSIAN", "HALO_NONE", "HALO_REFERENCE", "Halo", "WindowFit", "WindowPeak",
           "fit_window"]
