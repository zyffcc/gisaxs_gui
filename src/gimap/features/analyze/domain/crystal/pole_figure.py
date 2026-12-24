"""The pole figure of one ring of a fibre-textured film, and a fit of its orientation distribution.

**Profile.** I(χ) of the ring (1° bins over [−90°, 90°], Analyze's azimuthal curve) minus the background b under the
ring is folded onto |χ| in 90 bins of 1° by inverse-variance weighting (as for the Hermans factor, Physics and
Methods 7.7). Bins without pixels, and when b > 0 bins below 0.2 b and their neighbours (a shadow), are unmeasured.
The input is a binned mean pixel intensity before the detector Lorentz factor. The number per unit
polar angle is proportional to the folded density times sin χ.

**Fit.** N(χ) = A · N_model(χ) with N_model of ``pole_models`` averaged over each 1° bin, by weighted least squares
on the measured bins only (``scipy.optimize.least_squares``, bounds as below). The missing wedge and other
unmeasured bins do not enter the fit; the oriented fraction 1 − φ and the Hermans factor of the fitted
distribution include them as the model fills them. Errors: the covariance (JᵀJ)⁻¹ scaled by max(1, χ²_red) (as
(7.12)); the errors of derived quantities (oriented fraction, FWHM of a Maier–Saupe fit, f, the 2D order) by
linear propagation through the numerical Jacobian. They are statistical: the background b, the model and the
window are taken as exact. The χ²_red reported and judged (``quality_reasons``) adds a relative systematic error to σ,
σ_sys = ``SYSTEMATIC_FLOOR`` · N_total (N_total the bin's density before the background is subtracted); the fit's
weights and the scale of its covariance use σ alone.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from typing import Optional

import numpy as np

from .....shared.orientation_notes import CHI2_ABOVE, NOT_CONVERGED, NOT_IDENTIFIABLE
from .....shared.ring_profile import HORIZON_FRACTION, fold_levels, fold_ring, measured_hermans
from .pole_models import GAUSSIAN, MAIER_SAUPE, MODELS, binned, crystallites_per_radian, fwhm_deg, hermans, order_2d

BINS = 90
MIN_BINS = 8
FWHM_BOUNDS = (0.3, 150.0)
M_BOUNDS = (-60.0, 60000.0)
CHI_MAX = 90.0
SYSTEMATIC_FLOOR = 0.02
"""Relative systematic error of the corrected ring intensity per 1° bin (flat field, polarisation, absorption and
solid-angle corrections): added in quadrature to σ in the χ²_red of the orientation fits, which decides whether a fit
describes its profile (Physics and Methods 7.11). It scales with the total intensity, the background included. The
fits' weights, their errors and the model selection use σ alone."""
"""The input already has the exit-angle exclusion. An explicit polar-angle limit can narrow it further."""
START_WIDTHS = (4.0, 15.0, 45.0)
"""Further starting FWHMs (°) of the fit."""
START_DIRECTIONS = (20.0, 45.0, 70.0)
"""Further starting directions χ0 (°) when the direction is fitted."""


@dataclass(frozen=True)
class PoleProfile:
    chi: np.ndarray
    """Bin centres, 0.5° … 89.5°."""
    value: np.ndarray
    """N(χ): background-subtracted density times sin χ (NaN unmeasured)."""
    sigma: np.ndarray
    measured: np.ndarray
    background: float
    lorentz_input: bool
    """Legacy record field, always false for a binned orientation profile."""
    horizon_excluded_deg: tuple[int, int] | None = None
    background_bins: Optional[np.ndarray] = None
    """The folded background of each |χ| bin when it changes around the ring (``background`` is then its mean)."""
    background_modes: Optional[np.ndarray] = None
    """(sectors × bins) what one standard error of each sector level of that background moves N(χ) by."""
    background_sigma: Optional[float] = None
    """The standard error of b (``None`` when b has none): it moves every bin's N(χ) by sin χ times it, together."""

    def modes(self, keep) -> Optional[np.ndarray]:
        return None if self.background_modes is None else self.background_modes[:, keep]

    @property
    def fit_sigma(self) -> np.ndarray:
        """σ of each bin for a fit: the counting error with the sector levels' errors in quadrature (``sigma`` alone
        without a background that changes around the ring)."""
        if self.background_modes is None:
            return self.sigma
        return np.sqrt(self.sigma ** 2 + np.sum(self.background_modes ** 2, axis=0))

    @property
    def weighted_coverage(self) -> float:
        """Σ_measured sin χ / Σ_all sin χ (7.24)."""
        weight = np.sin(np.radians(self.chi))
        return float(weight[self.measured].sum() / weight.sum())

    @property
    def coverage(self) -> float:
        return float(self.measured.mean())

    def gate_sigma(self, floor: float = SYSTEMATIC_FLOOR) -> np.ndarray:
        """σ of the χ²_red judged: σ with ``floor`` times the bin's total density (background included) in quadrature."""
        level = self.background if self.background_bins is None else self.background_bins
        total = np.maximum(self.value + level * np.sin(np.radians(self.chi)), 0.0)
        return np.sqrt(self.fit_sigma ** 2 + (floor * total) ** 2)

    def herman_measured(self) -> Optional[float]:
        """f from the measured bins. Negative net counts are retained after background subtraction."""
        return measured_hermans(self.chi[self.measured], self.value[self.measured])[0]



@dataclass(frozen=True)
class PoleFit:
    ok: bool
    model: str
    message: str = ""
    profile: Optional[PoleProfile] = None
    values: dict = field(default_factory=dict)
    """name → value: scale, fraction_iso, width (FWHM ° or m), chi0_deg, oriented_fraction, fwhm_deg, herman,
    herman_oriented, order_2d."""
    errors: dict = field(default_factory=dict)
    fixed: tuple[str, ...] = ()
    chi2_red: float = math.nan
    points: int = 0
    curve_chi: np.ndarray = field(default_factory=lambda: np.empty(0))
    curve_value: np.ndarray = field(default_factory=lambda: np.empty(0))
    """The fitted N(χ) on a 0.25° grid over [0°, 90°] (per degree, as the profile)."""
    at_bound: tuple[str, ...] = ()
    """Free parameters (not the scale) that ended at a bound: what they stand for is not determined by the fit."""

    converged: bool = False

    chi_max: float = CHI_MAX
    chi2_red_statistical: float = math.nan
    """χ²_red with σ alone (it scales the covariance); ``chi2_red`` adds ``SYSTEMATIC_FLOOR``."""

    @property
    def measured_bins(self):
        if self.profile is None:
            return np.zeros(0, dtype=bool)
        return self.profile.measured & (self.profile.chi <= self.chi_max)

    @property
    def weighted_coverage(self):
        if self.profile is None:
            return None
        weight = np.sin(np.radians(self.profile.chi))
        return float(weight[self.measured_bins].sum() / weight.sum())

    @cached_property
    def measured_moment(self):
        if self.profile is None:
            return None, None, None
        p = self.profile
        keep = self.measured_bins
        return measured_hermans(p.chi[keep], p.value[keep], p.sigma[keep], modes=p.modes(keep))

    @property
    def herman_isotropic(self):
        """The same measured-bin moment for a constant pole density, including the selected χ limit."""
        if self.profile is None:
            return None
        chi = self.profile.chi[self.measured_bins]
        return measured_hermans(chi, np.sin(np.radians(chi)))[0]

    @property
    def quality_reasons(self) -> tuple[str, ...]:
        reasons = []
        if not self.ok or not self.converged:
            reasons.append(NOT_CONVERGED)
        if self.chi2_red > 5.:
            reasons.append(CHI2_ABOVE)
        if self.values.get("fwhm_deg", 0.) > 100.:
            reasons.append("FWHM exceeds 100°")
        # (an infinite error, or an isotropic fraction uncertain by more than its whole range [0, 1]: a fit of a few
        # counts that takes a spike of noise for the oriented part)
        if self.ok and (any(not math.isfinite(self.errors.get(name, 0.))
                            for name in ("scale", "fraction_iso", "width", "chi0_deg"))
                        or self.errors.get("fraction_iso", 0.) > 1.):
            reasons.append(NOT_IDENTIFIABLE)
        labels = {"fraction_iso": "isotropic fraction at a bound", "width": "width at a bound",
                  "chi0_deg": "direction at a bound"}
        reasons.extend(labels[name] for name in self.at_bound if name in labels)
        return tuple(reasons)

    def record(self) -> dict:
        profile = self.profile
        return {
            "model": self.model, "ok": self.ok, "message": self.message,
            "values": dict(self.values), "errors": dict(self.errors), "fixed": list(self.fixed),
            "at_bound": list(self.at_bound), "converged": self.converged, "quality_reasons": list(self.quality_reasons),
            "reduced_chi2": self.chi2_red, "reduced_chi2_statistical": self.chi2_red_statistical,
            "relative_systematic_floor": SYSTEMATIC_FLOOR, "points": self.points,
            "coverage": None if profile is None else float(self.measured_bins.mean()),
            "weighted_coverage": self.weighted_coverage,
            "herman_measured": self.measured_moment[0], "herman_measured_err": self.measured_moment[1],
            "herman_isotropic": self.herman_isotropic,
            "background": None if profile is None else profile.background,
            "background_varies": profile is not None and profile.background_bins is not None,
            "lorentz_input": None if profile is None else profile.lorentz_input,
            "relative_crystallinity": self.relative_crystallinity,
        }

    @cached_property
    def relative_crystallinity(self) -> Optional[dict]:
        """∫ N(χ) dχ over 0–90° (χ in radians) of the band-mean profile: the relative degree of crystallinity of the
        ring per Å⁻¹ of its q band (``over_band`` integrates it over the band; Physics and Methods 7.13).
        ``measured``: the measured bins up to ``chi_max`` (statistical ``measured_err``); ``filled``:
        that plus the fitted N(χ) in every other bin, when the fit passes its quality criteria (else ``None``);
        ``filled_share``: the part of ``filled`` that the fit supplies; ``unmeasured_deg``: the bins not measured."""
        if self.profile is None:
            return None
        determined = self.ok and not self.quality_reasons and self.curve_chi.size
        return crystallinity(self.profile, self.measured_bins, self.chi_max,
                             (self.curve_chi, self.curve_value) if determined else None)


def crystallinity(profile: PoleProfile, keep: np.ndarray, chi_max: float, curve=None) -> Optional[dict]:
    """``PoleFit.relative_crystallinity`` of ``profile``'s bins ``keep``, the other bins filled from ``curve``
    (``(chi, N)`` of a model that describes the ring; ``None``: no fill)."""
    step = math.radians(float(np.mean(np.diff(profile.chi)))) if profile.chi.size > 1 else math.radians(1.)
    if not keep.any():
        return None
    measured = float(np.sum(profile.value[keep]) * step)
    variance = float(np.sum(np.square(profile.sigma[keep])))
    shared = profile.modes(keep)
    if shared is not None:  # each sector level of a changing background moves all its bins together
        variance += float(np.sum(np.square(np.nansum(shared, axis=1))))
    level = profile.background_sigma
    if level is not None and math.isfinite(level) and level > 0:  # and so does b
        variance += (float(level) * float(np.sum(np.sin(np.radians(profile.chi[keep]))))) ** 2
    error = float(math.sqrt(variance) * step)
    filled = share = None
    if curve is not None:
        missing = ~keep
        fill = float(np.sum(np.interp(profile.chi[missing], curve[0], curve[1])) * step)
        filled = measured + max(fill, 0.)
        share = (filled - measured) / filled if filled > 0 else None
    return {"measured": measured, "measured_err": error, "filled": filled, "filled_share": share,
            "unmeasured_deg": _intervals(profile.chi[~keep]), "chi_max": chi_max}


def over_band(record: Optional[dict], q_width: float) -> Optional[dict]:
    """``PoleFit.relative_crystallinity`` integrated over the ring's q band of width ``q_width`` (Å⁻¹): the band mean
    times its width, so that a band of a fixed multiple of the peak width holds the same share of the peak however
    sharp it is. ``q_band_inv_A`` keeps the width."""
    if not record:
        return record
    scaled = dict(record)
    for key in ("measured", "measured_err", "filled"):
        if scaled.get(key) is not None:
            scaled[key] = float(scaled[key]) * float(q_width)
    scaled["q_band_inv_A"] = float(q_width)
    return scaled


def _intervals(chi: np.ndarray) -> list[list[float]]:
    """Contiguous runs of 1° bin centres as [low edge, high edge] in degrees."""
    runs: list[list[float]] = []
    for centre in np.sort(np.asarray(chi, dtype=float)):
        low, high = centre - 0.5, centre + 0.5
        if runs and low <= runs[-1][1] + 1e-9:
            runs[-1][1] = high
        else:
            runs.append([low, high])
    return [[round(a, 3), round(b, 3)] for a, b in runs]


def fold_profile(chi_deg, intensity, sigma, background=0.0, *, horizon_chi_deg=None,
                 horizon_fraction=HORIZON_FRACTION, modes=None, level=None) -> PoleProfile:
    """Crystallites per bin from mean pixel intensity before the detector Lorentz correction.

    ``background``: b, or b at each χ of the profile when it changes around the ring, with ``modes`` (sectors × χ)
    the change one standard error of each sector level makes and ``level`` the b it averages to (recorded)."""
    varying = np.ndim(background) > 0
    b = np.asarray(background, dtype=float) if varying else float(background)
    centres, mean, spread, measured, _shadow, horizon = fold_ring(
        chi_deg, intensity, sigma, b, horizon_chi_deg=horizon_chi_deg, horizon_fraction=horizon_fraction, level=level)
    factor = np.sin(np.radians(centres))
    value = np.where(measured, mean * factor, np.nan)
    error = np.where(measured, spread * factor, np.nan)
    if not varying:
        return PoleProfile(centres, value, error, measured, b, False, horizon)
    bins = fold_levels(chi_deg, intensity, sigma, b)
    folded = None
    if modes is not None and np.size(modes):
        folded = np.where(measured, fold_levels(chi_deg, intensity, sigma, np.atleast_2d(modes)) * factor, 0.0)
    if level is None:
        level = float(np.nanmean(bins[measured])) if measured.any() else float(np.nanmean(b))
    return PoleProfile(centres, value, error, measured, level, False, horizon, bins, folded)


def _parameters(model: str, values: dict) -> tuple[float, float, float, float]:
    return values["scale"], values["fraction_iso"], values["width"], values["chi0_deg"]


def _derived(model: str, scale: float, fraction: float, width: float, chi0: float) -> dict:
    oriented = 1.0 - fraction
    f_total = hermans(model, fraction, width, chi0)
    return {
        "oriented_fraction": oriented, "fwhm_deg": fwhm_deg(model, width), "herman": f_total,
        "herman_oriented": hermans(model, 0.0, width, chi0), "order_2d": order_2d(model, fraction, width, chi0),
    }


def _start(profile: PoleProfile, model: str, chi0: Optional[float], width: Optional[float]) -> dict:
    """Starting values: the scale from the measured sum, φ from the lowest pole densities, the direction from the
    highest one, the FWHM from the bins above half of it (or ``width``)."""
    measured = profile.measured & np.isfinite(profile.value)
    chi, value = profile.chi[measured], profile.value[measured]
    scale = max(float(np.clip(value, 0.0, None).sum()) / max(profile.coverage, 0.1), 1e-12)
    density = value / np.maximum(np.sin(np.radians(chi)), 1e-3)
    floor = float(np.percentile(density, 20)) if len(density) else 0.0
    fraction = float(np.clip(floor / (scale * math.radians(1.0)), 0.02, 0.95))
    top = int(np.argmax(density)) if len(density) else 0
    centre = float(chi[top]) if chi0 is None and len(chi) else float(chi0 or 0.0)
    if width is None:
        above = int(np.sum(density > 0.5 * (density[top] + floor))) if len(density) else 10
        folded = centre < 10.0 or centre > 80.0  # half of the peak lies beyond the fold
        width = float(np.clip(above * (2.0 if folded else 1.0), 2.0, 60.0))
    return {"scale": scale, "fraction_iso": fraction, "width": _spread(model, width), "chi0_deg": centre}


def _spread(model: str, fwhm: float) -> float:
    """The width parameter of ``model`` for a FWHM in degrees: the FWHM itself, or m ≈ 4 ln 2 / FWHM² (radians)."""
    return float(fwhm) if model != MAIER_SAUPE else 4.0 * math.log(2.0) / math.radians(max(float(fwhm), 0.5)) ** 2


def fit_pole_figure(profile: PoleProfile, model: str = GAUSSIAN, *, chi0_deg: Optional[float] = 0.0,
                    width: Optional[float] = None, fraction_iso: Optional[float] = None,
                    chi_max: float = CHI_MAX, start_values: Optional[dict] = None) -> PoleFit:
    """Fit ``model`` to ``profile``; ``chi0_deg`` ``None`` fits the direction, a number fixes it; ``fraction_iso``
    a number fixes φ (0: no isotropic part). ``width`` is a starting FWHM in degrees. Only bins with χ ≤ ``chi_max``
    are fitted (``CHI_MAX``). Several starts are tried (``START_WIDTHS``, the start φ and 0.5) and the lowest χ²
    is kept: a single start can end in a minimum with φ at 0 and a very broad peak."""
    from scipy.optimize import least_squares

    if model not in MODELS:
        raise ValueError(f"Unknown orientation model {model!r}.")
    measured = profile.measured & np.isfinite(profile.value) & np.isfinite(profile.sigma) & (profile.sigma > 0)
    measured &= profile.chi <= float(chi_max)
    if measured.sum() < MIN_BINS:
        return PoleFit(False, model, f"only {int(measured.sum())} measured χ bins (at least {MIN_BINS})", profile, chi_max=chi_max)
    if not np.nanmax(profile.value[measured] / profile.sigma[measured]) >= 3.0:
        return PoleFit(False, model, "no χ bin of the ring is 3 σ above the background", profile, chi_max=chi_max)
    centres = profile.chi[measured]
    low, high = centres - 0.5, centres + 0.5
    data, error = profile.value[measured], profile.fit_sigma[measured]
    start = _start(profile, model, chi0_deg, width)
    if fraction_iso is not None:
        start["fraction_iso"] = float(fraction_iso)
    names = ["scale", "fraction_iso", "width", "chi0_deg"]
    fixed = tuple(name for name, value in (("chi0_deg", chi0_deg), ("fraction_iso", fraction_iso)) if value is not None)
    free = [name for name in names if name not in fixed]
    width_bounds = M_BOUNDS if model == MAIER_SAUPE else FWHM_BOUNDS
    bounds = {"scale": (0.0, np.inf), "fraction_iso": (0.0, 1.0), "width": width_bounds, "chi0_deg": (0.0, 90.0)}
    per_degree = math.radians(1.0)  # N per radian → per degree, the unit of the profile

    def values_of(vector) -> dict:
        values = dict(start)
        values.update(zip(free, vector))
        return values

    # The bin-integrated shape depends only on width and direction. Reuse it
    # for scale/fraction steps of the numerical Jacobian, especially for ψ quadrature.
    isotropic = per_degree * binned(low, high, GAUSSIAN, 1., 15., 0.)

    @lru_cache(maxsize=12)
    def oriented(spread, chi0):
        return per_degree * binned(low, high, model, 0., spread, chi0)

    def model_of(values: dict) -> np.ndarray:
        scale, fraction, spread, chi0 = _parameters(model, values)
        if model == GAUSSIAN:
            return scale * per_degree * binned(low, high, model, fraction, spread, chi0)
        return scale * ((1. - fraction) * oriented(spread, chi0) + fraction * isotropic)

    def residuals(vector) -> np.ndarray:
        return (model_of(values_of(vector)) - data) / error

    lower = np.array([bounds[name][0] for name in free])
    upper = np.array([bounds[name][1] for name in free])
    margin = 1e-6 * (np.abs(lower) + 1.0)
    solution = None
    widths = [start["width"]] + [_spread(model, value) for value in START_WIDTHS if width is None]
    fractions = sorted({start["fraction_iso"], 0.5}) if fraction_iso is None else [start["fraction_iso"]]
    if model != GAUSSIAN:
        fractions = [start["fraction_iso"]]
    if model == MAIER_SAUPE:
        widths.append(-20.)  # A girdle perpendicular to the director has m < 0.
    centres = [start["chi0_deg"]] + (list(START_DIRECTIONS) if chi0_deg is None else [])
    trials = (dict(start, width=w, fraction_iso=f, chi0_deg=c) for w, f, c in itertools.product(widths, fractions, centres))
    if start_values is not None:
        trials = [dict(start, **{name: start_values[name] for name in free})]
    for trial in trials:
        x0 = np.array([trial[name] for name in free], dtype=float)
        x0 = np.minimum(np.maximum(x0, lower + margin), np.where(np.isfinite(upper), upper - margin, np.inf))
        try:
            found = least_squares(residuals, x0, bounds=(lower, upper), x_scale="jac", max_nfev=4000)
        except Exception:  # noqa: BLE001 - a start that fails is skipped; no start at all is reported below
            continue
        if solution is None or (found.success, -found.cost) > (solution.success, -solution.cost):
            solution = found
    if solution is None:
        return PoleFit(False, model, "the fit failed from every start", profile, chi_max=chi_max)
    dof = max(1, len(data) - len(free))
    chi2_red = float(np.sum(solution.fun ** 2) / dof)
    judged = float(np.sum((solution.fun * error / profile.gate_sigma()[measured]) ** 2) / dof)  # with the systematic error
    values = values_of(solution.x)
    try:
        # Scale columns before inversion. The count scale and the fraction can
        # differ by many orders of magnitude. Forming JᵀJ first can discard
        # the scale direction and underestimate the error of the wedge fill.
        lengths = np.linalg.norm(solution.jac, axis=0)
        if not np.all(lengths > 0):
            raise np.linalg.LinAlgError("undetermined fit parameter")
        scaled = solution.jac / lengths
        if np.linalg.matrix_rank(scaled) < len(free):
            raise np.linalg.LinAlgError("undetermined fit parameter")
        inverse = np.linalg.pinv(scaled) / lengths[:, None]
        covariance = (inverse @ inverse.T) * max(1.0, chi2_red)
    except np.linalg.LinAlgError:
        covariance = np.full((len(free), len(free)), np.nan)
    errors = {name: float(math.sqrt(max(covariance[i, i], 0.0))) for i, name in enumerate(free)}
    errors.update({name: 0.0 for name in fixed})
    # Fill only the contiguous low-χ gap. Keep measured counts and leave the
    # horizon and internal detector gaps out. The derivative below propagates
    # the fitted parameter covariance through just this extrapolated contribution.
    first = int(np.flatnonzero(measured)[0])
    wedge = profile.chi[:first]
    p2 = (3. * np.cos(np.radians(profile.chi))**2 - 1.) / 2.
    measured_counts = profile.value[measured]
    measured_sum = measured_counts.sum()
    measured_moment = np.dot(measured_counts, p2[measured])

    def all_derived(values):
        scale, fraction, width, chi0 = _parameters(model, values)
        result = _derived(model, scale, fraction, width, chi0)
        extra = scale * per_degree * binned(wedge - 0.5, wedge + 0.5, model, fraction, width, chi0)
        total = measured_sum + extra.sum()
        result["herman_wedge_fill"] = (measured_moment + np.dot(extra, p2[:first])) / total if total > 0. else math.nan
        return result

    derived = all_derived(values)

    def derived_vector(vector) -> np.ndarray:
        return np.array(list(all_derived(values_of(vector)).values()), dtype=float)

    jacobian = np.zeros((len(derived), len(free)))
    for i, name in enumerate(free):
        step = 1e-4 * max(abs(solution.x[i]), 1e-3)
        up, down = solution.x.copy(), solution.x.copy()
        up[i] = min(up[i] + step, upper[i])
        down[i] = max(down[i] - step, lower[i])
        if up[i] > down[i]:
            jacobian[:, i] = (derived_vector(up) - derived_vector(down)) / (up[i] - down[i])
    derived_cov = jacobian @ covariance @ jacobian.T
    for i, name in enumerate(derived):
        errors[name] = float(math.sqrt(max(derived_cov[i, i], 0.0))) if np.isfinite(derived_cov[i, i]) else math.nan
    values.update(derived)
    grid = np.linspace(0.0, 90.0, 361)
    curve = values["scale"] * per_degree * crystallites_per_radian(
        np.radians(grid), model, values["fraction_iso"], values["width"], values["chi0_deg"])
    message = "" if solution.success else str(solution.message)
    at_bound = [name for i, name in enumerate(free) if name != "scale"
                and (solution.active_mask[i] != 0 or abs(solution.x[i] - lower[i]) < 1e-6 * (abs(lower[i]) + 1)
                     or abs(solution.x[i] - upper[i]) < 1e-6 * (abs(upper[i]) + 1))]
    if at_bound:
        message = (message + "; " if message else "") + "at its bound: " + ", ".join(at_bound)
    return PoleFit(True, model, message, profile, {k: float(v) for k, v in values.items()}, errors, fixed,
                   judged, int(len(data)), grid, curve, tuple(at_bound), bool(solution.success), chi_max,
                   chi2_red_statistical=chi2_red)


STRONGEST_SMOOTHING = 5
"""Bins averaged (running mean) before the strongest measured direction is read off (``strongest_direction``)."""


def strongest_direction(profile: Optional[PoleProfile]) -> Optional[float]:
    """|χ| (°) where the measured pole density N(χ)/sin χ, averaged over ``STRONGEST_SMOOTHING`` bins, is highest;
    ``None`` without enough measured bins."""
    if profile is None:
        return None
    chi = np.asarray(profile.chi, dtype=float)
    density = np.asarray(profile.value, dtype=float) / np.sin(np.radians(chi))
    keep = np.asarray(profile.measured, bool) & np.isfinite(density)
    if keep.sum() < STRONGEST_SMOOTHING:
        return None
    kernel = np.ones(STRONGEST_SMOOTHING)
    total = np.convolve(np.where(keep, density, 0.0), kernel, mode="same")
    count = np.convolve(keep.astype(float), kernel, mode="same")
    mean = np.where(keep & (count >= STRONGEST_SMOOTHING - 1), total / np.maximum(count, 1.0), -np.inf)
    return float(chi[int(np.argmax(mean))]) if np.isfinite(mean).any() and mean.max() > -np.inf else None


NORMAL_BELOW, PLANE_ABOVE = 20.0, 70.0
"""Strongest measured bins below ``NORMAL_BELOW`` (°) fix χ0 along the normal, above ``PLANE_ABOVE`` in the plane;
between them χ0 is fitted (``automatic_direction``; Run Automatic Analysis uses the same limits)."""


def automatic_direction(profile: Optional[PoleProfile]) -> Optional[float]:
    """χ0 (°) to fit at, from the strongest measured bins (``NORMAL_BELOW``, ``PLANE_ABOVE``), ``None`` to fit it;
    along the normal without enough measured bins."""
    strongest = strongest_direction(profile)
    if strongest is None or strongest < NORMAL_BELOW:
        return 0.0
    return 90.0 if strongest > PLANE_ABOVE else None


__all__ = ["BINS", "GAUSSIAN", "MAIER_SAUPE", "NORMAL_BELOW", "PLANE_ABOVE", "PoleFit", "PoleProfile",
           "STRONGEST_SMOOTHING", "SYSTEMATIC_FLOOR", "automatic_direction", "crystallinity", "fit_pole_figure",
           "fold_profile", "over_band", "strongest_direction"]
