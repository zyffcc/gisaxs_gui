"""Two directions in the pole figure of one ring: crystallites with the plane normal along the film normal (χ ≈ 0°),
crystallites with it in the film plane (χ ≈ 90°), and a random part.

A film can hold both. In a conjugated polymer the lamellar (h00) ring of edge-on crystallites stands out of plane and
that of face-on ones in the plane; layered perovskites and many small-molecule films do the same. One oriented part
with an isotropic fraction (``pole_figure``) cannot describe such a ring, and the Hermans factor of the mixture,
f = φ_n f_n + φ_p f_p, can be near 0 although no crystallite is random. The model

    ρ(χ) = φ_n g(χ; 0°, w_n) + φ_p g(χ; 90°, w_p) + (1 − φ_n − φ_p) / 2π

with g the Gaussian in polar angle of ``pole_models`` (normalised over the hemisphere, w its FWHM) is fitted to the
measured bins as ``pole_figure.fit_pole_figure`` fits one direction: N(χ) = A · N_model(χ) averaged over each 1° bin,
weighted least squares, the χ²_red judged with the systematic floor, the covariance scaled by max(1, χ²_red) and the
derived values propagated linearly. It is parametrised by the oriented fraction o and the in-plane share s of it
(φ_n = o (1 − s), φ_p = o s), both in [0, 1]; each FWHM lies in ``WIDTH_BOUNDS``, so that a streak narrower than a few
bins (the specular rod beside the missing wedge) is no direction.

An attenuated run of bins at the horizon edge (``pole_systematics.attenuated_edge``: the pole density falls below 0.75
of the 10° before it) is left out of this fit and of the one-direction fits it is compared with: a direction in the
plane rises toward the horizon, where absorption and the exit-angle cut lower the last bins.

The ring has two directions (``found``) when this fit describes it (converged, χ²_red ≤ ``CHI2_LIMIT`` with the
systematic floor, no width at its bound), each oriented part holds at least ``MIN_SHARE`` of the crystallites or of the
intensity in the measured bins and its share is at least ``MIN_SIGMAS`` times its error, and the Bayesian information criterion BIC = χ² + k ln n prefers it over one direction by at least
``BIC_MARGIN``: against the one-direction fit given and, when that is passed, one with the direction free. χ² is that
with the systematic floor, so that a difference inside the 2 % the corrections leave open does not decide.

Like the one-direction fit, it fills the low-angle wedge: ``herman_wedge_fill`` is the moment of the measured bins with
the model in the unmeasured bins below the first measured one, and ``wedge_estimate`` refits it from its own values on
another selection of the same ring (the systematic range of f, ``pole_systematics``).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Optional

import numpy as np

from .pole_figure import MIN_BINS, PoleFit, PoleProfile, fit_pole_figure
from .pole_models import GAUSSIAN, binned, crystallites_per_radian, hermans
from .pole_systematics import attenuated_edge

CHI2_LIMIT = 5.0
"""The χ²_red (with the systematic floor) above which a fit does not describe its profile, as for one direction."""
MIN_SHARE = 0.10
"""Each oriented part of a ring with two directions holds at least this fraction of its crystallites or of the intensity
in the measured bins. Both are needed: the pole density is weighted by sin χ, so a lobe at χ ≈ 0 holds few crystallites
for the intensity the detector records (two lobes of FWHM 19° and equal height on the detector give 9 % along the
normal), and a part in the plane holds many crystallites for little intensity."""
MIN_SIGMAS = 3.0
BIC_MARGIN = 10.0
"""A BIC lower by this much is strong evidence for the model with two directions (Kass and Raftery 1995)."""
WIDTH_BOUNDS = (3.0, 90.0)
"""FWHM (°) of each oriented part: narrower than three 1° bins it is not resolved, wider than 90° it is no direction."""
START_FRACTIONS = (0.5, 0.9)
START_SHARES = (0.3, 0.7)
START_WIDTHS = (8.0, 25.0)
SCALE_CEILING = 20.0
"""The scale A is at most this many times the measured counts over the measured share of χ: an oriented part hidden in
the unmeasured χ (a narrow lobe at the horizon) cannot carry nearly all crystallites while a trace of the other
describes the measured bins."""
MAX_EVALUATIONS = 200
"""Evaluations of one start: a converging start needs fewer than 120; one that does not converge (a narrow lobe that
drifts into the unmeasured χ, where nothing weighs it) is not read as a direction."""
AGREEING_STARTS = 3
"""The starts stop once this many converged ones reach the best minimum (within 1e-6 of its χ²)."""
WIDTH_STEP = 0.05
"""The binned lobes are computed at FWHMs on this grid (°) and interpolated linearly between: a lobe in the plane needs
the azimuthal average of (7.46), and the fit asks for it at every evaluation (the change is below 1e-4 of its peak)."""
NAMES = ("scale", "oriented", "in_plane_share", "fwhm_normal", "fwhm_plane")
SHARES = ("along_normal", "in_plane", "random")
NO_REFERENCE = "no one-direction fit to compare with"
AS_WELL = "one direction describes the ring as well"


@dataclass(frozen=True)
class TwoDirections:
    ok: bool
    message: str = ""
    values: dict = field(default_factory=dict)
    """name → value: the parameters (``NAMES``) and ``along_normal``, ``in_plane`` and ``random`` (fractions of the
    crystallites), ``normal_intensity`` and ``plane_intensity`` (fractions of the model's intensity in the measured
    bins), ``herman`` (f of the whole distribution, the unmeasured χ as the model fills it) and
    ``herman_wedge_fill`` (the measured bins with the model in the low-angle wedge)."""
    errors: dict = field(default_factory=dict)
    chi2_red: float = math.nan
    """With the systematic floor, as judged."""
    chi2_red_statistical: float = math.nan
    points: int = 0
    bic_gain: float = math.nan
    """BIC of the better one-direction fit minus that of this fit (χ² with the systematic floor): positive favours two
    directions; NaN when nothing was compared."""
    at_bound: tuple[str, ...] = ()
    converged: bool = False
    curve_chi: np.ndarray = field(default_factory=lambda: np.empty(0))
    curve_value: np.ndarray = field(default_factory=lambda: np.empty(0))
    """The fitted N(χ) on a 0.25° grid over [0°, 90°] (per degree, as the profile)."""
    left_out_deg: Optional[tuple[float, float]] = None
    """The attenuated run at the horizon edge left out of the fits, as [low edge, high edge] in degrees."""
    compared: bool = True
    """Whether the fit was compared with one direction (a refit for the systematic range is not)."""

    @property
    def fit_reasons(self) -> tuple[str, ...]:
        """Why the fit does not describe its profile (empty when it does)."""
        if not self.ok:
            return (self.message or "fit failed",)
        reasons = []
        if not self.converged:
            reasons.append("fit did not converge")
        if not self.chi2_red <= CHI2_LIMIT:
            reasons.append(f"reduced χ² exceeds {CHI2_LIMIT:g}")
        reasons.extend(f"{name} at a bound" for name in self.at_bound if name.startswith("fwhm") or name == "scale")
        return tuple(reasons)

    @property
    def reasons(self) -> tuple[str, ...]:
        """Why the ring is not read as two directions (empty when it is)."""
        reasons = list(self.fit_reasons)
        if not self.ok:
            return tuple(reasons)
        for name, seen in (("along_normal", "normal_intensity"), ("in_plane", "plane_intensity")):
            value, error = self.values.get(name, math.nan), self.errors.get(name, math.nan)
            if not (value >= MIN_SHARE or self.values.get(seen, math.nan) >= MIN_SHARE):
                reasons.append(f"{name} below {MIN_SHARE:.0%} of the crystallites and of the measured intensity")
            elif not (math.isfinite(error) and value >= MIN_SIGMAS * error):
                reasons.append(f"{name} not {MIN_SIGMAS:g} σ above 0")
        if not math.isfinite(self.bic_gain):
            reasons.append(NO_REFERENCE)
        elif self.bic_gain < BIC_MARGIN:
            reasons.append(AS_WELL)
        return tuple(reasons)

    @property
    def found(self) -> bool:
        return self.ok and self.compared and not self.reasons

    def refit(self, profile: PoleProfile, chi_max: float = 90.0) -> "TwoDirections":
        """This model refitted, from its own values, to ``profile`` (another selection of the same ring)."""
        return fit_two_directions(profile, chi_max=chi_max, start_values=self.values)

    def wedge_estimate(self, profile: PoleProfile, chi_max: float = 90.0) -> tuple:
        """``(filled, sigma, reasons)``: ``herman_wedge_fill`` and its 1σ of this model refitted, from its own values, to
        ``profile`` (another selection of the same ring), or ``(None, None, reasons)`` when that refit does not describe
        it."""
        refit = self.refit(profile, chi_max)
        if refit.fit_reasons:
            return None, None, list(refit.fit_reasons)
        filled, sigma = refit.values.get("herman_wedge_fill", math.nan), refit.errors.get("herman_wedge_fill", math.nan)
        if not (math.isfinite(filled) and math.isfinite(sigma)):
            return None, None, ["wedge extrapolation or its uncertainty is undefined"]
        return filled, sigma, []

    def record(self) -> dict:
        return {"found": self.found, "ok": self.ok, "message": self.message, "values": dict(self.values),
                "errors": dict(self.errors), "reduced_chi2": self.chi2_red,
                "reduced_chi2_statistical": self.chi2_red_statistical, "points": self.points,
                "bic_gain": self.bic_gain, "bic_with_systematic_floor": True, "at_bound": list(self.at_bound),
                "converged": self.converged, "reasons": list(self.reasons),
                "horizon_edge_left_out_deg": None if self.left_out_deg is None else list(self.left_out_deg)}


def _bic(chi2: float, free: int, points: int) -> float:
    return float(chi2) + free * math.log(max(points, 1))


def single_bic(fit: Optional[PoleFit]) -> float:
    """BIC of a one-direction fit, with the χ² judged (the systematic floor), or NaN without one."""
    if fit is None or not fit.ok or not math.isfinite(fit.chi2_red):
        return math.nan
    free = 4 - len(fit.fixed)
    return _bic(fit.chi2_red * max(1, fit.points - free), free, fit.points)


def fit_two_directions(profile: PoleProfile, single: Optional[PoleFit] = None, *, chi_max: float = 90.0,
                       free_direction: bool = True, start_values: Optional[dict] = None) -> TwoDirections:
    """Fit two directions and a random part to ``profile`` (bins with χ ≤ ``chi_max``) and compare with ``single``,
    the one-direction fit of the same profile, and, when ``free_direction`` and the two directions pass every other
    test, with a one-direction fit whose direction is free. ``start_values`` (the values of an earlier fit): one start
    from them and no comparison, for a refit on another selection of the same ring."""
    from scipy.optimize import least_squares

    measured = profile.measured & np.isfinite(profile.value) & np.isfinite(profile.sigma) & (profile.sigma > 0)
    measured &= profile.chi <= float(chi_max)
    if measured.sum() < MIN_BINS + 2:
        return TwoDirections(False, f"only {int(measured.sum())} measured χ bins (at least {MIN_BINS + 2})")
    kept = measured.copy()  # (the moment with the wedge filled keeps every measured bin, as the one-direction fit does)
    edge, stop = attenuated_edge(replace(profile, measured=measured))
    trimmed = edge < stop
    if trimmed:  # (the one-direction fits it is compared with see the same bins)
        measured[edge:] = False
        profile = replace(profile, measured=profile.measured & (np.arange(profile.chi.size) < edge))
        if single is not None and start_values is None:
            direction = single.values.get("chi0_deg") if "chi0_deg" in single.fixed else None
            single = fit_pole_figure(profile, single.model, chi0_deg=direction, chi_max=chi_max)
    if measured.sum() < MIN_BINS + 2:
        return TwoDirections(False, f"only {int(measured.sum())} measured χ bins (at least {MIN_BINS + 2})")
    low, high = profile.chi[measured] - 0.5, profile.chi[measured] + 0.5
    data, error = profile.value[measured], profile.fit_sigma[measured]
    first = int(np.flatnonzero(kept)[0])
    wedge = profile.chi[:first]
    per_degree = math.radians(1.0)

    @lru_cache(maxsize=4096)
    def node(index: int, direction: float, where: str) -> np.ndarray:
        width = index * WIDTH_STEP
        if where == "wedge":
            return per_degree * binned(wedge - 0.5, wedge + 0.5, GAUSSIAN, 0.0, width, direction)
        return per_degree * binned(low, high, GAUSSIAN, 0.0, width, direction)

    def lobe(width: float, direction: float, where: str) -> np.ndarray:
        position = width / WIDTH_STEP
        index = int(math.floor(position))
        part = position - index
        first = node(index, direction, where)
        return first if part < 1e-9 else (1.0 - part) * first + part * node(index + 1, direction, where)

    isotropic = {"bins": per_degree * binned(low, high, GAUSSIAN, 1.0, 15.0, 0.0),
                 "wedge": per_degree * binned(wedge - 0.5, wedge + 0.5, GAUSSIAN, 1.0, 15.0, 0.0)}

    def model_of(vector, where: str = "bins") -> np.ndarray:
        scale, oriented, share, normal, plane = (float(value) for value in vector)
        return scale * (oriented * (1.0 - share) * lobe(normal, 0.0, where)
                        + oriented * share * lobe(plane, 90.0, where) + (1.0 - oriented) * isotropic[where])

    def residuals(vector) -> np.ndarray:
        return (model_of(vector) - data) / error

    inverse_sine = 1.0 / np.sin(np.radians(profile.chi[measured]))  # (intensity per bin ∝ N(χ) / sin χ)
    p2 = (3.0 * np.cos(np.radians(profile.chi)) ** 2 - 1.0) / 2.0
    counts = profile.value[kept]
    counts_sum, counts_moment = float(counts.sum()), float(np.dot(counts, p2[kept]))

    def derived_of(vector) -> dict:
        values = dict(zip(NAMES, (float(value) for value in vector)))
        oriented, share = values["oriented"], values["in_plane_share"]
        normal, plane = oriented * (1.0 - share), oriented * share
        extra = model_of(vector, "wedge") if first else np.zeros(0)
        total = counts_sum + float(extra.sum())
        seen_normal = normal * float(np.dot(lobe(values["fwhm_normal"], 0.0, "bins"), inverse_sine))
        seen_plane = plane * float(np.dot(lobe(values["fwhm_plane"], 90.0, "bins"), inverse_sine))
        seen = seen_normal + seen_plane + (1.0 - oriented) * float(np.dot(isotropic["bins"], inverse_sine))
        return {"along_normal": normal, "in_plane": plane, "random": 1.0 - oriented,
                "normal_intensity": seen_normal / seen if seen > 0 else math.nan,
                "plane_intensity": seen_plane / seen if seen > 0 else math.nan,
                "herman": normal * hermans(GAUSSIAN, 0.0, values["fwhm_normal"], 0.0)
                + plane * hermans(GAUSSIAN, 0.0, values["fwhm_plane"], 90.0),
                "herman_wedge_fill": (counts_moment + float(np.dot(extra, p2[:first]))) / total if total > 0
                else math.nan}

    scale = max(float(np.clip(data, 0.0, None).sum()) / max(float(measured.mean()), 0.1), 1e-12)
    lower = np.array([0.0, 0.0, 0.0, WIDTH_BOUNDS[0], WIDTH_BOUNDS[0]])
    upper = np.array([SCALE_CEILING * scale, 1.0, 1.0, WIDTH_BOUNDS[1], WIDTH_BOUNDS[1]])
    margin = 1e-6 * (upper - lower)  # (relative to each range: the scale can be 1e-8 on a monitor-normalised frame)
    if start_values is not None:
        starts = [np.array([float(start_values[name]) for name in NAMES])]
    else:  # (the share varies fastest, so that the first starts try both)
        starts = [np.array([scale, oriented, share, normal, plane]) for oriented, normal, plane, share
                  in itertools.product(START_FRACTIONS, START_WIDTHS, START_WIDTHS, START_SHARES)]
    solution, converged_costs = None, []
    for start in starts:
        start = np.minimum(np.maximum(start, lower + margin), upper - margin)
        try:
            found = least_squares(residuals, start, bounds=(lower, upper), x_scale="jac", max_nfev=MAX_EVALUATIONS)
        except Exception:  # noqa: BLE001 - a start that fails is skipped; no start at all is reported below
            continue
        if solution is None or (found.success, -found.cost) > (solution.success, -solution.cost):
            solution = found
        if found.success:
            converged_costs.append(float(found.cost))
            best = min(converged_costs)
            if sum(cost <= best * (1.0 + 1e-6) + 1e-12 for cost in converged_costs) >= AGREEING_STARTS:
                break
    if solution is None:
        return TwoDirections(False, "the fit failed from every start")
    points = int(len(data))
    dof = max(1, points - len(NAMES))
    chi2 = float(np.sum(solution.fun ** 2))
    judged = float(np.sum((solution.fun * error / profile.gate_sigma()[measured]) ** 2) / dof)
    values = dict(zip(NAMES, (float(value) for value in solution.x)))
    try:
        lengths = np.linalg.norm(solution.jac, axis=0)
        if not np.all(lengths > 0):
            raise np.linalg.LinAlgError("undetermined fit parameter")
        scaled = solution.jac / lengths
        if np.linalg.matrix_rank(scaled) < len(NAMES):
            raise np.linalg.LinAlgError("undetermined fit parameter")
        inverse = np.linalg.pinv(scaled) / lengths[:, None]
        covariance = (inverse @ inverse.T) * max(1.0, chi2 / dof)
    except np.linalg.LinAlgError:
        covariance = np.full((len(NAMES), len(NAMES)), np.nan)
    errors = {name: float(math.sqrt(max(covariance[i, i], 0.0))) for i, name in enumerate(NAMES)}
    derived = derived_of(solution.x)
    jacobian = np.zeros((len(derived), len(NAMES)))
    for i in range(len(NAMES)):
        step = 1e-4 * max(abs(solution.x[i]), 1e-3)
        up, down = solution.x.copy(), solution.x.copy()
        up[i], down[i] = min(up[i] + step, upper[i]), max(down[i] - step, lower[i])
        if up[i] > down[i]:
            plus, minus = derived_of(up), derived_of(down)
            jacobian[:, i] = [(plus[name] - minus[name]) / (up[i] - down[i]) for name in derived]
    spread = jacobian @ covariance @ jacobian.T
    for i, name in enumerate(derived):
        errors[name] = float(math.sqrt(max(spread[i, i], 0.0))) if np.isfinite(spread[i, i]) else math.nan
    values.update({name: float(value) for name, value in derived.items()})
    at_bound = tuple(name for i, name in enumerate(NAMES)
                     if abs(solution.x[i] - lower[i]) < margin[i] or abs(solution.x[i] - upper[i]) < margin[i])
    grid = np.linspace(0.0, 90.0, 361)
    curve = values["scale"] * per_degree * (
        values["along_normal"] * crystallites_per_radian(np.radians(grid), GAUSSIAN, 0.0, values["fwhm_normal"], 0.0)
        + values["in_plane"] * crystallites_per_radian(np.radians(grid), GAUSSIAN, 0.0, values["fwhm_plane"], 90.0)
        + values["random"] * crystallites_per_radian(np.radians(grid), GAUSSIAN, 1.0, 15.0, 0.0))
    left_out = (float(profile.chi[edge] - 0.5), float(profile.chi[stop - 1] + 0.5)) if trimmed else None
    result = TwoDirections(True, "" if solution.success else str(solution.message), values, errors, judged, chi2 / dof,
                           points, math.nan, at_bound, bool(solution.success), grid, curve, left_out,
                           compared=start_values is None)
    if start_values is not None:
        return result
    two = _bic(judged * dof, len(NAMES), points)
    references = [single_bic(single)]

    def gain() -> float:
        known = [value for value in references if math.isfinite(value)]
        return min(known) - two if known else math.nan

    result = replace(result, bic_gain=gain())
    if free_direction and (result.found or result.reasons == (NO_REFERENCE,)):
        # (a ring with one tilted direction is no mixture: try it before saying so)
        references.append(single_bic(fit_pole_figure(profile, GAUSSIAN, chi0_deg=None, chi_max=chi_max)))
        result = replace(result, bic_gain=gain())
    return result


__all__ = ["AS_WELL", "BIC_MARGIN", "CHI2_LIMIT", "MIN_SHARE", "MIN_SIGMAS", "NO_REFERENCE", "SHARES", "TwoDirections",
           "WIDTH_BOUNDS", "fit_two_directions", "single_bic"]
