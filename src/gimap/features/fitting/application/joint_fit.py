"""Fit several curves together (Fitting ▸ Fit Several Curves Together…; Physics and Methods 9.18): the curves, their
kind and geometry, the models made for each from the page's model, the fit and its record.

A curve is a horizontal cut (I(|q_y|) at one exit angle: its αi, αf and λ; both halves of a signed cut on |q|), a
vertical cut (I(q_z) at one in-plane q: its αi, λ, q_∥ and, when Analyze refracted its q_z, the film's critical angle)
or another curve (no angles: the effective interface). Analyze ▸ Send Both Cuts to Fitting writes the vertical cut
with its geometry in the ``# observation:`` line (``cut`` = ``vertical``, ``alpha_i_deg``, ``wavelength_nm``,
``q_parallel_nm``, ``critical_angle_deg``, ``horizontal_alpha_f_deg``), which ``hints`` reads. A horizontal cut of
Analyze states its own αi and λ (``alpha_i_deg``, ``wavelength_nm``; ``alpha_f_deg`` when recorded): what it does not
state is taken from the page's model, as for any other curve, and the result and its record say so
(``CurveSpec.geometry_from_page``, ``PAGE_GEOMETRY``).

Every curve's model is the page's model with that curve's geometry: a horizontal cut with both angles and a known
substrate is in the four-term DWBA on it, without the angles at q_z = 0, otherwise at the page model's level; a
vertical cut needs the substrate (``vertical_cut``). Its beam tail is off (Tail A fixed at 0) and has no q resolution;
a tail held at 0 has its width and exponent fixed in every curve. Upright cylinders get their height h and σh/h as
shared parameters in every curve when a vertical cut is among them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Mapping, Optional, Sequence

import numpy as np

from src.gimap.shared.version import SOFTWARE

from .fit_quality import POOR_CHI2, poor_agreement
from ..domain import fit_links
from ..domain.fit_engine import (CHOOSING, START_APART, FitData, FitStopped, fit_scales, residuals, shape_grid,
                                 start_values)
from ..domain.fit_resolution import MISSING_DQ
from ..domain.fit_model import FitModel, evaluate, grazing, model_to_dict
from ..domain.joint_fit import SHARED, HeightRangeCheck, JointCurve, JointResult, curve_errors, default_shared, fit_curves
from ..domain.substrates import CUSTOM, MATERIALS, Substrate
from ..domain.vertical_cut import VerticalCut

KINDS = (("horizontal", "Horizontal cut"), ("vertical", "Vertical cut"), ("other", "Other curve (q_z = 0)"))
NEEDS_SUBSTRATE = "{name}: a vertical cut needs the substrate (choose a material or type δ and β)"
NEEDS_ANGLES = "{name}: a vertical cut needs αi and λ"
VERTICAL_IN_FILM = ("{name}: a vertical cut is modelled for particles on the top surface only; for particles inside "
                    "the top layer fit horizontal cuts")
NO_EXIT_ANGLE = "{name}: no point of the vertical cut lies above the sample horizon"
FEW_POINTS = "{name}: fewer than 3 points to fit"
FEW_ABOVE_CUTOFF = "{name} has fewer than 3 usable points above the exit-angle limit. Lower the limit or widen the cut."
DEFAULT_MIN_EXIT_ANGLE_AC = 2.0
HEIGHT_ASSUMPTION = "The fitted height assumes a dilute particle layer and no correlations between height and radius."
CHECKING_HEIGHT = "Checking the height on a second vertical range …"
CHOOSING_HEIGHT = "Choosing starting heights for the vertical cut …"
START_HEIGHT_RANGE_NM = (2.0, 100.0)
START_HEIGHT_RATIO = 1.12
START_HEIGHT_FITS = 3
"""A new height is started from the lowest local minima of the vertical cuts' residual on a geometric grid over this
range (heights START_HEIGHT_RATIO apart), each refined; the best fit is kept (Physics and Methods 9.18). The fringes of
the vertical cut give the residual a local minimum every few nanometres: one start ends in the nearest."""
SAME_POINTS = "Both vertical ranges contain the same usable points. The height comparison is unavailable."
CHECK_FAILED = "The second vertical range could not be fitted. The height comparison is unavailable."
CHECK_STOPPED = "The height comparison was stopped."
HEIGHT_RANGE_LINE = ("{height} is {selected} nm at the selected cutoff and {alternate} nm "
                     "at a cutoff of {multiple} αc.")
HEIGHT_RANGE_WARNING = ("{height} depends on the vertical fit range. The change exceeds twice the combined "
                        "height uncertainty or 2% of the selected height.")
PAGE_GEOMETRY = "{name}: {quantities} not recorded in the file; the current page geometry was used ({values})."
GEOMETRY_SYMBOLS = {"alpha_i": ("αi", "°"), "alpha_f": ("αf", "°"), "wavelength": ("λ", " nm")}
HORIZONTAL_WARNING = ("Poor fit on {name} (horizontal χ²ᵣ = {chi2} > 10). Check residuals, σ and the model "
                      "before quoting sizes or errors.")
LAYER_WARNING = ("{name} has a vertical reduced χ² of {chi2} (> 3). The model omits the effective refractive index "
                 "of the particle layer. For dense or high-Z layers the fitted height is likely underestimated. "
                 "See Physics and Methods §9.18 for height biases in the BornAgain benchmark.")
SEARCH_AGAIN = ("First fit again with Search the ranges, then refine: a refinement can end at a neighbouring fringe "
                "of the height, a few nanometres off. A height that stays is the model's answer.")
"""After a Refine whose vertical cut fits poorly (``LAYER_WARNING``): the next step that tells the two causes apart."""
ON_SPECULAR = ("{name}: a vertical cut at q∥ = {q} nm⁻¹ lies on or near the specular rod, which the particles' model "
               "leaves out: take the vertical cut beside it in Analyze (Cuts step), e.g. at the structure peak.")
CROSSES_ROD = ("The vertical band of {name} crosses the specular rod (qy = 0). The particle model excludes this "
               "scattering. Move the band beside the rod in Analyze and extract the cut again.")
SPECULAR_Q = 0.02
"""A vertical cut whose q∥ is below this (nm⁻¹) is warned of (``warnings``)."""


@dataclass(frozen=True)
class CurveSpec:
    """One curve of the joint fit: points (|q| or q_z in nm⁻¹), its kind and geometry."""
    name: str
    q: np.ndarray
    intensity: np.ndarray
    sigma: Optional[np.ndarray] = None
    kind: str = "horizontal"
    alpha_i: float = 0.0
    alpha_f: float = 0.0
    wavelength: float = 0.1
    q_parallel: float = 0.0
    critical_angle: float = 0.0
    path: str = ""
    dq: Optional[np.ndarray] = None
    band_crosses_specular: Optional[bool] = None
    source: Optional[dict] = None
    geometry_from_page: tuple[str, ...] = ()
    """The geometry (``alpha_i``, ``alpha_f``, ``wavelength``) an Analyze cut did not record, taken from the page."""

    def with_geometry(self, **changes) -> "CurveSpec":
        return replace(self, **changes)


def hints(observation: Optional[Mapping]) -> dict:
    """Read each cut's own geometry from its observation, without borrowing from another cut."""
    observation = dict(observation or {})
    if observation.get("cut") != "vertical":
        if observation.get("cut") != "horizontal" and observation.get("source") != "native_detector_columns":
            return {}
        out = {"kind": "horizontal"}  # what the cut does not state is the page's (module docstring), never 0°
        for key, name in (("alpha_i_deg", "alpha_i"), ("alpha_f_deg", "alpha_f"), ("wavelength_nm", "wavelength")):
            value = observation.get(key)
            if type(value) in (float, int) and math.isfinite(value):
                out[name] = float(value)
        return out
    out = {"kind": "vertical"}
    if isinstance(observation.get("band_crosses_specular"), bool):
        out["band_crosses_specular"] = observation["band_crosses_specular"]
    for key, name in (("alpha_i_deg", "alpha_i"), ("wavelength_nm", "wavelength"), ("q_parallel_nm", "q_parallel"),
                      ("critical_angle_deg", "critical_angle"), ("horizontal_alpha_f_deg", "horizontal_alpha_f")):
        value = observation.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            out[name] = float(value)
    return out


def warnings(specs: Sequence["CurveSpec"]) -> list[tuple[str, dict]]:
    """(template, values) of what a person should know of the curves before fitting them together."""
    messages = []
    for spec in specs:
        if spec.kind != "vertical":
            continue
        if spec.band_crosses_specular:
            messages.append((CROSSES_ROD, {"name": spec.name}))
        elif abs(spec.q_parallel) < SPECULAR_Q:
            messages.append((ON_SPECULAR, {"name": spec.name, "q": f"{spec.q_parallel:.3g}"}))
    return messages


def substrate_of(material: str, delta: float = 0.0, beta: float = 0.0) -> Optional[Substrate]:
    """The substrate chosen: a material of the table, ``custom`` with δ and β, or ``""`` (none)."""
    if not material:
        return None
    if material == CUSTOM:
        return Substrate(CUSTOM, float(delta), float(beta))
    if material not in MATERIALS:
        raise ValueError(f"Unknown substrate {material!r}")
    return Substrate(material)


def _without_tail(model: FitModel) -> FitModel:
    model = model.with_parameter(("globals", "res_amplitude"), value=0.0, free=False, tie=None)
    model = model.with_parameter(("globals", "diffuse_amplitude"), value=0.0, free=False, tie=None)
    return model.with_parameter(("globals", "q_resolution"), value=0.0, free=False)


def _tail_shape_fixed(model: FitModel) -> FitModel:
    """A tail (or a diffuse term) held at 0 has no shape to fit."""
    for amplitude, shape in (("res_amplitude", ("res_width", "res_exponent")),
                             ("diffuse_amplitude", ("diffuse_width", "diffuse_hurst"))):
        term = model.globals[amplitude]
        if term.free or term.tie or term.value:
            continue
        for key in shape:
            model = model.with_parameter(("globals", key), free=False)
    return model


def with_heights(model: FitModel) -> FitModel:
    """Upright cylinders with their height as parameters (values kept where they were already)."""
    from ..domain.fit_model import Parameter

    components = []
    for component in model.components:
        if component.family == "vertical_cylinder" and not component.heights:
            params = dict(component.params)
            for key in ("h", "sigma_h"):
                params.setdefault(key, Parameter.default(key))
            component = replace(component, params=params, heights=True)
        components.append(component)
    return replace(model, components=tuple(components))


def curve_model(spec: CurveSpec, model: FitModel, substrate: Optional[Substrate], heights: bool, *,
                min_exit_angle_ac: float = DEFAULT_MIN_EXIT_ANGLE_AC) -> FitModel:
    """The page's model with this curve's geometry (module docstring)."""
    model = replace(model, cut=None)
    if heights:
        model = with_heights(model)
    if spec.kind == "vertical":
        if substrate is None:
            raise ValueError(NEEDS_SUBSTRATE.format(name=spec.name))
        if substrate.placement != "surface":
            raise ValueError(VERTICAL_IN_FILM.format(name=spec.name))
        if not (spec.alpha_i > 0 and spec.wavelength > 0):
            raise ValueError(NEEDS_ANGLES.format(name=spec.name))
        delta, beta = substrate.optical(spec.wavelength)
        cut = VerticalCut(float(spec.q_parallel), float(spec.wavelength), float(spec.alpha_i), delta, beta,
                          float(spec.critical_angle), min_exit_angle_ac)
        model = _without_tail(replace(model, cut=cut, substrate=substrate, resolution_mode="constant"))
    else:
        angles = (spec.alpha_i, spec.alpha_f) if spec.kind == "horizontal" else (0.0, 0.0)
        model = model.with_values({("globals", "alpha_i"): angles[0], ("globals", "alpha_f"): angles[1],
                                   ("globals", "wavelength"): spec.wavelength})
        if substrate is not None:
            model = replace(model, substrate=substrate)
    return _tail_shape_fixed(model)


def curve_data(spec: CurveSpec, model: FitModel) -> FitData:
    """Horizontal curves fold onto |q| in FitData. Vertical q_z is signed until its exit angle is checked."""
    q = np.asarray(spec.q, float)
    intensity = np.asarray(spec.intensity, float)
    sigma = None if spec.sigma is None else np.asarray(spec.sigma, float)
    if model.cut is not None:
        angles = model.cut.exit_angles_deg(q)
        keep = np.isfinite(angles)
        if not keep.any():
            raise ValueError(NO_EXIT_ANGLE.format(name=spec.name))
        q, intensity = q[keep], intensity[keep]
        sigma = None if sigma is None else sigma[keep]
    if model.resolution_mode == "file" and spec.dq is None:
        raise ValueError(MISSING_DQ)
    data = FitData.prepare(q, intensity, sigma, dq=spec.dq if model.resolution_mode == "file" else None,
                           weighting=model.weighting)
    if model.cut is not None and model.cut.min_exit_angle_ac > 0:
        # Apply the range after weighting so removing the last usable σ cannot bring invalid rows back as log data.
        # The tolerance keeps a point exactly on the limit after the inverse q_z transform.
        keep = model.cut.exit_angles_deg(data.q) >= model.cut.min_exit_angle_deg - 1e-12
        data = replace(data, q=data.q[keep], intensity=data.intensity[keep],
                       sigma=None if data.sigma is None else data.sigma[keep])
    if data.q.size < 3:
        if model.cut is not None and model.cut.min_exit_angle_ac > 0:
            raise ValueError(FEW_ABOVE_CUTOFF.format(name=spec.name))
        raise ValueError(FEW_POINTS.format(name=spec.name))
    return data


def joint_curves(specs: Sequence[CurveSpec], model: FitModel, substrate: Optional[Substrate], *,
                 min_exit_angle_ac: float = DEFAULT_MIN_EXIT_ANGLE_AC) -> list[JointCurve]:
    if not specs:
        raise ValueError("Add at least one curve")
    heights = any(spec.kind == "vertical" for spec in specs)
    curves = []
    for spec in specs:
        made = curve_model(spec, model, substrate, heights, min_exit_angle_ac=min_exit_angle_ac)
        curves.append(JointCurve(spec.name, curve_data(spec, made), made))
    return curves


def shareable(model: FitModel) -> list[tuple]:
    """The paths a person may share or not: the free non-linear values (scales are always each curve's own)."""
    from ..domain.fit_model import LINEAR

    return [path for path, p in model.parameters() if p.free and not p.tie and path[1] not in LINEAR]


def run_joint_fit(specs: Sequence[CurveSpec], model: FitModel, substrate: Optional[Substrate], shared, *,
                  min_exit_angle_ac: float = DEFAULT_MIN_EXIT_ANGLE_AC, method: str = "local", progress=None,
                  stop=None) -> JointResult:
    curves = joint_curves(specs, model, substrate, min_exit_angle_ac=min_exit_angle_ac)
    heights = {(owner, key) for owner, c in enumerate(curves[0].model.components) if c.heights
               for key in ("h", "sigma_h")}
    fitted = frozenset(shared) | heights
    result = None
    if method == "local":
        for owner, component in enumerate(model.components):
            if (owner, "h") in heights and "h" not in component.params:
                curves, result = _start_height(curves, (owner, "h"), fitted, progress, stop)
                if result.stopped:
                    return result
        for path in _seen_shapes(curves, fitted):
            tried = [curves[0].model.get(path).value] + start_shapes(curves, path, stop, progress)
            curves, result = _refine_from(curves, path, tried, fitted, progress, stop)
            if result.stopped:
                return result
            at, later = _later_shapes(curves, result, path, tried, stop, progress)
            if later:  # compared again at the values refined so far
                trial, again = _refine_from(at, path, later, fitted, progress, stop)
                if again.stopped:  # the lower χ²ᵣ of the two, marked as stopped (as in _refine_from)
                    if not again.chi2_reduced < result.chi2_reduced:
                        return replace(result, stopped=True, converged=False, message=again.message)
                    return again
                if _rank(again) > _rank(result):
                    curves, result = trial, again
    if result is None:
        result = fit_curves(curves, fitted, method=method, progress=progress, stop=stop)
    fitted_heights = [path for path in sorted(heights) if path[1] == "h"
                      and (result.models[0].get(path).free or result.models[0].get(path).tie)]
    if not fitted_heights or not any(c.model.cut for c in curves) or not result.converged:
        return result
    alternate = 0.0 if min_exit_angle_ac else DEFAULT_MIN_EXIT_ANGLE_AC
    if progress is not None:
        progress(0.99, CHECKING_HEIGHT)
    check = _compare_height_range(result, specs, alternate, fitted_heights, stop)
    return replace(result, height_range_check=check)


def _compare_height_range(result, specs, alternate, fitted_heights, stop) -> HeightRangeCheck:
    """Only the vertical cutoff changes. Retain the horizontal data, links, starts and fitting method."""
    check = HeightRangeCheck(alternate)
    try:
        comparison = []
        for spec, curve in zip(specs, result.start_curves):
            if curve.model.cut is not None:
                cut_model = replace(curve.model, cut=replace(curve.model.cut, min_exit_angle_ac=alternate))
                curve = JointCurve(curve.name, curve_data(spec, cut_model), cut_model)
            comparison.append(curve)
        check = replace(check, points=tuple(c.data.q.size for c in comparison))
        if check.points == result.points:
            return replace(check, unavailable=SAME_POINTS)
        second = fit_curves(comparison, result.shared, method=result.method, stop=stop)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        # An unusable second range (e.g. too few points above 2αc) leaves the requested fit available.
        return replace(check, unavailable=CHECK_FAILED)
    if not second.converged:
        return replace(check, unavailable=CHECK_STOPPED if second.stopped else CHECK_FAILED)
    return replace(check, estimates={p: values_of(second, p)[0] for p in fitted_heights})


def start_heights(curves, path, stop=None) -> list[float]:
    """The starting heights of a newly introduced height on the retained points: the lowest local minima of the
    residual of the vertical cuts (free intensity scales solved) on the grid of ``START_HEIGHT_RANGE_NM``, at most
    ``START_HEIGHT_FITS``. A horizontal cut has no height fringes: at an unrefined radius it only adds noise. A run of
    equal residuals gives one start (its first point)."""
    parameter = curves[0].model.get(path)
    low, high = max(parameter.lower, START_HEIGHT_RANGE_NM[0]), min(parameter.upper, START_HEIGHT_RANGE_NM[1])
    if not low < high:
        return [parameter.value]
    grid = np.geomspace(low, high, int(math.ceil(math.log(high / low) / math.log(START_HEIGHT_RATIO))) + 1)
    vertical = [curve for curve in curves if curve.model.cut is not None] or list(curves)
    costs = []
    for height in grid:
        if stop is not None and stop():
            break
        cost = 0.0
        for curve in vertical:
            trial = curve.model.with_values({path: float(height)})
            r = residuals(fit_scales(trial, curve.data), curve.data)
            cost += float(r @ r)
        costs.append(cost)
    if not costs:
        return [parameter.value]
    last = len(costs) - 1
    minima = [i for i, cost in enumerate(costs) if (i == 0 or cost < costs[i - 1]) and (i == last or cost <= costs[i + 1])]
    return [float(grid[i]) for i in sorted(minima, key=costs.__getitem__)[:START_HEIGHT_FITS]]


def _rank(result: JointResult) -> tuple[bool, float]:
    """Converged before not, then the lower χ²ᵣ (a fit without a finite χ²ᵣ last)."""
    chi2 = result.chi2_reduced
    return result.converged, -chi2 if math.isfinite(chi2) else -math.inf


def _seen_shapes(curves, fitted) -> list:
    """The shared, free shape parameters some curve depends on: the H/R of hemispheroids (with a vertical cut, or a
    horizontal cut with its angles: in the effective interface a hemispheroid is a sphere) and the L of lying
    cylinders."""
    model = curves[0].model
    angles = any(c.model.cut is not None or grazing(c.model) is not None for c in curves)
    out = []
    for owner, component in enumerate(model.components):
        for key in ("aspect", "L"):
            path = (owner, key)
            if (not shape_grid(model, path) or path not in fitted or not model.get(path).free or model.get(path).tie
                    or (key == "aspect" and not angles)):
                continue
            out.append(path)
    return out


def start_shapes(curves, path, stop=None, progress=None) -> list[float]:
    """Further starting values of a shape parameter (``start_values`` on ``shape_grid``) by the residuals of all
    curves added, their scales solved. Local steps from H/R = 1 can end at a wrong H/R of flat islands with a fair
    χ²ᵣ. Stopped: none."""
    if progress is not None:
        progress(0.0, CHOOSING[path[1]])

    def cost(value):
        total = 0.0
        for curve in curves:  # values linked to H/R follow it
            trial = fit_links.apply_links(curve.model.with_values({path: value}))
            r = residuals(fit_scales(trial, curve.data), curve.data)
            total += float(r @ r)
        return total

    try:
        return start_values(curves[0].model.get(path), cost, shape_grid(curves[0].model, path), stop)
    except FitStopped:
        return []


def _later_shapes(curves, result, path, tried, stop, progress) -> tuple[list, list[float]]:
    """The curves at the fitted values and the starting values of ``path`` compared there (``start_shapes``), none
    within a factor ``START_APART`` of a value tried or fitted: a comparison at values that are themselves off can
    point the wrong way, and so can one at a fit that stopped in a wrong minimum."""
    at = [replace(c, model=m) for c, m in zip(curves, result.models)]
    done = list(tried) + [result.models[0].get(path).value]
    return at, [value for value in start_shapes(at, path, stop, progress)
                if all(max(value, d) > START_APART * min(value, d) for d in done)]


def _start_height(curves, path, fitted, progress, stop) -> tuple[list[JointCurve], JointResult]:
    """Refine from each starting height (``start_heights``); keep the fit of the lowest χ²ᵣ and its start."""
    if progress is not None:
        progress(0.0, CHOOSING_HEIGHT)
    return _refine_from(curves, path, start_heights(curves, path, stop), fitted, progress, stop)


def _refine_from(curves, path, starts, fitted, progress, stop) -> tuple[list[JointCurve], JointResult]:
    """Refine from each value of ``path`` in ``starts``; keep the fit of the lowest χ²ᵣ and its start. Stopped: the
    lower χ²ᵣ of the fits so far and the one stopped, marked as stopped."""
    best = None
    for number, value in enumerate(starts):
        trial = [replace(c, model=c.model.with_values({path: value})) for c in curves]
        share = None if progress is None else (
            lambda fraction, line, number=number: progress((number + fraction) / len(starts), line))
        result = fit_curves(trial, fitted, method="local", progress=share, stop=stop)
        if result.stopped:
            if best is not None and not result.chi2_reduced < best[1].chi2_reduced:
                return best[0], replace(best[1], stopped=True, converged=False, message=result.message)
            return trial, result
        if best is None or _rank(result) > _rank(best[1]):
            best = trial, result
    return best


def plot_points(spec: CurveSpec, model: FitModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(x, I, model) of a curve's fitted points (|q_y| or q_z in nm⁻¹)."""
    data = curve_data(spec, model)
    return data.q, data.intensity, evaluate(model, data.q, dq=data.dq)


def values_of(result: JointResult, path) -> list[tuple[float, float]]:
    """(value, 1σ) of one parameter in every curve (the same for a shared one)."""
    out = []
    for number, model in enumerate(result.models):
        error = result.errors.get((SHARED, path), result.errors.get((number, path), math.nan))
        out.append((float(model.get(path).value), float(error)))
    return out


def key_name(key) -> str:
    owner, path = key
    name = fit_links.parameter_name(path)
    return name if owner == SHARED else f"{name} [{owner + 1}]"


def height_range_rows(result: JointResult) -> list[dict]:
    """Compare shared heights. Quadrature is a diagnostic scale for these overlapping ranges."""
    check = result.height_range_check
    rows = []
    if check is None:
        return rows
    for path, (alternate, alt_error) in check.estimates.items():
        selected, error = values_of(result, path)[0]
        delta = abs(selected - alternate)
        sigma = math.hypot(error, alt_error)
        rows.append({"height": fit_links.parameter_name(path), "selected_nm": selected, "alternate_nm": alternate,
                     "selected_sigma_nm": error if math.isfinite(error) else None,
                     "alternate_sigma_nm": alt_error if math.isfinite(alt_error) else None,
                     "combined_sigma_nm": sigma if math.isfinite(sigma) else None, "difference_nm": delta,
                     "warn": delta > 0.02 * abs(selected) or (math.isfinite(sigma) and delta > 2 * sigma)})
    return rows


def curve_label(specs, index: int) -> str:
    name = specs[index].name
    return f"{index + 1} · {name}" if len({s.name.casefold() for s in specs}) < len(specs) else name


def horizontal_review(result: JointResult, index: int) -> dict:
    """A warning with supplied σ only. Retain the raw statistic in the fit record even if too unstable to rate."""
    dof = result.curve_dof[index]
    choice = result.models[index].weighting
    weighting = result.weightings[index]
    reduced = result.reduced_chi2_for(index)
    if choice != "file" or weighting != "sigma":
        status = "no_supplied_sigma"
    elif not math.isfinite(dof) or dof < 1:
        status = "insufficient_dof"
    elif not math.isfinite(reduced):
        status = "unavailable"
    else:
        status = "poor" if poor_agreement(weighting, choice, reduced) else "below_or_at_threshold"
    return {"status": status, "threshold": POOR_CHI2, "residual_dof": float(dof) if math.isfinite(dof) else None,
            "chi2_reduced": float(reduced) if status in ("poor", "below_or_at_threshold") else None}


def page_geometry(specs: Sequence[CurveSpec]) -> list[tuple[str, dict]]:
    """(``PAGE_GEOMETRY``, values) of each horizontal cut whose angles or wavelength came from the page."""
    messages = []
    for index, spec in enumerate(specs):
        keys = [key for key in GEOMETRY_SYMBOLS if key in spec.geometry_from_page]
        if spec.kind != "horizontal" or not keys:
            continue
        values = ", ".join(f"{GEOMETRY_SYMBOLS[key][0]} = {getattr(spec, key):g}{GEOMETRY_SYMBOLS[key][1]}"
                           for key in keys)
        messages.append((PAGE_GEOMETRY, {"name": curve_label(specs, index), "values": values,
                                         "quantities": ", ".join(GEOMETRY_SYMBOLS[key][0] for key in keys)}))
    return messages


def _fits_height(result: JointResult) -> bool:
    return any(path[1] == "h" and (parameter.free or parameter.tie) for path, parameter in result.models[0].parameters())


def needs_attention(result: JointResult, specs: Sequence[CurveSpec]) -> list[tuple[str, dict]]:
    messages = warnings(specs) + page_geometry(specs)
    for index, spec in enumerate(specs):
        if spec.kind == "horizontal":
            review = horizontal_review(result, index)
            if review["status"] == "poor":
                chi2 = review["chi2_reduced"]
                shown = f"{chi2:.4g}"
                if float(shown) <= POOR_CHI2:
                    shown = str(chi2)
                messages.append((HORIZONTAL_WARNING, {"name": curve_label(specs, index), "chi2": shown}))
        if spec.kind == "vertical":
            chi2 = result.reduced_chi2_for(index)
            if chi2 > 3.0:
                messages.append((LAYER_WARNING, {"name": curve_label(specs, index), "chi2": f"{chi2:.3g}"}))
                if result.method == "local" and _fits_height(result) and (SEARCH_AGAIN, {}) not in messages:
                    messages.append((SEARCH_AGAIN, {}))
    if result.height_range_check is not None and result.height_range_check.unavailable:
        messages.append((result.height_range_check.unavailable, {}))
    messages.extend((HEIGHT_RANGE_WARNING, {"height": row["height"]}) for row in height_range_rows(result)
                    if row["warn"])
    return messages


def joint_record(result: JointResult, specs: Sequence[CurveSpec], substrate: Optional[Substrate]) -> dict:
    """The record of a joint fit (Save Record…): curves, models, shared values, χ², errors, covariance."""
    def number(value):
        return None if value is None or not math.isfinite(float(value)) else float(value)

    curves = []
    for index, (spec, model) in enumerate(zip(specs, result.models)):
        curves.append({
            "name": spec.name, "path": spec.path, "kind": spec.kind, "points": result.points[index],
            "weighting": result.weightings[index], "chi2_per_point": number(result.curve_chi2[index]),
            "residual_dof": number(result.curve_dof[index]), "chi2_reduced": number(result.reduced_chi2_for(index)),
            "geometry": {"alpha_i_deg": spec.alpha_i, "alpha_f_deg": spec.alpha_f, "wavelength_nm": spec.wavelength,
                         "q_parallel_nm": spec.q_parallel if spec.kind == "vertical" else None,
                         "band_crosses_specular": spec.band_crosses_specular if spec.kind == "vertical" else None,
                         "critical_angle_deg": spec.critical_angle if spec.kind == "vertical" else None},
            "model": model_to_dict(model),
            "errors": {fit_links.parameter_name(path): number(error)
                       for path, error in curve_errors(result, index).items()},
        })
        if spec.kind == "horizontal":
            curves[-1]["horizontal_review"] = horizontal_review(result, index)
            if spec.geometry_from_page:  # not recorded in the file: the page's model at the time of the fit
                curves[-1]["geometry_from_page"] = [key for key in GEOMETRY_SYMBOLS if key in spec.geometry_from_page]
        if model.cut is not None:
            curves[-1]["vertical_range"] = {"min_exit_angle_ac": model.cut.min_exit_angle_ac,
                                            "min_exit_angle_deg": model.cut.min_exit_angle_deg}
    from .fit_reproduction import joint_recipe

    check = result.height_range_check
    return {
        "software": SOFTWARE, "kind": "gimap_joint_fit_v1", "q_unit": "nm^-1",
        **({"reproduction": joint_recipe(result, specs)} if result.start_curves else {}),
        "objective": "sum over the curves of sum r^2, r = (I - m)/sigma (ln(I/m) without sigma)",
        "method": result.method, "converged": result.converged, "stopped": result.stopped, "message": result.message,
        "chi2_reduced": number(result.chi2_reduced), "free_values": result.free, "evaluations": result.evaluations,
        "seconds": result.seconds, "substrate": None if substrate is None else substrate.to_dict(),
        "shared": sorted(fit_links.parameter_name(path) for path in result.shared),
        "at_bounds": [key_name(key) for key in result.at_bounds],
        "model_assumptions": [HEIGHT_ASSUMPTION],
        **({"height_range_check": {"alternate_min_exit_angle_ac": check.min_exit_angle_ac,
                                   "alternate_points_per_curve": list(check.points), "unavailable": check.unavailable,
                                   "heights": height_range_rows(result)}} if check is not None else {}),
        "needs_attention": [template.format(**values) for template, values in needs_attention(result, specs)],
        **({"island_heights": [{"particle": index + 1, "H_nm": round(height, 6), "H_sigma_nm": number(sigma),
                                "H_over_R_at_bound": bound} for index, height, sigma, bound in heights]}
           if (heights := joint_island_heights(result)) else {}),
        **({"rod_lengths": [{"particle": index + 1, "L_nm": round(length, 6), "L_sigma_nm": number(sigma),
                             "determined": determined, "two_pi_over_q_min_nm": round(longest, 6)}
                            for index, length, sigma, determined, longest in lengths]}
           if (lengths := joint_rod_lengths(result)) else {}),
        "covariance_keys": [key_name(key) for key in result.covariance_keys],
        "covariance": [[number(v) for v in row] for row in result.covariance],
        "curves": curves,
    }


def joint_island_heights(result: JointResult) -> list[tuple[int, float, float, bool]]:
    """``fit_uncertainty.island_heights`` of the shared R and H/R of a joint fit."""
    from .fit_uncertainty import island_heights

    return island_heights(result.models[0], result, key=lambda path: (SHARED, path))


def joint_rod_lengths(result: JointResult) -> list[tuple[int, float, float, bool, float]]:
    """``fit_uncertainty.rod_lengths`` of the shared L of a joint fit, q_min the lowest q of its horizontal cuts."""
    from .fit_uncertainty import rod_lengths

    lows = [float(np.min(c.data.q)) for c in result.start_curves if c.model.cut is None and c.data.q.size]
    if not lows:
        return []
    return rod_lengths(result.models[0], result, min(lows), key=lambda path: (SHARED, path))


def model_for_page(page_model: FitModel, result: JointResult, number: int = 0) -> FitModel:
    """The page's model with the fitted values of curve ``number`` (shared ones included), its scales and, for a
    horizontal cut, its angles and substrate. Cylinder heights and height spreads are fixed at their joint values."""
    fitted = result.models[number]
    model = page_model
    if fitted.cut is None:
        model = replace(model, substrate=fitted.substrate).with_values(
            {("globals", key): fitted.globals[key].value for key in ("alpha_i", "alpha_f", "wavelength")})
    if any(c.heights for c in fitted.components):
        model = with_heights(model)
    values = {path: p.value for path, p in fitted.parameters() if path[0] != "globals" or path[1] in (
        "background", "res_amplitude", "res_width", "res_exponent", "diffuse_amplitude", "diffuse_width",
        "diffuse_hurst")}
    model = model.with_values({path: value for path, value in values.items()
                               if path[0] == "globals" or path[0] < len(model.components)})
    for owner, component in enumerate(model.components):
        if component.heights:
            for key in ("h", "sigma_h"):
                model = model.with_parameter((owner, key), free=False)
    return model


__all__ = ["CHOOSING_HEIGHT", "SEARCH_AGAIN", "DEFAULT_MIN_EXIT_ANGLE_AC", "FEW_ABOVE_CUTOFF", "HEIGHT_ASSUMPTION", "HEIGHT_RANGE_LINE", "KINDS",
           "CurveSpec", "SHARED", "curve_data", "curve_errors", "curve_model", "default_shared",
           "height_range_rows", "hints", "curve_label", "horizontal_review", "HORIZONTAL_WARNING", "joint_curves", "joint_record",
           "PAGE_GEOMETRY", "page_geometry",
           "key_name", "model_for_page", "needs_attention", "plot_points", "run_joint_fit", "shareable", "substrate_of",
           "joint_island_heights", "joint_rod_lengths", "start_shapes", "start_heights", "values_of", "warnings",
           "with_heights"]
