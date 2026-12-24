"""Predict parameters for particles inside the top layer (Physics and Methods 9.21).

The proposal network and its posterior know particles on a surface. Predict therefore runs with the particles on the
top surface of the same layers (``surface``), without sampling, and keeps the best least-squares solutions of every
composition it tried (``refine.predict``'s ``best_per_composition``: a composition the surface model fits badly is
not dropped). Each is refined again by least squares with the particles inside the layer (``refined_inside``); one that
stays above χ²ᵣ = ``refine.CHI2_RETRY`` is refitted from radii ``RETRY_RADII`` times its own with a spread of
``RETRY_SPREAD`` (and a crowded spacing opened, ``RETRY_SPACING``), and the best converged fit kept. Each solution then
carries the values, χ²ᵣ and least-squares errors of the particles inside; its intervals are the refined value ± 1 and
1.96 errors (as for solutions compared by BIC). Solutions of one composition that end within ``SAME`` of each other, or
within both their 68 % intervals, in every value both determine are one solution (the lower BIC kept). The solutions are
compared by BIC, from a fit with the model error added to σ as Predict does (``refine.MODEL_ERROR_FLOOR``). The
posterior intervals and probabilities of the surface model are not reported.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Callable, Optional

import numpy as np

from .. import fit_engine
from .. import fit_model as fm
from ..substrates import Substrate
from . import encoding as E
from . import refine
from .infer import Cut

FLAG = "inside_layer"
"""The flag of a solution refined with the particles inside the layer."""
UNCONVERGED = "not_converged"
"""The flag of a solution whose least-squares fit inside the layer stopped before it converged."""
RETRY_RADII, RETRY_SPREAD = (0.55, 1.8, 2.5), 0.15
RETRY_SPACING, CROWDED = 2.5, 2.2
"""A retry from larger radii starts a free spacing D at ``RETRY_SPACING`` R where it would be below ``CROWDED`` R."""
SURFACE_ONLY = ("log_evidence", "posterior_", "composition_", "ess_", "mode_", "network_", "substrate_level")
"""Diagnostics of the surface run (its evidence, sampling and DWBA level) that a refined solution does not keep."""
SAME = 0.02
"""Relative difference in every value below which two solutions of one composition are the same solution."""


def surface(substrate: Substrate) -> Substrate:
    """The same substrate and layers with the particles on the top surface (what Predict's network knows)."""
    return replace(substrate, placement="surface", depth_nm=0.0)


def _slots(model: fm.FitModel, composition: int) -> list[int]:
    """The component of each population of ``composition`` (populations in the order of their types, each type's in
    the order of their radii): a refined model whose radii changed order keeps every value with its own type."""
    left = sorted(range(len(model.components)), key=lambda i: model.components[i].value("R"))
    order = []
    for kind in E.composition_types(composition):
        match = next(i for i in left if (model.components[i].family, bool(model.components[i].structure)) == kind)
        left.remove(match)
        order.append(match)
    return order


def _values(solution, fitted) -> tuple[dict, list]:
    """The solution's reported values from the least-squares errors of the fit inside the layer, and its flags."""
    model = fitted.model
    order = _slots(model, solution.composition)
    slot = {index: number for number, index in enumerate(order)}

    def label(path) -> str:
        owner, key = path
        return refine._label(path if owner == "globals" else (slot.get(owner, owner), key))

    # The errors are scaled by χ²ᵣ (fit_engine): below 1 that would make them narrower than the counts allow.
    widen = 1.0 / math.sqrt(min(1.0, fitted.chi2_reduced)) if fitted.chi2_reduced > 0 else 1.0
    values, flags = {}, []
    for dim, name in refine._names(solution.composition):
        owner, key = refine._path(solution.composition, dim)
        path = (owner if owner == "globals" else order[owner], key)
        parameter = model.get(path)
        best = float(parameter.value)
        error = fitted.errors.get(path)
        error = None if error is None or not np.isfinite(error) else float(error) * widen
        if error is None:  # not determined by the curve: anywhere in its range
            low, high = parameter.lower, parameter.upper
            quantiles = [best, low, high, low, high]
        elif E.LOGARITHMIC[dim] and best > 0:
            spread = best * np.exp(np.array([-1, 1, -1.96, 1.96]) * min(error / best, 5.0))
            quantiles = [best, *spread]
        else:
            quantiles = [best, best - error, best + error, best - 1.96 * error, best + 1.96 * error]
        quantiles = list(np.clip(quantiles, parameter.lower, parameter.upper))
        values[name] = refine.Interval(best, *(float(x) for x in quantiles), error)
        width = parameter.upper - parameter.lower
        if error is None or (np.isfinite(width) and width > 0 and (quantiles[2] - quantiles[1]) / width
                             > refine.UNCONSTRAINED):
            flags.append(f"unconstrained:{name}")
    flags += [f"at_bound:{label(p)}" for p in fitted.at_bounds]
    flags += [f"correlated:{label(a)}~{label(b)}" for a, b, _rho in fitted.correlated]
    if not fitted.converged:
        flags.append(UNCONVERGED)
    return values, flags


def _retried(fitted, data, stop):
    """``fitted``, or a fit from other radii when it stays above ``refine.CHI2_RETRY`` (module docstring)."""
    best = fitted
    if fitted.chi2_reduced <= refine.CHI2_RETRY:
        return best
    for factor in RETRY_RADII:
        start = fitted.model
        for index, component in enumerate(start.components):
            radius, spread = component.params["R"], component.params["sigma_R"]
            value = max(min(max(radius.value * factor, radius.lower), fm.FILM_RADIUS_SHARE * radius.upper),
                        radius.lower)
            start = start.with_parameter((index, "R"), value=value)
            spacing = component.params.get("D") if component.structure else None
            if spacing is not None and spacing.free and spacing.value < CROWDED * value:
                start = start.with_parameter((index, "D"), value=min(max(RETRY_SPACING * value, spacing.lower),
                                                                     spacing.upper))
            if spread.free:
                start = start.with_parameter((index, "sigma_R"),
                                             value=min(max(RETRY_SPREAD, spread.lower), spread.upper))
        again = fit_engine.fit(start, data, method="local", stop=stop, shape_start=False)
        if again.stopped:
            return again
        better = math.isfinite(again.chi2_reduced) and again.chi2_reduced < best.chi2_reduced
        if better and (again.converged or not best.converged):  # (never a converged fit for one that is not)
            best = again
    return best


def _same(a, b) -> bool:
    """Whether two refined solutions are one: the same composition, and every value both determine within ``SAME``
    or within the half-widths of both 68 % intervals (a wide interval does not swallow a sharp distinct one)."""
    loose = {f.split(":", 1)[1] for f in (*a.flags, *b.flags) if f.startswith("unconstrained:")}

    def close(x, y) -> bool:
        width = min(0.5 * (x.high68 - x.low68), 0.5 * (y.high68 - y.low68))
        return abs(x.best - y.best) <= max(SAME * max(abs(x.best), abs(y.best)), width) + 1e-12

    return a.composition == b.composition and all(
        close(a.values[name], b.values[name]) for name in a.values if name in b.values and name not in loose)


def refined_inside(solutions, substrate: Substrate, q, intensity, sigma=None, *,
                   model_error_floor: float = refine.MODEL_ERROR_FLOOR,
                   progress: Optional[Callable[[int, int], None]] = None,
                   stop: Optional[Callable[[], bool]] = None) -> list:
    """Predict's ``solutions`` (with the particles on the surface) refined with the particles inside the layer of
    ``substrate``, on the points Predict fits, most probable by BIC first (module docstring)."""
    cut = Cut.prepare(q, intensity, sigma)
    data = fit_engine.FitData.prepare(cut.q, cut.intensity, cut.sigma)
    weighed = data if model_error_floor <= 0 else fit_engine.FitData.prepare(
        cut.q, cut.intensity, np.hypot(cut.sigma, model_error_floor * np.abs(cut.intensity)))
    out, bics, reasons = [], [], []
    for number, solution in enumerate(solutions):
        if progress is not None:
            progress(number, len(solutions))
        model = replace(solution.model, substrate=substrate)
        try:
            model = fm.held_in_film(model)
            fitted = fit_engine.fit(model, data, method="local", stop=stop, shape_start=False)
            if not fitted.stopped:
                fitted = _retried(fitted, data, stop)
            floor = fitted if weighed is data or fitted.stopped else fit_engine.fit(
                fitted.model, weighed, method="local", stop=stop, shape_start=False)
        except ValueError as exc:  # a population the layer cannot hold (module docstring of cut_model.film)
            reasons.append(str(exc))
            continue
        if fitted.stopped or floor.stopped:
            raise RuntimeError("Fitting cancelled")
        values, flags = _values(solution, fitted)
        residual = fit_engine.residuals(floor.model, weighed)
        bic = float(residual @ residual) + floor.free * math.log(max(floor.points, 1))
        extras = dict(solution.extras or {})
        diagnostics = {key: value for key, value in dict(extras.get("diagnostics") or {}).items()
                       if not key.startswith(SURFACE_ONLY)}
        diagnostics.update(interval_kind="bic", compared_by="bic", inside_layer={
            "placement": substrate.placement,
            "depth_nm": substrate.depth_nm if substrate.placement == "depth" else None,
            "surface_chi2": float(solution.chi2_reduced), "converged": bool(fitted.converged)})
        extras.update(diagnostics=diagnostics, compared_by="bic", posterior_summary={}, importance_starts=[])
        refined = replace(solution, model=fitted.model, chi2_reduced=float(fitted.chi2_reduced),
                          log_rmse=float(fitted.log_rmse), values=values,
                          flags=tuple(flags) + tuple(refine.window_flags(fitted.model, data.q)) + ("bic", FLAG),
                          log_evidence=float("nan"), ess=float("nan"), extras=extras)
        twin = next((i for i, other in enumerate(out) if _same(other, refined)), None)
        if twin is None:
            out.append(refined)
            bics.append(bic)
        elif bic < bics[twin]:
            out[twin], bics[twin] = refined, bic
    if progress is not None:
        progress(len(solutions), len(solutions))
    if not out and reasons:
        raise ValueError(reasons[0])  # (why none could: the layer holds no size, or not this population)
    if out:
        weights = np.exp(-0.5 * (np.array(bics) - min(bics)))
        weights /= weights.sum()
        for solution, weight in zip(out, weights):
            solution.probability = float(weight)
    return sorted(out, key=lambda s: -s.probability)


__all__ = ["FLAG", "UNCONVERGED", "refined_inside", "surface"]
