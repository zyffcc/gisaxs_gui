"""How well the values of a manual fit (Refine, Search) are determined: the correlation matrix from the covariance,
the strongly correlated pairs, the values the curve does not determine, the χ² profile of one parameter, and links
and constraints between parameters (the API the page uses; the work is in the domain).

* ``correlation``: the free parameters and their correlation matrix r_ij = C_ij / √(C_ii C_jj) (NaN for a direction
  the curve does not see);
* ``strong_pairs``: |r| above ``SHOWN_CORRELATION`` (0.9);
* ``uncertainty_record``: all of it for the JSON record of a save;
* ``chi2_profile``: ``domain.fit_profile`` (Δχ² = 1 in units of the best fit's χ²ᵣ);
* ``island_heights``: the height H = (H/R)·R of each hemispheroid, its 1σ from the covariance of R and H/R;
* ``rod_lengths``: whether the curve determines the length L of each lying cylinder, and 2π/q_min.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..domain import beam_tail, fit_links
from ..domain.fit_edges import bound_side
from ..domain.fit_engine import FitData
from ..domain.fit_model import FAMILIES, FitModel, INTERFERENCES, parameter_info
from ..domain.fit_profile import POINTS, Profile, grid, profile

SHOWN_CORRELATION = 0.9
"""Pairs listed as strongly correlated in the uncertainty view and the report (the fit's own warning uses 0.95)."""

Expression = fit_links.Expression
Inequality = fit_links.Inequality
parameter_name = fit_links.parameter_name
describe_links = fit_links.describe
link_names = fit_links.names
linked = fit_links.linked
prune_links = fit_links.prune
renumbered = fit_links.renumbered
with_inequalities = fit_links.with_inequalities
undetermined = beam_tail.undetermined
tail_flags = beam_tail.tail_flags
tail_reach = beam_tail.tail_reach
DIFFUSE = beam_tail.DIFFUSE
sensitive_tail_errors = beam_tail.sensitive_tail_errors
TAIL_CAUTION = ("Beam tail amplitude is at its zero bound. Errors can depend on the starting shape of the tail. "
                "Check the χ² profile or compare fits from different starting values.")
flagged = beam_tail.flagged
TAIL_REACH_NOTE = ("The beam tail is wider than the first point (w = {width} nm⁻¹, first point {q_min} nm⁻¹) and gives "
                   "{share} % of the model at twice that q: it can take up scattering of the particles (a spread of "
                   "sizes, large clusters). Fix w at {q_min} nm⁻¹ or below, Refine, and compare χ²ᵣ and the values.")
"""``beam_tail.tail_reach``: said in the Results step and the report."""


def parameter_label(model: FitModel, path: tuple) -> str:
    """“1·Sphere R (nm)”, “Background”: a parameter as the report names it."""
    owner, key = path
    info = parameter_info(None if owner == "globals" else model.components[owner], key)
    unit = f" ({info.unit})" if info.unit else ""
    if owner == "globals":
        return info.label + unit
    return f"{owner + 1}·{FAMILIES[model.components[owner].family][0]} {info.label}{unit}"


def correlation(result) -> tuple[tuple, np.ndarray]:
    """(paths, r): the correlation matrix of the free parameters of ``result`` (empty without a covariance)."""
    paths = tuple(getattr(result, "covariance_paths", ()) or ())
    covariance = np.asarray(getattr(result, "covariance", ()) or (), float)
    if not paths or covariance.shape != (len(paths), len(paths)):
        return (), np.zeros((0, 0))
    diagonal = np.diag(covariance)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.sqrt(np.where(diagonal > 0, diagonal, np.nan))
        matrix = covariance / np.outer(scale, scale)
    np.fill_diagonal(matrix, np.where(np.isfinite(scale), 1.0, np.nan))
    return paths, np.clip(matrix, -1.0, 1.0)


def strong_pairs(result, threshold: float = SHOWN_CORRELATION) -> list[tuple[tuple, tuple, float]]:
    """Pairs of free parameters with |r| > ``threshold``, strongest first."""
    paths, matrix = correlation(result)
    pairs = [(paths[i], paths[j], float(matrix[i, j])) for i in range(len(paths)) for j in range(i + 1, len(paths))
             if math.isfinite(matrix[i, j]) and abs(matrix[i, j]) > threshold]
    return sorted(pairs, key=lambda pair: -abs(pair[2]))


def _name(path) -> str:
    return parameter_name(path)


def uncertainty_record(result) -> dict:
    """For the ``fit`` block of the JSON record: the correlation matrix with its parameter order, the pairs above
    ``SHOWN_CORRELATION``, the values the curve does not determine and the beam tail's flags."""
    paths, matrix = correlation(result)
    return {
        "correlation": {"parameters": [_name(path) for path in paths],
                        "matrix": [[None if not math.isfinite(v) else round(float(v), 6) for v in row] for row in matrix]},
        "covariance": [[None if not math.isfinite(v) else float(v) for v in row]
                       for row in np.asarray(getattr(result, "covariance", ()) or (), float).reshape(len(paths), -1)]
        if paths else [],
        f"correlated_above_{SHOWN_CORRELATION:g}": [[_name(a), _name(b), round(r, 6)] for a, b, r in strong_pairs(result)],
        "undetermined": [_name(path) for path in undetermined(result)],
        **({"covariance_warning": TAIL_CAUTION} if sensitive_tail_errors(result) else {}),
        "beam_tail_flags": [[_name(path), why] for path, why in tail_flags(result)],
    }


def profile_values(model: FitModel, path: tuple, error: Optional[float], points: int = POINTS) -> np.ndarray:
    """The default grid of a profile (``fit_profile.grid``): ±3 errors around the value, within its range."""
    return grid(model, path, error, points)


def chi2_profile(model: FitModel, data: FitData, path: tuple, values, *, progress=None, stop=None) -> Profile:
    """The χ² profile of ``path`` (``domain.fit_profile.profile``)."""
    return profile(model, data, path, values, progress=progress, stop=stop)


def interference_label(component) -> str:
    return INTERFERENCES[component.interference][0] if component.structure else "none"


LENGTH_OPEN = 1.0 / 3.0
"""σ_L above this fraction of L: the length is not determined (its interval is open towards long rods)."""


def rod_lengths(model: FitModel, result, q_min: float, key=None) -> list[tuple[int, float, float, bool, float]]:
    """(index, L in nm, its 1σ in nm, determined, 2π/q_min in nm) of each lying cylinder whose L the fit took. Not
    determined: no finite error, an error above ``LENGTH_OPEN`` × L, or L at a bound. ``q_min``: the lowest q fitted
    (nm⁻¹); rods much longer than 2π/q_min change the curve little. ``key`` as in ``island_heights``."""
    key = key or (lambda path: path)
    errors = getattr(result, "errors", {}) or {}
    bounds = set(getattr(result, "at_bounds", ()) or ())
    longest = 2.0 * math.pi / q_min if q_min > 0 else math.inf
    out = []
    for index, component in enumerate(model.components):
        path = key((index, "L"))
        if component.family != "lying_cylinder" or path not in errors:
            continue
        length, sigma = component.value("L"), float(errors[path])
        determined = math.isfinite(sigma) and sigma <= LENGTH_OPEN * length and path not in bounds
        out.append((index, length, sigma, determined, longest))
    return out


def island_heights(model: FitModel, result, key=None) -> list[tuple[int, float, float, bool]]:
    """(index, H in nm, its 1σ in nm, H/R at a bound) of each hemispheroid whose H/R the fit took (not one the curve
    does not depend on, nor one held): H = a R with σ_H² = a² C_RR + R² C_aa + 2 a R C_Ra from the covariance. NaN
    when either is not determined, or R is tied to another value (its correlation with a is not kept); at a bound when
    R or H/R stopped at the end of its range. ``key``: the result's key of a path (a joint fit's
    ``("shared", path)``)."""
    key = key or (lambda path: path)
    errors = getattr(result, "errors", {}) or {}
    paths = list(getattr(result, "covariance_paths", ()) or getattr(result, "covariance_keys", ()) or ())
    covariance = np.asarray(getattr(result, "covariance", ()) or (), float)
    usable = covariance.shape == (len(paths), len(paths))
    bounds = set(getattr(result, "at_bounds", ()) or ())
    out = []
    for index, component in enumerate(model.components):
        aspect, radius = key((index, "aspect")), key((index, "R"))
        if component.family != "hemispheroid" or aspect not in errors:
            continue
        a, r = component.value("aspect"), component.value("R")
        sigma, held = math.nan, model.get((index, "R"))
        if usable and aspect in paths and (radius in paths or not (held.free or held.tie)):
            terms = [(paths.index(path), slope) for path, slope in ((radius, a), (aspect, r)) if path in paths]
            variance = sum(si * sj * covariance[i, j] for i, si in terms for j, sj in terms)
            sigma = math.sqrt(variance) if math.isfinite(variance) and variance > 0 else math.nan
        out.append((index, a * r, sigma, aspect in bounds or radius in bounds))
    return out


NO_ORDER = ("{name}: σnn/D of this population is at its upper limit, so the curve shows no neighbour order and does "
            "not determine the distance D. Fit without the structure factor.")
"""The note and tooltip of a paracrystal distance whose disorder ended at its upper limit (``disordered_distances``)."""


def disordered_distances(model: FitModel, result, ended=()) -> list[tuple]:
    """The paths ``(index, "D")`` of free distances whose population's σnn/D stopped at the upper end of its range:
    the structure factor then has no peak, so the curve does not fix D (Physics and Methods 9.5). Without a fit
    (``result`` None), the paths at a bound are ``ended`` (those of a solution of Predict parameters)."""
    found = []
    for path in (result.at_bounds if result is not None else ended):
        if path[0] == "globals" or path[1] != "sigma_nn" or bound_side(model.get(path)) != "upper":
            continue
        distance = (path[0], "D")
        component = model.components[path[0]]
        if "D" in component.params and component.params["D"].free:
            found.append(distance)
    return found


__all__ = [
    "DIFFUSE", "NO_ORDER", "disordered_distances", "SHOWN_CORRELATION", "TAIL_CAUTION", "sensitive_tail_errors",
    "Expression", "Inequality", "Profile", "chi2_profile", "correlation", "describe_links", "flagged",
    "interference_label", "island_heights", "rod_lengths", "link_names", "linked", "parameter_label",
    "parameter_name", "profile_values", "prune_links", "renumbered", "strong_pairs", "tail_flags",
    "TAIL_REACH_NOTE", "tail_reach", "uncertainty_record", "undetermined", "with_inequalities",
]
