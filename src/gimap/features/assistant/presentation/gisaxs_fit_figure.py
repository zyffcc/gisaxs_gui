"""The figure of a GISAXS fit of the automatic analysis, drawn as Fitting's Save Plot draws its own: the fitted points
with their σ as error bars, the points the fit left out in grey, the solution's curve, under it the residuals
(I − fit)/σ of the fitted points, the legend under the axes and the state of the fit in the title. One journal column
wide on white (``shared/figures``); PNG, TIFF, SVG or PDF by the file's suffix. The words of a figure stay English,
as its axes do."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import Optional

import numpy as np

from src.gimap.shared import fit_names
from src.gimap.shared.figures import COLUMN_WIDTH_CM, publication_figure, save_figure, style_publication_axes

from ..application.gisaxs_choice import bound_phrases, chance, chosen, poor_fit, population_values
from ..application.gisaxs_export import fit_on
from ..application.report_numbers import gisaxs_chi2

DATA_COLOUR, FIT_COLOUR, LEFT_OUT_COLOUR = "#1f4e79", "#c62828", "#9e9e9e"
WIDEN = 1.6
"""The q axis runs from the fitted range's ends, widened by this factor on the log scale, within the data: points
far inside the beam stop (|q| ≈ 10⁻⁴ Å⁻¹) are no part of the figure."""
POOR = "Poor fit · check residuals"
TITLE_WIDTH, LEGEND_WIDTH = 50, 66
"""Characters per line of the title (7 pt) and of a legend entry (6 pt) on a figure one column wide: longer text is
wrapped, not cut at the figure's edges."""
STATES = {"alone": "Fitted model", "reported": "Most probable of {n} models", "other": "Solution {k} of {n}, not the "
          "most probable"}


def fitted_points(fit: dict, index: int, q: np.ndarray, model: np.ndarray) -> np.ndarray:
    """Which points of the curve the solution was fitted to: the record's own mask when it has one, else the points
    where the solution's curve is defined."""
    native = fit.get("native") or []
    used = np.asarray((native[index] if index < len(native) else {}).get("used_in_fit") or (), dtype=object)
    if used.shape == q.shape and all(isinstance(value, (bool, np.bool_)) for value in used):
        return used.astype(bool)
    return np.isfinite(model)


def fit_state(fit: dict, index: int) -> str:
    """The state of solution ``index`` in a few words, for the title (as Fitting's captions say it)."""
    solutions = fit.get("solutions") or []
    solution = solutions[index] if index < len(solutions) else {}
    if poor_fit(solution):
        return POOR
    models = {row.get("model") for row in solutions if row.get("model")}
    if solution.get("alone") or len(models) <= 1:
        return STATES["alone"]
    reported, _top = chosen(fit)
    if index == reported:
        return STATES["reported"].format(n=len(models))
    return STATES["other"].format(k=index + 1, n=len(solutions))


def fit_label(fit: dict, index: int) -> str:
    """The legend of the solution's curve: which fit, the model and its R, its weight and χ²ᵣ, values at a bound."""
    solutions = fit.get("solutions") or []
    top = solutions[index] if index < len(solutions) else {}
    radii = population_values(top, "R")
    name = str(top.get("model") or "").replace("_", " ")
    weight = chance(top, solutions)
    by_bic = fit_names.weight_key(top) == "bic_weight"
    reported, _solution = chosen(fit)
    which = ("best fit" if not weight or top.get("alone") or by_bic else "most probable fit") if index == reported \
        else f"fit {index + 1}"
    bounds = ", ".join(bound_phrases(top))
    return (f"{which}: {name}" + (f" R {radii} nm" if radii != "—" else "") + " ("
            + (f"{weight}, " if weight else "") + f"χ²ᵣ {gisaxs_chi2(top.get('chi2'))})"
            + (f" ⚠ {bounds}" if bounds else ""))


def fit_figure(fit: dict, index: Optional[int] = None, *, width_cm: float = COLUMN_WIDTH_CM):
    """The figure of solution ``index`` (the one the run reports by default), or ``None`` without a fit to draw."""
    solutions = fit.get("solutions") or []
    data = fit.get("data") or {}
    q = np.abs(np.asarray(data.get("q_inv_angstrom") or (), dtype=float))
    intensity = np.asarray(data.get("intensity") or (), dtype=float)
    if not solutions or q.size < 2 or q.size != intensity.size:
        return None
    index = chosen(fit)[0] if index is None or not 0 <= index < len(solutions) else index
    sigma = _column(data, "sigma", q.size)
    weights = _column(data, "fit_sigma", q.size)
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, sigma)
    curves = fit.get("curves") or []
    model = fit_on(q, (curves[index] if index < len(curves) else None) or fit.get("best_curve"))
    used = fitted_points(fit, index, q, model)  # (in the record's order: its mask is)
    order = np.argsort(q)
    columns = (q, intensity, sigma, weights, model, used)
    q, intensity, sigma, weights, model, used = (column[order] for column in columns)
    shown = np.isfinite(q) & np.isfinite(intensity) & (q > 0) & (intensity > 0)
    inside = shown & used
    if not inside.any():
        return None
    figure = publication_figure(width_cm, width_cm * 1.05)
    grid = figure.add_gridspec(2, 1, height_ratios=(3, 1))
    axes = figure.add_subplot(grid[0])
    below = figure.add_subplot(grid[1], sharex=axes)
    outside = shown & ~used
    handles = []
    if outside.any():
        handles.append(axes.scatter(q[outside], intensity[outside], s=2.5, color=LEFT_OUT_COLOUR, linewidths=0,
                                    label="not fitted"))
    bars = np.where(np.isfinite(sigma[inside]), sigma[inside], 0.0)
    lower = np.minimum(bars, 0.999 * intensity[inside])  # (the lower bar ends above 0 on the log axis)
    with_sigma = bool((bars > 0).any())
    points = axes.errorbar(q[inside], intensity[inside], yerr=np.vstack([lower, bars]), fmt="o", ms=1.6,
                           color=DATA_COLOUR, ecolor=DATA_COLOUR, elinewidth=0.4, capsize=0, mew=0, alpha=0.9,
                           label="data (±σ)" if with_sigma else "data")
    drawn = np.isfinite(model) & (model > 0)
    line, = axes.plot(q[drawn], model[drawn], lw=0.9, color=FIT_COLOUR, label=fit_label(fit, index))
    handles = [points, line, *handles]  # (the data, the fit, then what was left out)
    axes.set_xscale("log")
    axes.set_yscale("log")
    low, high = float(q[inside].min()), float(q[inside].max())
    within = shown & (q >= low / WIDEN) & (q <= high * WIDEN)
    axes.set_xlim(max(low / WIDEN, float(q[shown].min())) * 0.95, min(high * WIDEN, float(q[shown].max())) * 1.05)
    values = intensity[within]
    axes.set_ylim(0.5 * float(values.min()), 2.0 * float(values.max()))
    with np.errstate(divide="ignore", invalid="ignore"):
        residual = (intensity - model) / np.where(weights > 0, weights, math.nan)
        ylabel = "(I − fit)/σ"
        if not (inside & np.isfinite(residual)).any():  # no σ to weigh by: the relative residual
            residual, ylabel = (intensity - model) / np.where(model > 0, model, math.nan), "(I − fit)/fit"
    good = inside & np.isfinite(residual)
    below.axhline(0.0, color=LEFT_OUT_COLOUR, lw=0.6)
    below.scatter(q[good], residual[good], s=2.5, color=DATA_COLOUR, linewidths=0)
    below.set_ylabel(ylabel)
    below.set_xlabel("|qy| (Å⁻¹)")
    axes.set_ylabel(intensity_label(data))
    axes.tick_params(labelbottom=False)
    title = textwrap.fill(title_of(fit.get("curve")), TITLE_WIDTH)
    axes.set_title(f"{title}\n{fit_state(fit, index)}", fontsize=7, parse_math=False)
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    below.xaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))  # (a cut spans about a decade: 0.01, 0.02, 0.05)
    below.xaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value:g}"))
    below.xaxis.set_minor_formatter(NullFormatter())
    figure.legend(handles, [textwrap.fill(handle.get_label(), LEGEND_WIDTH) for handle in handles],
                  loc="outside lower center", fontsize=6, frameon=False, markerscale=2, ncols=1)
    style_publication_axes(axes)
    style_publication_axes(below)
    axes.tick_params(which="both", labelbottom=False)
    figure.align_ylabels([axes, below])
    return figure


def title_of(note) -> str:
    """The cut in the title: the first part of its note (*mean of both halves up to |qy| = …*); the whole note, which
    says how the halves were joined point by point, is in the record and the report."""
    return str(note or "horizontal cut").split("; ", 1)[0]


def intensity_label(data: dict) -> str:
    """The y axis: the intensity with its unit as Analyze named the cut's (``I (counts/pixel)`` → *Intensity
    (counts/pixel)*), else in arbitrary units."""
    label = str(data.get("intensity_label") or "")
    if label.startswith("I (") and label.endswith(")"):
        return f"Intensity {label[2:]}"
    return f"Intensity ({label})" if label and label != "I" else "Intensity (arb. units)"


def write_fit_figure(fit: dict, index: Optional[int], path) -> Optional[Path]:
    """Save the figure of solution ``index`` (``fit_figure``); ``None`` when there is nothing to draw."""
    figure = fit_figure(fit, index)
    return None if figure is None else save_figure(figure, path)


def _column(data: dict, key: str, size: int) -> np.ndarray:
    values = np.asarray(data.get(key) or (), dtype=float)
    return values if values.size == size else np.full(size, math.nan)


__all__ = ["POOR", "STATES", "fit_figure", "fit_label", "fit_state", "fitted_points", "intensity_label", "title_of",
           "write_fit_figure"]
