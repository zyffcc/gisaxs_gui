"""Tables of a GISAXS fit for files: the fitted curve and the solutions (units in the headers)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.gimap.shared import fit_names

from .gisaxs_choice import (INTERVAL_KEYS, POOR_CHI2, PRECISE_SHARE, chosen, interval, misfit, second_search_values,
                            undetermined_values)

A_TO_NM = 10.0
"""q in Å⁻¹ × 10 = q in nm⁻¹ (the fit works in nm⁻¹)."""


def fit_on(q_inv_angstrom, best_curve: Optional[dict]) -> np.ndarray:
    """The best fit at |q| of the data (NaN outside the fitted range)."""
    q = np.abs(np.asarray(q_inv_angstrom, dtype=float)) * A_TO_NM
    best_curve = best_curve or {}
    x = np.asarray(best_curve.get("q_inv_nm") or (), dtype=float)
    y = np.asarray(best_curve.get("intensity") or (), dtype=float)
    if x.size < 2 or x.size != y.size:
        return np.full(q.shape, np.nan)
    order = np.argsort(x)
    return np.interp(q, x[order], y[order], left=np.nan, right=np.nan)


def fit_has_flags(fit: dict) -> bool:
    index, _ = chosen(fit)
    native = fit.get("native") or []
    return index < len(native) and native[index].get("used_in_fit") is not None


def fit_curve_table(fit: dict, *, require_flags: bool = False) -> tuple[str, np.ndarray]:
    """``(header, columns)``: q (Å⁻¹), I, σ of the fitted curve and the fit the run reports (``best_curve``: the
    chosen solution, ``gisaxs_choice``) at the same q."""
    data = fit.get("data") or {}
    q = np.asarray(data.get("q_inv_angstrom") or (), dtype=float)
    columns = np.column_stack([
        q, np.asarray(data.get("intensity") or (), dtype=float), np.asarray(data.get("sigma") or (), dtype=float),
        fit_on(q, fit.get("best_curve")),
    ]) if q.size else np.empty((0, 4))
    header = "q (A^-1), I, sigma, I_fit"
    if "fit_sigma" in data:
        columns = np.column_stack((columns, data["fit_sigma"]))
        header += ", fit_sigma"
    # Never infer membership from a displayed model value. The model extends
    # beyond the fitted range. Older records need not have a row-by-row mask.
    index, solution = chosen(fit)
    native = fit.get("native") or []
    row = native[index] if index < len(native) else {}
    used = np.asarray(row.get("used_in_fit"))
    predicted = np.asarray(row.get("fitted_intensity"))
    weights = np.asarray(data.get("fit_sigma", data.get("sigma")))
    counts = (solution or {}).get("points") or fit.get("fitted_points") or {}
    if (q.size and used.dtype.kind == "b" and used.shape == q.shape and counts.get("given") == q.size
            and counts.get("fitted") == int(used.sum()) and predicted.shape == (int(used.sum()),)
            and predicted.dtype.kind in "fiu" and np.isfinite(predicted).all()
            and np.array_equal(row.get("sigma"), weights)
            and np.shape(row.get("q_inv_nm")) == q.shape
            and np.allclose(row["q_inv_nm"], q * A_TO_NM, rtol=1e-13, atol=0)
            and np.array_equal(row.get("observed"), columns[:, 1])):
        columns[:, 3] = np.nan
        columns[used, 3] = predicted
        columns = np.column_stack((columns, used))
        header += ", used_in_fit"
    elif require_flags:
        raise ValueError("Fit rows do not match. Deselect the fitted curve or run the analysis again.")
    else:
        header += " [I_fit interpolated for display, point usage unavailable]"
    return f"{header}  [{fit.get('curve')}]", columns


def _intervals(row: dict, number: int) -> list[str]:
    """``R_low68`` … ``D_high68`` of one component (from 0) of a solution, as text ("" where the fit gave none)."""
    cells = []
    for key in INTERVAL_KEYS:
        found = interval(row, key, number)
        cells += ["", ""] if found is None else [str(found[0]), str(found[1])]
    return cells


def fit_solutions_csv(fit: dict, provenance: str = "") -> str:
    """One line per component of each solution: rank, model, χ²ᵣ, probability, parameters (R, h, D in nm; the σ
    columns are relative widths σ/value, without a unit), the 68 % posterior intervals of R, h and D when the fit
    gave them, then ``at_bounds`` (the values that ended on a bound of their range, as ``name:upper`` or
    ``name:lower``, a component's number after the name when there are several) and ``chosen`` (the solution the
    run reports, the most probable). ``#`` lines come first: the lines of ``provenance`` when given (the release,
    the inputs by SHA-256 and the geometry, as in the curve tables), then what the table is (with the curve that was
    fitted) and the units; then the column names."""
    rows = fit.get("solutions") or []
    index, _solution = chosen(fit)
    weight_key = fit_names.weight_key(_solution or {})
    by_bic = weight_key == "bic_weight"
    keys = sorted({key for row in rows for component in row["components"] for key in component if key != "type"})
    ranges = any(row.get("intervals") for row in rows)
    limits = [f"{key}_{end}68" for key in INTERVAL_KEYS for end in ("low", "high")] if ranges else []
    posterior = any(row.get("posterior_summary") for row in rows)
    sampled_columns = [f"{key}_posterior_{stat}" for key in keys for stat in ("median", "low68", "high68")] if posterior else []
    diagnostics = any(row.get("diagnostics") for row in rows)
    diag_keys = (["ess", "compared_by", "posterior_kind", "interval_kind", "log_evidence", "log_evidence_mc_error",
                  "point_count", "points_per_decade", "peak_q_nm_inv", "peak_spacing_nm_inv",
                  "validation_spacing_nm_inv"] if diagnostics else [])
    if diagnostics and not by_bic:
        diag_keys += ["composition_probability", "composition_probability_mc_low68", "composition_probability_mc_high68"]
    searched = any(second_search_values(row) for row in rows)
    lines = [f"# {line}" for line in provenance.splitlines()] + [
        f"# GISAXS fit solutions [{' '.join(str(fit.get('curve')).split())}]: one line per component of each solution",
        "# units: R, h, D in nm; sigma_R, sigma_h, sigma_D are relative widths (sigma/value, no unit); "
        "chi2 (the reduced chi^2 = sum((I - model)^2 / sigma^2) / (N - number of free values) over the fitted "
        "points, with the curve's sigma), "
        + ("bic_weight (normalised BIC weight)" if by_bic else "probability (relative to the compositions tried)")
        + ", log_rmse, amplitude, weight (the normalised amplitude) and intensity_share (the population's mean share "
        "of the model's intensity over the fitted points) have no unit; "
        + (("R_low68 ... D_high68: the 68 % least-squares interval in nm; " if by_bic else
            "R_low68 ... D_high68: the reported 68 % interval in nm; ") if ranges else "")
        + ("second_search: the R and D that a second search of the same model places elsewhere, with the other value "
           "in nm (not determined by the curve; their intervals hold for this minimum only); " if searched else "")
        + "at_bounds: values that ended on a bound of their range (not determined by the curve); chosen: the solution "
        f"reported; fit_quality: poor (chi2 above {POOR_CHI2:g}) or unconverged (no value of the solution is a "
        "measurement), systematic (the residuals stay on one side along stretches of the curve: look at them first), "
        f"precise (beyond the noise by at most {PRECISE_SHARE:.0%} of the intensity: the precision of the data, not a "
        "misfit), empty for a fit that describes the curve within its noise; not_determined: the values of the "
        "component the curve does not determine, as the Results card says them",
        *([f"# fitted points: {fit_names.points_text(fit.get('fitted_points'))}"] if fit.get("fitted_points") else []),
        f"rank,model,chi2,{weight_key},log_rmse,converged,component," + ",".join(keys + limits + sampled_columns + diag_keys)
        + (",second_search" if searched else "") + ",at_bounds,chosen,fit_quality,not_determined",
    ]
    for number, row in enumerate(rows):
        many = len(row["components"] or ()) > 1
        ended = " ".join(
            f"{item.get('parameter')}{'' if not many or item.get('component') is None else int(item['component']) + 1}"
            f":{item.get('bound')}" for item in row.get("at_bounds") or ())
        moved = " ".join(f"{key}{index + 1 if many else ''}:{value:.4g}"
                         for key, index, value, _difference in second_search_values(row))
        quality = "unconverged" if not row.get("converged", True) else misfit(row)
        undetermined = undetermined_values(row, rows, fit)
        weight = row.get(weight_key, row.get("probability"))
        chance = "" if weight is None else str(weight)
        diag = {**(row.get("diagnostics") or {}), "ess": row.get("ess")}
        if diag.get("composition_probability_mc68"):
            diag["composition_probability_mc_low68"], diag["composition_probability_mc_high68"] = diag["composition_probability_mc68"]
        for place, component in enumerate(row["components"] or [{"type": ""}]):
            sampled = [(row.get("posterior_summary") or {}).get(f"{key}_{place+1}", {}).get(stat)
                       for key in keys for stat in ("median", "low68", "high68")] if posterior else []
            values = ",".join(["" if component.get(key) is None else str(component[key]) for key in keys]
                              + (_intervals(row, place) if ranges else [])
                              + ["" if v is None else str(v) for v in sampled + [diag.get(k) for k in diag_keys]])
            lines.append(
                f"{row['rank']},{row['model']},{row['chi2']},{chance},{row['log_rmse']},{row.get('converged', True)},"
                f"{component['type']},{values},{moved + ',' if searched else ''}{ended},{number == index},{quality},"
                + " ".join(key for key, at in sorted(undetermined) if at == place)
            )
    return "\n".join(lines) + "\n"


__all__ = ["fit_curve_table", "fit_on", "fit_solutions_csv"]
