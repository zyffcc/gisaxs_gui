"""Coordinates and fit evidence for a completed one-dimensional profile.

The record states what was profiled: χ² is the total Σrᵢ² over the N fitted points (not divided by N − p), with the
residual rᵢ of the fit (``residual_definition``: divided by the file's σ when the fit used it), and the scaled
Δχ² = (Σr² − best) / s² with s² = best / (N − p) of the best fit (Physics and Methods 9.16).
"""
from __future__ import annotations

import csv
import io
import math

from .fit_uncertainty import parameter_name
from .single_fit import INFO, fit_record


def residual_definition(data) -> tuple[str, bool]:
    """(rᵢ as written in the record, whether σ from the file weights it) for the fitted points ``data``."""
    if data.sigma is None:
        return "ln(I) - ln(model)", False
    if data.weight_mode == "relative":
        return "(I - model) / I", False
    if data.weight_mode == "poisson":
        return "(I - model) / sqrt(I)", False
    return "(I - model) / sigma", True


def profile_record(profile, result, data, curve, selection):
    side, q_range, excluded = selection
    record = fit_record(result.model, data, curve, side=side, q_range=q_range,
                        result=result, excluded=excluded, include_recipe=False)
    grid = []
    for value, total, rise, trial in zip(profile.values, profile.totals, profile.delta, profile.trials, strict=True):
        if trial is None or profile.stopped or not math.isfinite(rise):
            raise ValueError("Incomplete profile")
        grid.append({"value": value, "total": total, "delta": float(rise), "status": trial.status,
                     "at_bounds": [parameter_name(key) for key in trial.bounds],
                     "parameters": {parameter_name(key): v for key, v in trial.parameters}})
    residual, sigma_weighted = residual_definition(data)
    record["kind"] = "gimap_chi2_profile_v1"
    record["profile"] = {
        "parameter": parameter_name(profile.path), "unit": INFO[profile.path[-1]].unit,
        "parameter_units": {parameter_name(key): INFO[key[-1]].unit for key, _ in result.model.parameters()},
        "best_value": profile.best_value, "best_total": profile.best_total,
        "points": result.points, "free_parameters": result.free,
        "dof": result.points - result.free, "scale": profile.scale, "interval": profile.interval(),
        "chi2_definition": "total: sum_squared_residuals = sum of r_i^2 over the fitted points, not reduced",
        "residual_definition": residual, "sigma_weighted": sigma_weighted,
        "threshold": 1.0, "delta_definition": "(sum_squared_residuals - best_total) / scale",
        "scale_definition": "best_total / max(N - p, 1)",
        "method": "Fix the selected parameter, refine the others from the previous point on each side.",
        "grid": grid,
    }
    return record


def grid_csv(record):
    profile = record["profile"]
    source = record["curve"]
    digest = (source.get("source") or {}).get("sha256") or "unavailable"
    stream = io.StringIO()
    stream.write(f"# GIMaP {record['software_version']} | source SHA-256 {digest}\n")
    stream.write(f"# {profile['parameter']} [{profile['unit'] or '1'}] | best_total {profile['best_total']}"
                 f" | scale {profile['scale']} | see profile.json for settings and units\n")
    stream.write(f"# chi2 = sum of r^2 (total, not reduced), r = {profile['residual_definition']}"
                 f" | N {profile['points']} | p {profile['free_parameters']} | dof {profile['dof']}"
                 f" | scale = best_total / dof | scaled_delta_chi2 = (chi2 - best_total) / scale\n")
    parameters = list(profile["parameter_units"])
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["# value", "sum_squared_residuals", "scaled_delta_chi2", "status", "at_bounds", *parameters])
    for row in profile["grid"]:
        writer.writerow([row["value"], row["total"], row["delta"], row["status"],
                         " ".join(row["at_bounds"]), *(row["parameters"][k] for k in parameters)])
    return stream.getvalue()
