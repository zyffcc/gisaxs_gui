"""What a result says beyond its values: where they lie in their ranges, other solutions, the sizes of its spheres."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.gimap.shared.version import SOFTWARE

from ..domain.spray.family import FAMILY, VERSION, parameters, position
from ..domain.spray.fit import Estimate, estimates
from .models import MISFIT_LIMIT, Result

RADIUS_STEP_NM = 0.25
NUMBER_WEIGHTED = "number-weighted distribution of the sphere radii (two log-normal populations)"


@dataclass(frozen=True)
class Bar:
    """An interval inside the range of its parameter, as shares of the range (0–1)."""

    low: float
    value: float
    high: float


def bar(estimate: Estimate) -> Bar:
    low, value, high = position([estimate.z - estimate.sigma, estimate.z, estimate.z + estimate.sigma])
    return Bar(float(low), float(value), float(high))


def limits(substrate: str, name: str) -> tuple[float, float]:
    """The range of a parameter."""
    parameter = next(p for p in parameters(substrate) if p.name == name)
    return parameter.low, parameter.high


def is_indication(result: Result) -> bool:
    """The model misses the pattern by more than its limit: the fit's values are indications only."""
    return result.fit is not None and result.fit.model_error > MISFIT_LIMIT


def other_solutions(result: Result) -> list[dict[str, float]]:
    """The values that differ (by more than their interval) in every other solution that fits nearly as well."""
    fit = result.fit
    if fit is None:
        return []
    out = []
    for x in fit.alternatives:
        names = [one.name for one in fit.estimates]
        there = estimates(fit.substrate, x[: len(names)], np.zeros(len(names)), names)
        differ = {other.name: other.value for one, other in zip(fit.estimates, there)
                  if abs(other.z - one.z) > max(one.sigma, 1e-3)}
        if differ:
            out.append(differ)
    return out


def radius_distribution(result: Result) -> dict[str, Any] | None:
    """The sizes of a result's spheres for the SEM comparison: the share of all spheres in every bin of radius
    (``None`` without values). A copy: later results do not change it."""
    shown = {one.name: one.value for one in result.shown}
    if not {"h_small", "R_small", "s_small", "h_large", "R_large", "s_large"} <= set(shown):
        return None
    top = max(shown[f"R_{tag}"] * np.exp(4.0 * shown[f"s_{tag}"]) for tag in ("small", "large"))
    radius = np.arange(RADIUS_STEP_NM, top + RADIUS_STEP_NM, RADIUS_STEP_NM)
    density = np.zeros(len(radius))
    for tag in ("small", "large"):
        median, width = shown[f"R_{tag}"], shown[f"s_{tag}"]
        number = shown[f"h_{tag}"] / (4.0 / 3.0 * np.pi * median**3 * np.exp(4.5 * width**2))
        density += number * np.exp(-0.5 * (np.log(radius / median) / width) ** 2) / (radius * width)
    source = "fit" if result.fit is not None else "network"
    return {
        "radius_nm": radius, "probability": density / density.sum(), "source": result.files[0].replace("\\", "/").rsplit("/", 1)[-1],
        "metadata": {
            "quantity": NUMBER_WEIGHTED, "model": f"{FAMILY} {VERSION}", "software_version": SOFTWARE,
            "values_from": source, "state": result.number + 1, "frames": list(result.files),
            "angles_deg": list(result.angles), "indication_only": is_indication(result),
            "values": {one.name: [one.value, one.low, one.high] for one in result.shown},
        },
    }


__all__ = ["Bar", "bar", "is_indication", "limits", "other_solutions", "radius_distribution"]
