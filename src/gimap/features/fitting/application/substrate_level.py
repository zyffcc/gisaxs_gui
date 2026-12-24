"""The level at which Model treats the spheres of a horizontal cut (Physics and Methods 9.10, 9.17), and the substrates
a person can choose for the four-term DWBA.

Four levels, from what Model holds: αi = αf = 0, the effective interface (q_z = 0); the angles with |r| = 0, the Born
term at the cut's q_z; the angles with |r| > 0, the direct and the exit-reflected path with a free effective r; the
angles with a known substrate, the four-term DWBA with fixed reflection amplitudes from the substrate and any layers.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Mapping, Optional

from ..domain.fit_model import FitModel, grazing
from ..domain.substrates import CUSTOM, ENERGY_RANGE_KEV, HC_KEV_NM, MATERIALS, SUBSTRATES, Substrate

LEVELS = {
    "eia": "Effective interface (q_z = 0)",
    "born": "Born term at the cut's q_z",
    "two_path": "Two paths, free r",
    "dwba": "Four-term DWBA, substrate known",
    "film": "Particles inside the top layer (four channels of its field)",
}
SUBSTRATE_CHOICES = (("", "Unknown"),) + tuple((key, MATERIALS[key].label) for key in SUBSTRATES) + (
    (CUSTOM, "Typed δ, β"),)
"""The substrate combo of Model: none (the levels without it), a substrate of the table, or δ and β typed."""
LAYER_CHOICES = tuple((key, material.label) for key, material in MATERIALS.items()) + ((CUSTOM, "Typed δ, β"),)
"""The top layer's material: any material of the table (a polymer film, an oxide), or δ and β typed."""


@dataclass(frozen=True)
class Level:
    key: str
    substrate: Optional[Substrate] = None
    delta: Optional[float] = None
    beta: Optional[float] = None
    error: str = ""
    """Why a substrate chosen cannot be used (a wavelength outside the table)."""

    @property
    def label(self) -> str:
        return LEVELS[self.key]


def level(model: FitModel) -> Level:
    """The level of the model's spheres (module docstring)."""
    try:
        geometry = grazing(model)
    except ValueError as exc:  # the table does not cover the wavelength
        return Level("eia", model.substrate, error=str(exc))
    if geometry is None:
        return Level("eia", model.substrate)
    if geometry.mode in ("dwba", "film"):
        return Level(geometry.mode, model.substrate, geometry.delta, geometry.beta)
    if geometry.mode == "two_path" and geometry.refl_amp == 0:
        return Level("born", model.substrate)
    return Level(geometry.mode, model.substrate)


def with_substrate(model: FitModel, material: str, delta: float = 0.0, beta: float = 0.0) -> FitModel:
    """The model with a substrate of the table (key), ``custom`` δ and β, or none (``""``)."""
    if not material:
        return replace(model, substrate=None)
    # (the layers and where the particles are)
    kept = ({"layers": model.substrate.layers, "placement": model.substrate.placement,
             "depth_nm": model.substrate.depth_nm} if model.substrate else {})
    if material == CUSTOM:
        return replace(model, substrate=Substrate(CUSTOM, float(delta), float(beta), **kept))
    return replace(model, substrate=Substrate(material, **kept))


def prediction_model(model: FitModel, cut: dict) -> FitModel:
    """Apply the geometry edited in Predict to Model, preserving its other parameters and their limits."""
    substrate = Substrate.from_dict(cut.get("substrate"))
    edited = model.substrate != substrate or any(
        value != model.globals[key].value for key, value in cut["grazing"].items())
    model = replace(model, substrate=substrate)
    if model.predict_level is not None and edited:
        ai, af = (cut["grazing"].get(key, 0) for key in ("alpha_i", "alpha_f"))
        level_number = (4 if substrate else 3) if ai and af else 2 if ai or af else 1
        model = replace(model, predict_level=level_number)
    for key, value in cut["grazing"].items():
        parameter = model.globals[key]
        model = model.with_parameter(("globals", key), value=value, lower=min(value, parameter.lower),
                                     upper=max(value, parameter.upper))
    return model


def batch_geometry(cut: dict) -> dict:
    """Job options for measured angles and a known substrate; otherwise the batch window's Cut qz applies."""
    support = Substrate.from_dict(cut.get("substrate"))
    if support is None:
        return {}
    g = cut["grazing"]
    if not (0 < g["alpha_i"] < 90 and 0 < g["alpha_f"] < 90):
        raise ValueError("Enter both cut angles between 0° and 90° for the known substrate.")
    if not (math.isfinite(g["wavelength"]) and g["wavelength"] > 0):
        raise ValueError("Wavelength and photon energy must be positive.")
    geometry = support.geometry(g["wavelength"], g["alpha_i"], g["alpha_f"])
    return dict(grazing=g, substrate=support.to_dict(), qz=geometry.qz_born, qz_minus=geometry.k_i - geometry.k_f)


CUT_KEYS = (("alpha_i_deg", "alpha_i", 90.0), ("alpha_f_deg", "alpha_f", 90.0), ("wavelength_nm", "wavelength", math.inf))
"""A record's key, Model's field and the value it must stay below: the geometry Analyze records with a horizontal cut."""


def recorded_cut_geometry(observation: Optional[Mapping]) -> Optional[dict]:
    """αi and αf (°) and λ (nm) of a horizontal GISAXS cut, as Analyze recorded them with it; ``None`` unless all
    three are there and positive (a transmission curve, a vertical cut, a cut made without αi, an older record)."""
    if not isinstance(observation, Mapping) or observation.get("source") != "native_detector_columns":
        return None
    if observation.get("cut", "horizontal") != "horizontal":
        return None
    values = {}
    for key, name, limit in CUT_KEYS:
        value = observation.get(key)
        if type(value) not in (float, int) or not (math.isfinite(value) and 0 < value < limit):
            return None
        values[name] = float(value)
    return values


def cut_geometry_of(model: FitModel) -> dict:
    """Model's αi, αf (°) and λ (nm)."""
    return {name: float(model.globals[name].value) for _key, name, _limit in CUT_KEYS}


def same_geometry(first: Optional[Mapping], second: Optional[Mapping]) -> bool:
    if not first or not second:
        return False
    return all(math.isclose(float(first[name]), float(second[name]), rel_tol=1e-9, abs_tol=1e-12)
               for _key, name, _limit in CUT_KEYS)


def with_cut_geometry(model: FitModel, geometry: Mapping) -> FitModel:
    """Model with the cut's αi, αf and λ; its substrate and every other parameter kept (``prediction_model``)."""
    support = None if model.substrate is None else model.substrate.to_dict()
    return prediction_model(model, {"grazing": {name: float(geometry[name]) for _key, name, _limit in CUT_KEYS},
                                    "substrate": support})


__all__ = ["CUSTOM", "CUT_KEYS", "ENERGY_RANGE_KEV", "HC_KEV_NM", "LAYER_CHOICES", "LEVELS", "Level", "MATERIALS",
           "SUBSTRATE_CHOICES",
           "Substrate", "batch_geometry", "cut_geometry_of", "level", "prediction_model", "recorded_cut_geometry",
           "same_geometry", "with_cut_geometry", "with_substrate"]
