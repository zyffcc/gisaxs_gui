"""Substrate and optional films beneath a particle in the horizontal four-term DWBA (Physics and Methods 9.17)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Mapping, Optional

from src.gimap.shared.material_optics import (
    ATOMIC_WEIGHT, AVOGADRO, ENERGY_RANGE_KEV, HC_KEV_NM, MATERIALS, R_E_NM, SUBSTRATES, Material,
    optical_constants, scattering_factors,
)
from src.gimap.shared.numbers import format_number

from .cut_model.film import Film
from .cut_model.geometry import Geometry
from .cut_model.reflectivity import Layer

CUSTOM = "custom"
"""A substrate given by δ and β (at the cut's wavelength)."""
PLACES = ("surface", "spread", "depth")
"""Where the particles are: on the top surface (the four paths of ``Geometry`` in ``dwba``), spread through the top
layer, or all at one depth in it (``Geometry`` in ``film``). Without a layer the substrate itself is the (thick) film
the particles are in."""


@dataclass(frozen=True)
class Substrate:
    """Semi-infinite material or typed constants at the cut's λ, optionally with layers in top-to-bottom order."""
    material: str = CUSTOM
    delta: float = 0.0
    beta: float = 0.0
    layers: tuple[Layer, ...] = ()
    placement: str = "surface"
    depth_nm: float = 0.0
    """The depth of the particles' centres below the top of the layer they are in (``placement == "depth"``)."""
    medium: str = ""
    """The table material of a layer thicker than the beam reaches (it takes the substrate's place): δ and β come
    from the table at the cut's λ, as for a table substrate (``delta`` and ``beta`` hold them at the λ it was set
    at)."""
    under: str = ""
    """What lies under a layer thicker than the beam reaches (a table key or ``custom``; it does not count): kept so
    the geometry dialog shows it again."""

    def __post_init__(self):
        if self.material != CUSTOM and self.material not in MATERIALS:
            raise ValueError(f"Unknown substrate {self.material!r}")
        if self.material == CUSTOM and not (math.isfinite(self.delta) and self.delta > 0
                                            and math.isfinite(self.beta) and self.beta >= 0):
            raise ValueError("A substrate needs δ > 0 and β ≥ 0")
        if self.placement not in PLACES:
            raise ValueError(f"Unknown placement {self.placement!r} (one of {', '.join(PLACES)})")
        if self.medium and self.medium not in MATERIALS or self.under and self.under not in (*MATERIALS, CUSTOM):
            raise ValueError(f"Unknown material {self.medium or self.under!r}")
        for layer in self.layers:
            if layer.material and layer.material not in MATERIALS:
                raise ValueError(f"Unknown material {layer.material!r}")

    def optical(self, wavelength_nm: float) -> tuple[float, float]:
        """(δ, β) at ``wavelength_nm``."""
        if self.material == CUSTOM and not self.medium:
            return float(self.delta), float(self.beta)
        return optical_constants(self.medium or self.material, wavelength_nm)

    def layers_at(self, wavelength_nm: float) -> tuple[Layer, ...]:
        """The layers with δ and β at ``wavelength_nm``: a layer of the table takes them from it (also after the
        energy changed), a typed one keeps its own."""
        return tuple(replace(layer, **dict(zip(("delta", "beta"), optical_constants(layer.material, wavelength_nm))))
                     if layer.material else layer for layer in self.layers)

    def critical_angle_deg(self, wavelength_nm: float) -> float:
        """√(2δ) in degrees: the exit angle of the Yoneda row."""
        return math.degrees(math.sqrt(2.0 * self.optical(wavelength_nm)[0]))

    @property
    def label(self) -> str:
        def constants(delta, beta):
            return f"δ = {format_number(delta, digits=4)}, β = {format_number(beta)}"

        named = self.medium or (self.material if self.material != CUSTOM else "")
        base = MATERIALS[named].label if named else constants(self.delta, self.beta)
        layers = [f"{format_number(layer.thickness_nm, digits=6)} nm "
                  + (MATERIALS[layer.material].label if layer.material else f"({constants(layer.delta, layer.beta)})")
                  for layer in self.layers]
        return " / ".join([*layers, base])

    def geometry(self, wavelength_nm: float, alpha_i_deg: float, alpha_f_deg: float) -> Geometry:
        delta, beta = self.optical(wavelength_nm)
        layers = self.layers_at(wavelength_nm)
        if self.placement == "surface":
            return Geometry("dwba", wavelength_nm, alpha_i_deg, alpha_f_deg, delta=delta, beta=beta,
                            layers=layers, substrate_label=self.label)
        top = layers[0] if layers else None
        film = (Film(top.delta, top.beta, top.thickness_nm, self.placement, self.depth_nm) if top is not None
                else Film(delta, beta, None, self.placement, self.depth_nm))
        below = replace(self, layers=self.layers[1:], placement="surface").label if top is not None else ""
        return Geometry("film", wavelength_nm, alpha_i_deg, alpha_f_deg, delta=delta, beta=beta,
                        layers=layers[1:], substrate_label=below, film=film)  # (what the layer lies on)

    def to_dict(self) -> dict:
        result = {"material": self.material} if self.material != CUSTOM else {
            "material": CUSTOM, "delta": float(self.delta), "beta": float(self.beta)}
        if self.layers:  # (a typed layer: no material key)
            result["layers"] = [{k: v for k, v in asdict(layer).items() if k != "material" or v}
                                for layer in self.layers]
        if self.placement != "surface":
            result["placement"] = self.placement
            if self.placement == "depth":
                result["depth_nm"] = float(self.depth_nm)
        result.update({key: value for key, value in (("medium", self.medium), ("under", self.under)) if value})
        return result

    @classmethod
    def from_dict(cls, raw: Optional[Mapping]) -> Optional["Substrate"]:
        if not raw:
            return None
        material = str(raw.get("material") or CUSTOM)
        layers = tuple(Layer(float(layer["thickness_nm"]), float(layer["delta"]), float(layer["beta"]),
                             str(layer.get("material") or "")) for layer in raw.get("layers", ()))
        placed = {"placement": str(raw.get("placement") or "surface"), "depth_nm": float(raw.get("depth_nm") or 0.0),
                  "medium": str(raw.get("medium") or ""), "under": str(raw.get("under") or "")}
        if material == CUSTOM:
            return cls(CUSTOM, float(raw.get("delta", 0.0)), float(raw.get("beta", 0.0)), layers, **placed)
        return cls(material, layers=layers, **placed)


__all__ = ["CUSTOM", "PLACES", "ENERGY_RANGE_KEV", "MATERIALS", "SUBSTRATES", "Layer", "Material", "Substrate",
           "optical_constants",
           "scattering_factors"]
