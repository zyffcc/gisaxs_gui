"""Refractive-index decrements n = 1 − δ + iβ of the materials of a spray run (Physics and Methods 13.4).

δ, β from the atomic scattering factors of GIMaP's shared table (4.9–30 keV) at the densities the networks were
trained with; a porous or wet film is a volume mix of its materials.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from src.gimap.shared.xray_scattering import HC_KEV_NM, R_E_NM, scattering_factors

AVOGADRO = 6.02214076e23
_MASS = {"Au": 196.96657, "Si": 28.085, "O": 15.999, "C": 12.011, "H": 1.008}
FORMULA = {
    "Au": ({"Au": 1}, 19.32),
    "Si": ({"Si": 1}, 2.329),
    "SiO2": ({"Si": 1, "O": 2}, 2.20),
    "cellulose": ({"C": 6, "H": 10, "O": 5}, 1.50),
    "water": ({"H": 2, "O": 1}, 0.997),
}
"""Atoms per formula unit and density (g/cm³)."""


@dataclass(frozen=True)
class Index:
    delta: float
    beta: float


@dataclass(frozen=True)
class Optics:
    """The photon energy with everything that depends on it alone."""

    energy_kev: float
    k0: float
    """2π/λ, nm⁻¹"""
    materials: tuple[tuple[str, Index], ...]

    def __getitem__(self, name: str) -> Index:
        for key, value in self.materials:
            if key == name:
                return value
        raise KeyError(name)


def index(material: str, energy_kev: float) -> Index:
    formula, density = FORMULA[material]
    units = density / sum(_MASS[e] * n for e, n in formula.items()) * AVOGADRO * 1e-21  # formula units per nm³
    f1 = f2 = 0.0
    for element, count in formula.items():
        a, b = scattering_factors(element, energy_kev)
        f1, f2 = f1 + count * a, f2 + count * b
    wavelength = HC_KEV_NM / energy_kev
    scale = R_E_NM * wavelength**2 * units / (2.0 * math.pi)
    return Index(scale * f1, scale * f2)


@lru_cache(maxsize=32)
def optics(energy_kev: float) -> Optics:
    return Optics(float(energy_kev), 2.0 * math.pi * energy_kev / HC_KEV_NM,
                  tuple((name, index(name, energy_kev)) for name in FORMULA))


__all__ = ["FORMULA", "Index", "Optics", "index", "optics"]
