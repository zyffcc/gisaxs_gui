"""Refractive-index decrements n = 1 − δ + iβ of the campaign's materials at a photon energy (DERIVATION.md §3).

δ = r_e λ² n f₁/(2π), β = r_e λ² n f₂/(2π) with the tabulated atomic scattering factors of the Sputter package's
table (4–30 keV; it holds Ag, which GIMaP's shared table does not, and passes its own self-test). Read only.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_IAM = ROOT / "utils" / "sputter_client" / "code" / "iam"
if str(_IAM) not in sys.path:
    sys.path.insert(0, str(_IAM))
import xray_optics as _xo  # noqa: E402

HC_KEV_NM = 1.239841984
R_E_NM = 2.8179403262e-6
NA = 6.02214076e23
MASS = {"Au": 196.96657, "Ag": 107.8682, "Si": 28.085, "O": 15.999, "C": 12.011, "H": 1.008}

FORMULA = {
    "Au": ({"Au": 1}, 19.32),
    "Ag": ({"Ag": 1}, 10.49),
    "Si": ({"Si": 1}, 2.329),
    "SiO2": ({"Si": 1, "O": 2}, 2.20),
    "cellulose": ({"C": 6, "H": 10, "O": 5}, 1.50),
    "water": ({"H": 2, "O": 1}, 0.997),
}
"""Formula and density (g/cm³) of each material; a porous or wet film is a volume mix of these (``mix``)."""


@dataclass(frozen=True)
class Decrement:
    delta: float
    beta: float

    @property
    def critical_deg(self) -> float:
        return math.degrees(math.sqrt(2.0 * self.delta))

    def scaled(self, share: float) -> "Decrement":
        return Decrement(self.delta * share, self.beta * share)

    def plus(self, other: "Decrement") -> "Decrement":
        return Decrement(self.delta + other.delta, self.beta + other.beta)


def wavelength_nm(energy_kev: float) -> float:
    return HC_KEV_NM / energy_kev


def k0(energy_kev: float) -> float:
    return 2.0 * math.pi / wavelength_nm(energy_kev)


def decrement(material: str, energy_kev: float, density: float | None = None) -> Decrement:
    """δ, β of ``material`` (a key of ``FORMULA``) at ``energy_kev``, at its tabulated density or ``density``."""
    formula, rho = FORMULA[material]
    rho = rho if density is None else density
    lam = wavelength_nm(energy_kev)
    units = rho / sum(MASS[e] * n for e, n in formula.items()) * NA * 1e-21  # formula units per nm³
    f1 = f2 = 0.0
    for element, count in formula.items():
        a, b = _xo.f12(element, 1000.0 * energy_kev)
        f1, f2 = f1 + count * a, f2 + count * b
    scale = R_E_NM * lam * lam * units / (2.0 * math.pi)
    return Decrement(scale * f1, scale * f2)


def mix(parts: dict[str, float], energy_kev: float) -> Decrement:
    """Volume mix: ``{"cellulose": 0.6, "water": 0.1}`` (the rest vacuum) — a porous or wet CNF film."""
    total = Decrement(0.0, 0.0)
    for material, share in parts.items():
        total = total.plus(decrement(material, energy_kev).scaled(share))
    return total


__all__ = ["Decrement", "FORMULA", "decrement", "k0", "mix", "wavelength_nm"]
