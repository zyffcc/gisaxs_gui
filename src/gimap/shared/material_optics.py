"""Tabulated material optical constants for grazing-incidence X-ray scattering (Physics and Methods 9.17).

The refractive index n = 1 − δ + iβ of a material of density ρ and mass fractions w_j of elements of atomic weight
A_j and atomic scattering factors f₁ + i f₂ (forward scattering):

    δ + iβ = (r_e λ² / 2π) Σ_j n_j (f₁,j + i f₂,j),    n_j = ρ N_A w_j / A_j

f₁ and f₂ are those of Henke, Gullikson & Davis (1993, At. Data Nucl. Data Tables 54, 181) as tabulated by CXRO, every
fourth point of their tables from 4.9 to 30 keV (and every point between the L edges of gold); between the points f₁
is interpolated linearly in ln E and f₂ linearly in ln f₂ against ln E (within 0.15 % of f₁ and 0.35 % of f₂ of the
full tables; the tables themselves are good to a few per cent near an absorption edge). Outside 4.9–30 keV the table
refuses: δ and β are then typed. Materials (``MATERIALS``): Si (2.33 g/cm³), SiO₂ (2.20 g/cm³, thermal oxide or fused
silica), plate glass (NIST's composition, 2.40 g/cm³), Au (19.32 g/cm³), and the polymers Kapton (polyimide PMDA-ODA,
C₂₂H₁₀N₂O₅, 1.42 g/cm³), polystyrene (C₈H₈, 1.05 g/cm³), PMMA (C₅H₈O₂, 1.18 g/cm³) and cellulose (C₆H₁₀O₅,
1.50 g/cm³) at their bulk densities. Each entry represents a homogeneous material. A layered surface needs the
thickness and optical constants of each film.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

from src.gimap.shared.material_formula import ATOMIC_WEIGHT, AVOGADRO, parse_formula
from src.gimap.shared.xray_scattering import ENERGY_RANGE_KEV, HC_KEV_NM, R_E_NM
from src.gimap.shared.xray_scattering import scattering_factors as _forward_factors


@dataclass(frozen=True)
class Material:
    label: str
    density: float
    """g/cm³"""
    mass_fractions: Mapping[str, float]
    formula: str = ""
    """The chemical formula, when the material has one (plate glass has a composition by mass only)."""


def _of_formula(label: str, density: float, formula: str) -> Material:
    """A material of a chemical formula: its mass fractions from the standard atomic weights."""
    counts = parse_formula(formula)
    mass = sum(count * ATOMIC_WEIGHT[element] for element, count in counts.items())
    fractions = {element: count * ATOMIC_WEIGHT[element] / mass for element, count in counts.items()}
    return Material(label, density, fractions, formula)


MATERIALS = {
    "Si": Material("Si", 2.33, {"Si": 1.0}, "Si"),
    "SiO2": Material("SiO₂", 2.20, {"Si": 0.467435, "O": 0.532565}, "SiO2"),
    "glass": Material("Glass (plate)", 2.40, {"O": 0.4598, "Na": 0.096441, "Si": 0.336553, "Ca": 0.107205}),
    "Au": Material("Au", 19.32, {"Au": 1.0}, "Au"),
    "kapton": _of_formula("Kapton (polyimide)", 1.42, "C22H10N2O5"),
    "PS": _of_formula("Polystyrene (PS)", 1.05, "C8H8"),
    "PMMA": _of_formula("PMMA", 1.18, "C5H8O2"),
    "cellulose": _of_formula("Cellulose", 1.50, "C6H10O5"),
}
"""The materials of the table (key: label, density, mass fractions). Plate glass: NIST's composition of “Glass,
plate” (soda-lime). The polymers at their bulk densities: a spin-coated or porous film can be less dense (cellulose
films 1.2–1.5 g/cm³), which lowers δ and αc; type δ and β for such a film."""
SUBSTRATES = ("Si", "SiO2", "glass", "Au", "kapton")
"""The materials offered as a substrate (a half-space: a wafer, a slide, a foil) and compared with a Yoneda band in the
αi review. Polystyrene, PMMA and cellulose are film materials: a top layer, or the chosen Yoneda material (a substrate
band read as a polymer's, or the reverse, gives a wrong αi)."""
FILMS = tuple(key for key in MATERIALS if key not in SUBSTRATES)
"""The film materials of the table (offered as a top layer and as the Yoneda material, not as a substrate)."""
FILM_PRESETS = ("PS", "PMMA", "cellulose", "kapton", "SiO2", "Si", "Au")
"""The materials with a formula offered by Film from Its Composition: they fill its formula and bulk density."""



def scattering_factors(element: str, energy_kev: float) -> tuple[float, float]:
    """Forward scattering factors for the tabulated substrates."""
    try:
        return _forward_factors(element, energy_kev)
    except ValueError as error:
        lo, hi = ENERGY_RANGE_KEV
        raise ValueError(f"The table of substrates covers {lo:.1f}–{hi:.0f} keV (here {energy_kev:.3g} keV): "
                         "type δ and β of the substrate") from error


def optical_constants(material: str, wavelength_nm: float) -> tuple[float, float]:
    """(δ, β) of a material of ``MATERIALS`` at ``wavelength_nm``."""
    if material not in MATERIALS:
        raise ValueError(f"Unknown substrate {material!r} (one of {', '.join(MATERIALS)})")
    if not wavelength_nm > 0:
        raise ValueError("The substrate's index needs a wavelength > 0")
    entry = MATERIALS[material]
    energy = HC_KEV_NM / wavelength_nm
    total = 0j
    for element, fraction in entry.mass_fractions.items():
        f1, f2 = scattering_factors(element, energy)
        atoms_per_nm3 = entry.density * AVOGADRO * fraction / ATOMIC_WEIGHT[element] * 1e-21
        total += atoms_per_nm3 * complex(f1, f2)
    factor = R_E_NM * wavelength_nm**2 / (2.0 * math.pi)
    return factor * total.real, factor * total.imag


def critical_angle_deg(material: str, wavelength_nm: float) -> float:
    """Small-angle critical angle √(2δ), in degrees, at the supplied wavelength."""
    delta, _ = optical_constants(material, wavelength_nm)
    return math.degrees(math.sqrt(2.0 * delta))


def interface_reflectivity(sine: float, upper_delta: float, lower_delta: float, lower_beta: float = 0.0) -> float:
    """|r|² at a flat interface for a wave of glancing angle α in vacuum (``sine`` = sin α) travelling down in a medium
    of δ ``upper_delta`` onto one of n = 1 − δ + iβ: r = (k_z,upper − k_z,lower) / (k_z,upper + k_z,lower)."""
    upper = normal_wavevector_ratio(float(sine), upper_delta, 0.0)
    lower = normal_wavevector_ratio(float(sine), lower_delta, lower_beta)
    total = upper + lower
    return float(abs((upper - lower) / total) ** 2) if abs(total) > 0 else 1.0


def substrate_reflection(incidence_deg: float, wavelength_angstrom: float, critical_deg: float = 0.0) -> tuple:
    """(|r|² of the film–substrate interface for the larger of silicon and glass, 2 k_z,i inside the film in Å⁻¹) at
    the incidence angle, for a film of critical angle ``critical_deg`` (0: none); (None, None) outside the tabulated
    energies or without an angle and a wavelength. The wave the substrate reflects scatters a second peak of each
    reflection, higher in q_z by up to 2 k_z,i (Physics and Methods 7.11)."""
    sine = math.sin(math.radians(incidence_deg)) if math.isfinite(incidence_deg) else 0.0
    if not sine > 0 or not (math.isfinite(wavelength_angstrom) and wavelength_angstrom > 0):
        return None, None
    film = math.sin(math.radians(critical_deg or 0.0)) ** 2 / 2.0
    try:
        weight = max(interface_reflectivity(sine, film, *optical_constants(material, wavelength_angstrom / 10.0))
                     for material in ("Si", "glass"))
    except ValueError:  # outside the tables' energies
        return None, None
    inside = math.sqrt(max(sine * sine - 2.0 * film, 0.0))
    return weight, 2.0 * (2.0 * math.pi / wavelength_angstrom) * inside


def normal_wavevector_ratio(sine, delta: float, beta: float):
    """Refracted kz/k for sin(α) in vacuum and n = 1 − δ + iβ, using the decaying root."""
    real = sine * sine - 2 * delta
    if isinstance(sine, np.ndarray):
        return np.sqrt(real + 2j * beta)
    return cmath.sqrt(complex(real, 2 * beta))
