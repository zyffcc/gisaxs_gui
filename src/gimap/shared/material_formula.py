"""The refractive index of a material given by its chemical formula and mass density (Physics and Methods 9.17).

    δ + iβ = (r_e λ² / 2π) (ρ N_A / M) Σ_j c_j (f₁,j + i f₂,j),    M = Σ_j c_j A_j

with c_j the count of element j in the formula, A_j its standard atomic weight and f₁, f₂ the forward scattering
factors of the bundled Henke tables (``xray_scattering``), which hold H, C, N, O, Na, Si, Ca, I, Au and Pb from 4.9 to
30 keV: hybrid perovskites (MAPbI₃, FAPbI₃), PbI₂, polymers, silica, glass, Si and Au. The light elements of
``LIGHT_Z`` (F, S, Cl, P, … : thiophene polymers, fluorinated and chlorinated molecules, phosphates) have no table row:
their f₁ is taken as Z, and β is then not known (NaN). A formula with another element is refused with the elements
named; its δ and β are typed instead, or come from a CIF. The perovskite cations MA
(CH₃NH₃⁺ = CH₆N) and FA (CH(NH₂)₂⁺ = CH₅N₂) may be written as such: ``FA0.85MA0.15PbI3``.
"""

from __future__ import annotations

import math
import re

from src.gimap.shared.xray_scattering import ENERGY_RANGE_KEV, HC_KEV_NM, R_E_NM, TABULATED_ELEMENTS, scattering_factors

AVOGADRO = 6.02214076e23
ATOMIC_WEIGHT = {
    "H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "Na": 22.98977, "Si": 28.0855, "Ca": 40.078,
    "I": 126.90447, "Au": 196.96657, "Pb": 207.2,
    "Li": 6.94, "Be": 9.0121831, "B": 10.81, "F": 18.998403163, "Mg": 24.305, "Al": 26.9815385, "P": 30.973761998,
    "S": 32.06, "Cl": 35.45, "K": 39.0983,
}
"""Standard atomic weights (IUPAC, conventional values) of the elements of the Henke tables GIMaP holds and of
``LIGHT_Z``."""
LIGHT_Z = {"Li": 3, "Be": 4, "B": 5, "F": 9, "Mg": 12, "Al": 13, "P": 15, "S": 16, "Cl": 17, "K": 19}
"""Light elements without a row of the Henke tables: f₁ is taken as the atomic number Z and f₂ is not known. Every
absorption edge of these lies below 3.61 keV (the K edge of K), so at the 4.9 keV and more of the table they are at
least 1.35 times their K edge, where f₁ of the tabulated light elements C to Ca lies within −0.5 % and +2.9 % of Z."""
CATIONS = {"MA": {"C": 1.0, "H": 6.0, "N": 1.0}, "FA": {"C": 1.0, "H": 5.0, "N": 2.0}}
"""Organic cations of hybrid perovskites written by their usual abbreviations."""
NO_FORMULA = "Enter a formula, for example CH3NH3PbI3."
UNREADABLE = ("Cannot read the formula at “{rest}”: use element symbols, counts and parentheses, for example "
              "CH3NH3PbI3.")
COUNT_ALONE = "The count {count} follows no element or group."
CLOSING_ALONE = "A closing parenthesis has no opening one."
NOT_CLOSED = "An opening parenthesis is not closed."
NO_ELEMENT = "The formula holds no element."
NOT_TABULATED = "{elements}: not in GIMaP's table of scattering factors ({held}). Type δ and β, or give a CIF."
DENSITY_RANGE = "The density must lie between 0 and 30 g/cm³."
NO_WAVELENGTH = "The index needs a wavelength > 0."
ENERGY_OUTSIDE = "The table covers {low}–{high} keV (here {energy} keV): type δ and β."
TEMPLATES = (UNREADABLE, COUNT_ALONE, NOT_TABULATED, ENERGY_OUTSIDE)
"""The messages with values, for the interface language."""
_TOKEN = re.compile(r"(MA|FA)(?![a-z])|([A-Z][a-z]?)|(\()|(\))|(\d+(?:\.\d+)?|\.\d+)|(\s+)")


def parse_formula(text: str) -> dict[str, float]:
    """The count of every element in ``text``: element symbols with optional counts (decimals allowed), groups in
    parentheses with a count, MA and FA for the cations (``CH3NH3PbI3``, ``(CH3NH3)PbI3``, ``Cs0.05FA0.95PbI3``).
    ValueError for anything else."""
    stack: list[dict[str, float]] = [{}]
    pending: dict[str, float] = {}  # the element or group a count may follow, not yet added
    position = 0
    source = str(text or "").strip()
    if not source:
        raise ValueError(NO_FORMULA)

    def add(group: dict[str, float], times: float = 1.0) -> None:
        for symbol, number in group.items():
            stack[-1][symbol] = stack[-1].get(symbol, 0.0) + number * times

    while position < len(source):
        match = _TOKEN.match(source, position)
        if match is None:
            raise ValueError(UNREADABLE.format(rest=source[position:]))
        cation, element, opening, closing, count, _space = match.groups()
        position = match.end()
        if count:
            if not pending:
                raise ValueError(COUNT_ALONE.format(count=count))
            add(pending, float(count))
            pending = {}
            continue
        if _space:
            continue
        add(pending)
        pending = {}
        if cation or element:
            pending = dict(CATIONS[cation]) if cation else {element: 1.0}
        elif opening:
            stack.append({})
        elif closing:
            if len(stack) == 1:
                raise ValueError(CLOSING_ALONE)
            pending = stack.pop()
    add(pending)
    if len(stack) != 1:
        raise ValueError(NOT_CLOSED)
    counts = {symbol: round(number, 10) for symbol, number in stack[0].items() if number > 0}
    if not counts:
        raise ValueError(NO_ELEMENT)
    return counts


def without_f2(formula: str) -> tuple[str, ...]:
    """The elements of ``formula`` whose f₁ is taken as Z (``LIGHT_Z``), in the order of the formula."""
    return tuple(symbol for symbol in parse_formula(formula) if symbol in LIGHT_Z)


def formula_optics(formula: str, density_g_cm3: float, wavelength_nm: float) -> tuple[float, float]:
    """``(δ, β)`` of a material of ``formula`` and mass density ``density_g_cm3`` at ``wavelength_nm``; β is NaN when
    an element of ``LIGHT_Z`` (no f₂) is in it."""
    counts = parse_formula(formula)
    missing = sorted(symbol for symbol in counts if symbol not in TABULATED_ELEMENTS and symbol not in LIGHT_Z)
    if missing:
        held = ", ".join(sorted(ATOMIC_WEIGHT, key=lambda symbol: ATOMIC_WEIGHT[symbol]))
        raise ValueError(NOT_TABULATED.format(elements=", ".join(missing), held=held))
    if not (math.isfinite(density_g_cm3) and 0 < density_g_cm3 < 30):
        raise ValueError(DENSITY_RANGE)
    if not wavelength_nm > 0:
        raise ValueError(NO_WAVELENGTH)
    energy = HC_KEV_NM / wavelength_nm
    low, high = ENERGY_RANGE_KEV
    if not low <= energy <= high:
        raise ValueError(ENERGY_OUTSIDE.format(low=f"{low:.1f}", high=f"{high:.0f}", energy=f"{energy:.3g}"))
    mass = sum(number * ATOMIC_WEIGHT[symbol] for symbol, number in counts.items())
    units_per_nm3 = density_g_cm3 * AVOGADRO / mass * 1e-21
    factors = {symbol: (float(LIGHT_Z[symbol]), math.nan) if symbol in LIGHT_Z else scattering_factors(symbol, energy)
               for symbol in counts}  # (f₁ = Z and no f₂ for a light element without a table row)
    factor = R_E_NM * wavelength_nm ** 2 / (2.0 * math.pi) * units_per_nm3
    delta = factor * sum(number * factors[symbol][0] for symbol, number in counts.items())
    return delta, factor * sum(number * factors[symbol][1] for symbol, number in counts.items())


def formula_text(counts: dict[str, float]) -> str:
    """``C1 H6 N1 Pb1 I3``-like text of parsed counts, in the order given."""
    return " ".join(f"{symbol}{number:g}" for symbol, number in counts.items())


__all__ = ["ATOMIC_WEIGHT", "CATIONS", "LIGHT_Z", "TEMPLATES", "formula_optics", "formula_text", "parse_formula",
           "without_f2"]
