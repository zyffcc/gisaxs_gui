"""Calibration standard definitions."""

from __future__ import annotations

import math

from .models import CalibrationStandard


def _cubic_q(a_angstrom: float, squared_indices: tuple[int, ...]) -> tuple[float, ...]:
    return tuple(2.0 * math.pi * math.sqrt(value) / a_angstrom for value in squared_indices)


def _allowed_sums(rule, top: int) -> tuple[int, ...]:
    """``N = h² + k² + l²`` of the reflections a cubic lattice ``rule(h, k, l)`` allows, up to ``top``."""
    return tuple(sorted({h * h + k * k + l * l for h in range(8) for k in range(8) for l in range(8)
                         if 0 < h * h + k * k + l * l <= top and rule(h, k, l)}))


def _fcc(h: int, k: int, l: int) -> bool:
    """Face-centred cubic: h, k, l all odd or all even."""
    return h % 2 == k % 2 == l % 2


def _diamond(h: int, k: int, l: int) -> bool:
    """Diamond structure (Si): all odd, or all even with h + k + l = 4n (200 and 222 are absent)."""
    return _fcc(h, k, l) and (h % 2 == 1 or (h + k + l) % 4 == 0)


def _corundum_q(a_angstrom: float, c_angstrom: float, count: int) -> tuple[float, ...]:
    """q of the first ``count`` distinct spacings of a corundum-type crystal (space group R-3c, hexagonal axes,
    obverse setting): −h + k + l = 3n, and l even when h, k or i = −(h + k) is zero (the c glide)."""
    spacings = set()
    for h in range(-8, 9):
        for k in range(-8, 9):
            for l in range(-40, 41):
                if (h, k, l) == (0, 0, 0) or (-h + k + l) % 3 or ((h == 0 or k == 0 or h + k == 0) and l % 2):
                    continue
                inverse = 4.0 / 3.0 * (h * h + h * k + k * k) / a_angstrom ** 2 + l * l / c_angstrom ** 2
                spacings.add(round(1.0 / math.sqrt(inverse), 9))
    return tuple(2.0 * math.pi / d for d in sorted(spacings, reverse=True)[:count])


# Ag behenate uses the accepted 58.38 A lamellar spacing. LaB6 and CeO2
# values are generated transparently from their room-temperature cubic cells.
AGBH_Q1 = 2.0 * math.pi / 58.38
LAB6_Q = _cubic_q(4.1569, (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22))
CEO2_Q = _cubic_q(5.41165, (3, 4, 8, 11, 12, 16, 19, 20, 24, 27, 32, 35, 36, 40, 43, 44, 48))
# Si, Au, corundum and Cr2O3: the cells of pyFAI's calibrant library, so that a distance fitted here and one
# fitted in pyFAI on the same image agree; the lines follow from the space group.
SI_Q = _cubic_q(5.4312, _allowed_sums(_diamond, 48))
AU_Q = _cubic_q(4.0782, _allowed_sums(_fcc, 40))
AL2O3_Q = _corundum_q(4.7570, 12.9877, 20)
CR2O3_Q = _corundum_q(4.9590, 13.5959, 20)

STANDARDS: dict[str, CalibrationStandard] = {
    "agbh": CalibrationStandard(
        key="agbh",
        display_name="Silver behenate (AgBH)",
        q_values_inv_angstrom=tuple(AGBH_Q1 * order for order in range(1, 21)),
        relative_intensities=tuple(1.0 / order for order in range(1, 21)),
        notes="Lamellar orders calculated from d001 = 58.38 A.",
    ),
    "lab6": CalibrationStandard(
        key="lab6",
        display_name="Lanthanum hexaboride (LaB6)",
        q_values_inv_angstrom=LAB6_Q,
        notes="Cubic LaB6, a = 4.1569 A; unique low-order powder lines.",
    ),
    "ceo2": CalibrationStandard(
        key="ceo2",
        display_name="Cerium dioxide (CeO2)",
        q_values_inv_angstrom=CEO2_Q,
        notes="Fluorite CeO2, a = 5.41165 A; allowed all-odd/all-even reflections.",
    ),
    "lab6_ceo2": CalibrationStandard(
        key="lab6_ceo2",
        display_name="LaB6 + CeO2 mixture",
        q_values_inv_angstrom=tuple(sorted(set(LAB6_Q) | set(CEO2_Q))),
        notes="Both powder line sets, for a mixed LaB6/CeO2 calibrant.",
    ),
    "si": CalibrationStandard(
        key="si",
        display_name="Silicon (Si)",
        q_values_inv_angstrom=SI_Q,
        notes="Diamond-type Si, a = 5.4312 A (NIST SRM 640c-e); all-odd, or all-even with h + k + l = 4n.",
    ),
    "au": CalibrationStandard(
        key="au",
        display_name="Gold (Au)",
        q_values_inv_angstrom=AU_Q,
        notes="Face-centred cubic Au, a = 4.0782 A; all-odd/all-even reflections.",
    ),
    "al2o3": CalibrationStandard(
        key="al2o3",
        display_name="Corundum (Al2O3)",
        q_values_inv_angstrom=AL2O3_Q,
        notes="Corundum, R-3c, a = 4.7570 A, c = 12.9877 A; the first 20 spacings.",
    ),
    "cr2o3": CalibrationStandard(
        key="cr2o3",
        display_name="Chromium oxide (Cr2O3)",
        q_values_inv_angstrom=CR2O3_Q,
        notes="Eskolaite, R-3c, a = 4.9590 A, c = 13.5959 A; the first 20 spacings.",
    ),
}
AUTO_STANDARDS = ("agbh", "lab6", "ceo2", "lab6_ceo2")
"""The standards Auto Detect compares. Si, Au, corundum and Cr2O3 are fitted only when chosen: the 111 line of Si
(3.1357 A) lies 0.4 % from that of CeO2 (3.1244 A), close enough for the wrong standard to fit as well and give
a distance 0.4 % off."""


def get_standard(key: str) -> CalibrationStandard:
    try:
        return STANDARDS[key]
    except KeyError as exc:
        raise ValueError(f"Unknown calibration standard: {key}") from exc


def available_standards() -> tuple[CalibrationStandard, ...]:
    return tuple(STANDARDS.values())
