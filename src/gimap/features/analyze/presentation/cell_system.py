"""The crystal system of a cell in Phases ▸ Selected Phase: which lengths and angles follow which.

A cell typed as cubic keeps b = c = a when a is changed; the values a system fixes or ties are greyed. The system is
read from the cell when a phase is selected (the most symmetric one its values satisfy), so it is not stored."""

from __future__ import annotations

SYSTEMS = (
    ("cubic", "Cubic (a = b = c, all 90°)"),
    ("tetragonal", "Tetragonal (a = b, all 90°)"),
    ("hexagonal", "Hexagonal (a = b, γ = 120°)"),
    ("rhombohedral", "Rhombohedral (a = b = c, α = β = γ)"),
    ("orthorhombic", "Orthorhombic (all 90°)"),
    ("monoclinic", "Monoclinic (α = γ = 90°)"),
    ("triclinic", "Triclinic (all free)"),
)

# For a, b, c, α, β, γ: None free, an int the index of the value it follows, a float a fixed value.
_RULES = {
    "cubic": (None, 0, 0, 90.0, 90.0, 90.0),
    "tetragonal": (None, 0, None, 90.0, 90.0, 90.0),
    "hexagonal": (None, 0, None, 90.0, 90.0, 120.0),
    "rhombohedral": (None, 0, 0, None, 3, 3),
    "orthorhombic": (None, None, None, 90.0, 90.0, 90.0),
    "monoclinic": (None, None, None, 90.0, None, 90.0),
    "triclinic": (None,) * 6,
}
LENGTH_TOLERANCE = 1e-4  # Å (the cell lengths are shown to 4 decimals)
ANGLE_TOLERANCE = 1e-3  # degrees (shown to 3 decimals)


def tied(cell, system: str) -> tuple:
    """The cell with the values ``system`` ties or fixes set from its free ones."""
    values = [float(value) for value in cell]
    for index, rule in enumerate(_RULES[system]):
        if isinstance(rule, float):
            values[index] = rule
        elif isinstance(rule, int):
            values[index] = values[rule]
    return tuple(values)


def free(system: str) -> tuple:
    """For a, b, c, α, β, γ: whether the value can be typed in this system."""
    return tuple(rule is None for rule in _RULES[system])


def system_of(cell) -> str:
    """The most symmetric system whose ties the cell satisfies."""
    for key, _text in SYSTEMS:
        if all(abs(value - kept) <= (LENGTH_TOLERANCE if index < 3 else ANGLE_TOLERANCE)
               for index, (value, kept) in enumerate(zip(cell, tied(cell, key)))):
            return key
    return "triclinic"


__all__ = ["SYSTEMS", "free", "system_of", "tied"]
