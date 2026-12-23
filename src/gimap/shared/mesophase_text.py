"""The words for the ordered structure a set of Bragg peaks is consistent with (``shared.mesophase``), shared by the
numbers without a model and Fit Peaks in a Window. Every text is an English template; ``structure_text`` fills them
through the interface's translation."""

from __future__ import annotations

import math
from typing import Optional

from .mesophase import HEXAGONAL, JUDGED, LAMELLAE, PROMINENT_SHARE, RATIO_TOLERANCE, Structure
from .numbers import format_number

ORDERS_VALUE = "d = {d} nm from {count} orders at {ratios} (a lamellar stack)"
STRUCTURE_VALUE = "consistent with {structure} ({ratios}): d{index} = {d} nm, {length} {a} nm"
NOT_SEEN = "{ratios} not seen (a form factor can extinguish reflections)"
NOT_JUDGED = ("the maxima at q = {q} Å⁻¹ are not its reflections: weaker than {share} % of the strongest (a side lobe "
              "of the particles' form factor, or another phase)")
"""Maxima the structure test left out on its second pass (``shared.cut_spacing.ordered_structure``)."""
HEXAGONAL_INDICES = {1: "10", 3: "11", 4: "20", 7: "21", 9: "30", 12: "22", 13: "31", 16: "40", 19: "32", 21: "41",
                     25: "50"}
"""The hk of the reflections of hexagonally packed cylinders by h² + hk + k²."""
ALSO = "also consistent with {structure} if {unseen} is too weak to see"
NEXT_STRUCTURE = "A reflection only one of them has decides: look at the 2D pattern, or measure to higher q."
IN_PLANE = ("a cut along qy holds the in-plane spacings only: standing cylinders give 1:√3:2; standing lamellae and "
            "lying cylinders both give 1:2:3 (lying cylinders also have peaks off the Yoneda band); lamellae parallel "
            "to the substrate give none along qy (their peaks lie along qz)")
"""What a GISAXS cut along qy can show of a film's structure."""
SUBSCRIPTS = {"10": "₁₀", "110": "₁₁₀", "111": "₁₁₁", "211": "₂₁₁", "001": "₀₀₁"}
SEPARATOR = "; "
"""Between the structure and its notes (translated: a full-width semicolon in Chinese)."""
WORDS = ("structure", "length", "meaning")
"""Values that are words, translated with their template (a structure's name, what its length is)."""


def structure_values(found: Structure) -> tuple[str, dict, tuple]:
    """``(template, values, notes)`` of a named structure: its d₁ and lattice length in nm, then the reflections not
    seen and the other structures that fit as well, as (template, values) pairs."""
    lattice = found.lattice
    d = format_number(found.d1 / 10.0, found.d1_err / 10.0)
    notes = []
    if found.missing:
        notes.append((NOT_SEEN, {"ratios": unseen_text(found)}))
    for name, unseen in found.also:
        notes.append((ALSO, {"structure": name, "unseen": unseen}))
    if lattice is LAMELLAE:
        return ORDERS_VALUE, {"d": d, "count": len(found.matched), "ratios": found.ratios()}, tuple(notes)
    return STRUCTURE_VALUE, {"structure": lattice.name, "ratios": found.ratios(),
                             "index": SUBSCRIPTS.get(lattice.first, lattice.first), "d": d, "length": lattice.length,
                             "a": format_number(found.a / 10.0, found.a_err / 10.0)}, tuple(notes)


def unseen_text(found: Structure) -> str:
    """The reflections not seen: by index and position for cylinders, "20 (2 q₁₀)", and lamellae, "002 (2 q₀₀₁)" (a
    bare "2" reads as a count); by ratio for the cubic structures, whose indices are not unique."""
    lattice = found.lattice
    if not found.ok or not found.missing:
        return ""
    first = SUBSCRIPTS.get(lattice.first, lattice.first)
    if lattice is HEXAGONAL:
        return ", ".join(f"{HEXAGONAL_INDICES.get(m, lattice.label(m))} ({lattice.label(m)} q{first})"
                         for m in found.missing)
    if lattice is LAMELLAE:
        return ", ".join(f"00{math.isqrt(m)} ({lattice.label(m)} q{first})" for m in found.missing)
    return found.ratios(found.missing)


def left_out(found: Structure, positions) -> list[float]:
    """The maxima at ``positions`` (Å⁻¹) inside the structure's judged range that are not among its reflections
    (nor below its first one): those its second pass left out as weak (``NOT_JUDGED``)."""
    if not found.ok:
        return []
    inside = (*found.positions, *found.below)
    judged = found.q1 * max(JUDGED, found.lattice.ratios()[-1]) * (1.0 + RATIO_TOLERANCE)
    return [float(q) for q in sorted(positions)
            if q <= judged and all(abs(q - p) > 1e-9 * q for p in inside)]


def left_out_note(found: Structure, positions) -> Optional[tuple[str, dict]]:
    """(``NOT_JUDGED``, its values) for the maxima ``left_out`` leaves, or None."""
    weak = left_out(found, positions)
    if not weak:
        return None
    return NOT_JUDGED, {"q": ", ".join(f"{q:.4g}" for q in weak), "share": f"{100 * PROMINENT_SHARE:.0f}"}


def fill(template: str, values: dict, translate=lambda text: text) -> str:
    """``template`` translated and filled, its word values translated too."""
    filled = {key: translate(value) if key in WORDS else value for key, value in values.items()}
    return translate(template).format(**filled)


def structure_text(found: Structure, translate=lambda text: text) -> str:
    """A named structure in words (``""`` when none is named)."""
    if not found.ok:
        return ""
    template, values, notes = structure_values(found)
    return translate(SEPARATOR).join([fill(template, values, translate), *(fill(note, note_values, translate)
                                                                          for note, note_values in notes)])


__all__ = ["ALSO", "HEXAGONAL_INDICES", "IN_PLANE", "NEXT_STRUCTURE", "NOT_JUDGED", "NOT_SEEN", "ORDERS_VALUE",
           "SEPARATOR", "STRUCTURE_VALUE", "WORDS", "fill", "left_out", "left_out_note", "structure_text",
           "structure_values", "unseen_text"]
