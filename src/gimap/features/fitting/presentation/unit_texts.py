"""How Fitting's pages say the unit of q a curve file was read in (``application.curve_units``: the unit its header
states, else the setting “q unit of files without one in their header”): Single analysis' Curve step, In-situ
series' Curves step and selected frame, the 1D Predict window. The same words everywhere, translated."""

from __future__ import annotations

import re

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.curve_units import BLOCK_UNIT

UNIT_SHOWN = {"angstrom": "Å⁻¹", "nm": "nm⁻¹", "A^-1": "Å⁻¹", "nm^-1": "nm⁻¹"}
"""A unit as Fitting names it (``angstrom`` / ``nm``) or as 1D Predict's option does (``A^-1`` / ``nm^-1``)."""
UNIT_LABEL = "q unit of files without one in their header"
READ_IN = "q read in {unit}: {origin}"


def read_in(unit: str, origin: str) -> str:
    """“q read in Å⁻¹: stated in the file”, in the interface language; ``""`` when nobody said where it came from."""
    if not origin or unit not in UNIT_SHOWN:
        return ""
    return trf(READ_IN, unit=UNIT_SHOWN[unit], origin=tr(origin))


CONVERTED = "q read in {read}, shown in {shown}"
"""The plot's title when the file's q was converted for Fitting's axes (nm⁻¹): said where the numbers are seen."""


def converted_note(unit: str) -> str:
    """“q read in Å⁻¹, shown in nm⁻¹” for a curve read in Å⁻¹ (Fitting shows q in nm⁻¹); ``""`` for one read in nm⁻¹."""
    if UNIT_SHOWN.get(unit) != "Å⁻¹":
        return ""
    return trf(CONVERTED, read="Å⁻¹", shown="nm⁻¹")


__all__ = ["CONVERTED", "READ_IN", "UNIT_LABEL", "UNIT_SHOWN", "converted_note", "read_in"]


def read_error(reason: str) -> str:
    """Keep row numbers and the two literal units intact when the language changes."""
    if reason.startswith("Line "):
        match = re.match(r"Line (\d+) changes the q unit \(([^ ]+) → ([^)]+)\)", reason)
        if match:
            line, first, later = match.groups()
            return trf(BLOCK_UNIT, line=line, first=first, later=later)
    return tr(reason)
