"""Xc out of plane and in plane of a GIWAXS window (``domain/peak_window_sectors``): what Fit Peaks in a Window,
Try on This Frame and Batch Export ▸ Peaks in a window say of it, and the batch's columns and check."""

from __future__ import annotations

import math
from typing import Optional, Sequence

from src.gimap.shared.numbers import format_number

from ..domain.peak_window_sectors import SECTORS, SectorTexture, texture_changes, window_texture

TEXTURED = ("Xc is {out} out of plane and {inside} in plane: the peaks are textured, so the Xc of the full ring "
            "changes with the texture as well as with the crystalline fraction. Compare it only between frames of "
            "like texture, or compare a ring's rDoC, its relative crystallinity from the intensity over every "
            "orientation (Batch Export ▸ Orientation).")
SECTORS_SHOWN = "Xc is {out} out of plane and {inside} in plane."
"""The sectors' Xc when they do not differ beyond the limits of ``SectorTexture.textured``: said, so that no line is
not read as a film without texture."""
TEXTURED_NOTE = "textured: Xc out of plane {out}, in plane {inside}"
SECTORS_NOT_DETERMINED = "Xc of the sectors not determined: {reasons}"
TEXTURE_COLUMNS = ("Xc out of plane", "Xc out of plane err", "Xc in plane", "Xc in plane err")
TEXTURE_COMMENT = (
    "Xc out of plane, Xc in plane: Xc of the out-of-plane and the in-plane sector I(q), each fitted with the shapes of "
    "the full ring's fit and only their amplitudes free (the amorphous halo the internal standard, Physics and Methods "
    "7.14); they differ when the peaks are textured; empty when a sector does not cover the window, holds no halo "
    "above 3 sigma or does not keep the ring's shapes (the note says why)")
CHANGES_DIFFERENCE = (
    "CHECK: the texture changes across the frames: Xc out of plane minus Xc in plane runs from {low} to {high}, so the "
    "Xc of the full ring follows the texture as well as the crystalline fraction. To follow the crystalline amount "
    "without the texture's bias, compare a ring's rDoC, its relative crystallinity from the intensity over every "
    "orientation (Batch Export > Orientation).")
CHANGES_RATIO = (
    "CHECK: the texture changes across the frames: the peaks against the halo are {low} to {high} times as strong out "
    "of plane as in plane, so the Xc of the full ring follows the texture as well as the crystalline fraction. To "
    "follow the crystalline amount without the texture's bias, compare a ring's rDoC, its relative crystallinity from "
    "the intensity over every orientation (Batch Export > Orientation).")
TEMPLATES = (TEXTURED, SECTORS_SHOWN, TEXTURED_NOTE, SECTORS_NOT_DETERMINED, CHANGES_DIFFERENCE, CHANGES_RATIO)
"""English; ``zh_peak_window`` translates them."""


def sector_values(curves: dict) -> dict:
    """``{sector: (q, I, σ)}`` of the sector curves (``peak_window.window_sectors``)."""
    return {name: (curve.q, curve.intensity, curve.sigma) for name, curve in curves.items()}


def texture_of(fit, curves: Optional[dict]) -> Optional[SectorTexture]:
    """Xc out of plane and in plane of ``fit`` (the full ring's) from the sector curves, or ``None``."""
    if not curves or not all(name in curves for name in SECTORS):
        return None
    return window_texture(fit, sector_values(curves))


def _xc(sector) -> str:
    return format_number(sector.value, sector.error)


def textured_values(texture: Optional[SectorTexture]) -> Optional[dict]:
    """The values of ``TEXTURED`` when the peaks are textured, else ``None``."""
    if texture is None or not texture.textured:
        return None
    return {"out": _xc(texture.out_of_plane), "inside": _xc(texture.in_plane)}


def sector_line(texture: Optional[SectorTexture]) -> str:
    """What Fit Peaks in a Window and Try on This Frame say of the sectors (English; ``texts.message_text``
    translates it): textured, the two values, or why a sector gave none; empty without sectors."""
    if texture is None:
        return ""
    note = texture_note(texture)
    if note.startswith(SECTORS_NOT_DETERMINED.split("{")[0]):
        return note
    values = {"out": _xc(texture.out_of_plane), "inside": _xc(texture.in_plane)}
    return (TEXTURED if texture.textured else SECTORS_SHOWN).format(**values)


def texture_columns(texture: Optional[SectorTexture]) -> dict:
    """The four columns of a batch row (NaN where not determined)."""
    columns = dict.fromkeys(TEXTURE_COLUMNS, math.nan)
    if texture is None:
        return columns
    for sector, prefix in ((texture.out_of_plane, "Xc out of plane"), (texture.in_plane, "Xc in plane")):
        if sector.determined:
            columns[prefix], columns[f"{prefix} err"] = sector.value, sector.error
    return columns


def texture_note(texture: Optional[SectorTexture]) -> str:
    """The batch row's note on the sectors: textured, or why a sector's Xc was not determined (empty otherwise)."""
    if texture is None:
        return ""
    reasons = [f"{sector.name}: {sector.reason}" for sector in (texture.out_of_plane, texture.in_plane)
               if sector.reason]
    if reasons:
        return SECTORS_NOT_DETERMINED.format(reasons="; ".join(reasons))
    values = textured_values(texture)
    return TEXTURED_NOTE.format(**values) if values else ""


def texture_change_line(summaries: Sequence[Optional[dict]]) -> str:
    """The batch's CHECK line when the texture changes across the frames beyond the errors (empty otherwise)."""
    change = texture_changes(summaries)
    if change is None:
        return ""
    if change["by"] == "difference":
        return CHANGES_DIFFERENCE.format(low=f"{change['low']:+.2f}", high=f"{change['high']:+.2f}")
    return CHANGES_RATIO.format(low=_factor(change["low"]), high=_factor(change["high"]))


def _factor(value: float) -> str:
    """2 significant digits, never in powers of ten (“1e+02”)."""
    return f"{value:.0f}" if value >= 10 else f"{value:.2g}"


__all__ = ["CHANGES_DIFFERENCE", "CHANGES_RATIO", "SECTORS_NOT_DETERMINED", "TEMPLATES", "TEXTURED", "TEXTURED_NOTE",
           "TEXTURE_COLUMNS", "TEXTURE_COMMENT", "sector_values", "texture_change_line", "texture_columns",
           "texture_note", "texture_of", "textured_values"]
