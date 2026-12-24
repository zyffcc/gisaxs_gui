"""The words for rods or rings (``analyze/domain/rod_ring``): whether the side maximum of a GISAXS frame's horizontal
cut continues up the frame as a rod, and what that means for its spacing (Physics and Methods 8.4)."""

from __future__ import annotations

import math
from typing import Mapping, Optional

from .mesophase_text import SUBSCRIPTS
from .numbers import format_number

TOO_CLOSE = ("rod or ring not determined: the maximum lies within {limit} widths of q_y = 0, too close to the "
             "specular rod")
NOT_REACHED = ("rod or ring not determined: the frame does not reach q_z = {qz} Å⁻¹, above the top of every ring "
               "through the maximum")
TOO_FEW_ROWS = ("rod or ring not determined: too few rows above q_z = {qz} Å⁻¹ cover the maximum and both its sides "
                "(gaps or mask)")
WEAK = "rod or ring not determined: the rod above q_z = {qz} Å⁻¹ is weak ({z} standard errors above the background)"
TOO_FAINT = ("rod or ring not determined: above q_z = {qz} Å⁻¹ the frame is too faint to rule out a rod (one with a "
             "quarter of the contrast of the maximum on the cut would be lost in the noise)")
NO_REFERENCE = ("rod or ring not determined: the maximum could not be measured in the rows of the horizontal cut, "
                "against which a missing rod above q_z = {qz} Å⁻¹ is judged")
ONE_PLACE = ("rod or ring not determined: above q_z = {qz} Å⁻¹ the intensity at the maximum's q_y lies in part of the "
             "range or on one side of the specular rod only: a spot or a streak, not a rod. Compare with the image")
RODS_TEXT = ("a rod: the maximum at |q_y| = {q} Å⁻¹ continues from q_z = {low} to {high} Å⁻¹, above the top of every "
             "ring through it (|q| = {radius} Å⁻¹): the structure is arranged in the plane of the film (domains "
             "standing on the substrate, a layer of particles), and its length scale is 2π/q_y")
NOT_ROD_TEXT = ("no rod above q_z = {low} Å⁻¹, where every ring through the maximum has ended. The structure may take "
                "every orientation, a ring or arcs in the image (then its length scale is 2π/|q| = {d} nm), or the rod "
                "may fade there in the form factor of the film or the particles: compare with the image")
NOT_ROD_RANGE = ("no rod above q_z = {low} Å⁻¹, where every ring through the maximum has ended. The structure may "
                 "take every orientation, a ring or arcs in the image (then its length scale 2π/|q| is "
                 "{low_d}–{high_d} nm for a film αc from 0 to {critical}°, the largest the cut allows; set the film's "
                 "critical angle for one value), or the rod may fade there in the form factor of the film or the "
                 "particles: compare with the image")
NOT_ROD_VACUUM = ("no rod above q_z = {low} Å⁻¹, where every ring through the maximum has ended. The structure may "
                  "take every orientation, a ring or arcs in the image (then its length scale is 2π/|q| = {d} nm, "
                  "from the vacuum q_z of the cut; set the film's critical angle for its own), or the rod may fade "
                  "there in the form factor of the film or the particles: compare with the image")
RINGS_TEXT = ("rings: no rod above q_z = {low} Å⁻¹, and the maxima index one lattice in |q| = (q_y² + q′_z²)^½, with "
              "q′_z = {qz} ± {qz_err} Å⁻¹ of the cut in the film at αc {critical}°; an αc 0.01° higher changes "
              "d{index} by {shift} nm")
RINGS_TEXT_FITTED = ("rings: no rod above q_z = {low} Å⁻¹, and the maxima index one lattice in |q| = (q_y² + q′_z²)^½ "
                     "with one q′_z = {qz} ± {qz_err} Å⁻¹ fitted to them, so that neither αi nor the film's αc enters "
                     "d{index}")
RINGS_TENTATIVE = ("no rod above q_z = {low} Å⁻¹, and the maxima index one lattice as rings in |q| if the film's αc is "
                   "about {critical}°, the middle of the cut's band ({shift} nm in d{index} per 0.01° of αc): set the "
                   "film's critical angle to confirm")
RINGS_TENTATIVE_SET = ("no rod above q_z = {low} Å⁻¹; the maxima index no lattice in |q| at the film's αc of {set}°, "
                       "but index one as rings if it is about {critical}°, the middle of the cut's band ({shift} nm "
                       "in d{index} per 0.01° of αc): check the film's critical angle")
RINGS_STRUCTURE = "rings of {structure} ({ratios} in |q|, film αc {critical}°): d{index} = {d} nm, {length} {a} nm"
RINGS_STRUCTURE_FITTED = "rings of {structure} ({ratios} in |q|): d{index} = {d} nm, {length} {a} nm"
RINGS_STRUCTURE_TENTATIVE = ("rings of {structure} ({ratios} in |q|) if the film's αc is about {critical}°: "
                             "d{index} = {d} nm, {length} {a} nm")
RINGS_STRUCTURE_TENTATIVE_SET = ("rings of {structure} ({ratios} in |q|) if the film's αc is about {critical}°, not "
                                 "{set}°: d{index} = {d} nm, {length} {a} nm")
RINGS_EVERY_ORIENTATION = ("rings: domains of every orientation, whose spacings are 2π/|q|, not 2π/q_y of the cut's "
                           "maximum")
ROW_NAME = "Rod or ring"
RODS_VALUE = "a rod at q_z = {low}–{high} Å⁻¹: ordered in the plane (standing domains or one layer), length from q_y"
NOT_ROD_VALUE = "no rod above q_z = {qz} Å⁻¹; for rings 2π/|q| = {d} nm: compare with the image"
NOT_ROD_RANGE_VALUE = "no rod above q_z = {qz} Å⁻¹; for rings 2π/|q| = {low_d}–{high_d} nm: compare with the image"
RINGS_VALUE = "rings (every orientation): no rod above q_z = {qz} Å⁻¹"
TENTATIVE_VALUE = ("no rod above q_z = {qz} Å⁻¹; rings of {structure} if the film's αc is about {critical}°: set it "
                   "to confirm")
TENTATIVE_SET_VALUE = ("no rod above q_z = {qz} Å⁻¹; rings of {structure} if the film's αc is about {critical}°, not "
                       "{set}°: check αc")
UNDETERMINED_VALUE = "not determined"
ROW_TIP = ("A rod keeps its q_y up the frame: the structure is arranged in the plane of the film (domains standing on "
           "the substrate with every rotation about its normal, or a layer of particles), and its length scale "
           "is 2π/q_y. A ring keeps |q|: the structure takes every orientation, and its length scale is 2π/|q|. "
           "The rod is looked for above every ring through the maximum, row by row against a smooth background "
           "(Physics and Methods 8.4).")
TEXTS = (TOO_CLOSE, NOT_REACHED, TOO_FEW_ROWS, WEAK, TOO_FAINT, NO_REFERENCE, ONE_PLACE, RODS_TEXT, NOT_ROD_TEXT,
         NOT_ROD_RANGE, NOT_ROD_VACUUM, ROW_NAME, RODS_VALUE, NOT_ROD_VALUE, UNDETERMINED_VALUE, ROW_TIP, RINGS_TEXT,
         RINGS_TENTATIVE, NOT_ROD_RANGE_VALUE, RINGS_VALUE, TENTATIVE_VALUE, RINGS_STRUCTURE,
         RINGS_STRUCTURE_TENTATIVE, RINGS_EVERY_ORIENTATION, RINGS_TENTATIVE_SET, RINGS_STRUCTURE_TENTATIVE_SET,
         TENTATIVE_SET_VALUE, RINGS_TEXT_FITTED, RINGS_STRUCTURE_FITTED)


def set_aside(rings: Optional[Mapping]) -> bool:
    """Whether a ring lattice's record is suggested at the cut's exit angle because the maxima index no lattice at
    the film's αc set (``critical_set_deg``)."""
    return bool(rings) and rings.get("critical_set_deg") is not None


def fitted(rings: Optional[Mapping]) -> bool:
    """Whether a ring lattice's record has q′_z fitted with the maxima (neither α_i nor α_c in Q₁)."""
    return bool(rings) and rings.get("qz_cut") == "fitted"


def rings_values(rings: Mapping) -> dict:
    """The values of ``RINGS_TEXT`` and ``RINGS_TENTATIVE`` from a ring lattice's record (``rod_ring_check``)."""
    first = str(rings.get("first_reflection") or "")
    extra = {"set": f"{float(rings['critical_set_deg']):.3g}"} if set_aside(rings) else {}
    return {**extra, "structure": rings["name"], "ratios": rings["ratios"], "index": SUBSCRIPTS.get(first, first),
            "d": format_number(rings["d1_A"] / 10.0, rings["d1_err_A"] / 10.0), "length": rings["a_is"],
            "a": format_number(rings["a_A"] / 10.0, rings["a_err_A"] / 10.0),
            "critical": f"{float(rings['critical_deg']):.3g}", "qz": f"{float(rings['qz_cut_inv_A']):.4g}",
            "qz_err": f"{float(rings['qz_cut_half_span_inv_A']):.2g}",
            "shift": _shift(rings.get("d1_shift_per_0.01deg_critical_nm"))}


def _shift(value) -> str:
    return f"{float(value):+.2g}" if value is not None and math.isfinite(float(value)) else ""


def rings_structure(rings: Mapping) -> tuple[str, dict]:
    """``(template, values)`` of the lattice a ring lattice's record names (``RINGS_STRUCTURE``, or its tentative
    form without the film's critical angle)."""
    template = (RINGS_STRUCTURE_FITTED if fitted(rings) else RINGS_STRUCTURE_TENTATIVE_SET if set_aside(rings)
                else RINGS_STRUCTURE_TENTATIVE if rings.get("tentative") else RINGS_STRUCTURE)
    return template, rings_values(rings)


def _ring_spacing(record: Mapping) -> str:
    error = record.get("ring_spacing_err_nm")
    error = float(error) if error is not None and math.isfinite(float(error)) and float(error) > 0 else math.nan
    return format_number(float(record["ring_spacing_nm"]), error) if math.isfinite(error) else \
        f"{float(record['ring_spacing_nm']):.4g}"


def rod_ring_text(record: Optional[Mapping]) -> Optional[tuple[str, dict]]:
    """``(template, values)`` of a ``rod_or_ring`` record; ``None`` without one."""
    if not record or not record.get("verdict"):
        return None
    verdict, (low, high) = record["verdict"], record.get("qz_range_inv_A") or (float("nan"), float("nan"))
    rings = record.get("rings")
    if verdict == "not_rod" and rings:
        template = (RINGS_TEXT_FITTED if fitted(rings) else RINGS_TENTATIVE_SET if set_aside(rings)
                    else RINGS_TENTATIVE if rings.get("tentative") else RINGS_TEXT)
        return template, {"low": f"{low:.3g}", **rings_values(rings)}
    if verdict == "rods":
        return RODS_TEXT, {"q": f"{record['q1_inv_A']:.4g}", "low": f"{low:.3g}", "high": f"{high:.3g}",
                           "radius": f"{record['ring_radius_inv_A']:.4g}"}
    if verdict == "not_rod":
        spread = record.get("ring_spacing_range_nm")
        if spread and len(spread) == 2 and record.get("critical_upper_deg") is not None:
            return NOT_ROD_RANGE, {"low": f"{low:.3g}", "low_d": f"{min(spread):.3g}", "high_d": f"{max(spread):.3g}",
                                   "critical": f"{float(record['critical_upper_deg']):.3g}"}
        template = NOT_ROD_VACUUM if record.get("vacuum_qz") else NOT_ROD_TEXT
        return template, {"low": f"{low:.3g}", "d": _ring_spacing(record)}
    template = record.get("reason_template")
    return (str(template), dict(record.get("reason_values") or {})) if template else None


def rod_ring_row(record: Optional[Mapping]) -> Optional[tuple[str, dict, str]]:
    """``(value template, values, mark)`` of the row of a ``rod_or_ring`` record (mark ``ok``, ``check`` or
    ``none``); ``None`` without one. Its tooltip is ``rod_ring_text`` and ``ROW_TIP``."""
    if not record or not record.get("verdict"):
        return None
    verdict = record["verdict"]
    if verdict == "rods":
        low, high = record["qz_range_inv_A"]
        return RODS_VALUE, {"low": f"{low:.3g}", "high": f"{high:.3g}"}, "ok"
    if verdict == "not_rod":
        where = {"qz": f"{record['qz_range_inv_A'][0]:.3g}"}
        rings = record.get("rings")
        if rings and rings.get("tentative"):
            values = {**where, "structure": rings["name"], "critical": f"{rings['critical_deg']:.3g}"}
            if set_aside(rings):
                return TENTATIVE_SET_VALUE, {**values, "set": f"{float(rings['critical_set_deg']):.3g}"}, "check"
            return TENTATIVE_VALUE, values, "check"
        if rings:
            return RINGS_VALUE, where, "ok"
        spread = record.get("ring_spacing_range_nm")
        if spread and len(spread) == 2 and record.get("critical_upper_deg") is not None:
            return NOT_ROD_RANGE_VALUE, {**where, "low_d": f"{min(spread):.3g}", "high_d": f"{max(spread):.3g}"}, \
                "check"
        return NOT_ROD_VALUE, {**where, "d": _ring_spacing(record)}, "check"
    return UNDETERMINED_VALUE, {}, "none"


__all__ = ["NOT_REACHED", "NO_REFERENCE", "NOT_ROD_RANGE", "NOT_ROD_RANGE_VALUE", "NOT_ROD_TEXT", "NOT_ROD_VACUUM",
           "NOT_ROD_VALUE", "ONE_PLACE", "RINGS_EVERY_ORIENTATION", "RINGS_STRUCTURE", "RINGS_STRUCTURE_TENTATIVE",
           "RINGS_STRUCTURE_TENTATIVE_SET", "RINGS_TENTATIVE", "RINGS_TENTATIVE_SET", "RINGS_TEXT", "RINGS_VALUE",
           "RINGS_STRUCTURE_FITTED", "RINGS_TEXT_FITTED", "fitted",
           "RODS_TEXT", "RODS_VALUE", "ROW_NAME", "ROW_TIP", "TENTATIVE_SET_VALUE", "TENTATIVE_VALUE", "TEXTS",
           "TOO_CLOSE", "TOO_FAINT", "TOO_FEW_ROWS",
           "UNDETERMINED_VALUE", "WEAK", "rings_structure", "rings_values", "rod_ring_row", "rod_ring_text",
           "set_aside"]
