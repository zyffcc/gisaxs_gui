"""The words for rods or rings (``analyze/domain/rod_ring``): whether the side maximum of a GISAXS frame's horizontal
cut continues up the frame as a rod, and what that means for its spacing (Physics and Methods 8.4)."""

from __future__ import annotations

from typing import Mapping, Optional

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
                 "{low_d}–{high_d} nm for a film αc from 0 to {critical}°, the cut's exit angle; set the film's "
                 "critical angle for one value), or the rod may fade there in the form factor of the film or the "
                 "particles: compare with the image")
NOT_ROD_VACUUM = ("no rod above q_z = {low} Å⁻¹, where every ring through the maximum has ended. The structure may "
                  "take every orientation, a ring or arcs in the image (then its length scale is 2π/|q| = {d} nm, "
                  "from the vacuum q_z of the cut; set the film's critical angle for its own), or the rod may fade "
                  "there in the form factor of the film or the particles: compare with the image")
ROW_NAME = "Rod or ring"
RODS_VALUE = "a rod at q_z = {low}–{high} Å⁻¹: arranged in the plane, length from q_y"
NOT_ROD_VALUE = "no rod above q_z = {qz} Å⁻¹: compare with the image"
UNDETERMINED_VALUE = "not determined"
ROW_TIP = ("A rod keeps its q_y up the frame: the structure is arranged in the plane of the film (domains standing on "
           "the substrate with every rotation about its normal, or a layer of particles), and its length scale "
           "is 2π/q_y. A ring keeps |q|: the structure takes every orientation, and its length scale is 2π/|q|. "
           "The rod is looked for above every ring through the maximum, row by row against a smooth background "
           "(Physics and Methods 8.4).")
TEXTS = (TOO_CLOSE, NOT_REACHED, TOO_FEW_ROWS, WEAK, TOO_FAINT, NO_REFERENCE, ONE_PLACE, RODS_TEXT, NOT_ROD_TEXT,
         NOT_ROD_RANGE, NOT_ROD_VACUUM, ROW_NAME, RODS_VALUE, NOT_ROD_VALUE, UNDETERMINED_VALUE, ROW_TIP)


def rod_ring_text(record: Optional[Mapping]) -> Optional[tuple[str, dict]]:
    """``(template, values)`` of a ``rod_or_ring`` record; ``None`` without one."""
    if not record or not record.get("verdict"):
        return None
    verdict, (low, high) = record["verdict"], record.get("qz_range_inv_A") or (float("nan"), float("nan"))
    if verdict == "rods":
        return RODS_TEXT, {"q": f"{record['q1_inv_A']:.4g}", "low": f"{low:.3g}", "high": f"{high:.3g}",
                           "radius": f"{record['ring_radius_inv_A']:.4g}"}
    if verdict == "not_rod":
        spread = record.get("ring_spacing_range_nm")
        if spread and len(spread) == 2 and record.get("critical_upper_deg") is not None:
            return NOT_ROD_RANGE, {"low": f"{low:.3g}", "low_d": f"{min(spread):.3g}", "high_d": f"{max(spread):.3g}",
                                   "critical": f"{float(record['critical_upper_deg']):.3g}"}
        template = NOT_ROD_VACUUM if record.get("vacuum_qz") else NOT_ROD_TEXT
        return template, {"low": f"{low:.3g}", "d": f"{record['ring_spacing_nm']:.4g}"}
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
        return NOT_ROD_VALUE, {"qz": f"{record['qz_range_inv_A'][0]:.3g}"}, "check"
    return UNDETERMINED_VALUE, {}, "none"


__all__ = ["NOT_REACHED", "NO_REFERENCE", "NOT_ROD_RANGE", "NOT_ROD_TEXT", "NOT_ROD_VACUUM", "NOT_ROD_VALUE",
           "ONE_PLACE", "RODS_TEXT", "RODS_VALUE", "ROW_NAME", "ROW_TIP", "TEXTS", "TOO_CLOSE", "TOO_FAINT",
           "TOO_FEW_ROWS", "UNDETERMINED_VALUE", "WEAK", "rod_ring_row", "rod_ring_text"]
