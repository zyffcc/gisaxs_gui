"""Ring-point RMS of the calibration, or ring-radius RMS when no point fit was recorded; the lines matched and how
far each ring sits from its line (Δq/q)."""

from __future__ import annotations

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.numbers import format_number


POINTS = "ring points"
RADII = "ring radii"


def shown_rms(candidate) -> tuple[float | None, str]:
    """``(value in px, what it is: POINTS or RADII)`` of a calibration solution."""
    if getattr(candidate, "insufficient_support", False):
        return None, POINTS
    points = getattr(candidate, "point_rms_px", None)
    if points is not None:
        return float(points), POINTS
    return candidate.rms_residual_px, RADII


TITLES = {POINTS: "Ring-point RMS:", RADII: "Ring-radius RMS:"}
"""The title of the RMS row: which residual the value is."""


def rms_text(candidate) -> str:
    value, _kind = shown_rms(candidate)
    return "—" if value is None else f"{format_number(value)} px"


def rms_title(candidate) -> str:
    return tr(TITLES[shown_rms(candidate)[1]])


def rms_tip(candidate) -> str:
    if getattr(candidate, "insufficient_support", False):
        return tr(candidate.warnings[0])
    value, kind = shown_rms(candidate)
    if value is None:
        return tr("The automatic ring-matching step applies only to the original geometry.")
    if kind == POINTS:
        tip = tr("RMS distance of the fitted ring points from the rings of this geometry.")
        initial = getattr(candidate, "initial_point_rms_px", None)
        if initial is not None:
            tip += "\n" + trf("Before refinement, the RMS on these points was {rms} px.", rms=format_number(initial))
            flat = candidate.untilted_point_rms_px
            if flat is not None:
                tip += "\n" + trf("Fitting the same points with zero tilt gives {rms} px.", rms=format_number(flat))
        return tip
    return tr("RMS difference between observed and predicted ring radii at the automatic ring-matching step "
              "(azimuthal average).")


LINES_ROW = "{n} · |Δq/q| ≤ {largest} %"
LINES_TIP = ("The image integrated with this geometry puts the lines of the standard at q measured − q expected "
             "(Δq/q):\n{each}\nMean |Δq/q| {mean} %, largest {largest} %. This is the error of q the geometry "
             "gives. One line far from the others points to a misidentified ring or an asymmetric peak; all of them "
             "off together, to a wrong wavelength or standard.")
LINE_OFFSET = "line {line} (q = {q} Å⁻¹): {relative} %"


def _check(candidate):
    if candidate.manually_adjusted or candidate.insufficient_support:
        return None
    check = getattr(candidate, "line_check", None)
    return check if check and check.get("lines") else None


def lines_text(candidate) -> str:
    """The Matched rings row: how many, and the largest |Δq/q| of the line check (``—`` for a manual or unverified
    geometry; the count alone for a calibration read from a file)."""
    if candidate.manually_adjusted or candidate.insufficient_support:
        return "—"
    check = _check(candidate)
    if check is None:
        return str(candidate.matched_ring_count)
    return trf(LINES_ROW, n=candidate.matched_ring_count, largest=f"{100 * check['max_relative']:.2g}")


def lines_tip(candidate, q_values=()) -> str:
    """Each line's Δq/q (lines counted from 1 in the standard's list ``q_values``), the mean and the largest."""
    check = _check(candidate)
    if check is None:
        return ""
    numbers = {round(float(q), 6): index + 1 for index, q in enumerate(q_values)}
    each = "\n".join(trf(LINE_OFFSET, line=numbers.get(round(line["q"], 6), "?"), q=f"{line['q']:.5g}",
                         relative=f"{100 * line['dq'] / line['q']:+.2g}") for line in check["lines"])
    return trf(LINES_TIP, each=each, mean=f"{100 * check['mean_relative']:.2g}",
               largest=f"{100 * check['max_relative']:.2g}")


__all__ = ["LINES_ROW", "LINES_TIP", "POINTS", "RADII", "TITLES", "lines_text", "lines_tip", "rms_text", "rms_tip",
           "rms_title", "shown_rms"]
