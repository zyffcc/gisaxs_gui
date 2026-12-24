"""What Batch Export says of an orientation fit (Fitting ▸ Orientation of the I(χ) ring): the ring and pole model it
fits in every frame, and the fit of the frame on screen tried in the dialog (``batch_orientation``)."""

from __future__ import annotations

import math
from typing import Optional

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.numbers import format_number
from src.gimap.shared.orientation_notes import measured_f_text, share_text

from ..application.batch_orientation import OrientationSetup
from .texts import message_text
from .views.indexing_view import DIRECTION_ITEMS, MODEL_ITEMS

ORIENTATION_SETUP = "q = {low} to {high} Å⁻¹, {model}, {direction}"
ORIENTATION_NOT_MEASURED = "Not measured — {why}"
ORIENTATION_POLE = "Pole model: oriented fraction {fraction}, FWHM {fwhm}°, direction {direction}°"
ORIENTATION_TWO = ("Two directions: {parallel} of the crystallites with these planes parallel to the substrate, "
                   "{perpendicular} perpendicular, {random} random")


def batch_orientation_setup(analysis, panel=None) -> Optional[OrientationSetup]:
    """The ring of the frame on screen as a batch fits it in every frame — its I(χ) window, and the model, direction
    and χ limit of Phases and Indexing ▸ Pole Figure (``panel``; its defaults without one) — or ``None`` when the
    frame has no I(χ) ring."""
    reduction = getattr(analysis, "reduction", None)
    if reduction is None:
        return None
    window = reduction.markers.get("chi_q_window")
    curve = reduction.curve("azimuthal")
    if window is None or curve is None or curve.is_empty:
        return None
    options = panel.pole_options() if panel is not None else {}
    return OrientationSetup(tuple(sorted(float(value) for value in window)), **options)


def orientation_setup_text(setup: Optional[OrientationSetup]) -> str:
    """The ring and pole model in a few words, or ``""``."""
    if setup is None:
        return ""
    models = dict(MODEL_ITEMS)
    direction = {None: "fitted", 0.0: "normal", 90.0: "plane"}.get(setup.direction, "set")
    directions = dict(DIRECTION_ITEMS)
    said = (tr(directions[direction]) if direction != "set" else f"χ0 = {float(setup.direction):g}°")
    # (four decimals: Run Automatic Analysis centres the window on the ring of the frame it analysed, and two
    # frames' windows can differ in the fourth)
    return trf(ORIENTATION_SETUP, low=f"{setup.window[0]:.4f}", high=f"{setup.window[1]:.4f}",
               model=tr(models.get(setup.model, setup.model)), direction=said)


def _number(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number


def orientation_summary(found: dict) -> tuple[str, str]:
    """The orientation of the frame on screen (``batch_orientation.frame_orientation``) in a few lines."""
    row = found.get("row") or {}
    note = str(row.get("note") or "")
    said_note = "; ".join(message_text(part) for part in note.split("; ")) if note else ""
    if not math.isfinite(_number(row.get("rDoC"))):
        return trf(ORIENTATION_NOT_MEASURED, why=said_note), "warning"
    lines = []
    if math.isfinite(_number(row.get("f measured"))):
        low, high = _number(row.get("f sys low")), _number(row.get("f sys high"))
        limits = (low, high) if math.isfinite(low) and math.isfinite(high) else None
        lines.append("Hermans f = " + measured_f_text(row["f measured"], row.get("f measured err"), limits,
                                                       isotropic=row.get("f_iso"), word=tr))
    lines.append("rDoC = " + format_number(row["rDoC"], row.get("rDoC err")))
    if math.isfinite(_number(row.get("fraction parallel"))):
        shares = {key: share_text(row[f"fraction {key}"], row.get(f"fraction {key} err"),
                                  (row.get(f"fraction {key} sys low"), row.get(f"fraction {key} sys high")))
                  for key in ("parallel", "perpendicular", "random")}
        lines.append(trf(ORIENTATION_TWO, **shares))
    if math.isfinite(_number(row.get("oriented fraction"))):
        lines.append(trf(ORIENTATION_POLE, fraction=format_number(row["oriented fraction"], row.get("oriented fraction err")),
                         fwhm=format_number(row["FWHM (deg)"], row.get("FWHM err")),
                         direction=format_number(row["direction (deg)"], row.get("direction err"))))
    if said_note:
        lines.append(said_note)
    return "\n".join(lines), "warning" if note else "ok"


__all__ = ["batch_orientation_setup", "orientation_setup_text", "orientation_summary"]
