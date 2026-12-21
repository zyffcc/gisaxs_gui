"""The reflections of the phases shown in Fit Peaks in a Window: their lines on the plot and the tooltip of the
Reflection cell (``application/window_reflections``)."""

from __future__ import annotations

import math
from typing import Optional, Sequence

from PyQt5.QtCore import Qt

from src.gimap.app.presentation.i18n import tr, trf

from ..application.window_reflections import BY_Q_ONLY, ReflectionLine

LINE_TIP = "{phase} ({hkl}): q = {q} Å⁻¹, d = {d} Å"
ASSIGNED_TIP = ("{phase} ({hkl}) at q = {q_hkl} Å⁻¹: the peak lies {delta} Å⁻¹ from it (d {relative} %), within "
                "δ = {tolerance} Å⁻¹ = max(3σ(q), FWHM/2).")
ALSO_WITHIN = "Also within δ: {items}."
TENTATIVE = "Tentative (?): this phase gives positions only, without extinctions or intensities."
NONE_WITHIN = "No reflection of the phases shown within δ = {tolerance} Å⁻¹ = max(3σ(q), FWHM/2)."
NEAREST_NOT_PROOF = "The nearest reflection, not a proof: check the other peaks of the phase."
UNDER_ONE = ("Another reflection of the phases shown lies under this peak (within FWHM/2): one peak may hold both, "
             "so its q and d can lie between theirs and L may be too small. Add a starting peak at the other "
             "reflection (Add Peak), or fit a χ region where one of them dominates.")
UNDER_MORE = ("{count} more reflections of the phases shown lie under this peak (within FWHM/2): one peak may hold "
              "them, so its q and d can lie between theirs and L may be too small. Add a starting peak at each "
              "(Add Peak), or fit a χ region where one of them dominates.")
COLUMN_TIP = ("The nearest reflection of the phases shown (Phases) within δ = max(3σ(q), FWHM/2), the rule of Run "
              "Automatic Analysis, with the other reflections of its phase within δ joined in order of q (002/110). "
              "?: tentative; (+n): n reflections of other phases within δ.")


def _signed(value: Optional[float], digits: int = 4) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:+.{digits}f}"


def reflection_tip(record: Optional[dict], matched_by: str = "") -> str:
    """The tooltip of a Reflection cell, in the program's language (empty for a peak that is not significant)."""
    if record is None:
        return ""
    if not record.get("assigned"):
        return trf(NONE_WITHIN, tolerance=f"{record['tolerance']:.4f}")
    relative = record.get("relative_d")
    percent = None if relative is None else 100.0 * relative
    lines = [trf(ASSIGNED_TIP, phase=record["phase"], hkl=record["hkl"], q_hkl=f"{record['q_hkl']:.4f}",
                 delta=_signed(record.get("delta_q")), relative=_signed(percent, 2),
                 tolerance=f"{record['tolerance']:.4f}")]
    others = record.get("alternatives") or []
    if others:
        items = "; ".join(f"{item['phase']} ({item['hkl']}) {_signed(item['delta_q'])} Å⁻¹" for item in others)
        lines.append(trf(ALSO_WITHIN, items=items))
    if record.get("tentative"):
        lines.append(tr(TENTATIVE))
    if matched_by == BY_Q_ONLY:
        lines.append(tr("Matched by |q| only: check χ on the q map."))
    lines.append(tr(NEAREST_NOT_PROOF))
    return "\n".join(lines)


def under_peak_note(count: int) -> str:
    """What a peak with ``count`` other reflections under it says (empty for none)."""
    if count <= 0:
        return ""
    return tr(UNDER_ONE) if count == 1 else trf(UNDER_MORE, count=count)


def draw_reflection_lines(plot, lines: Sequence[ReflectionLine]) -> list:
    """Dotted vertical lines in each phase's colour, ``(hkl)`` on those labelled; the items added to ``plot``. They
    take no clicks, so a click on one still adds a starting peak there."""
    import pyqtgraph as pg

    items = []
    for line in lines:
        item = pg.InfiniteLine(pos=line.q, angle=90, movable=False, pen=pg.mkPen(line.color, width=1.2,
                                                                                 style=Qt.DotLine))
        item.setToolTip(trf(LINE_TIP, phase=line.phase, hkl=line.label, q=f"{line.q:.4f}", d=f"{line.d:.4f}"))
        item.setZValue(5)
        item.setAcceptedMouseButtons(Qt.NoButton)
        if line.labelled:
            # read upwards along the line, its end just below the top of the plot
            pg.InfLineLabel(item, text=f"({line.label})", position=0.97, rotateAxis=(1, 0),
                            anchors=[(1, 1), (1, 1)], color=line.color)
        plot.addItem(item, ignoreBounds=True)
        items.append(item)
    return items


__all__ = ["COLUMN_TIP", "draw_reflection_lines", "reflection_tip", "under_peak_note"]
