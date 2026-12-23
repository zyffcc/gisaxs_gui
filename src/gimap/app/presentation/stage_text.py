"""Texts about stages and odd frames (``shared/series_stages``) in the interface language — the same
words in Analyze ▸ Series, Fitting ▸ In-situ series and Compare. The kernel itself stays English
(its texts go into exported tables and records)."""

from __future__ import annotations

from typing import Callable

from src.gimap.shared.series_stages import SHORTEST
from src.gimap.shared.series_stages.comparable import DIM_REASON, dim_percent, step_percent, step_reason

from .i18n import tr, trf


def axis_symbol(x_label: str) -> str:
    """The axis a series runs along, for ``odd_reason`` and ``change_text``: “q (Å⁻¹)” → “q”,
    “χ (°)” → “χ” (as ``CurvePlot.set_labels`` reads it)."""
    return str(x_label).split(" (")[0].split(" or ")[0].strip().strip("|") or "x"


def curve_span(x_label: str, low: float, high: float) -> str:
    """``low`` to ``high`` on the axis of ``x_label`` with its symbol and unit: “q = 0.1 to 2 Å⁻¹”, “χ = −86.5 to
    86.5°”."""
    unit = str(x_label).split(" (", 1)[1].rstrip(")") if " (" in str(x_label) else ""
    def number(value: float) -> str:
        return f"{float(value):.4g}".replace("-", "−")
    return f"{axis_symbol(x_label)} = {number(low)} to {number(high)}{'' if unit in ('', '°') else ' '}{unit}"


def odd_reason(frame, axis: str = "q") -> str:
    """Why a frame is odd; ``axis`` names the x of the series (“q”, “χ” …; ``frame.q`` is on it)."""
    if getattr(frame, "dim", None) is not None:
        return trf(DIM_REASON, percent=dim_percent(frame.dim))
    if getattr(frame, "step", None) is not None:
        return trf(step_reason(frame.step), percent=step_percent(frame.step))
    if frame.q is None:
        return tr("no finite positive intensity in the compared range")
    if frame.narrow:
        return tr("differs only near {axis} {q}: probably the detector, not the sample").format(
            axis=axis, q=f"{frame.q:.4g}")
    return tr("differs from the frames before and after it ({times}× their step), most near {axis} {q}").format(
        times=f"{frame.z:.0f}", axis=axis, q=f"{frame.q:.4g}")


def change_text(change, axis: str = "q", names=None) -> str:
    """What grows and falls from one stage to the next; ``axis`` names the x of the series; ``names``: x → the
    reflection there (``PbI2 001``; "" for none), said beside the change."""
    def entry(q, percent: str) -> str:
        name = names(q) if names is not None else ""
        return f"{q:.4g} ({name}, {percent})" if name else f"{q:.4g} ({percent})"

    grows = ", ".join(entry(q, f"+{percent:.0f} %") for q, percent in change.rises)
    drops = ", ".join(entry(q, f"{percent:.0f} %") for q, percent in change.falls)
    parts = [tr("grows most at {axis} {list}").format(axis=axis, list=grows) if grows else "",
             tr("falls most at {axis} {list}").format(axis=axis, list=drops) if drops else ""]
    return tr("Stage {a} → {b}: {what}").format(a=change.stage - 1, b=change.stage,
                                               what="; ".join(part for part in parts if part))


STEADY_STAGE = "One stage: a steady change, without a jump, a delayed start or a change of pace by 1.5 times or more."
STEADY_DETAIL = ("Near frame {frames} the curves bend in log I, but the intensity where they vary most keeps one "
                 "steady rate there: no new stage.")
NOT_LEVELLED = "Half of the change by frame {half}; still changing at the last frame (not levelled off)."


def one_shape_stage(stages) -> str:
    """One segment is not evidence that the measured intensity is constant; a boundary left out because the
    intensity keeps one steady rate across it makes it a steady change."""
    if getattr(stages, "steady", ()) and stages.count == 1:
        return tr(STEADY_STAGE)
    text = tr("One stage by curve shape. Overall intensity may still rise and fall.")
    if 2 not in stages.boundaries:
        text += " " + trf("Two stages need at least {n} usable frames.", n=2 * SHORTEST)
    return text


def stages_summary(stages, frame: Callable[[int], str] = lambda row: str(row + 1)) -> str:
    """“3 stages: frames 1–40, 41–95, 96–180 · 2 odd frames”; ``frame(row)`` names a frame."""
    if stages.count > 1:
        ranges = ", ".join(f"{frame(first)}–{frame(last)}" for first, last in stages.ranges())
        text = tr("{count} stages: frames {ranges}").format(count=stages.count, ranges=ranges)
    else:
        text = one_shape_stage(stages)
    if stages.odd:
        text += " · " + (tr("1 odd frame") if len(stages.odd) == 1 else tr("{n} odd frames").format(n=len(stages.odd)))
    return text


def steady_detail(stages, frame: Callable[[int], str] = lambda row: str(row + 1)) -> str:
    """Where a boundary was left out because the intensity keeps one steady rate ("" when none was, or when another
    number of stages is shown)."""
    rows = getattr(stages, "steady", ())
    if not rows or stages.count != 1:
        return ""
    return trf(STEADY_DETAIL, frames=", ".join(frame(row) for row in rows))


def pace_text(stages, frame: Callable[[int], str] = lambda row: str(row + 1)) -> str:
    """By which frames half and 90 % of the change happened; without a 90 % frame, that the change goes on."""
    if stages.half_row is None:
        return ""
    if stages.ninety_row is None:
        return trf(NOT_LEVELLED, half=frame(stages.half_row))
    return tr("Half of the change by frame {half}, 90 % by frame {ninety}.").format(
        half=frame(stages.half_row), ninety=frame(stages.ninety_row))


__all__ = ["axis_symbol", "change_text", "curve_span", "odd_reason", "one_shape_stage", "pace_text", "stages_summary",
           "steady_detail"]
