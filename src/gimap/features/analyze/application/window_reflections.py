"""The reflections of the phases shown, in Fit Peaks in a Window (User Manual 5.4; Physics and Methods 7.14).

Lines: the powder rings |q| of every phase shown (the Phases window) that fall inside the window, each drawn; the
``(hkl)`` labels only where they do not crowd — after a fit the reflections the peaks were assigned to first, then the
strongest (|F|²·m relative to the strongest ring of its phase), at least ``LABEL_GAP`` of the window apart, at most
``MAX_LABELS``.

Assignment: each significant fitted peak goes to the nearest of these reflections within
δ = max(3 σ(q₀), FWHM/2) (``domain/crystal/assignment``, eq. 7.42, the rule of Run Automatic Analysis), with the FWHM as
observed (the peak's own and the footprint's), so that a peak fitted convolved with the footprint keeps its window.
The others within δ are listed too: the assignment is the nearest, not a proof. Those within FWHM/2 of the peak lie
under it (``under_peak``): its width may hold them, so a size from it may be too small. A peak wider than
BROAD_RELATIVE_WIDTH of its q, or whose width ended at its limit, is not indexed (``WIDE_NOT_INDEXED``): its δ would
hold reflections far from it. The match uses |q| only; on a χ sector a reflection of another direction can lie at the
same |q|. A cut along qy gets none: the powder rings are not its axis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from src.gimap.shared.hkl_labels import hkl_label
from src.gimap.shared.radial_peaks import BROAD_RELATIVE_WIDTH

from ..domain.crystal.assignment import assign
from ..domain.peak_window import AS_WIDE, NOT_SIGNIFICANT, not_determined
from .indexing import ASSIGNMENT_RULE, PhaseOverlay, candidates

LABEL_GAP = 0.06
"""Fraction of the window width two labelled reflections are at least apart."""
MAX_LABELS = 12
BY_Q_ONLY = "matched by |q| only: check χ on the q map"
WIDE_NOT_INDEXED = (f"not indexed: the peak is too wide (FWHM above {100 * BROAD_RELATIVE_WIDTH:.0f} % of its q, or "
                    "at its limit) to name one reflection")
"""Said on a χ sector, where a reflection of another direction can lie at the same |q|."""


@dataclass(frozen=True)
class ReflectionLine:
    phase: str
    label: str
    q: float
    color: str
    relative: float
    """|F|²·m relative to the strongest ring of its phase (1: the strongest)."""
    labelled: bool = False

    @property
    def d(self) -> float:
        return 2.0 * math.pi / self.q


def _shown(overlays: Sequence[PhaseOverlay]) -> list[PhaseOverlay]:
    return [overlay for overlay in overlays if overlay.spec.visible and overlay.rings]


def reflection_lines(overlays: Sequence[PhaseOverlay], window: tuple[float, float], *, labels: bool = True,
                     assigned: Sequence[tuple[str, str]] = ()) -> tuple[ReflectionLine, ...]:
    """The rings of the phases shown inside ``window``, in q order; ``labels``: whether any is labelled;
    ``assigned``: ``(phase, hkl)`` of the reflections the fitted peaks were assigned to, labelled first."""
    low, high = sorted(float(value) for value in window)
    lines = []
    for overlay in _shown(overlays):
        strongest = max((ring.intensity for ring in overlay.rings), default=0.0) or 1.0
        lines += [ReflectionLine(overlay.spec.name, ring.label, float(ring.q), overlay.spec.color,
                                 float(ring.intensity) / strongest)
                  for ring in overlay.rings if low <= ring.q <= high]
    if not labels or not lines:
        return tuple(sorted(lines, key=lambda line: line.q))
    gap, chosen, first = LABEL_GAP * (high - low), [], set(assigned)
    for line in sorted(lines, key=lambda line: ((line.phase, line.label) not in first, -line.relative, line.q)):
        if len(chosen) >= MAX_LABELS:
            break
        if all(abs(line.q - other.q) >= gap for other in chosen):
            chosen.append(line)
    named = {id(line) for line in chosen}
    return tuple(sorted((ReflectionLine(**{**vars(line), "labelled": id(line) in named}) for line in lines),
                        key=lambda line: line.q))


def _observed_width(row) -> float:
    fwhm, broadening = getattr(row, "fwhm", math.nan), getattr(row, "broadening", 0.0) or 0.0
    if fwhm is None or not math.isfinite(fwhm) or fwhm <= 0:
        return math.nan
    return math.hypot(fwhm, broadening)


def assign_window(rows: Sequence[Any], overlays: Sequence[PhaseOverlay], *, lateral: bool = False,
                  sector: bool = False) -> dict[str, Any]:
    """``{"phases", "rule", "matched_by", "peaks"}`` for the fitted ``rows`` (``PeakRow``): per peak its assignment
    (``Assignment.record`` + ``peak``, ``tentative``) or ``None`` when it is not significant; ``{}`` when no phase is
    shown or the curve is a cut along qy."""
    shown = _shown(overlays)
    if lateral or not shown:
        return {}
    found = candidates(shown)
    loose = {overlay.spec.name for overlay in shown if overlay.spec.positions_only}
    peaks: list[Optional[dict]] = []
    for row in rows:
        if (NOT_SIGNIFICANT in (row.note or "") or "q" in not_determined(row.note) or row.q is None
                or not math.isfinite(row.q)):  # (a centre at the window's edge has no position to index)
            peaks.append(None)
            continue
        error = row.q_err if row.q_err is not None and math.isfinite(row.q_err) else math.nan  # none: δ = FWHM/2
        width = _observed_width(row)
        if AS_WIDE in (row.note or "") or (math.isfinite(width) and width > BROAD_RELATIVE_WIDTH * abs(float(row.q))):
            peaks.append({"peak": int(row.number), "q": float(row.q), "fwhm": width, "assigned": False,
                          "phase": None, "hkl": None, "tolerance": math.nan, "not_indexed": WIDE_NOT_INDEXED})
            continue
        item = assign(float(row.q), float(error), width, found)
        peaks.append({"peak": int(row.number), **item.record(),
                      "tentative": bool(item.match is not None and item.match.phase in loose)})
    return {"phases": [overlay.spec.record() for overlay in shown], "rule": ASSIGNMENT_RULE,
            "matched_by": BY_Q_ONLY if sector else "|q|", "peaks": peaks}


def assigned_reflections(reflections: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """``(phase, hkl)`` of the reflection each assigned peak lies on."""
    return tuple((record["phase"], record["hkl"]) for record in reflections.get("peaks", []) or []
                 if record and record.get("assigned"))


def under_peak(record: Optional[dict]) -> int:
    """How many other reflections of the phases shown lie within FWHM/2 of an assigned peak (under it)."""
    if not record or not record.get("assigned"):
        return 0
    try:
        half = 0.5 * float(record.get("fwhm"))
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(half) or half <= 0:
        return 0
    return sum(1 for item in record.get("alternatives") or [] if abs(float(item["delta_q"])) <= half)


def reflection_cell(record: Optional[dict]) -> str:
    """The table cell: ``PbI2 (001)``, with the hkl of the same phase also within δ joined by q_hkl (``M (002/110)``,
    ``shared/hkl_labels``: the name Run Automatic Analysis and the plot give, which does not flip with the noise in q
    or with αc), `` ?`` when tentative, `` (+n)`` for the reflections of other phases within δ; ``—`` none within δ;
    empty for a peak that is not significant."""
    if record is None:
        return ""
    if not record.get("assigned"):
        return "—"
    text = f"{record['phase']} ({hkl_label(record)})"
    if record.get("tentative"):
        text += " ?"
    others = sum(1 for item in record.get("alternatives") or [] if item.get("phase") != record.get("phase"))
    return text + (f" (+{others})" if others else "")


def peak_labels(reflections: dict[str, Any], count: int) -> tuple[str, ...]:
    """``PbI2 001`` (with the hkl of the same phase also within δ: ``110/002``) of each of ``count`` peaks; empty for
    a peak not assigned, and none at all when the fit had no phases or another number of peaks."""
    records = list(reflections.get("peaks", []) or []) if reflections else []
    if len(records) != count:
        return ()
    labels = []
    for record in records:
        if not record or not record.get("assigned"):
            labels.append("")
            continue
        labels.append(f"{record['phase']} {hkl_label(record)}")
    return tuple(labels) if any(labels) else ()


def _signed(value: Optional[float]) -> str:
    return "—" if value is None or not math.isfinite(value) else f"{value:+.4f}"


def reflection_comments(reflections: dict[str, Any]) -> list[str]:
    """The ``#`` lines of the saved table (empty without phases)."""
    if not reflections:
        return []
    names = ", ".join(phase["name"] for phase in reflections.get("phases", []))
    lines = [f"reflections of the phases shown ({names}): {reflections['rule']}, {reflections['matched_by']}"]
    for number, record in enumerate(reflections.get("peaks", []), start=1):
        if record is None:
            lines.append(f"peak {number}: not significant, not assigned")
            continue
        if record.get("not_indexed"):
            lines.append(f"peak {number}: {record['not_indexed']}")
            continue
        if not record["assigned"]:
            lines.append(f"peak {number}: no reflection within delta = {record['tolerance']:.4f} 1/A")
            continue
        line = (f"peak {number}: {record['phase']} ({record['hkl']}), q - q_hkl = {_signed(record['delta_q'])} 1/A, "
                f"delta = {record['tolerance']:.4f} 1/A")
        if record.get("tentative"):
            line += ", tentative (the phase gives positions only)"
        others = "; ".join(f"{item['phase']} ({item['hkl']}), q - q_hkl = {_signed(item['delta_q'])} 1/A"
                           for item in record.get("alternatives") or [])
        hidden = under_peak(record)
        lines.append(line + (f"; also within delta: {others}" if others else "")
                     + (f"; {hidden} of them within FWHM/2 (under the peak: L may be too small)" if hidden else ""))
    return lines


__all__ = ["BY_Q_ONLY", "WIDE_NOT_INDEXED", "LABEL_GAP", "MAX_LABELS", "ReflectionLine", "assign_window",
           "assigned_reflections", "peak_labels", "reflection_cell", "reflection_comments", "reflection_lines",
           "under_peak"]
