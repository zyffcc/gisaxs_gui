"""What the map of a batch's frames says needs a look, for its README and its tables (English): a Yoneda band
outside the cut held in some frames and the frames odd for their shape or intensity, as the Series panel says them
after the batch (Physics and Methods 11.5, 11.11). The incidence angle measured in the frames has its own line
(``BatchRun.incidence_measured``)."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from .series_drift import yoneda_drift
from .series_stages import stages_of


DIM_NOTE = "odd frame: {share:.0f} % of the intensity of the frames beside it, so its rDoC does not compare"
ODD_POINTS = "odd frame, does not compare"
"""The legend of the hollow rDoC points of odd frames in the trend figure."""
"""The note of an orientation row whose frame the map finds odd for its intensity alone (``DIM_F`` added when the
frame has an f)."""
DIM_F = " (f does)"
DIM_LINE = ("rDoC of {frames} does not compare with the other frames: the map finds {them} odd for {their} intensity "
            "alone (a shorter exposure, an attenuator or a drop of the beam, README.txt, CHECK); f is a ratio and "
            "is not affected")


def map_checks(series: Any) -> list[str]:
    """One sentence per finding of the map of every frame (``SeriesMap``); ``[]`` without a map or findings."""
    return series_findings(series)[0]


def series_findings(series: Any) -> tuple[list[str], dict[str, float]]:
    """``map_checks`` and the frames odd for their intensity alone, by label, with that intensity in % of the
    frames beside it (or of the series' median for a frame with nearly none)."""
    if series is None or getattr(series, "rows", 0) < 1:
        return [], {}
    lines, dim = [], {}
    drift = yoneda_drift(series)
    if drift is not None and drift.misses:
        template, values = drift.notice()
        lines.append(template.format(**values) + ".")
    try:
        stages = stages_of(series)
    except ValueError:  # (too few frames or too little common q range: no odd frames looked for)
        stages = None
    labels = list(getattr(series, "labels", ()))
    for frame in stages.odd if stages is not None else ():
        label = labels[frame.row] if frame.row < len(labels) else f"row {frame.row + 1}"
        lines.append(f"Odd frame {label}: {frame.reason}.")
        share = frame.step if frame.step is not None else frame.dim
        if share is not None:
            dim[label] = 100.0 * float(share)
    return lines, dim


def dim_rows(rows: list, dim: dict) -> list[str]:
    """Add ``DIM_NOTE`` to the note of each orientation row of a frame in ``dim``; the table's line about them
    (``DIM_LINE``), or ``[]``."""
    named = []
    for row in rows:
        share = dim.get(str(row.get("frame") or ""))
        if share is None:
            continue
        f = row.get("f measured")
        note = DIM_NOTE.format(share=share) + (DIM_F if isinstance(f, (int, float)) and math.isfinite(f) else "")
        row["note"] = "; ".join(part for part in (str(row.get("note") or ""), note) if part)
        named.append(str(row["frame"]))
    if not named:
        return []
    many = len(named) > 1
    return [DIM_LINE.format(frames=", ".join(named), them="them" if many else "it", their="their" if many else "its")]


def note_previews(previews: list, rows: list, dim: dict) -> None:
    """Give the copies of the rows of the frames in ``dim`` that Series ▸ Results shows (``FrameFitPreview``, in
    ``previews``) the note ``dim_rows`` gave the rows, in place."""
    notes = {str(row.get("frame")): str(row.get("note") or "") for row in rows if str(row.get("frame") or "") in dim}
    for index, preview in enumerate(previews):
        if preview.label in notes:
            previews[index] = replace(preview, values={**preview.values, "note": notes[preview.label]},
                                      note=notes[preview.label])


__all__ = ["DIM_F", "DIM_LINE", "DIM_NOTE", "ODD_POINTS", "dim_rows", "note_previews", "map_checks", "series_findings"]
