"""What the map of a batch's frames says needs a look, for its README and its tables (English): a Yoneda band
outside the cut held in some frames and the frames odd for their shape or intensity, as the Series panel says them
after the batch (Physics and Methods 11.5, 11.11). The incidence angle measured in the frames has its own line
(``BatchRun.incidence_measured``)."""

from __future__ import annotations

from typing import Any

from .series_drift import yoneda_drift
from .series_stages import stages_of


def map_checks(series: Any) -> list[str]:
    """One sentence per finding of the map of every frame (``SeriesMap``); ``[]`` without a map or findings."""
    if series is None or getattr(series, "rows", 0) < 1:
        return []
    lines = []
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
    return lines


__all__ = ["map_checks"]
