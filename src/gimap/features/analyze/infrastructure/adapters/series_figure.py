"""The Series map and the trace under it as one publication figure: the run along x (frame, time or a logged quantity
that only rises or only falls), the map's axis (q, qy or χ) up, the trace below on the same x.

Each frame is a strip of the map as wide as the run between it and its neighbours: halfway to the frame before and to
the frame after. A step more than ``GAP_STEPS`` times the usual step (a pause of the run, frames left out) is a gap: the
frames on either side of it are strips half a usual step wide, and the gap stays blank. A row without a value on the
run's axis (a logged quantity outside its log) is not drawn.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.gimap.shared.figures import (
    COLUMN_WIDTH_CM, break_at_gaps, fit_axis_label, publication_figure, save_figure, style_publication_axes,
)

GAP_STEPS = 2.0
"""A step of the run more than this many usual steps is a gap of the map (blank)."""
EVENT_COLOUR = "#c2185b"


def run_strips(along) -> tuple[np.ndarray, np.ndarray]:
    """``(edges, rows)`` of the map along the run: ``edges`` ascending (or descending, as ``along``), and the row each
    strip between two edges shows (``-1``: a gap). Rows without a value are left out."""
    along = np.asarray(along, dtype=float)
    rows = np.flatnonzero(np.isfinite(along))
    if rows.size == 0:
        raise ValueError("No frame has a value on the run's axis.")
    values = along[rows]
    if rows.size == 1:
        return np.array([values[0] - 0.5, values[0] + 0.5]), rows.copy()
    steps = np.diff(values)
    if not (np.all(steps > 0) or np.all(steps < 0)):
        raise ValueError("The run's axis neither only rises nor only falls.")
    usual = float(np.median(np.abs(steps)))
    sign = 1.0 if steps[0] > 0 else -1.0
    edges = [values[0] - sign * 0.5 * min(abs(steps[0]), GAP_STEPS * usual)]
    shown = []
    for index, row in enumerate(rows):
        shown.append(row)
        if index == rows.size - 1:
            edges.append(values[index] + sign * 0.5 * min(abs(steps[-1]), GAP_STEPS * usual))
            break
        step = abs(steps[index])
        if step > GAP_STEPS * usual:  # a gap: this strip ends half a usual step on, the next begins as far before
            edges.append(values[index] + sign * 0.5 * usual)
            edges.append(values[index + 1] - sign * 0.5 * usual)
            shown.append(-1)
        else:
            edges.append(0.5 * (values[index] + values[index + 1]))
    return np.asarray(edges, dtype=float), np.asarray(shown, dtype=int)


def write_map_and_trace(
    path: Path, image, *, x_edges, along, along_label: str, x_label: str, trace, trace_label: str,
    colormap: str = "viridis", log_scale: bool = True, levels: Optional[tuple[float, float]] = None,
    title: str = "", events: Sequence[tuple[str, float]] = (), whole: bool = False,
) -> Path:
    """``image``: the map as shown (rows × columns, already log-scaled when ``log_scale``), its columns between
    ``x_edges``; ``along``: each row's place on the run; ``trace``: each row's value under the map; ``events``:
    ``(label, place on the run)`` drawn as dashed lines through both panels; ``whole``: the run counts whole frames."""
    from matplotlib.ticker import MaxNLocator

    image = np.asarray(image, dtype=float)
    edges, strips = run_strips(along)
    picture = np.full((image.shape[1], strips.size), np.nan)
    for column, row in enumerate(strips):
        if row >= 0:
            picture[:, column] = image[row]
    figure = publication_figure(COLUMN_WIDTH_CM, COLUMN_WIDTH_CM * 0.95)
    top, bottom = figure.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": (2.2, 1.0)})
    vmin, vmax = levels if levels is not None else (None, None)
    artist = top.pcolormesh(edges, np.asarray(x_edges, dtype=float), np.ma.masked_invalid(picture), cmap=colormap,
                            vmin=vmin, vmax=vmax, shading="flat", rasterized=True)
    bar = figure.colorbar(artist, ax=top, location="top", fraction=0.06, pad=0.03, aspect=35)
    bar.set_label("log₁₀ I" if log_scale else "I", size=7)
    bar.ax.tick_params(labelsize=6, width=0.6, length=2.0)
    top.set_ylabel(x_label)
    along = np.asarray(along, dtype=float)
    values = np.asarray(trace, dtype=float)
    keep = np.isfinite(along)
    apart = np.isfinite(values[keep]).sum() == 1 or not np.isfinite(values[keep]).all()
    if apart:  # points measured apart (a peak seen in some frames only): no line across the frames between them
        bottom.plot(along[keep], values[keep], marker="o", markersize=2.2, linestyle="none", color="#1f4e9c")
    else:
        bottom.plot(*break_at_gaps(along[keep], values[keep]), lw=0.9, color="#1f4e9c")
    bottom.set_ylabel(trace_label)
    bottom.set_xlabel(along_label)
    if whole:
        bottom.xaxis.set_major_locator(MaxNLocator(integer=True))
    for label, place in events:
        for axes in (top, bottom):
            axes.axvline(float(place), color=EVENT_COLOUR, lw=0.7, ls=(0, (3, 2)))
        top.annotate(str(label), (float(place), 1.0), xycoords=("data", "axes fraction"), xytext=(1.5, -1.5),
                     textcoords="offset points", fontsize=6, color=EVENT_COLOUR, va="top", ha="left")
    for axes in (top, bottom):
        style_publication_axes(axes)
    top.set_xlim(edges[0], edges[-1])
    if title:
        figure.suptitle(title, fontsize=8)
    for axes in (top, bottom):
        fit_axis_label(axes)  # (the trace's label names its window too: within its short panel)
    return save_figure(figure, path)


__all__ = ["GAP_STEPS", "run_strips", "write_map_and_trace"]
