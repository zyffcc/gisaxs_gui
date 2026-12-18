"""Several frames' q maps side by side on one colour scale (Series ▸ Export ▸ Shown Frames as q Maps…).

Each panel is one frame's q map (``ReciprocalSpaceMap``: row 0 is the largest qz) at its own q extent. The panels
share the q limits (the union of their ranges, so a peak is at the same place in every panel) and one colour scale:
the limits on screen when they were fixed there, else 1–99.7 % of the intensities of all panels together (above zero
on a log scale). A JSON record beside the figure names the frames, the scale and the settings of the map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .series_map import SeriesMap, series_record

COMMON_PERCENTILES = (1.0, 99.7)
"""The common colour scale: these percentiles of the intensities of every panel together."""
MAX_PANELS = 9
"""The pinned frames and the one picked (``MAX_PINS`` + 1)."""
SCALE_SCREEN = "screen"
SCALE_COMMON = "common"
SCALE_WORDS = {SCALE_SCREEN: "the q-map limits on screen",
               SCALE_COMMON: "1-99.7 % of the intensities of every panel together"}
EXPOSURE_SPREAD = 0.01
"""Exposure times further apart than this (relative) are said to differ."""
NO_Q_MAP = "{file}: no q map (it needs a geometry and, for grazing incidence, an incident angle)."
NO_INTENSITY = "These q maps have no intensity to draw (above zero, on a log scale)."


@dataclass(frozen=True)
class GalleryPanel:
    """One frame's q map in the gallery: its title (“frame 2 · 50 °C”), the map and where it came from."""

    title: str
    image: np.ndarray
    extent: tuple[float, float, float, float]
    """``(q0, q1, qz0, qz1)``: the horizontal range and the qz range of the map (row 0 at ``qz1``)."""
    x_label: str
    frame: dict = field(default_factory=dict)
    """``file``, ``frame_index``, ``number`` (in the listed series) and ``name`` for the record."""
    exposure_s: Optional[float] = None


def panel_of(analysis, title: str, frame: dict) -> GalleryPanel:
    """The panel of a frame analysed with its q map (``with_map=True``)."""
    rsm = analysis.reduction.reciprocal_space_map if analysis.reduction is not None else None
    if rsm is None:
        raise ValueError(NO_Q_MAP.format(file=frame.get("file") or Path(analysis.path).name))
    (q0, q1), (z0, z1) = rsm.q_parallel_range, rsm.qz_range
    exposure = (getattr(analysis, "header_values", None) or {}).get("exposure_time_s")
    return GalleryPanel(str(title), np.asarray(rsm.image, dtype=float), (float(q0), float(q1), float(z0), float(z1)),
                        str(rsm.x_label), dict(frame), float(exposure) if exposure else None)


def gallery_grid(count: int) -> tuple[int, int]:
    """``(rows, columns)``: up to 4 panels in one row, 5–6 as 2 × 3, 7–9 as 3 × 3."""
    count = int(count)
    if count < 1 or count > MAX_PANELS:
        raise ValueError(f"A gallery holds 1 to {MAX_PANELS} q maps.")
    if count <= 4:
        return 1, count
    return (2, 3) if count <= 6 else (3, 3)


def valid_levels(levels, *, log: bool) -> bool:
    """Finite limits, the lower below the upper, and above zero on a log scale."""
    if levels is None or len(levels) != 2:
        return False
    low, high = (float(value) for value in levels)
    return math.isfinite(low) and math.isfinite(high) and low < high and (not log or low > 0)


def gallery_levels(images: Sequence[np.ndarray], *, log: bool, screen=None) -> tuple[tuple[float, float], str]:
    """The one colour scale (intensity units) of every panel and where it is from: the limits on ``screen`` when
    they are valid, else ``COMMON_PERCENTILES`` of the finite intensities of all ``images`` together (only those
    above zero on a log scale)."""
    if valid_levels(screen, log=log):
        return (float(screen[0]), float(screen[1])), SCALE_SCREEN
    parts = []
    for image in images:
        values = np.asarray(image, dtype=float).ravel()
        values = values[np.isfinite(values)]
        parts.append(values[values > 0] if log else values)
    pooled = np.concatenate(parts) if parts else np.empty(0)
    if pooled.size == 0:
        raise ValueError(NO_INTENSITY)
    low, high = (float(value) for value in np.percentile(pooled, COMMON_PERCENTILES))
    if not low < high:  # (a flat map: its whole range, else a little around its one value)
        low, high = float(pooled.min()), float(pooled.max())
        if not low < high:
            low, high = (low / 2, low * 2) if log else (low - 0.5, low + 0.5)
    return (low, high), SCALE_COMMON


def gallery_limits(panels: Sequence[GalleryPanel]) -> tuple[tuple[float, float], tuple[float, float]]:
    """The q limits every panel shares: the union of their horizontal and their qz ranges."""
    xs = [value for panel in panels for value in panel.extent[:2]]
    zs = [value for panel in panels for value in panel.extent[2:]]
    return (min(xs), max(xs)), (min(zs), max(zs))


def exposure_spread(panels: Sequence[GalleryPanel]) -> list[float]:
    """The exposure times of the panels (s, each once) when they differ by more than ``EXPOSURE_SPREAD``; else []."""
    times = sorted({round(panel.exposure_s, 6) for panel in panels if panel.exposure_s})
    if len(times) < 2 or times[-1] <= times[0] * (1 + EXPOSURE_SPREAD):
        return []
    return times


def gallery_record(panels: Sequence[GalleryPanel], *, levels, scale: str, log: bool, colormap: str,
                   exposure_off: bool) -> dict[str, Any]:
    """What the figure shows, for its JSON record (the settings of the map are added by ``write_qmap_gallery``)."""
    (x0, x1), (z0, z1) = gallery_limits(panels)
    differ = exposure_spread(panels)
    record = {
        "figure": "q maps of several frames side by side, on one colour scale",
        "frames": [{**panel.frame, "title": panel.title, "q_range": list(panel.extent[:2]),
                    "qz_range": list(panel.extent[2:]), "exposure_time_s": panel.exposure_s} for panel in panels],
        "colour_scale": {"rule": scale, "source": SCALE_WORDS[scale], "limits": [float(levels[0]), float(levels[1])],
                         "unit": "intensity as on screen", "log": bool(log), "colormap": str(colormap)},
        "q_limits": {"horizontal": [x0, x1], "qz": [z0, z1], "axis": panels[0].x_label if panels else ""},
        "missing": "pixels without data (the missing wedge, gaps, the mask) are left blank",
    }
    if differ and exposure_off:
        record["exposure_note"] = ("the frames have different exposure times and their intensities are not divided "
                                   "by them: the colours differ by that too")
        record["exposure_times_s"] = differ
    return record


def write_qmap_gallery(figures, writer, series: Optional[SeriesMap], panels: Sequence[GalleryPanel], path: Path, *,
                       screen_levels=None, log: bool = True, colormap: str = "viridis",
                       exposure_off: bool = True) -> tuple[Path, dict]:
    """The figure at ``path`` and ``<name>.json`` beside it; returns both (the record says the scale and any
    difference of the exposure times)."""
    if not panels:
        raise ValueError("No q map to draw.")
    grid = gallery_grid(len(panels))
    levels, scale = gallery_levels([panel.image for panel in panels], log=log, screen=screen_levels)
    limits = gallery_limits(panels)
    path = Path(path)
    written = figures.write_gallery(
        [(panel.title, panel.image, panel.extent) for panel in panels], path, grid=grid, levels=levels, log_scale=log,
        colormap=colormap, limits=limits, x_label=panels[0].x_label, y_label="qz (Å⁻¹)",
    )
    record = gallery_record(panels, levels=levels, scale=scale, log=log, colormap=colormap, exposure_off=exposure_off)
    full = {**(series_record(series) if series is not None else {}), **record}
    writer.write_record(path.with_suffix(".json"), full)
    return written, record


def gallery_panels(analyze: Callable, requests: Sequence, titles: Sequence[str], frames: Sequence[dict], *,
                   cancelled: Optional[Callable[[], bool]] = None) -> Optional[list[GalleryPanel]]:
    """Each request analysed with its q map, as panels (thread-safe as ``analyze`` is); ``None`` when stopped."""
    panels = []
    for request, title, frame in zip(requests, titles, frames):
        if cancelled is not None and cancelled():
            return None
        panels.append(panel_of(analyze(request), title, frame))
    return panels


__all__ = [
    "COMMON_PERCENTILES", "GalleryPanel", "MAX_PANELS", "SCALE_COMMON", "SCALE_SCREEN", "SCALE_WORDS",
    "exposure_spread", "gallery_grid", "gallery_levels", "gallery_limits", "gallery_panels", "gallery_record",
    "panel_of", "valid_levels", "write_qmap_gallery",
]
