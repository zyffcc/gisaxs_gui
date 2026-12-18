"""Frames pinned on the frame plot of a Series map: up to ``MAX_PINS`` frames whose curves stay beside the frame
picked, to compare a few states of a run (start, middle and end; before and after annealing) or a few films listed
together as stacked 1D curves. **Offset Curves** shifts each curve above the one before (a factor of 10 on a log
intensity axis, a step on a linear one) and says so in its name; the exports keep the measured values.

A pin belongs to a frame (its file and frame index), not to a row: a map built again, of another curve or a part of
the list, shows the pins of the frames it holds. The map marks the rows pinned by a line in the colour of their curve.
"""

from __future__ import annotations

import re
from typing import Optional

import numpy as np
from PyQt5.QtCore import Qt

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.numbers import format_number

from ...application.series_map import frame_key
from ..series_texts import FRAME_NAME

MAX_PINS = 8
"""More curves than this on one plot are no longer told apart."""
PIN_MARKS = ("pins", "Pinned frames")
PIN_FULL = "Up to {n} frames can be pinned: unpin one first."
PIN_EVERY_TOO_MANY = "Pin Every Frame pins up to {n} frames; this map has {rows}."
PINNED = "Frame {n} pinned: pick another frame (on the map, or its number after Map frame) to draw it beside."
UNPINNED = "Frame {n} unpinned."
LOG_FACTOR = 10.0
"""The factor between neighbouring curves offset on a log intensity axis (decades read off the grid)."""
_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_UNIT = re.compile(r"\(([^()]*)\)\s*$")


def pin_key(ref):
    """A frame as pins know it: its file (whatever the case of its letters) and frame index; else the ref itself."""
    try:
        return frame_key(*ref)
    except (TypeError, ValueError):
        return ref


def offset_curves(curves: list, *, log: bool) -> list[tuple[np.ndarray, str]]:
    """``curves`` (intensities, from the bottom up) shifted apart, each with the words its name gets: × 10ᵏ on a log
    axis; on a linear one + k × the largest span of a curve, so that none overlaps the next."""
    if log:
        return [(np.asarray(y, dtype=float) * LOG_FACTOR ** k, f" (× {_power(k)})" if k else "")
                for k, y in enumerate(curves)]
    spans = [float(np.nanmax(y) - np.nanmin(y)) for y in curves if np.isfinite(y).any()]
    step = max(spans, default=0.0)
    return [(np.asarray(y, dtype=float) + k * step, f" (+ {format_number(k * step)})" if k and step else "")
            for k, y in enumerate(curves)]


def _power(k: int) -> str:
    """10ᵏ as a legend says it: 10 and 100 in full, 10³ and above as a power."""
    return f"{LOG_FACTOR ** k:g}" if k < 3 else "10" + str(k).translate(_SUPERSCRIPT)


class SeriesPinsMixin:
    """Needs the Series widgets (``views/series_view.py``), ``_series_map``, ``_series_row``, ``_series_map_axis``
    and ``_status``."""

    def _connect_series_pins(self) -> None:
        self._series_pins: list = []
        """The pinned frames (``pin_key``), in the order they were pinned."""
        self._series_pin_items: list = []
        self.series_map_view.marks.add_layer(*PIN_MARKS)
        self.series_pin_button.clicked.connect(lambda _checked=False: self._series_toggle_pin())
        self.series_pin_all_action.triggered.connect(lambda: self.pin_every_series_frame())
        self.series_unpin_action.triggered.connect(lambda: self.clear_series_pins())
        self.series_offset_action.toggled.connect(lambda _on: self._series_redraw_frame())
        self.series_profile_plot.log_check.toggled.connect(
            lambda _on: self._series_redraw_frame() if self.series_offset_action.isChecked() else None)
        self.series_pin_button.menu().aboutToShow.connect(self._series_pin_menu)

    def _series_pin_menu(self) -> None:
        series = self._series_map
        self.series_pin_all_action.setEnabled(series is not None and 1 < series.rows <= MAX_PINS)
        self.series_pin_all_action.setToolTip(
            "" if series is None or series.rows <= MAX_PINS else trf(PIN_EVERY_TOO_MANY, n=MAX_PINS, rows=series.rows))
        self.series_unpin_action.setEnabled(bool(self._series_pins))

    def series_pinned_rows(self) -> list[int]:
        """The rows of the map pinned, in row order."""
        series = self._series_map
        if series is None:
            return []
        pinned = set(self._series_pins)
        return [row for row, ref in enumerate(getattr(series, "refs", ())) if pin_key(ref) in pinned]

    def series_shown_rows(self) -> list[int]:
        """The rows the frame plot shows: the pinned ones and the one picked, in row order."""
        series = self._series_map
        if series is None:
            return []
        return sorted({*self.series_pinned_rows(), int(np.clip(self._series_row, 0, series.rows - 1))})

    def _series_toggle_pin(self) -> None:
        series = self._series_map
        refs = getattr(series, "refs", ()) if series is not None else ()
        if not 0 <= self._series_row < len(refs):
            self.series_pin_button.setChecked(False)
            return
        key = pin_key(refs[self._series_row])
        held = {pin_key(ref) for ref in refs}
        self._series_pins = [pin for pin in self._series_pins if pin in held]  # (frames of other maps: let go)
        number = series.number(self._series_row)
        if key in self._series_pins:
            self._series_pins.remove(key)
            self._status(trf(UNPINNED, n=number))
        elif len(self._series_pins) >= MAX_PINS:
            self._status(trf(PIN_FULL, n=MAX_PINS), "warning")
        else:
            self._series_pins.append(key)
            self._status(trf(PINNED, n=number))  # (its curve alone until another frame is picked)
        self._series_redraw_frame()

    def pin_every_series_frame(self) -> None:
        series = self._series_map
        if series is None or not series.rows <= MAX_PINS:
            return
        self._series_pins = [pin_key(ref) for ref in series.refs]
        self._series_redraw_frame()

    def clear_series_pins(self) -> None:
        """No frame pinned (Unpin All, and the frame list cleared): no pinned curve, no line on the map."""
        self._series_pins = []
        self._series_mark_pins(None, [], [])
        self.series_profile_plot.copy_source = None  # (no shifted curves; nor a map they were of)
        self._series_redraw_frame()

    def _series_redraw_frame(self) -> None:
        if self._series_map is not None:
            self._series_pick_row(self._series_row + 0.5, move_band=False)

    def _series_draw_frame_curves(self, series, row: int, signed: bool) -> None:
        """The curve of the frame picked, with those of the frames pinned (named by the frame axis), and the map's
        marks of the pinned rows."""
        refs = getattr(series, "refs", ())
        self.series_pin_button.setChecked(0 <= row < len(refs) and pin_key(refs[row]) in self._series_pins)
        rows = self.series_shown_rows()
        plot = self.series_profile_plot
        plot.copy_source = None
        if len(rows) < 2:
            plot.set_curves([(trf(FRAME_NAME, n=series.number(row)), series.x, series.profile(row))], legend=[signed])
            self._series_mark_pins(series, [], [])
            return
        profiles = [series.profile(shown) for shown in rows]
        offset = self.series_offset_action.isChecked()
        if offset:
            shifted = offset_curves(profiles, log=plot.log_check.isChecked())
        else:
            shifted = [(profile, "") for profile in profiles]
        order = list(zip(rows, shifted))
        if offset:  # the legend from the top curve down, as the stack reads
            order.reverse()
            plot.copy_source = lambda: [(self._series_pin_name(series, shown), series.x, series.profile(shown))
                                        for shown in rows]  # Copy Data: the measured values, not the shifted ones
        curves = [(self._series_pin_name(series, shown) + said, series.x, values) for shown, (values, said) in order]
        plot.set_curves(curves, legend=[True] * len(curves))
        colours = plot.curve_colors()
        pinned = [(shown, colour) for (shown, _), colour in zip(order, colours) if shown != row]
        self._series_mark_pins(series, [shown for shown, _ in pinned], [colour for _, colour in pinned])

    def _series_pin_name(self, series, row: int) -> str:
        """“frame 4 · 85 °C”: the frame number and its value on the map's frame axis (none on an axis of frames)."""
        name = str(trf(FRAME_NAME, n=series.number(row)))
        values, title, whole = self._series_map_axis(series)
        if whole or not 0 <= row < len(values) or not np.isfinite(values[row]):
            return name
        title = tr(str(title))
        unit = _UNIT.search(title)
        value = format_number(float(values[row]))
        said = f"{value} {unit.group(1)}" if unit else f"{title} = {value}"
        return f"{name} · {said}"

    def _series_mark_pins(self, series, rows: list[int], colours: list[str]) -> None:
        """A line across the map in the middle of each pinned row, in its curve's colour."""
        import pyqtgraph as pg

        view = self.series_map_view
        for item in self._series_pin_items:
            view.marks.forget(PIN_MARKS[0], item)
            try:
                view.plot.removeItem(item)
            except RuntimeError:  # the scene is gone
                pass
        self._series_pin_items = []
        for row, colour in zip(rows, colours):
            line = pg.InfiniteLine(pos=float(row) + 0.5, angle=0, movable=False,
                                   pen=pg.mkPen(colour, width=2.0, style=Qt.DotLine))
            line.setZValue(11)
            view.plot.addItem(line, ignoreBounds=True)
            view.marks.track(PIN_MARKS[0], line, True)
            self._series_pin_items.append(line)

    def _series_pin_names(self) -> Optional[str]:
        """``_pinned`` for the file of a figure or table of several frames, else ``None``."""
        return "_pinned" if len(self.series_shown_rows()) > 1 else None


__all__ = ["LOG_FACTOR", "MAX_PINS", "PIN_FULL", "PIN_MARKS", "SeriesPinsMixin", "offset_curves", "pin_key"]
