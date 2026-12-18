"""The frames of a part of the run, handed on from the Series map (User Manual 5.6).

Zoomed in on some rows of the map (a transition seen on a preview), the line above the map offers them: *build them
with every frame* (Options ▸ Frames set to them, Keep all, no preview) or *Batch Export them…* (the dialog limited to
them). A map built from a part of the list says so, with **All frames** to go back to the whole run. The frame
numbers stay those of the list.
"""

from __future__ import annotations

import math
from typing import Optional

from PyQt5.QtCore import QSignalBlocker, QTimer

from src.gimap.app.presentation.i18n import trf

RANGE_VIEW = ("Frames {first}–{last} in view: <a href=\"build\">build them with every frame</a> · "
              "<a href=\"batch\">Batch Export them…</a>")
RANGE_SET = "Frames {first}–{last} of the list only. <a href=\"all\">All frames</a>"
RANGE_SET_FROM = "Frames {first} to the last of the list only. <a href=\"all\">All frames</a>"


class SeriesRangeMixin:
    """Needs ``series_range_label``, ``series_map_view``, ``series_first_spin``, ``series_last_spin``, ``series_step_spin``,
    ``build_series_map``, ``batch_export_dialog`` and ``_series_built``."""

    def _connect_series_range(self) -> None:
        self._series_range_timer = QTimer(self)
        self._series_range_timer.setSingleShot(True)
        self._series_range_timer.setInterval(250)  # (said once the zoom rests)
        self._series_range_timer.timeout.connect(self._series_show_range)
        self.series_map_view.view_box.sigYRangeChanged.connect(lambda *_args: self._series_range_timer.start())
        self.series_range_label.linkActivated.connect(self._series_range_link)

    def _series_rows_in_view(self) -> Optional[tuple[int, int]]:
        """``(first row, last row)`` whose middles the map shows, when that is fewer than all rows and two or more;
        else ``None``."""
        series = getattr(self, "_series_map", None)
        if series is None or series.rows < 3:
            return None
        low, high = self.series_map_view.view_box.viewRange()[1]
        first = max(0, int(math.ceil(low - 0.5)))
        last = min(series.rows - 1, int(math.floor(high - 0.5)))
        if last - first < 1 or (first == 0 and last == series.rows - 1):
            return None
        return first, last

    def _series_frames_of_rows(self, first: int, last: int) -> tuple[int, int]:
        """The frame numbers of the list from the first frame of row ``first`` to the last of row ``last`` (a row
        of a sum holds several)."""
        series = self._series_map
        end = series.number(last)
        if len(series.facts) == series.rows:
            end += max(1, int(getattr(series.facts[last], "summed", 1) or 1)) - 1
        return int(series.number(first)), int(end)

    def _series_show_range(self) -> None:
        """The line above the map: the frames in view and what to do with them, or the part of the list the map
        is built from."""
        label = self.series_range_label
        series = getattr(self, "_series_map", None)
        if series is None or getattr(self, "_batch_live", False):
            label.hide()
            return
        rows = self._series_rows_in_view()
        built = getattr(self, "_series_built", None) or {}
        first, last = int(built.get("first") or 1), int(built.get("last") or 0)
        if rows is not None:
            self._series_range_frames = self._series_frames_of_rows(*rows)
            label.setText(trf(RANGE_VIEW, first=self._series_range_frames[0], last=self._series_range_frames[1]))
        elif first > 1 or last:
            self._series_range_frames = None
            label.setText(trf(RANGE_SET, first=first, last=last) if last else trf(RANGE_SET_FROM, first=first))
        else:
            label.hide()
            return
        label.show()

    def _series_range_link(self, link: str) -> None:
        frames = getattr(self, "_series_range_frames", None)
        if link == "all":
            self._series_set_range(1, 0)
            self._series_every_frame = False  # (the whole run: a long one previewed again)
            self.build_series_map()
        elif link == "build" and frames is not None:
            self._series_set_range(*frames)
            if self.series_step_spin.value() != 1:  # (every frame: not Keep 1 in n)
                self.series_step_spin.setValue(1)
            self._series_every_frame = True
            self.build_series_map()
        elif link == "batch" and frames is not None:
            self.batch_export_dialog(frames=frames)

    def _series_set_range(self, first: int, last: int) -> None:
        """Options ▸ Frames set to ``first``–``last`` (0: to the last), said under the buttons."""
        for spin, value in ((self.series_first_spin, first), (self.series_last_spin, last)):
            with QSignalBlocker(spin):
                spin.setValue(int(value))
        self._series_range_changed()

    def _series_batch_range(self) -> Optional[tuple[int, int]]:
        """The frames of Options ▸ Frames when they are not every frame (Batch Export… of the Series tab takes them),
        else ``None``."""
        first, last = int(self.series_first_spin.value()), int(self.series_last_spin.value())
        return (first, last) if first > 1 or last else None


__all__ = ["RANGE_SET", "RANGE_SET_FROM", "RANGE_VIEW", "SeriesRangeMixin"]
