"""A long run previewed first: Build Map on more than ``PREVIEW_ABOVE`` rows keeps about ``PREVIEW_ROWS`` of them
(1 in n, evenly), says so above the map, and offers **Build with every frame** (User Manual 5.6).

A run of thousands of frames is first seen at a glance in seconds; the frames of interest are then built in full.
Nothing is decimated without being said: the line above the map, the stages' text and every export name the preview.
A Keep 1 in n chosen in the options is never changed, nor is a watched run previewed. A monitor of the log matched to
a preview's frames is matched again to every frame once they are built (the frames between had no value).
"""

from __future__ import annotations

import math
from typing import Optional

from PyQt5.QtCore import QTimer

from src.gimap.app.presentation.i18n import tr, trf

PREVIEW_ABOVE = 300
"""A map of more rows than this is built as a preview first."""
PREVIEW_ROWS = 200
"""About so many rows a preview keeps."""

PREVIEW_LINE = ("Preview of a long run: 1 in {n} frames ({rows} of {total}). "
                "<a href=\"all\">Build with every frame</a>")
PREVIEW_LINE_SUMS = ("Preview of a long run: 1 in {n} sums ({rows} of {total}). "
                     "<a href=\"all\">Build with every sum</a>")
PREVIEW_NEXT = ("Build Map first previews this long run: 1 in {n} frames ({rows} of {total}); then Build with every "
                "frame, above the map, takes them all.")
PREVIEW_NEXT_SUMS = ("Build Map first previews this long run: 1 in {n} sums ({rows} of {total}); then Build with every "
                     "sum, above the map, takes them all.")
PREVIEW_STAGES = ("Found on 1 in {n} frames: a brief state may show as an odd frame and a short transition may lie "
                  "between the frames kept — build the range of interest with every frame before citing stage "
                  "boundaries.")
PREVIEW_STAGES_SHORT = "on 1 in {n} frames"
PREVIEW_MONITOR = ("Matched to the frames of the preview: it is matched again to every frame when they are built "
                   "(Build with every frame), and a Batch Export before leaves the others out")
PREVIEW_MONITOR_AGAIN = "Every frame is built: {column} is matched to them and the map built again."
PREVIEW_MONITOR_HELD = "The frames are built first without {column}, then divided by it: the map is built twice."
PREVIEW_MONITOR_STOPPED = ("Stopped: the map is not divided by {column}. Choose it again under Monitor once the frames "
                           "are built.")
PREVIEW_SAVED = "Saved {name} (a preview: 1 in {n} frames)"


def preview_every(rows: int, every: int, *, watched: bool, every_frame: bool) -> int:
    """The step of a preview of ``rows`` rows (1: no preview): only while Keep 1 in n is 1, the run is not watched and
    every frame was not asked for."""
    if every_frame or watched or int(every) > 1 or int(rows) <= PREVIEW_ABOVE:
        return 1
    return int(math.ceil(int(rows) / PREVIEW_ROWS))


class SeriesPreviewMixin:
    """Needs ``series_preview_label``, ``series_step_spin``, ``view_model``, ``build_series_map``, the monitor of
    ``SeriesMonitorMixin`` and ``_series_built``."""

    def _connect_series_preview(self) -> None:
        self._series_every_frame = False
        """Every frame was asked for (Build with every frame), until the list changes."""
        self._series_preview_next: Optional[dict] = None
        """The preview the build about to start makes (taken into ``_series_built``)."""
        self._series_monitor_pending: Optional[str] = None
        """A monitor of the log to match again once every frame is built."""
        self.series_preview_label.linkActivated.connect(self._series_preview_link)

    def _series_preview_step(self, rows: int, first: int, last: int) -> int:
        """1 in how many rows the next map keeps (``rows``: as many as the frames ``first``–``last`` hold): the
        preview's or the options' step. A monitor of the log matched to a preview of other frames is held until
        these are built (call before the requests of the run are made: they carry the normalisation)."""
        every = max(1, int(self.series_step_spin.value()))
        step = preview_every(rows, every, watched=bool(self.view_model.watch.active),
                             every_frame=bool(self._series_every_frame))
        self._series_preview_next = ({"every": step, "rows": len(range(0, int(rows), step)), "of": int(rows),
                                      "first": int(first), "last": int(last)} if step > 1 else None)
        return step if step > 1 else every

    def _series_preview_monitor(self) -> None:
        """Just before a map is built: a monitor of the log matched to a preview of other frames is held until these
        are built (the requests of the run carry the normalisation)."""
        table, base = self._series_monitor_table(), getattr(self, "_series_monitor_base", None)
        matched_to = (getattr(base, "built_with", None) or {}).get("preview") if base is not None else None
        if table is not None and isinstance(matched_to, dict) and matched_to != self._series_preview_next:
            self._series_preview_release_monitor(table)

    def _series_preview_may(self, rows: int) -> bool:
        """A list of about ``rows`` rows may be previewed (a cheap test before counting them in the range)."""
        return int(rows) > PREVIEW_ABOVE

    def _series_preview_words(self, rows: int, sums: bool) -> str:
        """The note under the options before a build: what Build Map will preview (empty: no preview)."""
        step = preview_every(rows, max(1, int(self.series_step_spin.value())),
                             watched=bool(self.view_model.watch.active), every_frame=bool(self._series_every_frame))
        if step == 1:
            return ""
        return trf(PREVIEW_NEXT_SUMS if sums else PREVIEW_NEXT, n=step, rows=len(range(0, int(rows), step)),
                   total=int(rows))

    def build_series_every_frame(self) -> None:
        """Build with every frame: the map again without a preview's step (until the list changes)."""
        self._series_every_frame = True
        self.build_series_map()

    def _series_preview_link(self, link: str) -> None:
        if link == "all":
            self.build_series_every_frame()

    def _series_preview_forget(self) -> None:
        """The list changed: the next long map is previewed again."""
        self._series_every_frame = False

    def _series_preview(self) -> Optional[dict]:
        """``{"every", "rows", "of"}`` of the map shown when it is a preview, else ``None``."""
        if getattr(self, "_series_map", None) is None:
            return None
        preview = (getattr(self, "_series_built", None) or {}).get("preview")
        return preview if isinstance(preview, dict) else None

    def _series_show_preview(self) -> None:
        """The line above the map while it is a preview."""
        preview, label = self._series_preview(), self.series_preview_label
        if preview is None or getattr(self, "_batch_live", False):
            label.hide()
            return
        sums = any(int(getattr(fact, "group", 1) or 1) > 1 for fact in self._series_map.facts)
        label.setText(trf(PREVIEW_LINE_SUMS if sums else PREVIEW_LINE, n=preview["every"], rows=preview["rows"],
                          total=preview["of"]))
        label.show()

    def _series_preview_stages(self, short: bool = False) -> str:
        """What the stages' text adds on a preview (empty: not a preview)."""
        preview = self._series_preview()
        if preview is None:
            return ""
        return trf(PREVIEW_STAGES_SHORT if short else PREVIEW_STAGES, n=preview["every"])

    # -- a monitor of the log matched to a preview ---------------------------------------------------------

    def _series_preview_monitor_note(self, base) -> list:
        """The note under the monitor while it was matched to a preview's frames."""
        built = getattr(base, "built_with", None) or {}
        return [(PREVIEW_MONITOR, {})] if isinstance(built.get("preview"), dict) else []

    def _series_preview_release_monitor(self, table) -> None:
        """Other frames than a preview's are to be built while the monitor was matched to that preview's: they are
        built undivided, the monitor matched to them afterwards (``_series_preview_finished``)."""
        self._series_monitor_pending = table.column
        self.view_model.set_log_monitor(None)
        self._sync_normalisation_widgets()
        self._series_show_monitor_choice()
        self._series_say_monitor()
        self._status(trf(PREVIEW_MONITOR_HELD, column=table.column), "info")

    def _series_preview_finished(self) -> None:
        """A map is built: a monitor held for it is matched to its frames, and the map built again."""
        column, self._series_monitor_pending = self._series_monitor_pending, None
        series = getattr(self, "_series_map", None)
        if column is not None and getattr(self, "_batch_stopping", False):  # stopped: not built again, and said
            self._status(trf(PREVIEW_MONITOR_STOPPED, column=column), "warning")
            return
        if column is None or series is None or self._series_log is None or column not in self._series_log.quantities:
            return

        def again() -> None:
            if self.batch_running() or self._series_map is not series:
                return
            self._status(trf(PREVIEW_MONITOR_AGAIN, column=column), "info")
            self._series_match_monitor(series, column)

        QTimer.singleShot(0, again)  # (after the batch that built the map has ended)


__all__ = ["PREVIEW_ABOVE", "PREVIEW_LINE", "PREVIEW_LINE_SUMS", "PREVIEW_MONITOR", "PREVIEW_MONITOR_AGAIN",
           "PREVIEW_MONITOR_HELD", "PREVIEW_MONITOR_STOPPED", "PREVIEW_NEXT", "PREVIEW_SAVED", "PREVIEW_NEXT_SUMS", "PREVIEW_ROWS", "PREVIEW_STAGES", "PREVIEW_STAGES_SHORT",
           "SeriesPreviewMixin", "preview_every"]
