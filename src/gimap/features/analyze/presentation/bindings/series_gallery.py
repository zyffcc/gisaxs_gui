"""Series ▸ Export ▸ Shown Frames as q Maps…: the q maps of the frames shown on the frame plot (those pinned and
the one picked) side by side on one colour scale, as one figure with a JSON record (``application/qmap_gallery.py``).

The frames are analysed again with the settings of the map, in the background; the menu entry stops it while it
runs. A map built with other settings than those in force is built again first, so that the q maps are of the same
frames, made the same way, as the curves beside them.
"""

from __future__ import annotations

from pathlib import Path
from threading import Event
from typing import Optional

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.figures import FIGURE_FILE_FILTER

from ..series_texts import STALE_SETTINGS
from ..texts import message_text
from .series_mixed import EXPOSURE_NOTE

GALLERY_ACTION = "Shown Frames as q Maps…"
GALLERY_STOP = "Stop Drawing the q Maps"
GALLERY_TITLE = "Export the q Maps of the Shown Frames"
GALLERY_BUSY = "Drawing the q maps of {n} frames …"
GALLERY_STOPPED = "The q maps were not drawn (stopped)."
GALLERY_FAILED = "Could not draw the q maps: {error}"
GALLERY_SAVED = "Saved {name}: one colour scale, {scale}"
GALLERY_SCALES = {"screen": "the q-map limits on screen", "common": "1–99.7 % of every panel's intensities"}
GALLERY_OUTSIDE = "Frame {n} is no longer among the frames to analyse (Options ▸ Frames): build the map again."


class SeriesGalleryMixin:
    """Needs the Series widgets, ``series_shown_rows`` and ``_series_pin_name`` (``series_pins.py``), ``view_model``,
    ``tasks``, ``detector_view``, ``_scale_sources``, ``_status``, ``notify_written``, ``_series_path`` and
    ``_series_batch_range``."""

    def _connect_series_gallery(self) -> None:
        self._series_gallery_job: Optional[Event] = None
        self.series_export_qmaps_action.triggered.connect(lambda: self.export_series_qmaps())

    def _series_gallery_entry(self) -> None:
        """Offered with two frames shown or more and a q map on screen; while drawing, it stops."""
        analysis = self.view_model.state.analysis
        has_map = (analysis is not None and analysis.reduction is not None
                   and analysis.reduction.reciprocal_space_map is not None)
        busy = self._series_gallery_job is not None
        action = self.series_export_qmaps_action
        action.setVisible(busy or (has_map and len(self.series_shown_rows()) > 1))
        action.setText(tr(GALLERY_STOP if busy else GALLERY_ACTION))

    def _series_gallery_screen(self):
        """The q-map limits on screen when they were fixed for the frames listed now (Levels not on Auto)."""
        view = self.detector_view
        state = view.levels.state_for("qmap")
        if state.auto or not state.fixed or self._scale_sources.get("qmap") != tuple(self.view_model.state.files):
            return None
        return float(state.fixed[0]), float(state.fixed[1])

    def _stop_series_qmaps(self) -> bool:
        """Stop the q maps being drawn (the entry again, the list cleared, the window closed); ``True`` if they were."""
        job = getattr(self, "_series_gallery_job", None)
        if job is None:
            return False
        job.set()
        self.tasks.cancel("series-qmaps")
        self._series_gallery_job = None
        return True

    def export_series_qmaps(self, path: Optional[Path] = None) -> bool:
        """Ask where, then draw the q maps in the background; ``True`` when it started. Again while it runs: stop."""
        if self._stop_series_qmaps():
            self._status(tr(GALLERY_STOPPED))
            return False
        series, rows = self._series_map, self.series_shown_rows()
        if series is None or len(rows) < 2:
            return False
        if self.view_model.series_settings_changed(self._series_built):
            self._status(tr(STALE_SETTINGS), "warning")
            return False
        frames = self._series_batch_range()  # (the frames of the Series tab: a Sum N groups from its first)
        if frames is None:
            requests = self.view_model.series_map_requests(series, rows)
        else:
            with self.view_model.only_frames(int(frames[0]), int(frames[1]) or None):
                requests = self.view_model.series_map_requests(series, rows)
        missing = next((row for row, request in zip(rows, requests) if request is None), None)
        if missing is not None:
            self._status(trf(GALLERY_OUTSIDE, n=series.number(missing)), "warning")
            return False
        path = path or self._series_path(GALLERY_TITLE, "qmaps.png", FIGURE_FILE_FILTER)
        if path is None:
            return False
        titles = [self._series_pin_name(series, row) for row in rows]
        frames = [{"file": Path(series.refs[row][0]).name, "frame_index": int(series.refs[row][1]),
                   "number": int(series.number(row))} for row in rows]
        view = self.detector_view
        options = dict(screen_levels=self._series_gallery_screen(), log=view.log_check.isChecked(),
                       colormap=view.colormap_combo.currentText(),
                       exposure_off=self.view_model.state.corrections.normalisation.exposure == "off")
        cancelled = Event()
        self._series_gallery_job = cancelled
        self._status(trf(GALLERY_BUSY, n=len(rows)))
        model = self.view_model
        self.tasks.submit(
            "series-qmaps",
            lambda: model.write_qmap_gallery(series, requests, titles, frames, Path(path), cancelled=cancelled.is_set,
                                             **options),
            on_done=lambda result: self._series_gallery_done(cancelled, result),
            on_error=lambda message, _trace: self._series_gallery_failed(cancelled, message),
        )
        return True

    def _series_gallery_done(self, job: Event, result) -> None:
        if job is not self._series_gallery_job:
            return  # stopped meanwhile (said then)
        self._series_gallery_job = None
        if result is None:
            self._status(tr(GALLERY_STOPPED))
            return
        written, record = result
        scale = tr(GALLERY_SCALES[record["colour_scale"]["rule"]])
        self.notify_written(trf(GALLERY_SAVED, name=written.name, scale=scale), written.parent)
        times = record.get("exposure_times_s")
        if times:
            listed = ", ".join(f"{value:g}" for value in times[:4]) + (" …" if len(times) > 4 else "")
            self._status(trf(EXPOSURE_NOTE, times=listed), "warning")

    def _series_gallery_failed(self, job: Event, message: str) -> None:
        if job is not self._series_gallery_job:
            return
        self._series_gallery_job = None
        self._status(trf(GALLERY_FAILED, error=message_text(message)), "error")


__all__ = ["GALLERY_ACTION", "GALLERY_STOP", "SeriesGalleryMixin"]
