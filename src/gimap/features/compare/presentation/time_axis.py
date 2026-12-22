"""Compare's time axis: the change plot against the time since each series' first frame — from the frames' own time
(Analyze's map, a results database) or, for a series without one, from seconds per frame entered once."""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np
from PyQt5.QtCore import QSignalBlocker
from PyQt5.QtWidgets import QInputDialog

from src.gimap.app.presentation.i18n import tr, trf

TIME = "time"
SECONDS_TITLE = "Seconds per Frame"
SECONDS_QUESTION = "{name} has no time in its frames. Seconds from one frame to the next:"
SECONDS_NONE = "No seconds per frame were entered for {name}: the axis stays as it was."
ENTERED = "entered: {seconds} s per frame"
"""``SeriesData.time_from`` of a series timed by seconds per frame typed in Compare (in its exports and record)."""
TIMED_BY_HAND = "Time of {names}: from the seconds per frame you entered."
BACK_TO_FRAMES = "Back to frames: {names} has no time. Choose Time (s) to enter its seconds per frame."


class CompareTimeMixin:
    """Needs ``x_axis_combo``, ``series``, ``_compared``, ``comparison``, ``_shown``, ``_status`` and
    ``_draw_change``."""

    _x_key = "frame"
    _back_to_frames = ""
    """The series without time that sent the axis back to frames at the last comparison (``_time_notice``)."""

    def _times(self, index: int) -> Optional[np.ndarray]:
        """Seconds since the first frame of compared series ``index``, one per frame (NaN: not known), or ``None``."""
        if not 0 <= index < len(self._compared) or self._compared[index].times is None:
            return None
        return np.asarray(self._compared[index].times, dtype=float)

    def _untimed(self) -> list[int]:
        """Compared series without a time (a sample, one curve, needs none: it is a level on the change plot)."""
        return [index for index in range(len(self._compared))
                if self._times(index) is None and self._compared[index].rows > 1]

    def _x_axis_chosen(self) -> None:
        key = self.x_axis_combo.currentData() or "frame"
        if key == TIME and self.comparison is not None and not self._ask_seconds():
            self._set_x_axis(self._x_key)  # cancelled: the axis it had
            return
        self._x_key = key
        self._draw_change()

    def _ask_seconds(self) -> bool:
        """Seconds per frame for every compared series without a time; ``False`` when one question is cancelled.
        The answer becomes the series' own time (in the tables, the record and the project): the same new series
        replaces the old one in the page's list and in the comparison's, so nothing is compared again."""
        asked = []
        for index in self._untimed():
            item = self._compared[index]
            seconds, accepted = QInputDialog.getDouble(self, tr(SECONDS_TITLE),
                                                       trf(SECONDS_QUESTION, name=self._shown(index)), 0.0, 0.0,
                                                       1.0e6, 3)  # (no step offered: a guess gives rates wrong)
            if accepted and seconds <= 0:
                self._status(lambda name=self._shown(index): trf(SECONDS_NONE, name=name))
            if not accepted or seconds <= 0:
                return False
            timed = replace(item, times=tuple(np.arange(item.image.shape[0], dtype=float) * float(seconds)),
                            time_from=ENTERED.format(seconds=f"{float(seconds):g}"))
            for place, other in enumerate(self.series):
                if other is item:
                    self.series[place] = timed
            self._compared[index] = timed
            asked.append(self._shown(index))
        if asked:
            self._status(lambda names=", ".join(asked): trf(TIMED_BY_HAND, names=names))
        return True

    def _set_x_axis(self, key: str) -> None:
        with QSignalBlocker(self.x_axis_combo):
            self.x_axis_combo.setCurrentIndex(max(0, self.x_axis_combo.findData(key)))
        self._x_key = key
        self._draw_change()

    def _keep_time_axis(self) -> None:
        """After a new comparison on the time axis: back to frames when a series added since has no time."""
        self._back_to_frames = ""
        if (self.x_axis_combo.currentData() or "frame") != TIME:
            return
        missing = [self._shown(index) for index in self._untimed()]
        if missing:
            self._back_to_frames = ", ".join(missing)
            self._set_x_axis("frame")

    def _time_notice(self) -> str:
        """Said after “… series compared.” when the axis went back to frames."""
        return trf(BACK_TO_FRAMES, names=self._back_to_frames) if self._back_to_frames else ""


def time_entry(item) -> dict:
    """What a project keeps of a series' time."""
    times = getattr(item, "times", None)
    if times is None:
        return {}
    return {"times": [float(value) if np.isfinite(value) else None for value in times],
            "time_from": str(getattr(item, "time_from", "") or "")}


def times_from_entry(entry: dict) -> dict:
    """``times`` and ``time_from`` of a series as a project saved them (``{}`` when it kept none)."""
    values = entry.get("times")
    if not isinstance(values, list) or not values:
        return {}
    return {"times": tuple(float("nan") if value is None else float(value) for value in values),
            "time_from": str(entry.get("time_from") or "")}


__all__ = ["CompareTimeMixin", "ENTERED", "TIME", "time_entry", "times_from_entry"]
