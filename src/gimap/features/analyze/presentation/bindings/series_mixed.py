"""Rows of a Series map that are not alike: frames at other incidence angles, frames of other exposure times.

A run that switches between incidence angles gives frames whose cut at the same detector rows is another exit
angle: the map holds one angle (``application/series_angles.py``) and keeps the other rows aside
(``_series_aside``); the αi list beside the sentence above the map shows another angle, or every row. Every redraw
sorts the rows again (``_series_split_angles``), so frames written while watching join the map of their angle: the
split before is kept and the rows that arrived are added to it (``application.series_angles.AngleSplit``).

Rows of different exposure times, with the intensity not divided by the exposure, differ by their exposure alone:
a note under the sentence says so, and its link turns on the exposure from the file header and builds the map again.
A background frame subtracted with the one entered scale 1 from frames of different exposure times is too much for
some and too little for others: the note says so too, and its link scales it by each frame's dose (Auto).
A beam monitor of the file headers that changes by more than 10 % over the rows, with the frames not divided by a
monitor, would read as a change of the sample: the note says so, and its link divides by that header value.
"""

from __future__ import annotations

from operator import is_

from PyQt5.QtCore import QSignalBlocker

from src.gimap.app.presentation.i18n import tr, trf

from ...application.live_rows import row_identity
from ...application.series_angles import ALL, AngleSplit, same_incidence
from ...application.series_monitor import header_monitor_spread
from .normalisation import HEADER_ITEM

ANGLE_ITEM = "αi {angle}° · {n} frames"
ALL_ITEM = "All angles · {n} frames"
NO_ANGLE_ITEM = "No αi · {n} frames"
ANGLE_WORDS = "αi {angle}° only ({n} frames at other angles: choose them in the αi list)"
EXPOSURE_NOTE = "These frames have different exposure times ({times} s) and their intensities are not divided by them."
EXPOSURE_LINK = "Divide by the exposure time of the file header"
EXPOSURE_HTML = '{note} <a href="exposure">{link}</a>'
BACKGROUND_NOTE = ("The background frame is subtracted with scale 1 from each of these frames of different exposure "
                   "times.")
BACKGROUND_LINK = "Scale it by each frame's exposure"
BACKGROUND_HTML = '{note} <a href="background">{link}</a>'
MONITOR_NOTE = ("The beam monitor {name} of the file headers changes by {spread} % over these frames ({low}–{high}) "
                "and the intensities are not divided by it: a change of the beam would look like a change of the "
                "sample.")
MONITOR_LINK = "Divide by {name} of the file header"
MONITOR_HTML = '{note} <a href="monitor">{link}</a>'
COUNTER_NOTE = ("The beam monitor {name} of the file headers counts over each exposure, and its rate changes by "
                "{spread} % over these frames ({low}–{high} per s): the beam changed. Divide the frames by {name} in "
                "place of the exposure time, not by both.")
COUNTER_LINK = "Divide by {name} in place of the exposure time"


class SeriesMixedMixin:
    """Needs ``series_angle_combo``, ``series_exposure_label``, ``exposure_combo``, ``_series_rows``, ``_series_row``,
    ``_series_built``, ``view_model``, ``build_series_map`` and ``_normalisation_changed``."""

    def _connect_series_mixed(self) -> None:
        self._series_forget_angles()
        self.series_angle_combo.activated.connect(self._series_angle_chosen)
        self.series_exposure_label.linkActivated.connect(self._series_note_link)

    def _series_forget_angles(self) -> None:
        """A new map: no rows aside, its angle chosen afresh."""
        self._series_aside: list = []
        self._series_angle_choice = None
        """``None``: the angle of most rows (``default_incidence``); else ``ALL`` or the angle chosen in the list."""
        self._series_angle_shown = ALL
        self._series_angles_kept = None
        self.series_angle_combo.hide()
        self.series_exposure_label.hide()

    # -- one angle per map ---------------------------------------------------------------------------------------

    def _series_split_angles(self) -> None:
        """Before the map is drawn: the rows of its angle in ``_series_rows`` (the row picked stays picked; one at
        another angle gives way to the last row of the map), the others in ``_series_aside``."""
        rows = self._series_rows
        picked = row_identity(rows[self._series_row]) if 0 <= self._series_row < len(rows) else None
        kept = getattr(self, "_series_angles_kept", None)
        if kept is None:
            kept = self._series_angles_kept = AngleSplit()
        split = kept.split(rows, getattr(self, "_series_aside", []), self._series_built.get("numbers"),
                           self._series_angle_choice)
        self._series_rows, self._series_aside, self._series_angle_shown = split.kept, split.aside, split.angle
        self._series_row = split.places.get(picked, max(0, len(split.kept) - 1))
        self._series_built["incidence"] = split.line
        self._series_fill_angles(split.groups, split.rows)

    def _series_fill_angles(self, groups, rows: int) -> None:
        """The αi list: ``groups`` (``incidence_groups`` of every row), ``rows`` of all angles."""
        self._series_angle_items = (groups, rows)  # (written again after a switch of the language)
        combo = self.series_angle_combo
        with QSignalBlocker(combo):
            combo.clear()
            for angle, count in groups:
                text = (trf(NO_ANGLE_ITEM, n=count) if angle is None
                        else trf(ANGLE_ITEM, angle=f"{angle:.3g}", n=count))
                combo.addItem(text, angle)
            combo.addItem(trf(ALL_ITEM, n=rows), ALL)
            shown = self._series_angle_shown
            index = next((i for i in range(combo.count()) if (combo.itemData(i) == ALL) == (shown == ALL)
                          and (shown == ALL or same_incidence(combo.itemData(i), shown))), combo.count() - 1)
            combo.setCurrentIndex(index)
        combo.setVisible(len(groups) > 1)

    def _series_angles_language(self) -> None:
        """The αi list in the interface language (its items are composed: the switch does not translate them)."""
        kept = getattr(self, "_series_angle_items", None)
        if kept is not None:
            self._series_fill_angles(*kept)

    def _series_angle_chosen(self, index: int) -> None:
        """Another angle in the αi list: its map (the stages and traces of its rows)."""
        self._series_angle_choice = self.series_angle_combo.itemData(index)
        if self._series_map is None:
            return
        self._series_row = -1  # (the last row of the angle's map)
        self._clear_stages()
        self._show_series_map(keep_view=False, keep_q=True)
        self._find_stages()

    def _series_angle_words(self) -> str:
        """Said in the sentence above a map of one angle."""
        angle, aside = self._series_angle_shown, getattr(self, "_series_aside", [])
        if angle == ALL or angle is None or not aside:
            return ""
        return trf(ANGLE_WORDS, angle=f"{angle:.3g}", n=len(aside))

    # -- exposure times ------------------------------------------------------------------------------------------

    def _series_check_exposures(self) -> None:
        """A note when the rows were measured with different exposure times and the intensity is not divided by
        them (the exposure of the normalisation is off)."""
        label = self.series_exposure_label
        times = sorted(self._series_exposures())
        corrections = self.view_model.state.corrections
        notes = []
        norm = corrections.normalisation
        counted = norm.monitor == "header" and norm.monitor_key and header_monitor_spread(
            (row[3] for row in self._series_rows), limit=-1.0, name=norm.monitor_key)
        counted = bool(counted and counted.per_second)  # (divided by a monitor that counts over each exposure)
        if len(times) >= 2 and corrections.normalisation.exposure == "off" and not counted:
            listed = ", ".join(f"{value:g}" for value in times[:4]) + (" …" if len(times) > 4 else "")
            notes.append(trf(EXPOSURE_HTML, note=trf(EXPOSURE_NOTE, times=listed), link=tr(EXPOSURE_LINK)))
        if (len(times) >= 2 and corrections.background_path and not corrections.background_scale_auto
                and corrections.background_scale == 1.0):
            notes.append(trf(BACKGROUND_HTML, note=tr(BACKGROUND_NOTE), link=tr(BACKGROUND_LINK)))
        spread = self._series_monitor_spread() if corrections.normalisation.monitor == "off" else None
        if spread is not None:
            values = dict(name=spread.name, spread=f"{100 * spread.spread:.0f}", low=f"{spread.low:.4g}",
                          high=f"{spread.high:.4g}")
            note, link = (COUNTER_NOTE, COUNTER_LINK) if spread.per_second else (MONITOR_NOTE, MONITOR_LINK)
            notes.append(trf(MONITOR_HTML, note=trf(note, **values), link=trf(link, name=spread.name)))
        label.setText(" ".join(str(note) for note in notes))
        label.setVisible(bool(notes))

    def _series_exposures(self) -> set:
        """The exposure times of the rows; those of the rows checked before kept, while they are the same rows (a live
        map checks at every drawing: 40 ms of the window at 20 000 rows)."""
        rows = self._series_rows
        kept = getattr(self, "_series_exposures_kept", None)
        if kept is not None and len(rows) >= len(kept[0]) and all(map(is_, rows, kept[0])):
            seen, times = kept[0], set(kept[1])
        else:
            seen, times = [], set()
        times |= {round(float(row[3].exposure_s), 6) for row in rows[len(seen):] if getattr(row[3], "exposure_s", None)}
        self._series_exposures_kept = (list(rows), frozenset(times))
        return times

    def _series_monitor_spread(self):
        """The header monitor that changes over the rows (``header_monitor_spread``), found again only when rows
        were added or replaced."""
        rows = self._series_rows
        key = (len(rows), id(rows[0]) if rows else None, id(rows[-1]) if rows else None)
        kept = getattr(self, "_series_spread_kept", None)
        if kept is None or kept[0] != key:
            kept = self._series_spread_kept = (key, header_monitor_spread(row[3] for row in rows))
        return kept[1]

    def _series_note_link(self, link: str) -> None:
        if link == "background":
            self.series_scale_background()
        elif link == "monitor":
            self.series_divide_by_monitor()
        else:
            self.series_divide_by_exposure()

    def series_divide_by_monitor(self) -> None:
        """Mask & corrections ▸ Normalisation ▸ Monitor: the header value that changes over the rows, and the map
        built again with it. A monitor that counts over each exposure replaces the exposure time (dividing by both
        would divide by the exposure twice)."""
        spread = self._series_monitor_spread()
        index = -1 if spread is None else self.monitor_combo.findData(HEADER_ITEM + spread.name)
        if index < 0:
            return
        self.monitor_combo.setCurrentIndex(index)
        if spread.per_second:
            with QSignalBlocker(self.exposure_combo):
                self.exposure_combo.setCurrentIndex(max(0, self.exposure_combo.findData("off")))
        self._normalisation_changed()
        self._series_check_exposures()
        if self._series_map is not None and not self.batch_running():
            self.build_series_map()

    def series_divide_by_exposure(self) -> None:
        """Mask & corrections ▸ Normalisation ▸ Exposure: from the file header, and the map built again with it."""
        index = self.exposure_combo.findData("header")
        if index < 0:
            return
        self.exposure_combo.setCurrentIndex(index)
        self._normalisation_changed()
        self._series_check_exposures()  # a note that still applies stays
        if self._series_map is not None and not self.batch_running():
            self.build_series_map()

    def series_scale_background(self) -> None:
        """Corrections ▸ Auto beside the background's Scale: each frame's dose ratio, and the map built again with it."""
        with QSignalBlocker(self.background_scale_auto):
            self.background_scale_auto.setChecked(True)
        self._background_changed()
        self._series_check_exposures()  # a note that still applies stays
        if self._series_map is not None and not self.batch_running():
            self.build_series_map()


__all__ = ["SeriesMixedMixin"]
