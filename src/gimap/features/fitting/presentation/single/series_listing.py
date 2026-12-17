"""The curves of the In-situ series: choosing the folder, listing what matches, the frames to fit.

A folder is opened with Choose Folder…, by dropping it, by Analyze ▸ Send Series to Fitting or by a
project. Its curve files that match the pattern are listed in natural order; when nothing matches, the
``fit_input`` folder Analyze writes below it is taken (the person may have chosen ``gimap_analysis``), and when
there are no curves at all but detector frames, the frames are listed and each is cut as in Analyze
(``series_frames``; a pattern such as ``*.cbf`` asks for them directly). The
frames to fit are first … last, every n-th. Fits that were not saved are asked about before another list
takes their place; listing the same curves again (the pattern field merely lost the focus) changes nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtWidgets import QFileDialog, QListWidgetItem

from src.gimap.app.presentation.i18n import tr, trf

from ...application.series_fit import file_name
from ..views.fit_series_view import FOLDER_HINT, NO_FOLDER
from .series_frames import FRAMES_LISTED
from .series_text import FIT_INPUT_FOLDER, series_name, short_names

CURVES_HINT = FOLDER_HINT
"""Which folders the series takes: the tooltip of Choose Folder… (no longer a line of the Curves step)."""


class FitSeriesListingMixin:
    """Needs the series page: ``view_model``, ``running``, ``fits``, the widgets of the Curves step,
    ``_may_drop_results()``, ``_forget_halves()``, ``_probe_signed()``, ``_forget_stages()``, ``_mark_stages()``,
    ``refresh()``."""

    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Folder of the Curves"), self.folder or str(self._remembered("folder") or ""))
        if folder:
            self.open_series(folder)

    def open_series(self, folder, pattern: Optional[str] = None) -> bool:
        """List the curves of ``folder`` (Choose Folder…, a dropped folder, Analyze ▸ Send Series to Fitting)."""
        return self._open(folder, pattern, ask=True)

    def _open(self, folder, pattern: Optional[str] = None, *, ask: bool) -> bool:
        """``ask``: results that were not saved are asked about first (not when a project opens)."""
        if self.running:
            self._status(tr("Stop the running series first."), "warning")
            return False
        if ask and not self._may_drop_results():
            return False
        self._restore_listing = None
        self._clear_imported_sources()
        self.folder = str(folder)
        if pattern:
            self.pattern_edit.setText(pattern)
        self._forget_halves()  # a series opened anew: what was chosen for the one before is not its choice
        self._show_folder()
        return self._list_curves(again=True)

    def _folder_name(self) -> str:
        """What the series is called where the whole path has no room (``series_text.series_name``): in the
        status line and the titles of the trend (shown and saved). The whole path is on the chip."""
        return tr("Imported curves") if self.imported_mode() else series_name(self.folder)

    def _show_folder(self) -> None:
        if self.imported_mode():
            self._show_imported_sources()
            return
        parts = Path(self.folder).parts
        self.folder_chip.setText(self.folder if len(parts) <= 4 else str(Path("…", *parts[-3:])))
        self.folder_chip.setToolTip(self.folder)
        self._remember(folder=self.folder, pattern=self.pattern_edit.text())

    def _list_curves(self, *, again: bool = False) -> bool:
        """Start background discovery; True means the request was accepted."""
        if not self.folder or self.running or self._asking:
            return False
        return self._begin_listing(again)

    def _accept_listing(self, result, read, *, again, recursive, unit):
        paths, pattern, below, self._below, items = result
        if not again and paths and paths == self.paths:  # the same curves (the field only lost the focus): nothing changes
            self._listing = (self.pattern_edit.text(), self.subfolders_check.isChecked())
            self._say_listed()  # (not “Listing and previewing …” any longer)
            return bool(self.paths)
        if not again and not self._may_drop_results():  # the fits stay, and with them the curves as they are listed
            self.pattern_edit.setText(self._listing[0])
            self.subfolders_check.blockSignals(True)
            self.subfolders_check.setChecked(self._listing[1])
            self.subfolders_check.blockSignals(False)
            self._say_listed()
            return bool(self.paths)
        self.pattern_edit.setText(pattern)
        self._frame_items = items
        if below is not None:  # the folder Analyze wrote the curves into becomes the folder of the series
            self.folder = str(below)
            self._show_folder()
        if paths != self.paths:
            self._forget_stages()  # those of the curves listed before (Start would leave out their odd frames)
        self.paths, self._names = paths, None
        self.fits, self._curves, self._selected, self._start_model = {}, {}, None, None
        self._preview_curves, self._unsaved, self._untouched_start = {}, False, False
        self._listing = (self.pattern_edit.text(), self.subfolders_check.isChecked())
        self._forget_halves(choice=False)  # nothing is known of these curves yet
        for spin in (self.first_spin, self.last_spin, self.every_spin):
            spin.blockSignals(True)
            spin.setRange(1, max(1, len(self.paths)))
        self.first_spin.setValue(1)
        self.last_spin.setValue(max(1, len(self.paths)))
        for spin in (self.first_spin, self.last_spin, self.every_spin):
            spin.blockSignals(False)
        for index, outcome in read:
            self._cache_preview(index, outcome, "angstrom" if self.frames_mode() else unit)
        self._frames_changed()
        self._select_first()
        self._probe_signed()  # the first frame may have lost a half, or be no curve: a look at a few more
        if not self.paths:
            self._clear_frame()  # not the first frame of the curves listed before
            if self._below:
                self.frame_plot.set_empty_text(
                    "Several folders have curves. Choose one or tick “Also in subfolders”.")
                self._status(lambda places=self._below: trf(
                    "No curves here, but in {places}: choose one of them, or tick “Also in subfolders”.", places=places), "warning")
            else:
                self.frame_plot.set_empty_text(
                    "No matching files. Use Import Curves… to pick files, or change Files to match their names "
                    "(e.g. sample_*.dat) and press Enter.")
                self._status(lambda pattern=self.pattern_edit.text(), folder=self.folder: tr(
                    "No curves matching {pattern} in {folder}.").format(pattern=pattern, folder=folder), "warning")
        else:
            self._say_listed()
        self.refresh()  # the halves these curves were sent with (read with the first frame)
        return bool(self.paths)

    def _say_listed(self) -> None:
        """The status line once the curves are listed: how many, and where."""
        if not self.paths:
            return
        if self._below:
            self._status(lambda count=len(self.paths), place=self._below: trf(
                "{count} curves listed, in {place} of the chosen folder.", count=count, place=place))
        elif self.frames_mode():
            self._status(lambda count=len(self.paths): trf(FRAMES_LISTED, count=count))
        else:
            self._status(lambda count=len(self.paths): tr("{count} curves listed.").format(count=count))

    def _show_listing_state(self, listed, failed):
        # The rail and the chip say it (the folders it takes: Choose Folder…'s tooltip, ``CURVES_HINT``).
        if not self.paths:
            hint = tr("Choose the folder of the curves") if not self.folder else (
                tr("Listing files…") if self._listing_busy else tr("Check the folder and file pattern"))
            self.step_rail.set_state("curves", "pending", hint)
        elif failed:
            self.step_rail.set_state("curves", "warn", trf("{n} selected · {failed} unreadable", n=len(listed), failed=failed))
        else:
            self.step_rail.set_state("curves", "ok", tr("{listed} of {total} curves").format(
                listed=len(listed), total=len(self.paths)))

    def _listed(self) -> list[int]:
        """The frames to fit (indices into ``paths``): first to last, every n-th."""
        if not self.paths:
            return []
        first, last = self.first_spin.value() - 1, min(self.last_spin.value(), len(self.paths))
        return list(range(first, last, max(1, self.every_spin.value())))

    def _frames_changed(self) -> None:
        self.frame_list.blockSignals(True)
        self.frame_list.clear()
        for _index in self._listed():
            self.frame_list.addItem(QListWidgetItem())
        self._mark_stages()  # every line: its text, stage and colour
        self._keep_selection()
        self.frame_list.blockSignals(False)
        self.refresh()

    def _short_name(self, index: int) -> str:
        """The frame's file without what every listed name shares (``series_text.short_names``)."""
        if self._names is None or len(self._names) != len(self.paths):
            self._names = short_names([file_name(path, self.folder) for path in self.paths])
        return self._names[index]

    def close_series(self) -> None:
        """No folder (a project without a series opens): the curves, fits, stages and halves of before go,
        and the page is as it starts."""
        self._invalidate_loading()
        self._listing_busy = False
        self._restore_listing = None
        self._clear_imported_sources()
        self.folder, self.paths, self.fits, self.queue, self._names = "", [], {}, [], None
        self._curves, self._preview_curves, self._selected, self._start_model = {}, {}, None, None
        self._previous = self._last_done = self._drawn_with = None
        self._unsaved = self._untouched_start = False
        self._forget_halves()
        self.folder_chip.setText(tr(NO_FOLDER))
        self.folder_chip.setToolTip("")
        for spin in (self.first_spin, self.last_spin, self.every_spin):
            spin.blockSignals(True)
            spin.setRange(1, 1)
            spin.setValue(1)
            spin.blockSignals(False)
        self._clear_frame()
        self._status_text = None  # the line about the series of before is not said again
        self.status_label.setText("")
        self._forget_stages()
        self._frames_changed()  # the empty list, the steps, the empty table and trend
        self.show_step("curves")


__all__ = ["CURVES_HINT", "FIT_INPUT_FOLDER", "FitSeriesListingMixin"]
