"""The substrate and the options of the analysis: shown, changed, remembered.

Changing analysis parameters restarts the run after typing stops. A new record destination keeps the current run.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from pathlib import Path

from PyQt5.QtCore import QSignalBlocker, Qt, QTimer
from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.components.spin_input import replace_placeholder_on_click
from src.gimap.app.presentation.i18n import tr, trf

from ..application.models import RunSettings
from ..application.record_keeper import FOLDER, default_folder
from .texts import message_text

PREFERENCES_KEY = "spray_page"
DELAY_MS = 700
"""Quiet time after a change before the run is analysed again."""
REMEMBERED = ("substrate", "film_nm", "film_percent", "sum_seconds", "context_seconds", "fit", "record", "record_folder")
"""Options kept for the next run; the mask and the number of bare frames belong to one run."""


class OptionsMixin:
    """Needs ``settings``, ``preferences``, ``service`` and the widgets of the view."""

    def _init_options(self) -> None:
        saved = self.preferences.get(PREFERENCES_KEY) if self.preferences is not None else None
        if isinstance(saved, dict):
            self.settings = self.settings.with_values({key: saved.get(key) for key in REMEMBERED})
            last = saved.get("folder")
            self._last_folder = last if isinstance(last, str) else ""
        replace_placeholder_on_click(self.sum_spin, self.context_spin, first_click=True)
        self._options_timer = QTimer(self)
        self._options_timer.setSingleShot(True)
        self._options_timer.setInterval(DELAY_MS)
        self._options_timer.timeout.connect(self._use_options)
        self._show_options()
        self.options_button.toggled.connect(self._fold_options)
        self.substrate_control.activated.connect(
            lambda _index: self.change(substrate=self.substrate_control.currentData()))
        self.bare_spin.valueChanged.connect(lambda value: self.change(bare_frames=value))
        self.film_spin.valueChanged.connect(lambda value: self.change(film_nm=value))
        self.share_spin.valueChanged.connect(lambda value: self.change(film_percent=value))
        self.sum_spin.valueChanged.connect(lambda value: self.change(sum_seconds=value))
        self.context_spin.valueChanged.connect(lambda value: self.change(context_seconds=value))
        self.fit_check.toggled.connect(lambda on: self.change(fit=on))
        self.record_check.toggled.connect(lambda on: self.change(record=on))
        self.mask_button.clicked.connect(lambda: self.choose_mask())
        self.mask_clear.clicked.connect(lambda: self.change(mask=""))
        self.record_button.clicked.connect(lambda: self.choose_record_folder())
        self.record_clear.clicked.connect(lambda: self._set_record_folder(""))
        self.network_button.clicked.connect(lambda: self.install_network())

    def _fold_options(self, shown: bool) -> None:
        self.options_card.setVisible(shown)
        self.options_button.setArrowType(Qt.DownArrow if shown else Qt.RightArrow)

    def change(self, **values) -> None:
        """Use other options from now on."""
        changed = self.settings.with_values({**asdict(self.settings), **values})
        if changed == self.settings:
            return
        self.settings = changed
        self._show_options()
        self.remember_options()
        self._options_timer.start()

    def _use_options(self) -> None:
        if not self._disposed:
            self.settings_changed()

    def choose_substrate(self, key: str) -> None:
        """Set the substrate without analysing again (the caller opens a run)."""
        self.settings = replace(self.settings, substrate=key)
        self._show_options()

    def remember_options(self) -> None:
        if self.preferences is not None:
            values = asdict(self.settings)
            self.preferences.set(PREFERENCES_KEY, {**{key: values[key] for key in REMEMBERED},
                                                   "folder": self._last_folder})

    def _show_options(self) -> None:
        settings: RunSettings = self.settings
        pairs = ((self.bare_spin, settings.bare_frames), (self.sum_spin, settings.sum_seconds),
                 (self.context_spin, settings.context_seconds), (self.film_spin, settings.film_nm),
                 (self.share_spin, settings.film_percent))
        for spin, value in pairs:
            with QSignalBlocker(spin):
                spin.setValue(value)
        for check, on in ((self.fit_check, settings.fit), (self.record_check, settings.record)):
            with QSignalBlocker(check):
                check.setChecked(on)
        self.substrate_control.setCurrentIndex(self.substrate_control.findData(settings.substrate))
        for widget in self.film_rows:
            widget.setVisible(settings.substrate == "cnf")

    def refresh_options(self) -> None:
        """The paths and the buttons beside them."""
        settings = self.settings
        self.mask_label.setText(Path(settings.mask).name if settings.mask else tr("None"))
        self.mask_label.setToolTip(settings.mask)
        self.mask_clear.setEnabled(bool(settings.mask))
        folder = default_folder(self.folder, settings.record_folder) if self.folder or settings.record_folder else None
        self.record_label.setText(Path(settings.record_folder).name if settings.record_folder
                                  else trf("{name}, in the run's folder", name=FOLDER))
        self.record_label.setToolTip("" if folder is None else str(folder))
        for widget in (self.record_label, self.record_button):
            widget.setEnabled(settings.record)
        self.record_clear.setEnabled(settings.record and bool(settings.record_folder))

    def choose_mask(self, path: str = "") -> None:
        path = path or QFileDialog.getOpenFileName(
            self, tr("Choose a Mask"), self.settings.mask or self.folder,
            tr("Masks (*.npy *.edf *.tif *.tiff *.msk)"))[0]
        if path:
            self.change(mask=path)

    def save_record_copy(self) -> None:
        analysis = self.analysis
        if analysis is None or not analysis.stopped or analysis.keeper is None:
            return
        folder = QFileDialog.getExistingDirectory(self, tr("Save a Copy of This Record…"),
                                                  self.settings.record_folder or self._last_folder)
        if not folder or self.analysis is not analysis:
            return
        try:
            saved = analysis.keeper.save_copy(Path(folder))
        except (ValueError, OSError) as exc:
            self.say(lambda reason=str(exc): trf("The record cannot be written: {reason}", reason=reason), "warning")
            return
        message = "Record copied to {folder}" if analysis.finished else "Partial record saved in {folder}"
        show_toast(self.window(), lambda: trf(message, folder=saved.name), level="ok" if analysis.finished else "info",
                   action=("Open Folder", lambda: self.open_path(saved)))

    def choose_record_folder(self, folder: str = "") -> None:
        """Another folder for the records: what could not be written yet is written there, and nothing starts again."""
        analysis = self.analysis
        folder = folder or QFileDialog.getExistingDirectory(
            self, tr("Choose a Folder for the Records"), self.settings.record_folder or self._last_folder)
        if analysis is not self.analysis:
            return
        keeper = analysis.keeper if analysis is not None else None
        if not folder:
            if keeper is not None and keeper.problem:
                self._record_problem()
            return
        self._set_record_folder(folder)

    def _set_record_folder(self, folder: str) -> None:
        analysis = self.analysis
        keeper = analysis.keeper if analysis is not None else None
        if keeper is not None:
            destination = default_folder(self.folder, folder)
            reason = keeper.move_to(destination)
            self._told_record = keeper.problem
            if keeper.problem:
                self._record_problem()
                return
            if reason:
                self.say(lambda: trf("Could not change the record folder. Keeping the previous one. {reason}",
                                     reason=reason), "warning")
                return
        self._dismiss_record_notice()
        self.settings = replace(self.settings, record_folder=folder)
        self.remember_options()
        self.refresh_run()
        if keeper is not None and analysis.stopped:
            self._tell_record()
        elif keeper is not None and keeper.folder is not None:
            saved = keeper.folder
            show_toast(self.window(), lambda: trf("Recording continues in {folder}. No restart.",
                                                 folder=saved.name), level="ok",
                       action=("Open Folder", lambda: self.open_path(saved)))

    def install_network(self, path: str = "") -> None:
        path = path or QFileDialog.getOpenFileName(self, tr("Install a Network"), "", tr("Networks (*.npz)"))[0]
        if not path:
            return
        try:
            info = self.service.install_network(path)
        except (OSError, ValueError) as error:
            self.say(lambda reason=str(error): message_text(reason), "error")
            return
        self._network = ()
        show_toast(self.window(), lambda: trf("Network {name} installed", name=info.name), level="ok")
        if info.substrate == self.settings.substrate:
            self.settings_changed()


__all__ = ["DELAY_MS", "OptionsMixin", "PREFERENCES_KEY"]
