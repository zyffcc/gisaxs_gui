"""Export Curves (Ctrl+E; the command bar, the Analyze menu and the Export step): where it writes the frame on
screen, said under the Export step's button and changed there (Change…) or in the command bar's menu.

By default the folder is ``gimap_analysis/`` next to the data, without a question; only a folder that takes no file
makes the person choose another (``write_elsewhere``). A folder the person chooses holds for the frames of the data
folder it was chosen for: a frame of another data folder exports next to its own data again, and the status line
says so once.
"""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import Optional

from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.geometry.instrument_profile import folder_key

from ...application.manual_export import save_curve_set
from ..texts import message_text
from .export_report import ExportReportMixin
from .methods_copy import MethodsCopyMixin

EXPORT_TO = "Export writes to {folder}"
EXPORT_TARGET_HTML = '{text} · <a href="change">{change}</a>'
EXPORT_BACK = "Export writes next to the data again ({folder}): the folder chosen was for the frames in {data}."
EXPORT_STEP = "Writes to {folder}"
EXPORTED_STEP = "Saved to {folder}"
"""The Export step of the rail: where Export Curves writes the frame on screen, and once it did (until the frame is
analysed again), where it saved it."""


def short_folder(path: Path) -> str:
    """A folder elsewhere by its last two names (``…/run_3/out``): the end of a long path stays readable in the
    narrow step; the whole path is in the tooltip."""
    parts = Path(path).parts
    return str(path) if len(parts) <= 3 else "…/" + "/".join(parts[-2:])


class ExportTargetMixin(ExportReportMixin, MethodsCopyMixin):  # with the automatic analysis's report and the Methods
    """Needs ``view_model``, ``export_target_label``, ``export_folder_action``, ``write_elsewhere``,
    ``notify_written``, ``_cannot_export_curves``, ``_confirm_fit_cut``, ``_status`` and ``_tell_exported``."""

    _export_choice: Optional[tuple[Path, Path]] = None
    """``(data folder, export folder)``: the folder the person chose, for the frames of that data folder."""

    def _connect_export_target(self) -> None:
        self.export_target_label.linkActivated.connect(lambda _link: self.choose_export_folder())
        self.export_folder_action.triggered.connect(self.choose_export_folder)
        self._connect_methods_copy()  # Copy Methods Text (``methods_copy.py``)
        self._show_export_target()

    def export_target(self) -> Optional[Path]:
        """The folder Export writes to for the frame on screen (``None``: no frame)."""
        path = self.view_model.current_path
        if path is None:
            return None
        chosen = self._export_choice
        if chosen is not None and folder_key(chosen[0]) == folder_key(Path(path).parent):
            return chosen[1]
        return self.view_model.default_export_dir()

    def start_folder(self) -> Optional[Path]:
        """Where a save or load dialog starts: the folder Export writes to for the frame when it is there, else the
        data folder (``None``: no frame)."""
        target = self.export_target()
        if target is not None and target.is_dir():
            return target
        path = self.view_model.current_path
        return Path(path).parent if path is not None else None

    def keep_export_folder(self, folder) -> None:
        """``folder`` chosen by the person: Export writes there for the frames of this data folder."""
        path = self.view_model.current_path
        if path is not None:
            self._export_choice = (Path(path).parent, Path(folder))
        self._show_export_target()

    def choose_export_folder(self) -> None:
        start = self.export_target() or Path(getattr(self, "_last_folder", None) or ".")
        folder = QFileDialog.getExistingDirectory(self, tr("Export: choose a folder"), str(start))
        if folder:
            self.keep_export_folder(folder)
            show_toast(self, trf(EXPORT_TO, folder=str(folder)))  # the label says it too, out of sight in a small window

    def _check_export_folder(self, path) -> None:
        """Before a frame is read: a folder chosen for another data folder no longer holds (said once)."""
        chosen = self._export_choice
        if chosen is not None and folder_key(chosen[0]) != folder_key(Path(path).parent):
            self._export_choice = None
            self._status(trf(EXPORT_BACK, folder=Path(path).parent.name, data=chosen[0].name or str(chosen[0])), "info")

    def _show_export_target(self) -> None:
        target = self.export_target()
        self.export_target_label.setVisible(target is not None)
        if target is None:
            self.set_step_state("export", "pending")
            return
        data = Path(self.view_model.current_path).parent
        shown = target.name if target.parent == data else short_folder(target)
        saved = self._saved_to()
        if saved is not None:
            self.set_step_state("export", "ok", trf(EXPORTED_STEP,
                                                    folder=saved.name if saved.parent == data else short_folder(saved)))
        else:
            self.set_step_state("export", "pending", trf(EXPORT_STEP, folder=shown))
        text = trf(EXPORT_TO, folder=shown)
        self.export_target_label.setText(trf(EXPORT_TARGET_HTML, text=text, change=tr("Change…")))
        self.export_target_label.setToolTip(str(target))
        self.export_folder_action.setText(trf("Export Folder: {folder}…", folder=shown))
        self.export_results_action.setToolTip(trf("Write CSV curves and a JSON record to {folder} — Ctrl+E",
                                                  folder=str(target)))

    def export_current(self) -> None:
        """Export Curves (Ctrl+E): the frame's curves, its record and its curve for Fitting into ``export_target``,
        without a question; a folder that takes no file: the session's folder (``write_elsewhere``, asked once)."""
        if self._cannot_export_curves():
            return
        if self.view_model.state.analysis is None:
            self._status(trf("Export failed: {error}", error=tr("Open a frame first.")), "error")
            return
        if not self._confirm_fit_cut(exporting=True):
            return
        target = self.export_target()
        write = lambda folder: save_curve_set(Path(folder), self.view_model.export)  # noqa: E731
        try:
            try:
                written = write(target)
            except OSError as exc:
                written, _folder = self.write_elsewhere(write, exc)
        except (ValueError, OSError) as exc:
            self._status(trf("Export failed: {error}", error=message_text(exc)), "error")
            return
        report, said = self._export_report(written[0].parent)  # the automatic analysis's report, when asked for
        written = [*written, *([report] if report is not None else [])]
        self._tell_exported(written, target, note="\n".join(line for line in (self.fit_cut_note, said) if line))
        self._exported = (weakref.ref(self.view_model.state.analysis), written[0].parent)
        self._show_export_target()

    def _saved_to(self) -> Optional[Path]:
        """The folder Export Curves saved the analysis on screen to; ``None`` before, and after it was analysed again."""
        exported = getattr(self, "_exported", None)
        analysis = self.view_model.state.analysis
        if exported is None or analysis is None or exported[0]() is not analysis:
            return None
        return exported[1]


__all__ = ["EXPORTED_STEP", "EXPORT_BACK", "EXPORT_STEP", "EXPORT_TARGET_HTML", "EXPORT_TO", "ExportTargetMixin",
           "short_folder"]
