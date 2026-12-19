"""Persistence behavior for Calibration."""

from __future__ import annotations

import logging
from pathlib import Path


from PyQt5.QtCore import QSignalBlocker, Qt

from PyQt5.QtWidgets import (
    QFileDialog,
    QMessageBox,
)

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.theme.figures import exported_colors
from src.gimap.shared.figures import FIGURE_FILE_FILTER, save_figure

from ..result_numbers import geometry_text
from .energy_source import FROM_IMPORT

LOGGER = logging.getLogger(__name__)

SAVE_PLOT = "Save Calibration Plot"
"""The title of the preview's Save dialog."""
CLOSE_UNAPPLIED = "Close Without Applying"
"""The Close button while the result shown has not been applied: Analyze does not use it then."""


class PersistenceMixin:
    """Own persistence presentation behavior."""

    _unverified_confirmed = None
    """The unverified candidate the person agreed to use: Apply and Export do not ask again for it."""
    _applied_key = None
    """The solution and values last applied (``_shown_key``); the Close button says when the one shown differs."""
    _export_folder = None
    """The folder of the last file saved from this window: the next export and the preview's Save start there."""

    def _saved_in(self, source, name: str) -> str:
        """``name`` in the folder of the last file saved here, else beside ``source`` (the calibration frame)."""
        return str(Path(self._export_folder or Path(source).parent) / name)

    def save_preview(self, path=None):
        """The preview's Save: the rings over the frame as shown, in matplotlib's own colours (not the screen theme's),
        named after the frame; a toast says where it went. The path saved, or None."""
        source = self.result.source_image if self.result is not None else self.path_edit.text().strip().strip('"')
        if not path:
            suggested = self._saved_in(source, f"{Path(source).stem or 'calibration'}_calibration_rings.png")
            path, _ = QFileDialog.getSaveFileName(self, tr(SAVE_PLOT), suggested, FIGURE_FILE_FILTER)
        if not path:
            return None
        try:
            with exported_colors(self.figure):
                saved = save_figure(self.figure, path)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, tr(SAVE_PLOT), trf("Could not save {name}: {reason}", name=Path(path).name,
                                                         reason=exc))
            return None
        finally:
            self.canvas.draw_idle()
        self._export_folder = saved.parent
        self._show_saved_toast(trf("Saved {name}.", name=saved.name), saved)
        return saved

    def _shown_key(self):
        if self.result is None:
            return None
        return self.result.selected_index(), geometry_text(self.result.selected_candidate)

    def _sync_close_label(self, *_args) -> None:
        """Close says “Close Without Applying” while a result is shown that Analyze does not use yet."""
        unapplied = self.result is not None and self._shown_key() != self._applied_key
        self.close_button.setText(tr(CLOSE_UNAPPLIED if unapplied else "Close"))

    def _confirm_unverified(self):
        candidate = self.result.selected_candidate
        if not candidate.insufficient_support or candidate is self._unverified_confirmed:
            return True
        if QMessageBox.question(
            self, tr("Unverified"),
            tr("Fewer than two rings are confirmed. Use this geometry only if you verified it independently. Continue?"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return False
        self._unverified_confirmed = candidate
        return True

    def apply_result(self) -> None:
        if self.result is None:
            return
        if self._running:
            return
        self._commit_manual_values()
        if not self._confirm_unverified():
            return
        changed = self.view_model.significantly_changed_profile()
        if changed is not None:
            answer = QMessageBox.question(
                self,
                tr("Apply Geometry"),
                trf(
                    "This calibration moves the beam centre or distance of the saved instrument "
                    "profile \u201c{name}\u201d significantly. Overwrite the profile?",
                    name=changed.name,
                ),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                return
        self.view_model.apply_result()
        self._applied_key = self._shown_key()
        self._sync_close_label()
        self._sync_main_window_geometry()
        self.calibrationApplied.emit(self.result)
        # One confirmation: a toast that never blocks (no message box after the overwrite question).
        candidate, profile = self.result.selected_candidate, self.view_model.last_profile
        show_toast(self._toast_host(), lambda: self._applied_text(candidate, profile), level="ok")

    def _applied_text(self, candidate, profile) -> str:
        # The centre as the saved instrument profile holds it and as Analyze shows it.
        center_x, center_y, distance = geometry_text(candidate)
        text = trf(
            "Geometry calibration applied: centre ({x}, {y}) px, distance {distance} mm.",
            x=center_x, y=center_y, distance=distance,
        )
        if profile is not None:
            text += " " + trf(
                "Saved as instrument profile \u201c{name}\u201d; Analyze uses it automatically "
                "for frames from this detector.",
                name=profile.name,
            )
        return text

    def export_result(self, *, poni: bool = False) -> None:
        if self.result is None:
            return
        if self._running:
            return
        self._commit_manual_values()
        if not self._confirm_unverified():
            return
        default = self.view_model.default_export_path(self.result.source_image)
        if self._export_folder is not None:
            default = self._saved_in(default, Path(default).name)
        poni_filter = tr("pyFAI geometry (*.poni)")
        filters = poni_filter if poni else f"{tr('JSON Files (*.json)')};;{poni_filter}"
        if poni:
            default = str(Path(default).with_suffix(".poni"))
        path, chosen = QFileDialog.getSaveFileName(
            self, tr("Export .poni") if poni else tr("Export Calibration"), default, filters
        )
        if path and (poni or chosen == poni_filter) and not path.lower().endswith(".poni"):
            path = str(Path(path).with_suffix(".poni"))
        if path:
            try:
                self.view_model.export_result(path)
            except Exception as exc:
                LOGGER.exception("Failed to export calibration")
                QMessageBox.warning(self, tr("Export Calibration"), tr(str(exc)))
                return
            self._export_folder = Path(path).parent
            # The name only: the full path is one click away (Open Folder in the toast).
            text = trf("Calibration exported: {name}", name=self.view_model.source_name(path))
            candidate = self.result.selected_candidate
            if candidate.manually_adjusted:
                distance = geometry_text(candidate)[2]
                if Path(path).suffix.lower() == ".poni":
                    self.stage_label.setText(trf("Saved manual geometry · {distance} mm. Unverified.", distance=distance))
                else:
                    self.stage_label.setText(trf("Read back JSON · {distance} mm. Unverified.", distance=distance))
            else:
                self.stage_label.setText(text)
            self._show_saved_toast(text, path)

    def import_result(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Import Calibration"), self._start_folder(), tr("JSON Files (*.json)")
        )
        if path:
            self.import_result_from(path)

    def import_result_from(self, path: str) -> None:
        """Read an exported calibration (Import Calibration…, or a JSON file dropped on the window)."""
        try:
            previous_image = self.image
            self.result = self.view_model.import_result(path)
            self._remember_fitted_geometry()
            self.path_edit.setText(self.result.source_image)
            if self.image is not previous_image:
                self._preview_cache.clear()
                self._show_imported_frames()
            self._set_energy(self.result.energy_kev, FROM_IMPORT)
            self._set_pixels(self.result.pixel_size_x_m * 1e6, self.result.pixel_size_y_m * 1e6,
                             "imported calibration", "custom")
            roll = self.result.selected_candidate.rot3_deg
            self.rot3_spin.setValue(roll if -180 <= roll <= 180 else (roll + 180) % 360 - 180)
            # A new run fits the standard this calibration was made with: left on "Auto Detect" it could
            # settle on another one than the calibration that was imported.
            standard_index = self.standard_combo.findData(self.result.selected_candidate.standard_key)
            if standard_index >= 0:
                self.standard_combo.setCurrentIndex(standard_index)
            candidate_blocker = QSignalBlocker(self.candidate_table)
            self._populate_candidates()
            self.candidate_table.selectRow(self.result.selected_index())
            del candidate_blocker
            # Manual mode starts only from 'Manual refine'.
            self.manual_group.setChecked(False)
            self._show_candidate(self.result.selected_candidate)
            self._set_running(False)
            # Which frames the image is; a calibration made on summed frames gets that sum read now.
            self._read_imported_frames(
                trf("Imported calibration from {name}", name=self.view_model.source_name(path))
            )
        except Exception as exc:
            LOGGER.exception("Failed to import calibration")
            QMessageBox.warning(self, tr("Import Calibration"), tr(str(exc)))

    def dispose_when_idle(self) -> None:
        """Delete this window once nothing runs in it any more.

        For a window made for one use (Analyze opens one per calibration with ``exec_()``):
        call it after ``exec_()`` returned, never before, since a close during ``exec_()`` would
        then delete the window under its own event loop. With no image read or run pending the
        window closes and is deleted now. A close that already waits for a thread
        (``_close_when_idle``) closes it when that thread ends, and the window is deleted then.
        """
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        if not self._close_when_idle:
            self.close()

    def reject(self) -> None:
        """Esc goes through ``closeEvent``, which asks before cancelling a running calibration.

        QDialog's own reject() would hide the window without a close event. ``closeEvent`` does
        not call ``QDialog.closeEvent``, so this cannot recurse.
        """
        self.close()

    def closeEvent(self, event) -> None:
        if self._cal_thread is not None and self._cal_thread.isRunning():
            answer = QMessageBox.question(
                self,
                tr("Calibration Running"),
                tr("Cancel calibration and close?"),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.cancel_calibration()
            self._close_when_idle = True
            self.hide()
            event.ignore()
            return
        if self._load_thread is not None and self._load_thread.isRunning():
            self._close_when_idle = True
            self.hide()
            event.ignore()
            return
        # The Tools menu reuses this window: a deferred close must not carry over to the next
        # time it is shown.
        self._close_when_idle = False
        event.accept()
