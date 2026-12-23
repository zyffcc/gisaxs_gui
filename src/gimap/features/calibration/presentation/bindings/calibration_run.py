"""Calibration Run behavior for Calibration."""

from __future__ import annotations

import logging


from PyQt5.QtCore import QSignalBlocker, Qt, QThread, QTimer

from PyQt5.QtWidgets import (
    QMessageBox,
    QTableWidgetItem,
)

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.task_runner import WORKER_STACK_BYTES

from ...application import (
    CalibrationCancelledError,
    CalibrationResult,
)


from ..result_numbers import geometry_text
from ..residual_text import rms_text, rms_tip, rms_title
from ..workers import CalibrationWorker

LOGGER = logging.getLogger(__name__)


class CalibrationRunMixin:
    """Own calibration run presentation behavior."""

    def start_calibration(self) -> None:
        if self.image is None or (self._cal_thread is not None and self._cal_thread.isRunning()):
            return
        if not self.energy_ready() or not self._pixels_ready():
            return
        try:
            options = {
                "energy_kev": self.energy_spin.value(),
                "standard_key": self.standard_combo.currentData(),
                "estimated_distance_mm": self.estimated_distance_spin.value() or None,
                "distance_range_mm": self._distance_range(),
                "pixel_size_x_m": self.pixel_x_spin.value() * 1e-6,
                "pixel_size_y_m": self.pixel_y_spin.value() * 1e-6,
                "subtract_background": self.background_check.isChecked(),
                "tilt": self.run_tilt_mode(),
                "rot3_deg": self.rot3_spin.value(),
                "energy_source": self.run_energy_source(),
                "pixel_size_source": self.run_pixel_source(),
                "detector_name": self.run_detector_name(),
            }
        except ValueError as exc:
            QMessageBox.warning(self, tr("Calibration Input"), tr(str(exc)))
            return
        self.job_status.set_state(
            "running",
            "Starting calibration...",
            progress=0.0,
        )
        self._set_running(True)
        self._cal_thread = QThread(self)
        self._cal_thread.setStackSize(WORKER_STACK_BYTES)  # the ring fits call LAPACK
        self._cal_worker = CalibrationWorker(self.view_model, options)
        self._cal_worker.moveToThread(self._cal_thread)
        self._cal_thread.started.connect(self._cal_worker.run)
        self._cal_worker.progress.connect(self._calibration_progress)
        self._cal_worker.finished.connect(self._calibration_finished)
        self._cal_worker.failed.connect(self._calibration_failed)
        self._cal_worker.finished.connect(self._cal_thread.quit, Qt.DirectConnection)
        self._cal_worker.failed.connect(self._cal_thread.quit, Qt.DirectConnection)
        self._cal_thread.finished.connect(self._cleanup_calibration)
        self._cal_thread.start()

    def cancel_calibration(self) -> None:
        if self._cal_worker is not None:
            self._cal_worker.cancel()
            self.job_status.set_state(
                "running",
                "Cancelling after the current numerical step...",
                progress=self.progress.value() / max(1, self.progress.maximum()),
            )
            self.cancel_button.setEnabled(False)

    def _calibration_progress(self, value: int, stage: str) -> None:
        # The stage names of the engine stay English; JobStatus shows them in the interface language.
        self.job_status.set_state("running", stage, progress=value / 100.0)

    def _calibration_finished(self, result: CalibrationResult) -> None:
        self.result = result
        self._remember_fitted_geometry()
        self._show_fit_status()
        candidate_blocker = QSignalBlocker(self.candidate_table)
        self._populate_candidates()
        self.candidate_table.selectRow(0)
        del candidate_blocker
        # Manual mode starts only from 'Manual refine': the fitted values stay as they are.
        self.manual_group.setChecked(False)
        self._show_candidate(result.selected_candidate)
        self._set_running(False)

    def _show_fit_status(self, candidate=None) -> None:
        candidate = candidate or self.result.selected_candidate
        if candidate.manually_adjusted:
            self._fit_status = (tr("Manual geometry · Unverified. Apply or export before leaving manual mode.")
                                if self.manual_group.isChecked() else tr("Manual geometry · Unverified."))
            self.job_status.STATE_TEXT["idle"] = "Unverified"
            self.job_status.set_state("idle", self._fit_status, progress=0.0)
            return
        if candidate.insufficient_support:
            self._fit_status = tr(candidate.warnings[0])
            self.job_status.STATE_TEXT["idle"] = "Unverified"
            self.job_status.set_state("idle", self._fit_status, progress=0.)
            return
        summary = trf("Matched rings: {n}. Confidence: {level}.", n=candidate.matched_ring_count,
                      level=tr(candidate.confidence))
        note = "⚠ " + tr(candidate.warnings[0]) if candidate.warnings else tr("Check the ring overlay before Apply.")
        self._fit_status = f"{summary} {note}"
        if candidate.confidence == "High":
            self.job_status.set_state("succeeded", self._fit_status, progress=1.0)
        else:
            self.job_status.STATE_TEXT["idle"] = "Check rings"
            self.job_status.set_state("idle", self._fit_status, progress=1.0)

    def _calibration_failed(self, exc: Exception) -> None:
        if isinstance(exc, CalibrationCancelledError):
            self.job_status.set_state("cancelled", "Calibration cancelled.", progress=0.0)
        else:
            self.job_status.set_state(
                "failed",
                "Calibration failed. Adjust the inputs and try again.",
                progress=0.0,
            )
            # The engine's reasons are English sentences without values: exact keys of the table.
            QMessageBox.warning(self, tr("Geometry Calibration"), tr(str(exc)))
        self._set_running(False)

    def _cleanup_calibration(self) -> None:
        self._cal_worker = None
        if self._cal_thread is not None:
            self._cal_thread.deleteLater()
        self._cal_thread = None
        if self._close_when_idle and self._load_thread is None:
            QTimer.singleShot(0, self.close)

    def _populate_candidates(self, preview=None) -> None:
        if self.result is None:
            return
        self.candidate_table.setRowCount(len(self.result.candidates))
        selected_row = self.result.selected_index()
        for row, candidate in enumerate(self.result.candidates):
            if preview is not None and row == selected_row:
                candidate = preview
            center_x, center_y, distance = geometry_text(candidate)
            standard = tr(self.view_model.standard_display_name(candidate.standard_key))
            label = tr("Manual") if candidate.manually_adjusted else standard
            values = (
                "⚠ " + standard if candidate.insufficient_support else label,
                "—" if candidate.insufficient_support else f"{distance} mm",
                "—" if candidate.insufficient_support else f"{center_x}, {center_y}",
                "—" if candidate.manually_adjusted or candidate.insufficient_support else str(candidate.matched_ring_count),
                rms_text(candidate),  # the residual of the geometry shown (ring points with the tilt)
                tr(candidate.confidence),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(standard if column == 0 else value)
                if column == 0:  # the full name, which a narrow table shortens to the formula
                    item.setData(Qt.UserRole, value)
                if column == 0 and candidate.insufficient_support:
                    item.setToolTip(tr("Unverified estimate") + " · " + standard)
                if column == 4:  # the residual of the geometry shown: which one, on hover
                    item.setToolTip(rms_title(candidate) + " " + rms_tip(candidate))
                self.candidate_table.setItem(row, column, item)
        self._fit_candidate_columns()

    def _candidate_selected(self) -> None:
        if self.result is None:
            return
        rows = self.candidate_table.selectionModel().selectedRows()
        if not rows:
            return
        # Manual values committed for the previous candidate do not stay on it.
        self._restore_fitted_geometry()
        self.view_model.select_candidate(rows[0].row())
        if self.result.selected_candidate.insufficient_support:
            self.manual_group.setChecked(False)
        self._refresh_manual_result()
        self._show_fit_status()
