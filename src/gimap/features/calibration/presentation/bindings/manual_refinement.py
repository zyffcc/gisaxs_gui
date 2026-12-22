"""Manual Refinement behavior for Calibration."""

from __future__ import annotations

import logging
import math


from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtWidgets import (
    QMessageBox,
)

from src.gimap.app.presentation.i18n import tr

from ..pixel_coordinates import edited_center, shown_center

LOGGER = logging.getLogger(__name__)
# A press this close to the center marker (screen pixels) starts a drag.
MARKER_GRAB_PX = 12.0


class ManualRefinementMixin:
    """Own manual refinement presentation behavior."""

    def fit_selected_ring(self) -> None:
        if (
            self.result is None
            or self.experimental_ring_combo.currentData() is None
            or self.theory_ring_combo.currentData() is None
        ):
            return
        try:
            distance = self.view_model.manual_ring_distance(
                float(self.experimental_ring_combo.currentData()),
                float(self.theory_ring_combo.currentData()),
            )
            self.manual_distance.setValue(distance)
            self.stage_label.setText(
                tr("Manual distance updated from the selected experimental/theoretical ring pair.")
            )
        except ValueError as exc:
            QMessageBox.warning(self, tr("Manual Refinement"), tr(str(exc)))

    def _preview_press(self, event) -> None:
        """Start dragging the center marker in manual mode.

        Zoom and pan of the toolbar own the mouse while active, and only a press on the marker
        (within ``MARKER_GRAB_PX`` screen pixels) moves the center: a click elsewhere on the
        image never changes the fitted geometry.
        """
        if self.toolbar.mode or not self.manual_group.isChecked():
            return
        if event.button not in (None, 1) or not self._press_hits_center_marker(event):
            return
        self._dragging_center = True

    def _preview_move(self, event) -> None:
        if self.toolbar.mode:
            self._dragging_center = False
            return
        if not self._dragging_center:
            # A move cursor over the marker shows that it can be dragged.
            if self.manual_group.isChecked() and self._press_hits_center_marker(event):
                self.canvas.setCursor(Qt.SizeAllCursor)
            else:
                self.canvas.unsetCursor()
            return
        if (
            event.inaxes is self.axes
            and event.xdata is not None
            and event.ydata is not None
        ):
            # The axes and the manual fields count pixels alike (canonical): the mouse position goes in as it is.
            self.manual_x.setValue(event.xdata)
            self.manual_y.setValue(event.ydata)

    def _preview_release(self, _event) -> None:
        self._dragging_center = False

    def _press_hits_center_marker(self, event) -> bool:
        if event.inaxes is not self.axes or event.x is None or event.y is None:
            return False
        marker_x, marker_y = self.axes.transData.transform(
            (self.manual_x.value(), self.manual_y.value())
        )
        # Matplotlib event coordinates are physical pixels on high-DPI screens.
        scale = float(getattr(self.canvas, "device_pixel_ratio", 1.0) or 1.0)
        return math.hypot(event.x - marker_x, event.y - marker_y) <= MARKER_GRAB_PX * scale

    def _remember_fitted_geometry(self) -> None:
        """Keep the fitted geometry and its statistics for every candidate of a new result.

        Committing manual values writes them into the selected candidate in place, so this
        copy is what 'Reset to fitted', manual mode off and the next commit go back to. An
        imported result's selected candidate is an object of its own, not one of
        ``candidates``, so it is kept too: each object gets its own values back.
        """
        if self.result is None:
            self._fitted_geometry = None
            return
        unique = {
            id(candidate): candidate
            for candidate in (*self.result.candidates, self.result.selected_candidate)
            if candidate is not None
        }
        self._fitted_geometry = (
            self.result,
            # Manual adjustment replaces scalar fit statistics and the warning list.
            [(c, vars(c).copy()) for c in unique.values()],
        )

    def _restore_fitted_geometry(self) -> None:
        """Write the fitted geometry back onto each remembered candidate of the current result."""
        saved = getattr(self, "_fitted_geometry", None)
        if self.result is None or saved is None or saved[0] is not self.result:
            return
        for candidate, fitted in saved[1]:
            vars(candidate).update(fitted)

    def _load_fitted_into_manual_fields(self) -> None:
        """Put the selected fitted centre and distance into the manual fields (no redraw)."""
        if self.result is None:
            return
        self._restore_fitted_geometry()
        candidate = self.result.selected_candidate
        center_x, center_y = shown_center(candidate)
        for spin, value in (
            (self.manual_x, center_x),
            (self.manual_y, center_y),
            (self.manual_distance, candidate.distance_mm),
        ):
            blocker = QSignalBlocker(spin)
            spin.setValue(value)
            del blocker

    def reset_manual_to_fitted(self) -> None:
        """Reload the selected fitted solution into the manual fields and the overlay."""
        if self.result is None:
            return
        self._restore_fitted_geometry()
        self._refresh_manual_result()
        self._show_fit_status()
        if not self.result.selected_candidate.manually_adjusted:
            self.stage_label.setText(tr("Manual values reset to the fitted solution."))

    def _refresh_manual_result(self) -> None:
        """Keep geometry, RMS and uncertainties together in the result panel and table."""
        if self.result is None:
            return
        blocker = QSignalBlocker(self.candidate_table)
        self._populate_candidates()
        del blocker
        self._show_candidate(self.result.selected_candidate)

    def _manual_parameters(self):
        """Keep unedited fields at the fit's full precision, including a subpixel centre."""
        candidate = self.result.selected_candidate
        shown_x, shown_y = shown_center(candidate)

        def edited(spin, shown):
            return spin.value() != round(shown, spin.decimals())

        x, y = edited_center(candidate, self.manual_x.value() if edited(self.manual_x, shown_x) else None,
                            self.manual_y.value() if edited(self.manual_y, shown_y) else None)
        return dict(
            manual_enabled=self.manual_group.isChecked(),
            center_x_px=x, center_y_px=y,
            distance_mm=(self.manual_distance.value() if edited(self.manual_distance, candidate.distance_mm)
                         else candidate.distance_mm),
        )

    def _manual_entry_changed(self):
        if self.result is not None and self.manual_group.isChecked() and not self._running:
            # Preview from the pre-edit fit even after exporting a previous manual value.
            self._restore_fitted_geometry()
            preview = self._display_candidate()
            self._show_solution_values(preview)
            self._show_fit_status(preview)
            blocker = QSignalBlocker(self.candidate_table)
            self._populate_candidates(preview)
            del blocker
        self._overlay_timer.start()

    def _commit_manual_values(self) -> None:
        """Make the result match the window: the fitted solution, plus the manual values only
        while manual mode is on and they really differ (no silent change to a fitted result)."""
        if self.result is None:
            return
        self._restore_fitted_geometry()
        self.view_model.commit_manual_refinement(**self._manual_parameters())
        self._refresh_manual_result()

    def _sync_main_window_geometry(self) -> None:
        """Let Analyze see the applied calibration (the confirmation is Apply's toast)."""
        if self.result is None or self.main_window is None:
            return
        analyze = getattr(getattr(self.main_window, "components", None), "analyze_page", None)
        if analyze is None:
            return
        # The applied geometry is the one in use from now on: Analyze forgets a beam centre set
        # for the session, reads the recorded instrument profile and analyses the open frame again.
        calibrated = getattr(analyze, "geometry_calibrated", None)
        if callable(calibrated):  # (with the profile Apply saved: made now, it needs no "check it is this one")
            profile = getattr(self.view_model, "last_profile", None)
            calibrated(getattr(profile, "name", None))
        elif hasattr(analyze, "_refresh_profiles"):  # an Analyze page without that method
            analyze._refresh_profiles()
