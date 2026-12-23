"""Instrument-profile choices, geometry entry and remembered preferences for Analyze.

``FitHandoverMixin`` (Send to Fitting with a folder of its own when the data folder takes no file) is part of
the page through this mixin."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtWidgets import QMessageBox

from src.gimap.app.presentation.i18n import tr, trf

import math

from ..geometry_dialog import (
    HC_KEV_ANGSTROM, SOURCE_PONI, SOURCE_PROFILE, GeometryDialog, geometry_defaults, profile_line,
)
from ..geometry_summary import beside_frame_name
from ..preferences import AnalyzePreferences, load_preferences, save_preferences
from ..views.analyze_page_view import AUTO_PROFILE_TEXT
from .distance_review import DistanceReviewMixin
from .fit_handover import FitHandoverMixin
from .geometry_editor import GeometryEditorMixin
from .geometry_files import GeometryFilesMixin

REPLACE_MATCHED = ("“{name}” was matched to this frame by its detector, and frames from this detector use it: {change}. "
                   "Save Profile again to replace it, or enter a new name to keep both.")


AUTO_FILE = "Automatic: the .poni beside the frame"
AUTO_MATCHED = "Automatic: {name}"
"""The Instrument list's first entry once Automatic has picked a geometry for the frame shown."""


class ProfileActionsMixin(GeometryEditorMixin, GeometryFilesMixin, FitHandoverMixin, DistanceReviewMixin):
    """Own the Instrument combo, the no-geometry banner actions and preferences."""

    def _refresh_profiles(self) -> None:
        current = self.view_model.state.profile_name
        with QSignalBlocker(self.profile_combo):
            self.profile_combo.clear()
            self.profile_combo.addItem(tr(AUTO_PROFILE_TEXT), None)  # refilled after the window was translated
            for name in self.view_model.profile_names():
                self.profile_combo.addItem(name, name)
            index = self.profile_combo.findData(current) if current else 0
            self.profile_combo.setCurrentIndex(max(0, index))
        self._show_automatic_choice(self.view_model.state.analysis)  # (the refilled entry says the pick again)

    def _show_automatic_choice(self, analysis) -> None:
        """With Automatic selected, its entry says what it picked for this frame: the ``.poni`` beside it or a
        matched profile (``GeometryResolution.how``); else the mode alone."""
        resolution = getattr(analysis, "resolution", None)
        how = getattr(resolution, "how", None)
        if how == "file" or beside_frame_name(resolution, getattr(analysis, "path", None)):  # (also a profile saved
            # from that file: the same geometry, said as the file)
            text = tr(AUTO_FILE)
        elif how == "matched" and getattr(resolution, "profile", None) is not None:
            text = trf(AUTO_MATCHED, name=resolution.profile.name)
        else:
            text = tr(AUTO_PROFILE_TEXT)
        if self.profile_combo.count() and self.profile_combo.itemData(0) is None:
            self.profile_combo.setItemText(0, text)
            self.profile_combo.setItemData(0, text, Qt.ToolTipRole)

    def _profile_chosen(self, _index: int) -> None:
        name = self.profile_combo.currentData()
        self.view_model.set_profile(name)
        analysis = self.view_model.state.analysis
        if analysis is not None and self.view_model.poni_profile(name):  # picked for these frames: confirmed here
            self.view_model.confirm_profile_folder(name, Path(analysis.path).parent)
        self._sync_normalisation_widgets()
        self._remember()
        self.run_analysis()

    def _check_profile_folder(self, path) -> None:
        """Before a frame of another folder is read: a calibration file picked for the frames of one folder is not
        picked for another folder's frames. There it is matched once the person confirms it, which the Geometry step
        offers in one click (``ResolveGeometry``: ``held_profile``)."""
        profile = self.view_model.poni_profile(self.view_model.state.profile_name)
        if profile is not None and not profile.confirmed_for(Path(path).parent):
            self.view_model.set_profile(None)
            self._refresh_profiles()

    def _profile_saved(self, name: str) -> None:
        self._refresh_profiles()
        self._status(trf("Saved instrument profile “{name}”.", name=name), "ok")
        self.run_analysis()

    def _offer_previous_geometry(self) -> None:
        """Show “Use Previous Geometry” only when the former Fitting page stored one; “Use Profile Anyway” only when
        the profile picked is for frames of another size (``ResolveGeometry``)."""
        analysis = self.view_model.state.analysis
        refused = analysis.resolution.refused_profile if analysis is not None else None
        held = analysis.resolution.held_profile if analysis is not None else None
        self.banner_anyway_button.setVisible(bool(refused or held))
        if refused:
            self.banner_anyway_button.setText(trf("Use “{name}” Anyway", name=refused))
        elif held:  # a calibration confirmed for other folders: one click confirms it for this one
            self.banner_anyway_button.setText(trf("Use “{name}” for This Folder", name=held))
        geometry = self.view_model.fitting_geometry()
        self.use_fitting_button.setVisible(geometry is not None)
        if geometry is not None:
            self.use_fitting_button.setToolTip(trf(
                "Save the detector geometry of the former Cut & Fitting page as the instrument profile of this "
                "detector:\n{geometry}", geometry=_describe(geometry)))

    def _use_fitting_geometry(self) -> None:
        geometry = self.view_model.fitting_geometry()
        if geometry is None:
            self._status(tr("No previous geometry is stored; enter the geometry instead."), "error")
            return
        name = self.view_model.suggested_profile_name()
        answer = QMessageBox.question(
            self,
            tr("Use previous geometry"),
            trf("Save profile “{name}” with the geometry of the former Cut & Fitting page?\n\n{geometry}",
                name=name, geometry=_describe(geometry)),
        )
        if answer == QMessageBox.Yes:
            self.view_model.save_profile(name, geometry, source="former Cut & Fitting settings")
            self._profile_saved(name)

    def _enter_geometry(self) -> None:
        """Edit the geometry in use (or enter one); save it as a profile or delete that profile."""
        if self._raise_geometry_editor("_geometry_dialog"):
            return
        analysis = self.view_model.state.analysis
        target = self._geometry_editor_target()
        if target is None:
            self._status(tr("Open a frame first; the geometry is edited for its detector."), "warning")
            return
        current = analysis.geometry
        profile = analysis.resolution.profile
        defaults = geometry_defaults(analysis.metadata, analysis.shape)
        if current is not None:
            defaults.update(
                distance_mm=current.distance_m * 1e3,
                pixel_x_um=current.pixel_size_x_m * 1e6,
                pixel_y_um=current.pixel_size_y_m * 1e6,
                wavelength_angstrom=current.wavelength_angstrom,
                energy_kev=HC_KEV_ANGSTROM / current.wavelength_angstrom,
                wavelength_source=SOURCE_PONI if analysis.resolution.how == "file" else SOURCE_PROFILE,
                wavelength_source_name=profile.name if profile is not None else "",
                center_x=current.beam_center_x_px,
                center_y=current.beam_center_y_px,
                geometry_sources={},  # (the geometry in use: its profile or .poni, named in the line above)
                incidence_deg=profile.geometry.incidence_deg if profile else 0.0,
                sample_roll_deg=current.sample_roll_deg, sample_roll_measurement=analysis.sample_roll_measurement,
                rot1_deg=math.degrees(current.rot1_rad),
                rot2_deg=math.degrees(current.rot2_rad),
                rot3_deg=math.degrees(current.rot3_rad),
                orientation=current.orientation,
            )
        saved = profile is not None and analysis.resolution.how != "file"  # (a .poni beside the frame is no profile)
        if saved and current is not None:
            defaults["profile_line"] = profile_line(profile)  # how the profile in use was made
        name = profile.name if saved else self.view_model.suggested_profile_name()
        dialog = GeometryDialog(
            name, defaults, self, allow_delete=saved, center_step_px=self._center_step_px(),
        )
        if saved:
            from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS

            dialog.unverified_rings = UNVERIFIED_RINGS in (profile.source or "")
        dialog._edited_profile_name = profile.name if saved else None
        # A profile matched by detector serves other experiments too: replacing it is said first (``REPLACE_MATCHED``).
        dialog._matched_profile = profile.name if saved and analysis.resolution.how == "matched" else None
        dialog._replace_armed = None
        dialog.applyCenterRequested.connect(lambda: self._apply_geometry_editor_center(dialog))
        dialog.saveRequested.connect(lambda: self._save_geometry_editor_profile(dialog))
        dialog.deleteRequested.connect(lambda: self._delete_geometry_editor_profile(dialog))
        dialog.validationFailed.connect(lambda text: self._set_geometry_editor_status(dialog, text, "warning"))
        dialog.loadPoniRequested.connect(lambda: self.load_poni(dialog=dialog))
        dialog.exportPoniRequested.connect(lambda: self.export_poni(dialog=dialog))
        self._connect_known_peak(dialog)
        self._show_geometry_editor("_geometry_dialog", dialog, target)

    def _save_geometry_editor_profile(self, dialog) -> None:
        if not self._geometry_editor_is_current(dialog):
            dialog.close()
            return
        name = dialog.profile_name()
        change = (self.view_model.profile_change(name, dialog.geometry())
                  if name and name == getattr(dialog, "_matched_profile", None) else "")
        if change and getattr(dialog, "_replace_armed", None) != (name, change):
            dialog._replace_armed = (name, change)  # a second Save Profile replaces it; a new name saves a new one
            self._set_geometry_editor_status(dialog, REPLACE_MATCHED, "warning", name=name, change=change)
            dialog.name_edit.setFocus()
            dialog.name_edit.selectAll()
            return
        try:
            self.view_model.save_profile(dialog.profile_name(), dialog.geometry(), source=dialog.source_text(),
                                         sample_roll_measurement=dialog.roll_measurement)
            self.view_model.set_sample_roll(None)
        except (ValueError, OSError) as exc:
            self._set_geometry_editor_status(dialog, "Could not save the geometry: {error}", "error", error=str(exc))
            return
        self._cancel_geometry_previews()
        dialog._edited_profile_name = dialog.profile_name()
        self._known_peak_saved(dialog)
        self._profile_saved(dialog.profile_name())
        dialog._just_saved = dialog.profile_name()  # said in the window once the curves use it (``geometry_editor``)

    def _delete_geometry_editor_profile(self, dialog) -> None:
        if not self._geometry_editor_is_current(dialog):
            dialog.close()
            return
        name = dialog._edited_profile_name
        if name is None:
            return
        answer = QMessageBox.question(self, tr("Delete profile"), trf("Delete instrument profile “{name}”?", name=name))
        if answer == QMessageBox.Yes and self.view_model.delete_profile(name):
            dialog.close()
            self._refresh_profiles()
            self._remember()
            self._status(trf("Deleted instrument profile “{name}”.", name=name), "ok")
            self.run_analysis()

    def _open_calibration(self) -> None:
        if self._calibrate is None:
            return
        frame, frames = self._calibration_frames()  # the image shown here, also of a multi-frame file
        self._calibrate(self.view_model.current_path, frame=frame, sum_frames=frames)  # Apply: ``geometry_calibrated``

    def _calibration_frames(self) -> tuple[int, int]:
        """The frame shown (0-based) and how many frames its sum adds from it on, for Geometry Calibration to read
        the image Analyze shows. A sum over several files gives the frame alone: the calibration sums frames of
        one file."""
        path = self.view_model.current_path
        if path is None:
            return 0, 1
        frame = int(self.view_model.state.frame_index)
        added = self.view_model.summed_frames_for(path, frame)
        following = all(Path(other) == Path(path) and int(index) == frame + 1 + step
                        for step, (other, index) in enumerate(added))
        return frame, (1 + len(added)) if following else 1
        self._refresh_profiles()
        self.run_analysis()

    def geometry_calibrated(self, profile_name: Optional[str] = None) -> None:
        """A calibration was applied (the Calibration window calls this after Apply): its geometry is the one
        used from now on. A beam centre set earlier in this session is forgotten (it would replace the
        calibrated centre without a word), the instrument profiles are read again and the frame shown is
        analysed again; without a frame, the next one opened uses the calibration. ``profile_name``: the
        instrument profile Apply saved, made in this session (not one picked by detector to check)."""
        if profile_name:
            self.view_model.remember_saved_profile(profile_name)
        self.view_model.clear_beam_center()
        self._refresh_profiles()
        self.run_analysis()

    # -- preferences -------------------------------------------------------------------

    def _apply_preferences(self) -> None:
        preferences = load_preferences(self.view_model.settings, self.view_model.profile_names(automatic_only=True))
        # A calibration file picked by hand last time is not picked for a new data set: it is matched in the folders
        # it was confirmed for, and offered in others (``ResolveGeometry``). The αi stays, said with the first frame.
        if self.view_model.poni_profile(preferences.profile_name):
            preferences = replace(preferences, profile_name=None)
        self._last_folder = preferences.last_folder
        self.view_model.set_mode(preferences.mode)
        self.view_model.set_profile(preferences.profile_name)
        self.view_model.set_incidence(preferences.incidence_deg)
        with QSignalBlocker(self.mode_combo):
            self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(preferences.mode)))
        if preferences.incidence_deg is not None:
            with QSignalBlocker(self.incidence_spin):
                self.incidence_spin.setValue(preferences.incidence_deg)
        # An αi kept from the last session is said once, with the first frame (``bindings/incidence.py``).
        self._incidence_notice_pending = preferences.incidence_deg is not None
        self._incidence_profile = preferences.incidence_profile
        with QSignalBlocker(self.auto_export_check):
            self.auto_export_check.setChecked(preferences.auto_export)
        with QSignalBlocker(self.export_nxcansas_check):
            self.export_nxcansas_check.setChecked(preferences.nxcansas)
        self.view_model.export_nxcansas = preferences.nxcansas
        self._refresh_profiles()

    def _remember(self, *, last_folder: Optional[str] = None) -> None:
        if last_folder is not None:
            self._last_folder = last_folder
        state = self.view_model.state
        try:
            manual = bool(self.view_model.poni_profile(state.profile_name)
                          or state.profile_name and state.profile_name not in self.view_model.profile_names(automatic_only=True))
            save_preferences(
                self.view_model.settings,
                AnalyzePreferences(
                    mode=getattr(self, "_kept_mode", None) or state.mode,  # not a switch the automatic run made
                    profile_name=None if manual else state.profile_name,
                    incidence_deg=state.incidence_deg,
                    incidence_profile=self._incidence_profile,
                    last_folder=self._last_folder,
                    auto_export=self.auto_export_check.isChecked(),
                    nxcansas=self.export_nxcansas_check.isChecked(),
                ),
            )
        except OSError as exc:
            self._status(trf("Could not save the Analyze preferences: {error}", error=exc), "warning")


def _describe(geometry) -> str:
    return trf(
        "D = {distance} mm, λ = {wavelength} Å, αi = {incidence}°,\nbeam centre ({x}, {y}) px, pixel {px} × {py} µm",
        distance=f"{geometry.distance_m * 1e3:.1f}", wavelength=f"{geometry.wavelength_angstrom:.4f}",
        incidence=f"{geometry.incidence_deg:.3f}", x=f"{geometry.beam_center_x_px:.4f}",
        y=f"{geometry.beam_center_y_px:.4f}", px=f"{geometry.pixel_size_x_m * 1e6:.1f}",
        py=f"{geometry.pixel_size_y_m * 1e6:.1f}",
    )


__all__ = ["ProfileActionsMixin"]
