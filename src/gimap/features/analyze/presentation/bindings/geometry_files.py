"""Load .poni… and Export .poni… of the Geometry step, the geometry dialog and the no-geometry banner, and “Use
Anyway” for a profile picked for frames of another size.

* **Load .poni…** (Geometry step, banner): the file is checked against the frame shown (frame size when the file
  states one, header pixel size); a mismatch is said and asked about, never taken silently. A file with a
  wavelength becomes the instrument profile of this detector, picked for the frames (so a ``.poni`` lying beside
  them does not win over the file chosen), and the frame is reduced again. A file without one opens the geometry
  dialog filled with it, the wavelength “Required”. In the open geometry dialog, Load .poni… fills its fields
  (saved with Save Profile).
* **Export .poni…** writes the geometry of the dialog's fields, or the geometry in use (pyFAI PONI 2.1).
* **Use Anyway** (banner): the profile picked by hand is used on frames of this size too (said in the status line
  and remembered until another profile is picked).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtWidgets import QFileDialog, QMessageBox

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.geometry.calibration_origin import OPENED_SOURCE
from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS

from ...application import poni_problem, poni_profile, read_poni_file, write_poni_file
from ...application.geometry_files import LOADED_SOURCE
from ..geometry_dialog import SOURCE_PONI
from ..texts import message_text
from src.gimap.shared.geometry.conventions import size_text

PONI_FILTER = "pyFAI geometry (*.poni)"
LOADED = "Geometry from {name} saved as instrument profile “{profile}” and used for this detector."
OPENED = "{name}, opened with the frames, is their calibration (saved as instrument profile “{profile}”)."
OPENED_NOT_USED = "{name} was opened with the frames but not used: {problem} Choose the calibration with Load .poni…."
OPENED_NO_WAVELENGTH = "{name} states no wavelength: use Load .poni… to enter it."
"""A ``.poni`` opened together with the frames (``opened_calibration``): used as Load .poni… uses a file, nothing
asked while the frames open; what keeps it from being used is said in the status line."""
EXPORTED = "Geometry written to {name}."
FILE_COMMENTS = "The file's own comments: {comments}"
READ_WITH_COMMENTS = "Read {name}: check the values, then Save Profile. The file's own comments: {comments}"


class GeometryFilesMixin:
    """Needs ``view_model``, ``run_analysis``, ``_status``, ``_refresh_profiles``, ``_enter_geometry``."""

    def _poni_start_folder(self) -> str:
        path = self.view_model.current_path
        return str(Path(path).parent) if path is not None else (self._last_folder or "")

    def load_poni(self, path: Optional[str] = None, *, dialog=None, opened: bool = False) -> bool:
        """Read a ``.poni`` (asks for one when ``path`` is ``None``); ``True`` when its geometry was taken.
        ``opened``: the file was opened together with the frames: nothing is asked, its profile's source says so."""
        analysis = self.view_model.state.analysis
        if analysis is None:
            self._status(tr("Open a frame first; the geometry is edited for its detector."), "warning")
            return False
        dialog = dialog if dialog is not None or opened else getattr(self, "_geometry_dialog", None)
        if path is None:
            path, _ = QFileDialog.getOpenFileName(dialog if dialog is not None else self, tr("Load .poni"),
                                                  self._poni_start_folder(), tr(PONI_FILTER))
            if not path:
                return False
        try:
            poni = read_poni_file(path, frame_shape=analysis.shape)
        except (OSError, ValueError) as exc:
            self._status(trf("Could not read the .poni file: {error}", error=message_text(str(exc))), "error")
            return False
        # A file GIMaP wrote from a geometry fewer than two rings confirmed is used, and the Geometry step says
        # so for as long as it is in use (``workspace._show_geometry_state``).
        problem = poni_problem(poni, analysis.shape, (analysis.metadata.get("pixel_size_x_m"),
                                                      analysis.metadata.get("pixel_size_y_m")))
        if problem is not None and opened:
            self._status(trf(OPENED_NOT_USED, name=Path(path).name, problem=message_text(problem)), "warning")
            return False
        if problem is not None:
            answer = QMessageBox.question(
                self, tr("Load .poni"),
                trf("{problem}\n\nUse this geometry for the frame shown anyway?", problem=message_text(problem)),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                self._status(trf("{name} not used: {problem}", name=Path(path).name, problem=message_text(problem)),
                             "warning")
                return False
        name = Path(path).name
        # A PONI calibrates the detector. Only the profile supplies its default sample angle.
        profile = analysis.resolution.profile
        incidence = profile.geometry.incidence_deg if profile else 0.0
        if opened and not poni.wavelength_angstrom:
            self._status(trf(OPENED_NO_WAVELENGTH, name=name), "warning")
            return False
        if dialog is not None or not poni.wavelength_angstrom:
            if dialog is None:  # no wavelength in the file: the dialog asks for it
                self._enter_geometry()
                dialog = getattr(self, "_geometry_dialog", None)
                if dialog is None:
                    return False
            geometry = poni.geometry(wavelength_angstrom=poni.wavelength_angstrom or 1.0, incidence_deg=incidence)
            dialog.set_geometry(geometry, source=SOURCE_PONI, name=name)
            if not poni.wavelength_angstrom:
                dialog.set_wavelength(None, SOURCE_PONI, name)
            dialog.roll_measurement = poni.sample_roll_measurement
            dialog.unverified_rings = poni.insufficient_support
            dialog._poni_tilt = poni.tilt if poni.tilted else None
            if poni.comments:  # (what the file says of itself, such as when it was calibrated)
                self._set_geometry_editor_status(dialog, READ_WITH_COMMENTS, "info", name=name,
                                                 comments=" · ".join(poni.comments))
            else:
                self._set_geometry_editor_status(dialog, "Read {name}: check the values, then Save Profile.", "info",
                                                 name=name)
            return True
        profile_name = self.view_model.suggested_profile_name(poni.detector, file=path)  # (frame's name first)
        profile = poni_profile(poni, path, name=profile_name, detector_name=analysis.detector_name,
                               shape=analysis.shape, incidence_deg=incidence,
                               source_template=OPENED_SOURCE if opened else LOADED_SOURCE)
        try:
            self.view_model.save_profile(profile.name, profile.geometry, source=profile.source,
                                         poni_reference=profile.poni_reference, dropped_tilt=profile.dropped_tilt, sample_roll_measurement=poni.sample_roll_measurement)
        except (ValueError, OSError) as exc:
            self._status(trf("Could not save the geometry: {error}", error=message_text(str(exc))), "error")
            return False
        if poni.sample_roll_deg is not None:
            self.view_model.set_sample_roll(None)  # use the loaded angle, including an explicit zero
        self.view_model.set_profile(profile.name)  # the file chosen wins over a .poni lying beside the frames
        self._refresh_profiles()
        self._remember()
        if poni.insufficient_support:
            self._status(tr(UNVERIFIED_RINGS), "warning")
        else:
            said = trf(OPENED if opened else LOADED, name=name, profile=profile.name)
            if poni.comments:
                said += " " + trf(FILE_COMMENTS, comments=" · ".join(poni.comments))
            self._status(said, "ok")
        self.run_analysis()
        return True

    def export_poni(self, path: Optional[str] = None, *, dialog=None) -> Optional[Path]:
        """Write the geometry (of the open dialog's fields, else the one in use) as a ``.poni``."""
        analysis = self.view_model.state.analysis
        dialog = dialog if dialog is not None else getattr(self, "_geometry_dialog", None)
        try:
            geometry = dialog.geometry() if dialog is not None else (analysis.geometry if analysis else None)
        except ValueError as exc:
            self._status(message_text(str(exc)), "warning")
            return None
        if geometry is None:
            self._status(tr("There is no geometry to export: load a .poni, enter the geometry or calibrate."), "warning")
            return None
        if path is None:
            profile = analysis.resolution.profile if analysis is not None else None
            stem = (profile.name if profile is not None else Path(str(analysis.path)).stem) if analysis else "geometry"
            stem = "".join(char if char.isalnum() or char in "-_." else "_" for char in stem).strip("_") or "geometry"
            while stem.lower().endswith(".poni"):
                stem = stem[:-5] or "geometry"
            folder = Path(self._poni_start_folder())
            start = folder / f"{stem}.poni"
            count = 1
            while start.exists():
                suffix = "_copy" if count == 1 else f"_copy_{count}"
                start = folder / f"{stem}{suffix}.poni"
                count += 1
            owner = dialog if dialog is not None else self  # (the geometry window stays in front after the save)
            path, _ = QFileDialog.getSaveFileName(owner, tr("Export .poni"), str(start), tr(PONI_FILTER))
            if not path:
                return None
            if not path.lower().endswith(".poni"):
                path += ".poni"
        profile = analysis.resolution.profile if analysis is not None else None
        try:
            written = write_poni_file(geometry, path, shape=analysis.shape if analysis else None,
                                      source=(UNVERIFIED_RINGS if getattr(dialog, "unverified_rings", False)
                                              else profile.source if profile is not None and dialog is None else ""),
                                      sample_roll_measurement=(dialog.roll_measurement if dialog is not None
                                                               else analysis.sample_roll_measurement))
        except OSError as exc:
            self._status(trf("Could not write the .poni file: {error}", error=str(exc)), "error")
            return None
        self.notify_written(trf(EXPORTED, name=written.name), written.parent)
        return written

    def use_profile_anyway(self) -> None:
        """Use the profile picked by hand on frames of the size shown too (the banner's Use Anyway); or confirm a
        calibration held back in this folder for its frames (the banner's Use for This Folder)."""
        analysis = self.view_model.state.analysis
        resolution = analysis.resolution if analysis is not None else None
        if resolution is not None and resolution.held_profile and not resolution.refused_profile:
            folder = Path(analysis.path).parent
            if self.view_model.confirm_profile_folder(resolution.held_profile, folder) is not None:
                self._status(trf("Calibration “{name}” is used for the frames in {folder} too.",
                                 name=resolution.held_profile, folder=folder.name or str(folder)), "ok")
                self.run_analysis()
            return
        if resolution is None or not resolution.refused_profile:
            return
        shape = tuple(int(value) for value in analysis.shape)
        state = self.view_model.state
        state.forced_shapes = tuple(dict.fromkeys((*state.forced_shapes, shape)))
        self._status(trf("Profile “{name}” is used for {shape} frames too, as you asked.", name=resolution.refused_profile,
                         shape=size_text(shape)), "warning")
        self.run_analysis()


__all__ = ["GeometryFilesMixin", "OPENED", "OPENED_NOT_USED", "OPENED_NO_WAVELENGTH", "PONI_FILTER"]
