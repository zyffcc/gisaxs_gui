"""Options panel of Analyze: corrections and GIWAXS cuts, applied as they change."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PyQt5.QtCore import QSignalBlocker, Qt, QTimer
from PyQt5.QtWidgets import QDialog, QFileDialog

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.detector_io import DETECTOR_SUFFIXES
from src.gimap.shared.refraction_notes import CRITICAL_DEFAULT

from ...application.series_depth import composition_source
from ...domain.corrections import CRITICAL_ENTERED
from ...domain.giwaxs import box_angles
from ...domain.intensity import SYNCHROTRON_POLARIZATION, assumed_polarization
from ..texts import message_text
from ..views.analyze_page_view import FILE_FILTER
from src.gimap.app.presentation.components.disabled_reason import explain_disabled

from .background_scale import BackgroundScaleMixin
from .incidence import NOT_IN_TRANSMISSION
from .correction_spread import CorrectionSpreadMixin
from .normalisation import NormalisationMixin
from .reduction_errors import ReductionErrorsMixin

APPLY_DELAY_MS = 250
BOX_UNITS = "Values in Å⁻¹."
BOX_WHERE = ("Values in Å⁻¹. Centre |q| = {q} Å⁻¹ at χ = {chi}° from the surface normal. Box I(qz) runs up to {z}° "
             "from |q|, Box I(q∥) up to {par}°: beyond 15°, Fit Peaks in a Window gives no L on it.")
FLAT_FIELD_FILTER = (
    f"Flat fields ({' '.join('*' + suffix for suffix in DETECTOR_SUFFIXES)} *.npy);;NumPy (*.npy);;All files (*)"
)
"""A flat field is any frame the reader takes, or a NumPy array (``application/flat_field.py``)."""


POLARIZATION_FOLLOWS = ("Polarisation factor {factor}: this frame's wavelength is not a laboratory Kα line, so a "
                        "synchrotron beam is assumed. Enter another factor in Mask & corrections if it differs.")
POLARIZATION_FOLLOWS_LAB = ("Polarisation factor {factor}: this frame's wavelength is the {line} line of a laboratory "
                            "source, whose beam is unpolarised. Enter another factor in Mask & corrections if a "
                            "monochromator crystal polarises it.")

NO_BETA = ("β is left empty: GIMaP holds no absorption factor f₂ of {elements}. Enter the film's β to apply the "
           "absorption correction.")
NO_BETA_FILM = ("β is left empty: GIMaP holds no absorption factor f₂ of an element of this film. Enter the film's β "
                "to apply the absorption correction.")
CRITICAL_DEFAULT_TOAST = ("Refraction in the film uses αc = {critical}°, the field's starting value, not this "
                          "film's: enter the film's critical angle, or use From composition….")

class OptionsMixin(NormalisationMixin, ReductionErrorsMixin, CorrectionSpreadMixin, BackgroundScaleMixin):
    """Own the Options panel; every change re-runs the analysis once it settles."""

    def _connect_options(self) -> None:
        self._options_timer = QTimer(self)
        self._options_timer.setSingleShot(True)
        self._options_timer.setInterval(APPLY_DELAY_MS)
        self._options_timer.timeout.connect(self.run_analysis)
        self.sum_spin.setValue(self.view_model.sum_count)
        self.sum_spin.valueChanged.connect(self._sum_changed)
        self.gap_guard_spin.setValue(self.view_model.state.corrections.gap_guard_px)
        self.gap_guard_spin.valueChanged.connect(self._gap_guard_changed)
        self.bad_pixels_check.setChecked(self.view_model.state.corrections.bad_pixels)
        self.bad_pixels_check.toggled.connect(self._bad_pixels_changed)
        self.background_button.clicked.connect(self._choose_background)
        self.background_clear_button.clicked.connect(self._clear_background)
        self.flat_field_button.clicked.connect(lambda: self.load_flat_field())
        self.flat_field_clear_button.clicked.connect(self._clear_flat_field)
        for spin in (self.background_scale_spin, self.background_frame_spin):
            spin.valueChanged.connect(self._background_changed)
        self.background_scale_auto.toggled.connect(self._background_changed)
        self.background_transmission_check.toggled.connect(self._background_transmission_toggled)
        self.background_transmission_spin.valueChanged.connect(self._background_changed)
        self.background_scale_label.linkActivated.connect(self._use_background_ratio)
        for widget in (self.minimum_check, self.maximum_check):
            widget.toggled.connect(self._limits_changed)
        for spin in (self.minimum_spin, self.maximum_spin):
            spin.valueChanged.connect(self._limits_changed)
        self.refraction_check.toggled.connect(self._refraction_changed)
        self.critical_angle_spin.valueChanged.connect(self._critical_angle_typed)
        self.critical_angle_spin.lineEdit().textEdited.connect(self._critical_angle_edited)
        self.critical_angle_composition_button.clicked.connect(self.critical_angle_from_composition)
        self.film_controls.compositionRequested.connect(self.film_constants_from_composition)
        self.polarization_check.toggled.connect(self._propose_polarization)  # before the factor is used
        for widget in (self.solid_angle_check, self.polarization_check):
            widget.toggled.connect(self._intensity_changed)
        self.polarization_spin.valueChanged.connect(self._polarization_typed)
        self.polarization_spin.valueChanged.connect(self._intensity_changed)
        self.corrections_spread_label.linkActivated.connect(self._turn_on_corrections)
        self.film_controls.changed.connect(self._intensity_changed)
        for spin in (self.in_plane_spin, self.out_of_plane_spin):
            spin.valueChanged.connect(self._sector_widths_changed)
        self.bins_spin.valueChanged.connect(self._bins_changed)
        self.giwaxs_section.expandedChanged.connect(self._reveal_cut_grid)
        self.x_axis_control.activated.connect(self._x_axis_changed)
        self.sector_check.toggled.connect(self._sector_changed)
        for spin in (self.sector_chi_min, self.sector_chi_max, self.sector_q_min, self.sector_q_max):
            spin.valueChanged.connect(self._sector_changed)
        self.box_check.toggled.connect(self._box_changed)
        for spin in (self.box_par_min, self.box_par_max, self.box_qz_min, self.box_qz_max):
            spin.valueChanged.connect(self._box_changed)
        self.detector_view.boxChanged.connect(self._box_dragged)
        self.sector_grid.setEnabled(False)
        self.box_grid.setEnabled(False)
        for spin in (self.polarization_spin, self.critical_angle_spin):
            spin.setEnabled(False)
        self._connect_reduction_errors()
        self._connect_normalisation()

    def _options_changed(self) -> None:
        self._options_timer.start()

    def _sum_changed(self, value: int) -> None:
        self._show_sum_tools(None)
        self.view_model.set_sum_count(value)
        self._options_changed()

    # -- corrections -------------------------------------------------------------------

    def _gap_guard_changed(self, value: int) -> None:
        self.view_model.set_gap_guard(value)
        self._options_changed()

    def _bad_pixels_changed(self, enabled: bool) -> None:
        self.view_model.set_bad_pixels(enabled)
        self._options_changed()

    def _choose_background(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, tr("Background frame"), self._last_folder, FILE_FILTER
        )
        if path:
            self._apply_background(path)

    def _apply_background(self, path: str) -> None:
        self.view_model.set_background(
            path,
            frame=self.background_frame_spin.value(),
            scale=self._entered_background_scale(),
            auto=self.background_scale_auto.isChecked(),
            transmission=(self.background_transmission_spin.value() if self.background_transmission_check.isChecked()
                          else None),
        )
        self.background_label.setText(Path(path).name)
        self.background_label.setToolTip(path)
        self._options_changed()

    def _clear_background(self) -> None:
        self.view_model.set_background(None)
        self.background_label.setText(tr("No background"))
        self.background_label.setToolTip("")
        self._options_changed()

    def _background_transmission_toggled(self, checked: bool) -> None:
        self.background_transmission_spin.setEnabled(bool(checked))
        self._background_changed()

    def _background_changed(self, *_args) -> None:
        path = self.view_model.state.corrections.background_path
        if path:
            self._apply_background(path)

    def load_flat_field(self, path: str | Path | None = None) -> bool:
        """Divide every frame by a flat field (asks for one when ``path`` is ``None``); ``True`` when it was taken.
        One that cannot be read or is not of the size of the frame shown is refused with the reason."""
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr("Flat field"), self._last_folder, FLAT_FIELD_FILTER)
            if not path:
                return False
        path = Path(path)
        try:
            use = self.view_model.check_flat_field(path)
        except OSError as exc:
            self._status(trf("Could not read the flat field: {error}", error=exc.strerror or exc), "error")
            return False
        except ValueError as exc:  # the application's sentence: another size, not an image, no pixel above 0
            self._status(trf("Flat field not loaded: {error}", error=message_text(exc)), "error")
            return False
        self.view_model.set_flat_field(path)
        self._show_flat_field()
        self._status(trf("Flat field {name}: {count} pixels left out", name=use.name, count=use.masked_pixels), "ok")
        self.run_analysis()  # a file chosen, as a mask loaded: at once
        return True

    def _clear_flat_field(self) -> None:
        self.view_model.set_flat_field(None)
        self._show_flat_field()
        self.run_analysis()

    def _show_flat_field(self) -> None:
        """The flat field's file, and what it did to the frame shown (its mean and the pixels it leaves out)."""
        path = self.view_model.state.corrections.flat_field_path
        self.flat_field_label.setText(Path(path).name if path else tr("No flat field"))
        self.flat_field_label.setToolTip(path or "")
        analysis = self.view_model.state.analysis
        use = getattr(analysis, "flat_field", None) if path else None
        if use is not None and use.path == str(path):
            self.flat_field_status.setText(trf(
                "Normalised by its mean {mean}; {count} pixels at or below {floor} left out",
                mean=f"{use.mean:.4g}", count=use.masked_pixels, floor=f"{use.floor:g}"))
        self.flat_field_status.setVisible(use is not None and use.path == str(path))

    def _limits_changed(self, *_args) -> None:
        self.view_model.set_valid_range(
            self.minimum_spin.value() if self.minimum_check.isChecked() else None,
            self.maximum_spin.value() if self.maximum_check.isChecked() else None,
        )
        self._options_changed()

    def _critical_angle_typed(self, *_args) -> None:
        self._critical_angle_untouched = False
        self._refraction_changed()

    def _critical_angle_edited(self, *_args) -> None:
        """Typed into the field (the starting value typed again changes no value): no longer the field's default."""
        first = getattr(self, "_critical_angle_untouched", True)
        self._critical_angle_untouched = False
        if first and self.refraction_check.isChecked():
            self._refraction_changed()

    def _refraction_changed(self, *_args, source: str = CRITICAL_ENTERED) -> None:
        on = self.refraction_check.isChecked()
        self.critical_angle_spin.setEnabled(on)
        self._close_critical_default_toast()  # (a value typed, composed or unticked: its warning goes)
        if on and source == CRITICAL_ENTERED and getattr(self, "_critical_angle_untouched", True):
            source = CRITICAL_DEFAULT  # ticked with the field's starting value: no film's αc
            self._critical_default_toast = show_toast(
                self.window(), trf(CRITICAL_DEFAULT_TOAST, critical=f"{self.critical_angle_spin.value():g}"),
                level="warning", timeout_ms=20000)
        self.view_model.set_critical_angle(self.critical_angle_spin.value() if on else None, source)
        self._options_changed()

    def _close_critical_default_toast(self) -> None:
        toast, self._critical_default_toast = getattr(self, "_critical_default_toast", None), None
        if toast is not None:
            try:
                toast.close()
            except RuntimeError:  # (closed and deleted already)
                pass

    def _film_from_composition(self, absorption: bool = False):
        """The film of From composition… (``None``: cancelled), at the wavelength of the frame on screen: from the
        formula typed or a phase of Phases (``absorption``: for the absorption correction, no assumed β)."""
        from ..film_composition_dialog import FilmCompositionDialog

        analysis = self.view_model.state.analysis
        wavelength = getattr(getattr(analysis, "geometry", None), "wavelength_angstrom", None)
        formula, density, phase = getattr(self, "_film_composition", ("", "", ""))
        phases = tuple(spec for spec in getattr(getattr(self, "indexing", None), "phases", ())
                       if spec.visible and spec.source)  # shown, and from a CIF (a typed cell has no composition)
        dialog = FilmCompositionDialog(self, wavelength_angstrom=wavelength, formula=formula, density=density,
                                       phases=phases, phase=phase, mixture=getattr(self, "_film_mixture", ("", "")),
                                       absorption=absorption)
        try:
            if dialog.exec_() != QDialog.Accepted or dialog.film is None:
                return None
            self._film_composition = (dialog.formula_edit.text(), dialog.density_edit.text(), dialog.phase_name)
            self._film_mixture = dialog.mixture
            return dialog.film
        finally:
            dialog.deleteLater()

    def critical_angle_from_composition(self) -> None:
        """Corrections ▸ Refraction in the film: αc from the film's formula and density, and ticked."""
        film = self._film_from_composition()
        if film is None:
            return
        with QSignalBlocker(self.critical_angle_spin), QSignalBlocker(self.refraction_check):
            self.critical_angle_spin.setValue(round(film.critical_angle_deg, 3))
            self.refraction_check.setChecked(True)
        self._critical_angle_untouched = False
        self._refraction_changed(source=composition_source(film))

    def film_constants_from_composition(self) -> None:
        """Intensity corrections ▸ Absorption in the film: δ and β from the film's formula and density."""
        film = self._film_from_composition(absorption=True)
        if film is not None and film.beta_assumed:  # (an assumed β would set the absorption: left to type)
            why = (NO_BETA, {"elements": ", ".join(film.f1_as_z)}) if film.f1_as_z else (NO_BETA_FILM, {})
            self.film_controls.set_constants(film.delta, None, why=why)
        elif film is not None:
            self.film_controls.set_constants(film.delta, film.beta)

    def _propose_polarization(self, on: bool) -> None:
        """Ticked: the factor of the source the wavelength says (0 for a laboratory Kα line, else a synchrotron's
        0.99), unless another factor was entered."""
        if not on or self.polarization_spin.value() not in (0.0, SYNCHROTRON_POLARIZATION):
            return
        analysis = self.view_model.state.analysis
        geometry = None if analysis is None else analysis.geometry
        factor = assumed_polarization(None if geometry is None else geometry.wavelength_angstrom)[0]
        with QSignalBlocker(self.polarization_spin):
            self.polarization_spin.setValue(factor)
        self._polarization_proposed = True

    def _polarization_typed(self, *_args) -> None:
        """The factor was entered (by hand or from saved settings): it no longer follows the source."""
        self._polarization_proposed = False

    def follow_source_polarization(self, analysis) -> bool:
        """A frame of another source than the one the ticked factor was proposed for (a laboratory Kα line or a
        synchrotron): the proposed factor follows the source and the frame is analysed again (True). A factor
        typed by hand stays."""
        factor = self.view_model.state.corrections.polarization
        geometry = getattr(analysis, "geometry", None)
        untouched = self.polarization_spin.value() in (0.0, SYNCHROTRON_POLARIZATION)
        if factor is None and geometry is not None and untouched:
            with QSignalBlocker(self.polarization_spin):  # (unticked: show the factor a tick would use for this source)
                self.polarization_spin.setValue(assumed_polarization(geometry.wavelength_angstrom)[0])
        if factor is None or geometry is None or not getattr(self, "_polarization_proposed", False):
            return False
        proposed, source, line = assumed_polarization(geometry.wavelength_angstrom)
        if proposed == factor:
            return False
        with QSignalBlocker(self.polarization_spin):
            self.polarization_spin.setValue(proposed)
        show_toast(self.window(), trf(POLARIZATION_FOLLOWS_LAB if source == "laboratory" else POLARIZATION_FOLLOWS,
                                      factor=f"{proposed:g}", line=line or ""), level="warning", timeout_ms=20000)
        self._intensity_changed()
        return True

    def reset_intensity_corrections(self) -> None:
        """Clear: the intensity corrections, the film's refraction and the Lorentz factor belong to the sample and
        the source of the data set cleared; they are off again, as before the first file."""
        for check in (self.solid_angle_check, self.polarization_check, self.film_controls.check,
                      self.refraction_check, self.lorentz_check):
            with QSignalBlocker(check):
                check.setChecked(False)
        self.film_controls.restore(replace(self.view_model.state.corrections, film_thickness_nm=None,
                                           attenuation_length_um=None, film_cif_path=None, film_delta=None,
                                           film_beta=None))
        self.film_controls.forget_lengths()
        self.polarization_spin.setEnabled(False)
        self._polarization_proposed = False
        self.orientation_polar_check.setEnabled(True)
        self.critical_angle_spin.setEnabled(False)
        self._critical_angle_untouched = True
        self.lorentz_band_spin.setEnabled(False)
        self.view_model.set_intensity_corrections(solid_angle=False, polarization=None, film_thickness_nm=None,
                                                  attenuation_length_um=None)
        self.view_model.set_critical_angle(None)
        self.view_model.set_lorentz(False)

    def _intensity_changed(self, *_args) -> None:
        self.polarization_spin.setEnabled(self.polarization_check.isChecked())
        self.orientation_polar_check.setEnabled(not self.polarization_check.isChecked())
        self.view_model.set_intensity_corrections(
            solid_angle=self.solid_angle_check.isChecked(),
            polarization=self.polarization_spin.value() if self.polarization_check.isChecked() else None,
            **self.film_controls.values(),
        )
        self._options_changed()

    # -- GIWAXS ------------------------------------------------------------------------

    def _sector_widths_changed(self, *_args) -> None:
        self.view_model.set_sector_widths(self.in_plane_spin.value(), self.out_of_plane_spin.value())
        self._options_changed()

    def show_film_critical_angle(self) -> None:
        """Open Mask & corrections at the film's critical angle (Corrections ▸ Refraction in the film, αc): the
        Results numbers link here when the film thickness needs it."""
        self.show_step("mask")
        self.corrections_section.set_expanded(True)
        QTimer.singleShot(0, self._scroll_to_critical_angle)

    def _scroll_to_critical_angle(self) -> None:
        self.step_pages["mask"].ensureWidgetVisible(self.critical_angle_spin, 0, 24)
        self.refraction_check.setFocus(Qt.OtherFocusReason)

    def _reveal_cut_grid(self, open_: bool) -> None:
        if open_ and self.giwaxs_section.isVisible():
            QTimer.singleShot(0, self._scroll_to_grid)

    def _scroll_to_grid(self) -> None:
        if self.bins_spin.isVisible():
            self.step_pages["cuts"].ensureWidgetVisible(self.x_axis_control, 0, 12)

    def _cut_mode_texts(self, transmission: bool) -> None:
        self.giwaxs_section.toggle_button.setToolTip(
            tr("All azimuths. χ is 0° to the right and 90° up.") if transmission
            else tr("χ = 0° is the surface normal, ±90° the sample plane."))
        for widget in (self.box_check, self.box_grid, self.box_hint):
            widget.setVisible(not transmission)
        for action in (self.region_add_in_plane_action, self.region_add_out_of_plane_action):
            action.setVisible(not transmission)
        self.horizontal_pair.setVisible(transmission)
        self.region_both_check.setToolTip(
            tr("Fold the upper and lower halves onto |χ|.") if transmission
            else tr("GIWAXS patterns are symmetric in ±q∥: take the χ range on both sides, folded onto |χ|"))

    def _bins_changed(self, value: int) -> None:
        self.view_model.set_radial_bins(value or None)
        self._options_changed()

    def _x_axis_changed(self, _index: int) -> None:
        self.view_model.set_x_axis(self.x_axis_control.currentData())
        self._options_changed()

    def _sector_changed(self, *_args) -> None:
        enabled = self.sector_check.isChecked()
        self.sector_grid.setEnabled(enabled)
        if not enabled:
            self.view_model.set_sector(None)
        else:
            q_min = self.sector_q_min.value() or None
            q_max = self.sector_q_max.value() or None
            self.view_model.set_sector(
                (self.sector_chi_min.value(), self.sector_chi_max.value()), (q_min, q_max)
            )
        self._options_changed()

    def _box_changed(self, *_args) -> None:
        enabled = self.box_check.isChecked()
        self.box_grid.setEnabled(enabled)
        self._show_box_hint()
        if not enabled:
            self.view_model.set_box(None)
        else:
            self.view_model.set_box(
                (self.box_par_min.value(), self.box_par_max.value()),
                (self.box_qz_min.value(), self.box_qz_max.value()),
            )
        self._options_changed()

    def _show_box_hint(self) -> None:
        """Under the q box: its units, and where it lies (its centre's |q| and χ, how far its cuts run from |q|)."""
        if not self.box_check.isChecked():
            self.box_hint.setText(tr(BOX_UNITS))
            return
        q, chi, z, par = box_angles((self.box_par_min.value(), self.box_par_max.value()),
                                    (self.box_qz_min.value(), self.box_qz_max.value()))
        self.box_hint.setText(trf(BOX_WHERE, q=f"{q:.3f}", chi=f"{chi:.0f}", z=f"{z:.0f}", par=f"{par:.0f}"))

    def _box_dragged(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """The rectangle moved on the q map: take its corners as the q box."""
        spins = (self.box_par_min, self.box_par_max, self.box_qz_min, self.box_qz_max)
        for spin, value in zip(spins, (x0, x1, y0, y1)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        if not self.box_check.isChecked():
            self.box_check.setChecked(True)  # also applies the box
            return
        self._box_changed()

    def _sync_options(self, kind) -> None:
        """GIWAXS cuts only make sense for a GIWAXS reduction; the GISAXS ones for GISAXS. In transmission the cut
        regions (rings, sectors) apply, the in-/out-of-plane sectors and the GIWAXS corrections do not."""
        grazing_wide = kind not in ("gisaxs", "transmission")
        self.giwaxs_section.setEnabled(kind in ("giwaxs", "transmission"))
        self.giwaxs_section.setVisible(kind != "gisaxs")
        self._cut_mode_texts(kind == "transmission")
        self.regions_panel.setVisible(kind in ("giwaxs", "transmission"))
        self.gisaxs_cuts.setVisible(kind == "gisaxs")
        self.mirror_fill_check.setVisible(grazing_wide)  # a GIWAXS correction: not offered for GISAXS
        self.background_transmission_row.setVisible(kind == "transmission")  # T_B: SAXS in transmission only
        self.intensity_section.setVisible(grazing_wide)  # GIWAXS corrections: not offered for GISAXS
        self._sync_grazing_controls(kind in ("gisaxs", "giwaxs"))
        self._show_flat_field()  # (GISAXS and GIWAXS) what it did to the frame now shown
        self._sync_reduction_errors()
        self._show_normalisation()  # what the header offers, and by what the frame was multiplied


    def _sync_grazing_controls(self, grazing: bool) -> None:
        """In transmission there is no incidence angle and no film surface: αi, Keep entered αi, ψ and the film's αc
        are greyed out, with the reason in their tooltips (not hidden: Auto decides the technique frame by frame, and
        controls that come and go confuse more). Measure from Frame follows its own rule (``sample_roll``); the αi
        field's tooltip is rebuilt by ``_show_incidence_state``."""
        self.incidence_spin.setEnabled(grazing)
        self._show_incidence_state()
        widgets = [getattr(self, name, None) for name in (
            "incidence_lock_check", "sample_roll_spin", "refraction_check", "critical_angle_composition_button")]
        for widget in filter(None, widgets):
            explain_disabled(widget, None if grazing else NOT_IN_TRANSMISSION)
        if getattr(self, "critical_angle_spin", None) is not None:
            self.critical_angle_spin.setEnabled(grazing and self.refraction_check.isChecked())


__all__ = ["OptionsMixin"]
