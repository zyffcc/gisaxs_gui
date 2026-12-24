"""Behaviour of the Phases window: edit the phases, show their reflections, fit the pole figure of a ring.

The phases are the page's ``IndexingModel``; every change draws the overlay again (``page.indexing_changed``).
The pole figure is fitted on the task runner and drawn here: the folded (I(χ) − b) sin χ of the ring in
Analyze's I(χ) window (points, unmeasured bins left out) and the fitted distribution (line)."""

from __future__ import annotations

from functools import partial
import weakref
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtWidgets import QCheckBox, QDialog, QFileDialog, QTableWidgetItem, QWidget

from src.gimap.app.presentation.components.inputs import return_enters_fields
from src.gimap.app.presentation.components.toast import show_toast
from src.gimap.app.presentation.i18n import language_changed, tr, trf
from src.gimap.app.presentation.theme import theme_color, theme_manager

from ..application.export_record import export_stem
from ..application.indexing import POWDER, PhaseSpec, edited_name, table_rows
from ..application.pole_figure import AUTO_DIRECTION, pole_figure
from ..domain.crystal.phase_library import GROUPS, LIBRARY, library_phase
from ..domain.crystal.pole_models import MODELS
from .cell_refinement_panel import CellRefinementMixin
from .cell_system import free, system_of, tied
from .texts import message_text
from .crystal_orientation_panel import CrystalOrientationMixin
from .indexing_export import write_crystal_export, write_pole_export
from .indexing_texts import (
    MODEL_NAMES,
    centring_shown,
    orientation_text,
    phase_cell_text,
    phase_notes,
    pole_result_text,
    ring_text,
    symmetry_text,
)
from .views.indexing_view import IndexingView

POLE_POINTS, POLE_LEFT_OUT, POLE_MODEL, POLE_TWO = "#2563eb", "#9ca3af", "#f97316", "#059669"


def _item(text: str, data=None) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    if data is not None:
        item.setData(Qt.UserRole, data)
    return item


def _number(value, digits: int) -> str:
    return "" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


class _VisibilityCheck(QCheckBox):
    """The Show column contains one control. Its whole cell toggles the phase."""

    def hitButton(self, position):  # noqa: N802 - Qt API
        return self.rect().contains(position)


LIBRARY_ADDED = "Added {name}: {reference}."
STRUCTURE_FROM = "Structure: {reference}"
"""A phase of GIMaP's library: where its cell and atoms come from."""


POLE_STALE = "The frame was analysed again: press Fit Pole Figure for its pole figure."

COMPOSITION_OFF = ("Its atom sites do not add up to the CIF's formula × Z: peak positions stand, its computed "
                   "intensities may be off (Symmetry column).")
"""What the line under the buttons says after reading a CIF whose sites and formula disagree (in place of
“See the Symmetry column.”)."""


class IndexingPanel(QDialog, IndexingView, CrystalOrientationMixin, CellRefinementMixin):
    def __init__(self, page: QWidget):
        super().__init__(page)
        self.setWindowFlag(Qt.Tool, True)
        self._page = page
        self._filling = False
        self._rows: list[dict] = []
        self._read_messages = []
        self.setup_ui(self)
        return_enters_fields(self)  # (Return in a cell length: not Add from CIF…)
        self.buttons.rejected.connect(self.close)
        self.add_cif_button.clicked.connect(self._add_cif)
        self.add_cell_button.clicked.connect(self._add_cell)
        self._fill_library_menu()
        self.remove_button.clicked.connect(self._remove)
        self.rank_phases_button.clicked.connect(self._rank_phases)
        self.phase_table.itemSelectionChanged.connect(self._fill_editor)
        self.name_edit.editingFinished.connect(self._edited)
        for spin in (*self.cell_spins, *self.angle_spins, *self.index_spins):
            spin.valueChanged.connect(lambda _value: self._edited())
        self.centring_combo.currentIndexChanged.connect(lambda _index: self._edited())
        self.system_combo.currentIndexChanged.connect(self._system_chosen)
        self.orientation_combo.currentIndexChanged.connect(lambda _index: self._edited())
        for widget in (self.q_max_spin, self.critical_spin):
            widget.valueChanged.connect(lambda _value: self._settings_edited())
        for check in (self.refraction_check, self.reflected_check, self.labels_check):
            check.toggled.connect(lambda _on: self._settings_edited())
        self.use_reflection_button.clicked.connect(self._use_reflection)
        self.fit_button.clicked.connect(self.fit_pole)
        self.export_button.clicked.connect(self._export)
        self.pole_plot.saveFigureRequested.connect(lambda: self._page.save_plot(
            self.pole_plot, "crystal_orientation" if self._crystal_mode() else "pole_figure"))
        self.pole_plot.saveDataRequested.connect(self._export)
        self.background_check.toggled.connect(lambda on: self.background_spin.setEnabled(not on))
        self.direction_combo.currentIndexChanged.connect(self._direction_chosen)
        self.direction_combo.activated.connect(self._direction_picked)
        self._direction_chosen()
        self._direction_from, self._auto_window = "default", None  # (default, auto: from the bins, user)
        self._displayed_pole = None
        self._pole_source = None  # (a weak reference to the analysis the pole figure shown was fitted on)
        self._setup_crystal_orientation()
        self._setup_cell()
        language_changed().connect(self._refresh_language)
        theme_manager().changed.connect(self._theme_changed)  # the warning colour of a phase
        self._fill_settings()

    def _refresh_language(self, *_args) -> None:
        last_read = self.status_label.text() == getattr(self, "_last_read_text", None)
        self.refresh()
        if last_read:
            self._show_read_messages()
        if self._crystal_mode():
            self._show_crystal_ring()
        elif self._displayed_pole is not None:
            self._show_pole(self._displayed_pole)

    def _theme_changed(self, *_args) -> None:
        self.refresh()

    @property
    def model(self):
        return self._page.indexing

    # -- phases ---------------------------------------------------------------------------

    def _add_cif(self) -> None:
        frame = self._page.view_model.current_path
        paths, _filter = QFileDialog.getOpenFileNames(
            self, tr("Add Phase from CIF"), str(Path(frame).parent) if frame else "",
            tr("CIF files (*.cif);;All files (*)"))
        messages = []
        selected = None
        for path in paths:
            try:
                selected = self.model.add_cif(path)
            except (OSError, ValueError) as error:
                messages.append((Path(path).name, None, str(error), False))
                continue
            spec = self.model.phases[selected]
            mismatch = bool(spec.composition.get("composition_warning"))
            messages.append((Path(path).name, spec.name, None, COMPOSITION_OFF if mismatch else bool(spec.warnings)))
        if selected is not None:
            self._changed(select=selected)
        if messages:
            self._read_messages = messages
            self._show_read_messages()

    def _fill_library_menu(self) -> None:
        """Add Common Phase: the library's phases by group, each with its reference as tooltip."""
        for group in GROUPS:
            self.library_menu.addSection(group)
            for entry in LIBRARY:
                if entry.group == group:
                    action = self.library_menu.addAction(entry.name)
                    action.setToolTip(entry.citation())
                    action.setData(entry.key)
                    action.triggered.connect(partial(self._add_library, entry.key))

    def _add_library(self, key: str, _checked: bool = False) -> None:
        entry = library_phase(key)
        index = self.model.add_cif(entry.source)
        if tr(entry.name) != entry.name:
            self.model.replace(index, name=tr(entry.name))
        self._changed(select=index)
        self._read_messages = [(None, key, None, False)]
        self._show_read_messages()

    def _show_read_messages(self):
        lines = []
        for file, name, error, warning in self._read_messages:
            if file is None:  # a phase of the library (``name``: its key)
                entry = library_phase(name)
                lines.append(trf(LIBRARY_ADDED, name=tr(entry.name), reference=entry.citation()))
            elif error is not None:
                lines.append(f"{file} — " + trf("Could not read the CIF: {error}", error=tr(error)))
            else:
                read = trf("Read {name} from {file}.", name=name, file=file)
                said = tr(warning) if isinstance(warning, str) else tr("See the Symmetry column.")
                lines.append(read + (" ⚠ " + said if warning else ""))
        self._last_read_text = "\n".join(lines)
        self.status_label.setText(self._last_read_text)

    def _rank_phases(self) -> None:
        from .phase_ranking_dialog import PhaseRankingDialog

        dialog = getattr(self, "_ranking_dialog", None)
        if dialog is None:
            dialog = self._ranking_dialog = PhaseRankingDialog(self)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()  # (in front of Phases, which is a window of its own)

    def _add_cell(self) -> None:
        index = self.model.add(PhaseSpec(trf("Phase {n}", n=len(self.model.phases) + 1),
                                         (5.0, 5.0, 5.0, 90.0, 90.0, 90.0), "P", orientation=POWDER))
        self._changed(select=index)

    def _remove(self) -> None:
        index = self._selected()
        if index is None:
            return
        self._chosen_system = None  # (kept by row: the rows below move up)
        self.model.remove(index)
        self._changed(select=min(index, len(self.model.phases) - 1))

    def _selected(self) -> Optional[int]:
        rows = self.phase_table.selectionModel().selectedRows() if self.phase_table.selectionModel() else []
        return rows[0].row() if rows and rows[0].row() < len(self.model.phases) else None

    def _fill_editor(self) -> None:
        index = self._selected()
        enabled = index is not None
        for widget in (self.name_edit, *self.cell_spins, *self.angle_spins, self.system_combo, self.centring_combo,
                       self.orientation_combo, *self.index_spins, self.remove_button):
            widget.setEnabled(enabled)
        if index is None:
            self.symmetry_label.setText("")
            self.symmetry_label.setToolTip("")
            return
        spec = self.model.phases[index]
        self._filling = True
        try:
            self.name_edit.setText(spec.name)
            for spin, value in zip((*self.cell_spins, *self.angle_spins), spec.cell):
                spin.setValue(float(value))
            chosen = getattr(self, "_chosen_system", None)  # (a cubic cell also satisfies tetragonal…)
            system = (chosen[2] if chosen and chosen[:2] == (index, spec.name)
                      and tied(spec.cell, chosen[2]) == tuple(spec.cell) else system_of(spec.cell))
            self.system_combo.setCurrentIndex(self.system_combo.findData(system))
            self._grey_tied()
            letter, tip, editable = centring_shown(spec)  # a CIF phase: its space group's letter, greyed
            index_ = self.centring_combo.findText(letter) if letter else -1
            self.centring_combo.setCurrentIndex(index_)
            self.centring_combo.setEnabled(editable)
            self.centring_combo.setToolTip(tip)
            self.orientation_combo.setCurrentIndex(max(0, self.orientation_combo.findData(spec.orientation)))
            for spin, value in zip(self.index_spins, spec.indices):
                spin.setValue(int(value))
                spin.setEnabled(spec.orientation != POWDER)
            notes = phase_notes(spec)
            summary = symmetry_text(spec)
            if spec.reference:
                summary += "\n" + trf(STRUCTURE_FROM, reference=spec.reference)
            if spec.composition_text():
                summary += "\n" + message_text(spec.composition_text())
                if spec.composition.get("composition_note"):
                    summary += " " + tr(spec.composition["composition_note"])
            detail = summary + ("\n" + notes if notes else "")
            self.symmetry_label.setText(detail if spec.warnings else summary)
            self.symmetry_label.setToolTip(detail)
        finally:
            self._filling = False

    def _edited(self) -> None:
        index = self._selected()
        if self._filling or index is None:
            return
        indices = tuple(spin.value() for spin in self.index_spins)
        orientation = self.orientation_combo.currentData()
        if orientation != POWDER and not any(indices):
            self.status_label.setText(tr("The orientation needs indices other than 0 0 0."))
            return
        cell = self._tie_cell()
        try:
            PhaseSpec("check", cell).phase()
        except ValueError as error:
            self.status_label.setText(tr(str(error)))
            return
        spec = self.model.phases[index]
        centring = self.centring_combo.currentText() if self.centring_combo.isEnabled() else spec.centring
        name = edited_name(self.name_edit.text().strip() or spec.name, cell, spec.cif_cell)
        chosen = getattr(self, "_chosen_system", None)
        if chosen and chosen[:2] == (index, spec.name):  # the crystal system chosen stays with the renamed phase
            self._chosen_system = (index, name, chosen[2])
        self.model.replace(index, name=name, cell=cell, centring=centring, orientation=orientation, indices=indices)
        for spin in self.index_spins:
            spin.setEnabled(orientation != POWDER)
        self._changed(select=index)

    def _system_chosen(self, _index) -> None:
        if not self._filling:
            index = self._selected()
            name = self.model.phases[index].name if index is not None else None
            self._chosen_system = (index, name, self.system_combo.currentData())
        self._edited()

    def _tie_cell(self) -> tuple:
        """The cell typed, with the values its crystal system ties or fixes set (and shown) from the free ones."""
        spins = (*self.cell_spins, *self.angle_spins)
        cell = tied([spin.value() for spin in spins], self.system_combo.currentData() or "triclinic")
        filling, self._filling = self._filling, True
        try:
            for spin, value in zip(spins, cell):
                if spin.value() != value:
                    spin.setValue(value)
        finally:
            self._filling = filling
        self._grey_tied()
        return cell

    def _grey_tied(self) -> None:
        typed = free(self.system_combo.currentData() or "triclinic")
        for spin, can_type in zip((*self.cell_spins, *self.angle_spins), typed):
            spin.setEnabled(can_type and self.system_combo.isEnabled())

    def _visibility(self, index: int, visible: bool) -> None:
        self.model.replace(index, visible=bool(visible))
        self._page.indexing_changed()

    def _changed(self, select: Optional[int] = None) -> None:
        self._page.indexing_changed()
        if select is not None and 0 <= select < self.phase_table.rowCount():
            self.phase_table.selectRow(select)

    # -- settings -------------------------------------------------------------------------

    def _fill_settings(self) -> None:
        settings = self.model.settings
        self._filling = True
        try:
            self.q_max_spin.setValue(settings.q_max)
            self.critical_spin.setValue(settings.critical_angle_deg)
            self.refraction_check.setChecked(settings.refraction)
            self.reflected_check.setChecked(settings.reflected)
            self.labels_check.setChecked(settings.label_fraction > 0)
            self.reflected_check.setEnabled(settings.refraction)
            self.critical_spin.setEnabled(settings.refraction)
        finally:
            self._filling = False

    def _settings_edited(self) -> None:
        if self._filling:
            return
        self.reflected_check.setEnabled(self.refraction_check.isChecked())
        self.critical_spin.setEnabled(self.refraction_check.isChecked())
        self.model.set_settings(
            q_max=self.q_max_spin.value(), refraction=self.refraction_check.isChecked(),
            critical_angle_deg=self.critical_spin.value(), reflected=self.reflected_check.isChecked(),
            label_fraction=0.05 if self.labels_check.isChecked() else 0.0,
        )
        self._page.indexing_changed()

    # -- tables ---------------------------------------------------------------------------

    def refresh(self) -> None:
        """The phase list, the overlay settings, the reflections and the ring of I(χ) as they are now (also after a
        project replaced them)."""
        self._fill_settings()
        dialog = getattr(self, "_ranking_dialog", None)
        if dialog is not None:
            dialog.sync_phases()
        selected = self._selected()
        with QSignalBlocker(self.phase_table):
            self.phase_table.setRowCount(len(self.model.phases))
            for row, spec in enumerate(self.model.phases):
                check = _VisibilityCheck(self.phase_table)
                check.setChecked(spec.visible)
                check.toggled.connect(lambda on, index=row: self._visibility(index, on))
                self.phase_table.setCellWidget(row, 0, check)
                name = _item(spec.name)
                name.setForeground(_color(spec.color))
                if spec.formula:
                    name.setToolTip(trf("Formula: {formula}", formula=spec.formula))
                self.phase_table.setItem(row, 1, name)
                self.phase_table.setItem(row, 2, _item(phase_cell_text(spec)))
                symmetry = _item(symmetry_text(spec))
                notes = phase_notes(spec)
                symmetry.setToolTip(symmetry.text() + ("\n" + notes if notes else ""))
                if spec.warnings:  # kept while the phase is listed, not a status line the next action replaces
                    symmetry.setForeground(_color(theme_color("warning")))
                self.phase_table.setItem(row, 3, symmetry)
                self.phase_table.setItem(row, 4, _item(orientation_text(spec)))
        if selected is not None and selected < len(self.model.phases):
            self.phase_table.selectRow(selected)
        elif self.model.phases and selected is None:
            self.phase_table.selectRow(0)
        self._fill_editor()
        self._fill_reflections()
        self.ring_label.setText(ring_text(self._page.view_model.state.analysis))
        self._forget_stale_pole()
        self._refresh_crystal_options()
        self._refresh_cell()
        self.reflected_check.setEnabled(self.refraction_check.isChecked())
        self.critical_spin.setEnabled(self.refraction_check.isChecked())

    def _fill_reflections(self) -> None:
        overlays = self._page.indexing_overlays()
        rows = []
        for overlay in overlays:
            rows += table_rows(overlay)
        self._rows = rows
        table = self.reflection_table
        table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            values = (row["phase"], row["hkl"], _number(row["d_A"], 4), _number(row["q"], 4),
                      _number(row["q_parallel"], 4), _number(row["qz"], 4), _number(row["chi_deg"], 1),
                      str(row["multiplicity"]), f"{row['f2']:.4g}", _number(row["intensity"], 1))
            for column, text in enumerate(values):
                table.setItem(index, column, _item(text, index if column == 0 else None))
        if not overlays and self.model.phases:
            self.status_label.setText(tr("The overlay needs a GIWAXS frame with a geometry."))

    # -- pole figure ----------------------------------------------------------------------

    def _direction_chosen(self, *_args) -> None:
        self.direction_spin.setEnabled(self.direction_combo.currentData() == "set")

    def _direction_picked(self, *_args) -> None:
        self._direction_from = "user"

    def _direction(self) -> Optional[float]:
        key = self.direction_combo.currentData()
        return {"normal": 0.0, "plane": 90.0, "fitted": None}.get(key, self.direction_spin.value())

    def _fit_direction(self, window) -> Optional[float] | str:
        """The direction of a fit: chosen from the ring's strongest bins on its first fit and when the ring window has
        moved since, unless a direction was picked (``AUTO_DIRECTION``); else the one shown."""
        if self._direction_from == "default" or (self._direction_from == "auto" and window != self._auto_window):
            return AUTO_DIRECTION
        return self._direction()

    def _show_chosen_direction(self, result) -> None:
        """The direction chosen from the bins, shown in the dropdown (and used by Batch Export for every frame)."""
        if not getattr(result, "direction_from_bins", False):
            return
        key = {0.0: "normal", 90.0: "plane", None: "fitted"}.get(result.chi0_request, "fitted")
        with QSignalBlocker(self.direction_combo):
            self.direction_combo.setCurrentIndex(self.direction_combo.findData(key))
        self._direction_chosen()
        self._direction_from, self._auto_window = "auto", result.window

    def pole_options(self) -> dict:
        """The pole model, direction and χ limit of this tab for a batch (``OrientationSetup``); the defaults when
        the tab fits the crystal orientation of a phase."""
        model = self.model_combo.currentData()
        if model not in MODELS:
            return {}
        return {"model": model, "direction": self._direction(), "chi_max": float(self.chi_max_spin.value())}

    def _use_reflection(self) -> None:
        rows = self.reflection_table.selectionModel().selectedRows() if self.reflection_table.selectionModel() else []
        if not rows or rows[0].row() >= len(self._rows):
            self.status_label.setText(tr("Select a reflection in the table first."))
            return
        row = self._rows[rows[0].row()]
        half = max(0.01, 0.015 * row["q"])
        if row.get("chi_deg") is not None:
            self.direction_combo.setCurrentIndex(self.direction_combo.findData("set"))
            self.direction_spin.setValue(float(row["chi_deg"]))
            self._direction_from = "user"
        self.tabs.setCurrentIndex(2)
        page = self._page
        page.view_model.set_chi_window(row["q"] - half, row["q"] + half)
        page._after_indexing_analysis = self.fit_pole
        page.run_analysis()

    def fit_pole(self) -> None:
        """Fit the pole figure of the ring in Analyze's I(χ) window (on the task runner)."""
        if self._crystal_mode():
            self._fit_crystal_orientation()
            return
        analysis = self._page.view_model.state.analysis
        background = None if self.background_check.isChecked() else self.background_spin.value()
        reduction = None if analysis is None else analysis.reduction
        window = None if reduction is None else reduction.markers.get("chi_q_window")
        window = None if window is None else tuple(sorted(float(value) for value in window))
        model, direction = self.model_combo.currentData(), self._fit_direction(window)
        chi_max = self.chi_max_spin.value()
        self.result_label.setText(tr("Fitting the pole figure …"))
        source = weakref.ref(analysis)  # (not id(): a new analysis can take the id of one freed)
        self._page.tasks.submit(
            "pole_figure",
            lambda: pole_figure(analysis, model=model, chi0_deg=direction, background=background, chi_max=chi_max),
            on_done=lambda result: self._pole_ready(result, source),
            on_error=lambda message, _details: self.result_label.setText(tr(str(message))),
        )

    def _pole_ready(self, result, source=None) -> None:
        if source is not None and source() is not self._page.view_model.state.analysis:
            return  # (the frame was analysed again meanwhile: not its pole figure)
        self.model.last_pole = result
        self._displayed_pole, self._pole_source = result, source
        self._forget_written()  # (a new fit: the files written were of the one before)
        self._show_chosen_direction(result)
        if not self._crystal_mode():
            self._show_pole(result)

    def _forget_stale_pole(self) -> None:
        """A pole figure of an analysis no longer on screen (the frame analysed again: another αi, mask …) goes, so
        that it is neither shown nor exported with the new analysis; the line says to fit again."""
        if self._displayed_pole is None or self._pole_source is None \
                or self._pole_source() is self._page.view_model.state.analysis:
            return
        self.model.last_pole = self._displayed_pole = self._pole_source = None
        self._forget_written()
        if not self._crystal_mode():
            self.pole_plot.set_title("")
            self.pole_plot.set_curves([])
            self.result_label.setText(tr(POLE_STALE))

    def _forget_written(self) -> None:
        """The files written of a pole figure no longer shown: their line goes with it ("Wrote …0.200…" stayed
        under the pole figure of another frame)."""
        if getattr(self, "_wrote_text", None) and self.status_label.text() == self._wrote_text:
            self.status_label.clear()
        self._wrote_text = None

    def _show_pole(self, result) -> None:
        self.pole_plot.set_labels("χ (°)", tr("N(χ) ∝ crystallites per degree"))
        fit, profile = result.fit, result.fit.profile
        curves, colors, markers = [], [], []
        if profile is not None:
            shown = profile.measured & np.isfinite(profile.value)
            fitted = shown & (profile.chi <= result.chi_max)
            curves.append((tr("Measured N(χ)"), profile.chi[fitted], profile.value[fitted]))
            colors.append(POLE_POINTS)
            markers.append(True)
            if (shown & ~fitted).any():
                curves.append((tr("not fitted"), profile.chi[shown & ~fitted], profile.value[shown & ~fitted]))
                colors.append(POLE_LEFT_OUT)
                markers.append(True)
        two = result.two_directions
        if two is not None and two.found and two.curve_chi.size:  # (the model that describes the ring)
            curves.append((tr("Two directions and random"), two.curve_chi, two.curve_value))
            colors.append(POLE_TWO)
            markers.append(False)
        elif fit.ok and fit.curve_chi.size:
            curves.append((tr(MODEL_NAMES.get(fit.model, fit.model)), fit.curve_chi, fit.curve_value))
            colors.append(POLE_MODEL)
            markers.append(False)
        self.pole_plot.set_curves(curves, colors, markers=markers)
        low, high = result.window
        self.pole_plot.set_title(trf("Pole figure, q = {low}–{high} Å⁻¹", low=f"{low:.3f}", high=f"{high:.3f}"))
        self.result_label.setText(pole_result_text(result))
        if not result.fit.ok:
            return
        self.background_spin.setValue(float(result.background))

    def _export(self) -> None:
        analysis = self._page.view_model.state.analysis
        result = self.model.last_pole
        crystal = self._crystal_mode()
        ring = self._selected_crystal_ring() if crystal else None
        if analysis is None or (crystal and ring is None) or (not crystal and result is None):
            self.status_label.setText(tr("Fit a pole figure first."))
            return
        folder = self._page.export_target() or Path.home()
        suffix = "_crystal_orientation" if crystal else "_pole_figure"
        suggested = str(folder / f"{export_stem(analysis)}{suffix}.csv")
        path, _filter = QFileDialog.getSaveFileName(self, tr("Export Pole Figure"), suggested, tr("CSV files (*.csv)"))
        if not path:
            return
        indexing = self.model.record(analysis.geometry)
        if crystal:
            phase = self._crystal_result[self.crystal_ring_combo.currentData()[0]]
            written = write_crystal_export(Path(path), analysis, indexing, self._crystal_result, phase, ring)
        else:
            written = write_pole_export(Path(path), analysis, result, indexing)
        show_toast(self, trf("Wrote {name} and its record", name=written[0].name), level="ok",
                   action=(tr("Open Folder"), lambda: _open_folder(written[0].parent)))
        self._wrote_text = trf("Wrote {files}.", files=", ".join(str(item) for item in written))
        self.status_label.setText(self._wrote_text)


def _color(name: str):
    from PyQt5.QtGui import QColor

    return QColor(name)


def _open_folder(folder: Path) -> None:
    from PyQt5.QtCore import QUrl
    from PyQt5.QtGui import QDesktopServices

    QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


__all__ = ["IndexingPanel", "write_pole_export"]
