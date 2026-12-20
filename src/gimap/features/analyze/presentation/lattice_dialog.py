"""Behaviour of the Lattice window (Analyze, GISAXS): the structure and spacing a person sets, and the positions of
its reflections in a table. The page draws them (``bindings/lattice.py``); every change emits ``changed``."""

from __future__ import annotations

import math
from typing import Optional

from PyQt5.QtCore import QSignalBlocker, pyqtSignal
from PyQt5.QtWidgets import QDialog, QTableWidgetItem

from src.gimap.app.presentation.i18n import language_changed, tr, trf

from ..application.lattice_overlay import CRITICAL_NONE, ROD, SHEET, LatticeOverlay, LatticeSetup
from ..domain.mesophase_lattice import BY_KEY, CYLINDERS_STANDING, LAMELLAE_STANDING
from .views.lattice_view import LatticeView

LENGTH = "a = {a} nm, the {length}"
NORMAL = "spacing normal to the substrate s·d₁ = {d} nm"
ANGLES = "αi = {incidence}°; αc of the film = {critical}° ({source})."
ROD_LABEL, SHEET_LABEL = "{label} (rod)", "{label} (sheet)"
RODS_ONLY = (LAMELLAE_STANDING, CYLINDERS_STANDING)
EMPTY = "—"


def _number(value: float, digits: int) -> str:
    if value is None or not math.isfinite(value):
        return EMPTY
    return f"{value + 0.0:.{digits}f}".replace("-0." + "0" * digits, "0." + "0" * digits)  # no −0.0000


class LatticeDialog(QDialog, LatticeView):
    changed = pyqtSignal()
    """The structure, the spacing or what is drawn changed."""

    def __init__(self, parent=None, setup: Optional[LatticeSetup] = None) -> None:
        super().__init__(parent)
        self.setup_ui(self)
        self._overlay: Optional[LatticeOverlay] = None
        self.set_setup(setup or LatticeSetup())
        self.structure_combo.currentIndexChanged.connect(self._edited)
        for spin in (self.spacing_spin, self.scale_spin, self.critical_spin):
            spin.valueChanged.connect(self._edited)
        for check in (self.transmitted_check, self.reflected_check, self.show_check):
            check.toggled.connect(self._edited)
        self.buttons.rejected.connect(self.close)
        language_changed().connect(self._language)

    # -- the setup -------------------------------------------------------------------------

    def set_setup(self, setup: LatticeSetup) -> None:
        blockers = [QSignalBlocker(widget) for widget in (
            self.structure_combo, self.spacing_spin, self.scale_spin, self.critical_spin, self.transmitted_check,
            self.reflected_check)]
        index = self.structure_combo.findData(setup.structure)
        self.structure_combo.setCurrentIndex(max(index, 0))
        self.spacing_spin.setValue(float(setup.d1_nm))
        self.scale_spin.setValue(float(setup.vertical_scale))
        self.critical_spin.setValue(float(setup.critical_angle_deg))
        self.transmitted_check.setChecked(setup.transmitted)
        self.reflected_check.setChecked(setup.reflected)
        del blockers
        self._enable()

    def setup(self) -> LatticeSetup:
        return LatticeSetup(
            str(self.structure_combo.currentData()), float(self.spacing_spin.value()), float(self.scale_spin.value()),
            self.transmitted_check.isChecked(), self.reflected_check.isChecked(), float(self.critical_spin.value()))

    @property
    def shown(self) -> bool:
        """Whether the positions are drawn on the image and the cuts."""
        return self.show_check.isChecked()

    def _enable(self) -> None:
        """The contraction for lattices with spots; T and R for structures with spots or sheets (a rod has no
        channels)."""
        structure = BY_KEY[str(self.structure_combo.currentData())]
        self.scale_spin.setEnabled(structure.scaled)
        for check in (self.transmitted_check, self.reflected_check):
            check.setEnabled(structure.key not in RODS_ONLY)
        self._show_normal()

    def _show_normal(self) -> None:
        scaled = BY_KEY[str(self.structure_combo.currentData())].scaled
        self.normal_label.setText(trf(NORMAL, d=f"{self.scale_spin.value() * self.spacing_spin.value():.4g}")
                                  if scaled else "")

    def _edited(self, *_args) -> None:
        self._enable()
        self.changed.emit()

    # -- the positions ---------------------------------------------------------------------

    def show_overlay(self, overlay: Optional[LatticeOverlay]) -> None:
        """The reflections of the frame shown (``None``: no GISAXS frame)."""
        self._overlay = overlay
        setup = self.setup()
        structure = BY_KEY[setup.structure]
        a_nm = overlay.a_nm if overlay is not None else structure.lattice.factor * setup.d1_nm
        self.length_label.setText(trf(LENGTH, a=f"{a_nm:.4g}", length=tr(structure.lattice.length)))
        if overlay is None or overlay.reason:
            self.note_label.setText(tr(overlay.reason) if overlay is not None else tr(
                "Open a GISAXS frame with a geometry first."))
            self.table.setRowCount(0)
            return
        source = tr(overlay.critical_source) if overlay.critical_source != CRITICAL_NONE else tr("none")
        lines = [trf(ANGLES, incidence=f"{overlay.incidence_deg:.3f}", critical=f"{overlay.critical_deg:.3f}",
                     source=source)]
        lines += [tr(note) for note in overlay.notes]
        self.note_label.setText(" ".join(lines))
        self.table.setRowCount(len(overlay.rows))
        for row, item in enumerate(overlay.rows):
            label = item.label
            if item.kind == ROD:
                label = trf(ROD_LABEL, label=label)
            elif item.kind == SHEET:
                label = trf(SHEET_LABEL, label=label)
            values = (label, _number(item.q_parallel, 4), _number(item.qz, 4), _number(item.qz_t, 4),
                      _number(item.qz_r, 4), _number(item.alpha_t, 3), _number(item.alpha_r, 3))
            for column, text in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(text))

    def _language(self, *_args) -> None:
        self._show_normal()
        self.show_overlay(self._overlay)

    def dispose(self) -> None:
        try:
            language_changed().disconnect(self._language)
        except TypeError:
            pass


__all__ = ["ANGLES", "LENGTH", "LatticeDialog", "NORMAL", "ROD_LABEL", "RODS_ONLY", "SHEET_LABEL"]
