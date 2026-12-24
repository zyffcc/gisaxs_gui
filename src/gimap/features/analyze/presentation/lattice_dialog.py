"""Behaviour of the Lattice window (Analyze, GISAXS): the structure and spacing a person sets, and the positions of
its reflections in a table. The page draws them (``bindings/lattice.py``); every change emits ``changed``. Refine from
the Frame asks the page (``refineRequested``) and shows what it found (``show_fit``); Apply puts the refined values in
the fields, Undo the ones from before."""

from __future__ import annotations

import math
from typing import Optional

from PyQt5.QtCore import QSignalBlocker, pyqtSignal
from PyQt5.QtWidgets import QDialog, QTableWidgetItem

from src.gimap.app.presentation.i18n import language_changed, tr, trf

from src.gimap.shared.numbers import format_number

from ..application.lattice_overlay import (CRITICAL_GIVEN, CRITICAL_NONE, FROM_CUT, RING, ROD, SHEET,
                                           LatticeOverlay, LatticeSetup)
from ..application.lattice_overlay import FROM_RINGS, FROM_RINGS_FITTED
from ..application.lattice_refine import ERRORS_ARE, NEEDS_SPOTS, LatticeFit
from ..domain.mesophase_lattice import BY_KEY, CYLINDERS_STANDING, LAMELLAE_PARALLEL, LAMELLAE_STANDING, RINGS
from .views.lattice_view import LatticeView

LENGTH = "a = {a} nm, the {length}"
LENGTH_PLANE = "a = {a} nm, the {length} in the plane"
NORMAL = "spacing normal to the substrate s·d₁ = {d} nm"
ANGLES = "αi = {incidence}°; αc of the film = {critical}° ({source})."
ROD_LABEL, SHEET_LABEL, RING_LABEL = "{label} (rod)", "{label} (sheet)", "{label} (ring, top)"
RODS_ONLY = (LAMELLAE_STANDING, CYLINDERS_STANDING)
EMPTY = "—"
NO_SPOTS = (*RODS_ONLY, LAMELLAE_PARALLEL, *RINGS.values())
RINGS_NO_REFINE = ("Refine from the Frame needs spots: for rings take d₁ from Results ▸ Rod or ring, which indexes "
                   "them in |q|.")
REFINING = "Looking for the spots drawn on the frame…"
REFINED = "d₁ = {d1} nm"
REFINED_SCALE = "s = {scale}: the spacing normal to the substrate is {normal} nm, {change} % {way} than in the plane"
REFINED_CRITICAL = "αc of the film = {critical}°"
KEPT_CRITICAL = "αc of the film {critical}° kept: s changes by {change} for +0.01° of αc"
KEPT_CRITICAL_INCIDENCE = ("αc of the film {critical}° kept: s changes by {change} for +0.01° of αc and by {incidence} "
                           "for +0.01° of αi")
PER_INCIDENCE = "s changes by {change} for +0.01° of αi"
FROM_SPOTS = ("From {used} of the {drawn} spots drawn off the specular rod ({t} T, {r} R), RMS {rms} px ({share} % of "
              "the distance between neighbouring spots).")
LEFT_OUT = ("From {used} of the {drawn} spots drawn off the specular rod ({t} T, {r} R; {out} left out, far from the "
            "fit), RMS {rms} px ({share} % of the distance between neighbouring spots).")
APPLY_HINT = "Apply puts these values in the fields and moves the drawn spots."
APPLIED = "Applied: the fields and the drawn spots hold these values."
TYPED = "typed in this window"
FROM_FRAME = "set from this frame, as said above"
FROM_FILM = "the film's αc set in Analyze, as said above"
WORDS = ("higher", "lower", "smaller", "larger")
VALUES = "{values}."


def fit_text(fit: LatticeFit) -> str:
    """What Refine from the Frame found, in words: the values with their errors and what they rest on, or why it
    fitted nothing and what to do."""
    values = {key: tr(value) if value in WORDS else value for key, value in (fit.values or {}).items()}
    if not fit.fitted:
        return trf(fit.reason, **values)
    setup = fit.setup
    parts = [trf(REFINED, d1=format_number(setup.d1_nm, fit.d1_error))]
    if math.isfinite(fit.scale_error):
        change = format_number(100 * abs(1 - setup.vertical_scale), 100 * fit.scale_error)
        parts.append(trf(REFINED_SCALE, scale=format_number(setup.vertical_scale, fit.scale_error),
                         normal=format_number(setup.vertical_scale * setup.d1_nm, fit.normal_error), change=change,
                         way=tr("smaller" if setup.vertical_scale < 1 else "larger")))
    if math.isfinite(fit.critical_error):
        parts.append(trf(REFINED_CRITICAL, critical=format_number(fit.critical_deg, fit.critical_error)))
    incidence = f"{fit.scale_per_incidence:+.4f}" if math.isfinite(fit.scale_per_incidence) else ""
    if not math.isfinite(fit.critical_error) and math.isfinite(fit.scale_per_critical):
        parts.append(trf(KEPT_CRITICAL_INCIDENCE if incidence else KEPT_CRITICAL, critical=f"{fit.critical_deg:.3f}",
                         change=f"{fit.scale_per_critical:+.4f}", incidence=incidence))
    elif incidence:
        parts.append(trf(PER_INCIDENCE, change=incidence))
    used = {"used": len(fit.spots), "drawn": fit.drawn, "t": sum(spot.channel == "T" for spot in fit.spots),
            "r": sum(spot.channel == "R" for spot in fit.spots), "rms": f"{fit.rms_px:.2f}",
            "share": values.get("share", "—")}
    out = int(values.get("left_out", 0) or 0)
    lines = [trf(VALUES, values=tr("; ").join(parts)),
             trf(LEFT_OUT, out=out, **used) if out else trf(FROM_SPOTS, **used), tr(ERRORS_ARE)]
    lines += [trf(note, **values) for note in fit.notes]
    return lines[0] + "\n" + " ".join(lines[1:])  # (the answer first, what it rests on below)


def _number(value: float, digits: int) -> str:
    if value is None or not math.isfinite(value):
        return EMPTY
    return f"{value + 0.0:.{digits}f}".replace("-0." + "0" * digits, "0." + "0" * digits)  # no −0.0000


class LatticeDialog(QDialog, LatticeView):
    changed = pyqtSignal()
    """The structure, the spacing or what is drawn changed."""
    refineRequested = pyqtSignal(bool)
    """Refine from the Frame was pressed (whether αc is fitted too)."""

    def __init__(self, parent=None, setup: Optional[LatticeSetup] = None) -> None:
        super().__init__(parent)
        self.setup_ui(self)
        self._overlay: Optional[LatticeOverlay] = None
        self._fit: Optional[LatticeFit] = None
        self._before: Optional[LatticeSetup] = None
        self._applied = False
        self._applied_values: tuple = ()
        self.set_setup(setup or LatticeSetup())
        self.structure_combo.currentIndexChanged.connect(self._chosen)
        self.structure_combo.currentIndexChanged.connect(self._edited)
        self.show_check.toggled.connect(self._show_toggled)
        for spin in (self.spacing_spin, self.scale_spin, self.critical_spin):
            spin.valueChanged.connect(self._edited)
        for check in (self.transmitted_check, self.reflected_check, self.show_check):
            check.toggled.connect(self._edited)
        self.buttons.rejected.connect(self.close)
        self.refine_button.clicked.connect(self._refine)
        self.apply_fit_button.clicked.connect(self.apply_fit)
        self.undo_fit_button.clicked.connect(self.undo_fit)
        self.apply_fit_button.setVisible(False)
        self.undo_fit_button.setVisible(False)
        self.fit_label.setVisible(False)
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
        self._chosen()

    _origin: Optional[tuple] = None
    """The structure, d₁ and αc set from the frame, the values of the banner and the banner."""

    def start_from_cut(self, setup: LatticeSetup, values: dict, banner: str = FROM_CUT) -> None:
        """Show ``setup``, set from the frame (its horizontal cut, ``FROM_CUT``, or its rings), and say so with
        ``banner`` until the structure, d₁ or αc is changed."""
        self.set_setup(setup)
        self._origin = (self._origin_key(), dict(values), banner)
        self._origin_line()

    def origin_banner(self) -> Optional[str]:
        """The banner of the start set from the frame while the window still holds it (``None`` once changed)."""
        return self._origin[2] if self._origin is not None and self._origin[0] == self._origin_key() else None

    def _origin_key(self) -> tuple:
        return (str(self.structure_combo.currentData()), round(float(self.spacing_spin.value()), 3),
                round(float(self.critical_spin.value()), 3))

    def _origin_line(self) -> None:
        shown = self._origin is not None and self._origin[0] == self._origin_key()
        if not shown:
            self._origin = None
        values = dict(self._origin[1]) if shown else {}
        if shown and "structure" in values:
            values["structure"] = tr(values["structure"])
        self.origin_label.setText(trf(self._origin[2], **values) if shown else "")
        self.origin_label.setVisible(shown)

    def setup(self) -> LatticeSetup:
        return LatticeSetup(
            str(self.structure_combo.currentData()), float(self.spacing_spin.value()), float(self.scale_spin.value()),
            self.transmitted_check.isChecked(), self.reflected_check.isChecked(), float(self.critical_spin.value()))

    @property
    def shown(self) -> bool:
        """Whether the positions are drawn on the image and the cuts."""
        return self.show_check.isChecked()

    _awaiting = False
    """Opened on a frame that names no structure: Show stays unticked until a structure is chosen."""

    def await_choice(self) -> None:
        """Untick Show on the image and the cuts until a structure is chosen: in the list, or set as a whole
        (``set_setup``: the rings Results finds later, a refined fit). Ticking Show ends the wait too."""
        self.show_check.setChecked(False)
        self._awaiting = True

    def _chosen(self, *_args) -> None:
        if self._awaiting:
            self._awaiting = False
            self.show_check.setChecked(True)

    def _show_toggled(self, _checked: bool) -> None:
        self._awaiting = False

    def _enable(self) -> None:
        """The contraction for lattices with spots; T and R for structures with spots or sheets (a rod has no
        channels)."""
        structure = BY_KEY[str(self.structure_combo.currentData())]
        self.scale_spin.setEnabled(structure.scaled)
        for check in (self.transmitted_check, self.reflected_check):
            check.setEnabled(structure.key not in RODS_ONLY)
        spots = structure.key not in NO_SPOTS
        self.refine_button.setEnabled(spots)
        self.critical_fit_check.setEnabled(spots)
        self.refine_button.setToolTip(tr(
            "Find the spots drawn on the frame and fit d₁ and s (and αc, if ticked) to their positions; start with the "
            "drawn spots near the bright ones (d₁ and s within about 10 %)") if spots else tr(
            RINGS_NO_REFINE if structure.key in RINGS.values() else NEEDS_SPOTS))
        self._show_normal()

    def _show_normal(self) -> None:
        scaled = BY_KEY[str(self.structure_combo.currentData())].scaled
        self.normal_label.setText(trf(NORMAL, d=f"{self.scale_spin.value() * self.spacing_spin.value():.4g}")
                                  if scaled else "")

    def _edited(self, *_args) -> None:
        if self._fit is not None and str(self.structure_combo.currentData()) != self._fit.start.structure:
            self.clear_fit()  # (another structure: the spots found are not its spots)
        if self._before is not None and self._values() != self._applied_values:
            self._before = None  # (typed after Apply: Undo would overwrite it)
            self._applied = False
            self.undo_fit_button.setVisible(False)
            self.apply_fit_button.setVisible(self._fit is not None and self._fit.fitted)
            self._fit_line()
        self._origin_line()
        self._enable()
        self.changed.emit()

    # -- Refine from the Frame ---------------------------------------------------------------

    def _refine(self) -> None:
        self.refine_button.setEnabled(False)
        self.apply_fit_button.setVisible(False)
        self.fit_label.setVisible(True)
        self.fit_label.setText(tr(REFINING))
        self.refineRequested.emit(self.critical_fit_check.isChecked())

    def show_fit(self, fit: Optional[LatticeFit]) -> None:
        """What Refine from the Frame found (``None``: forget it)."""
        self._fit = fit
        self._applied = False
        self._enable()
        self.fit_label.setVisible(fit is not None)
        self._fit_line()
        self.fit_label.setProperty("gimapRole", "" if fit is None or fit.fitted else "warning")
        self.fit_label.style().unpolish(self.fit_label)
        self.fit_label.style().polish(self.fit_label)
        self.apply_fit_button.setVisible(fit is not None and fit.fitted)
        self.undo_fit_button.setVisible(self._before is not None and fit is not None)

    def _values(self) -> tuple:
        """What Apply sets: the structure, d₁, s and αc as the fields hold them."""
        setup = self.setup()
        return setup.structure, setup.d1_nm, setup.vertical_scale, setup.critical_angle_deg

    def _fit_line(self) -> None:
        """The fit in words, and whether its values are in the fields."""
        fit = self._fit
        if fit is None:
            self.fit_label.setText("")
            return
        text = fit_text(fit)
        if fit.fitted:
            text += " " + tr(APPLIED if self._applied else APPLY_HINT)
        self.fit_label.setText(text)

    def clear_fit(self) -> None:
        self._before = None
        self.show_fit(None)

    @property
    def fit(self) -> Optional[LatticeFit]:
        return self._fit

    def apply_fit(self) -> None:
        """The refined d₁, s and αc into the fields (the channels and the structure stay)."""
        if self._fit is None or not self._fit.fitted:
            return
        current = self.setup()
        self._before = current
        refined = self._fit.setup
        self.set_setup(LatticeSetup(current.structure, refined.d1_nm, refined.vertical_scale, current.transmitted,
                                    current.reflected, refined.critical_angle_deg))
        self._applied, self._applied_values = True, self._values()
        self.apply_fit_button.setVisible(False)
        self.undo_fit_button.setVisible(True)
        self._fit_line()
        self.changed.emit()

    def undo_fit(self) -> None:
        if self._before is None:
            return
        self.set_setup(self._before)
        self._before = None
        self._applied = False
        self.undo_fit_button.setVisible(False)
        self.apply_fit_button.setVisible(self._fit is not None and self._fit.fitted)
        self._fit_line()
        self.changed.emit()

    # -- the positions ---------------------------------------------------------------------

    def show_overlay(self, overlay: Optional[LatticeOverlay]) -> None:
        """The reflections of the frame shown (``None``: no GISAXS frame)."""
        self._overlay = overlay
        setup = self.setup()
        structure = BY_KEY[setup.structure]
        a_nm = overlay.a_nm if overlay is not None else structure.lattice.factor * setup.d1_nm
        plane = structure.scaled and abs(setup.vertical_scale - 1.0) > 1e-9  # (shrunk: a holds in the plane only)
        self.length_label.setText(trf(LENGTH_PLANE if plane else LENGTH, a=f"{a_nm:.4g}",
                                      length=tr(structure.lattice.length)))
        if overlay is None or overlay.reason:
            self.note_label.setText(tr(overlay.reason) if overlay is not None else tr(
                "Open a GISAXS frame with a geometry first."))
            self.table.setRowCount(0)
            return
        banner = self.origin_banner()  # (the start from the frame, untouched: its αc the film's or the frame's)
        given = TYPED if banner is None else FROM_FILM if banner in (FROM_RINGS, FROM_RINGS_FITTED) else FROM_FRAME
        source = {CRITICAL_NONE: tr("none"), CRITICAL_GIVEN: tr(given)}.get(overlay.critical_source,
                                                                            tr(overlay.critical_source))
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
            elif item.kind == RING:
                label = trf(RING_LABEL, label=label)
            values = (label, _number(item.q_parallel, 4), _number(item.qz, 4), _number(item.qz_t, 4),
                      _number(item.qz_r, 4), _number(item.alpha_t, 3), _number(item.alpha_r, 3))
            for column, text in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(text))

    def _language(self, *_args) -> None:
        self._origin_line()
        self._enable()
        self.show_overlay(self._overlay)
        self._fit_line()

    def dispose(self) -> None:
        try:
            language_changed().disconnect(self._language)
        except TypeError:
            pass


__all__ = ["ANGLES", "APPLIED", "APPLY_HINT", "FROM_SPOTS", "KEPT_CRITICAL_INCIDENCE", "LENGTH_PLANE", "PER_INCIDENCE", "TYPED", "KEPT_CRITICAL", "LEFT_OUT", "LENGTH", "LatticeDialog", "NORMAL", "REFINED",
           "REFINED_CRITICAL", "REFINED_SCALE", "REFINING", "RING_LABEL", "ROD_LABEL", "RODS_ONLY", "SHEET_LABEL",
           "fit_text"]
