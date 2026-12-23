"""d Along the Ring: one peak of Fit Peaks in a Window fitted again in sectors of χ, d against sin²ψ, d⊥ and d∥."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import QSignalBlocker, Qt, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.components.curve_plot_parts import CURVE_COLORS, Marker
from src.gimap.app.presentation.i18n import current_language, language_changed, tr, trf
from src.gimap.app.presentation.theme import set_role
from src.gimap.shared.numbers import format_number

from ..application.crystal_methods import NO_SPACING_METHODS, spacing_methods_text
from ..application.ring_spacing import (
    BEAM_Y, CRITICAL, INCIDENCE, REFRACTION, beam_x_correction, pixels, refraction_matters, ring_spacing,
    ring_spacing_record,
)
from ..application.window_methods import window_methods_text
from ..domain.ring_spacing import (
    FEW_POINTS, GAPPED, NARROW, NO_SHAPES, NOT_CONVERGED, ON_BOUND, POOR_FIT, SIDES, SIDES_FAR, SIDES_UNPAIRED, WEAK,
)
from .bindings.methods_copy import COPIED, in_chinese
from .views.ring_spacing_view import RingSpacingView

PEAK_ITEM = "Peak {number} at q = {q} Å⁻¹"
SOURCE = "From {source}; window {low}–{high} Å⁻¹"
BEAM_SOURCE = "; Beam centre x, y = {x}, {y} px"
DIFFERENT = "d⊥ = {perp} Å (along the surface normal), d∥ = {par} Å (in the plane): d∥ is {change} % {way} than d⊥."
SAME = ("d⊥ = {perp} Å (along the surface normal), d∥ = {par} Å (in the plane): the same within the errors "
        "({change} %).")
RANGE = ("(d∥ − d⊥)/d⊥ not settled until the film's αc is set: between {low} % and {high} % for αc from 0 to "
         "{critical}° (± {error} % statistical). Without refraction d⊥ = {perp} Å, d∥ = {par} Å.")
NOT_DETERMINED = "d⊥ and d∥ not determined: {reason}."
FAILED = "Not determined: {reason}"
WORDS = ("larger", "smaller")
GEOMETRY = "How far the geometry moves (d∥ − d⊥)/d⊥, in percentage points: {parts}."
BEAM_PART = "{change} for the beam centre 1 pixel lower (Beam centre y + 1)"
CRITICAL_PART = "{change} for αc 0.01° higher"
INCIDENCE_PART = "{change} for αi 0.01° higher"
REFRACTION_LEFT = ("q_z is not corrected for refraction in the film, which makes d too small near the surface normal "
                   "(d⊥) and hardly changes it in the plane: with αc = {critical}° (the largest of common films at this "
                   "wavelength) the difference would be {moved} % instead of {now} %.")
BEFORE = "Before quoting: {steps}."
STEP_CRITICAL = ("set the film's αc (from XRR, or from its composition and density) under Mask & corrections ▸ "
                 "Corrections ▸ Refraction in the film, αc, then Fit again")
STEP_BEAM_Y = "make sure of Beam centre y (and the sample height) to a fraction of a pixel"
STEP_BEAM_X = "correct Beam centre x by {shift} px in Geometry, unless the sample is rolled"
USED = "{used} directions of |χ|, sin²ψ {low}–{high}; line χ²ᵣ = {chi2}; the two sides of the beam averaged ({sides})."
NONE_LEFT = "No sector left out."
SIDES_VALUE = "they differ by {difference} %"
LEFT_OUT = "Left out: {parts}."
LEFT_PART = "{count} sectors: {what}"
LEFT_WORDS = {
    FEW_POINTS: "too few points (the missing wedge or the mask)",
    NARROW: "too little of the window",
    GAPPED: "a gap in the window",
    NOT_CONVERGED: "the fit did not converge",
    WEAK: "the peak too weak there (texture)",
    ON_BOUND: "the centre on the edge of its range",
    POOR_FIT: "a poor fit (a peak not in the window's fit, or an artefact)",
    NO_SHAPES: "no shapes from the window's fit",
}
STRESS = ("With the film's Young's modulus E and Poisson's ratio ν, the in-plane stress is σ ≈ E/(1+ν) × (d∥ − d⊥)/d⊥ "
          "(positive: tensile; an elastically isotropic film: for a strongly anisotropic crystal use the elastic constants "
          "of this reflection).")
CAVEAT = ("(d∥ − d⊥)/d⊥ is not the in-plane strain ε∥ = (d∥ − d₀)/d₀, which needs the unstrained d₀. A difference "
          "comes from strain when the peak is one family of planes; in a textured film of a low-symmetry crystal, "
          "overlapping reflections also change d with ψ.")
ERRORS = ("Errors are statistical (the sectors' fits and the scatter about the line). The distance and the wavelength "
          "move d⊥ and d∥ alike and cancel in their difference.")
PLOT_KEY = "Filled points +χ, open −χ, error bars 1σ; the line is fitted to the mean of the two sides."
PLOT_KEY_MEANS = ("Filled points +χ, open −χ, error bars 1σ; diamonds: the means of the two sides, to which the line is "
                  "fitted.")
SAVED = "Saved {name} and its settings record."
ONE_SIDE = "Grey points: measured on one side only, not in the line."
ONE_SIDE_COLOUR = "#a3a3a3"
MEAN_COLOUR = "#1f2937"


def open_ring_spacing(parent, page, window, index: int) -> "RingSpacingDialog":
    """The dialog for ``window`` (a ``WindowResult`` of the frame shown), starting with peak ``index``."""
    dialog = RingSpacingDialog(parent, page, window, page.view_model.state.analysis)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()  # (in front of Fit Peaks in a Window, which opened it)
    dialog.choose(index)
    return dialog


def _in_line(result) -> set:
    """The ids of the sectors in the line: all used, or with the two sides differing only those of a |χ| measured on both."""
    used = [sector for sector in result.sectors if sector.used]
    if SIDES not in result.notes:
        return {id(s) for s in used}
    plus = {round(abs(s.chi_mid), 6) for s in used if s.chi_mid >= 0}
    minus = {round(abs(s.chi_mid), 6) for s in used if s.chi_mid < 0}
    return {id(s) for s in used if round(abs(s.chi_mid), 6) in plus & minus}


def _means(result):
    """(sin²ψ, d) of the means of the two sides fitted by the line, or ``None``."""
    used = [s for s in result.sectors if s.used]
    plus = {round(abs(s.chi_mid), 6): s for s in used if s.chi_mid >= 0}
    pairs = [(plus[round(abs(s.chi_mid), 6)], s) for s in used if s.chi_mid < 0 and round(abs(s.chi_mid), 6) in plus]
    if not pairs:
        return None
    return (np.array([0.5 * (a.sin2_psi + b.sin2_psi) for a, b in pairs]),
            np.array([0.5 * (a.d + b.d) for a, b in pairs]))


def _value(value: float, error: float) -> str:
    return format_number(value, error if math.isfinite(error) else None)


def _percent(value: float) -> str:
    percent = 100 * value
    return f"{percent:+.0f}" if abs(percent) >= 10 else f"{percent:+.2g}"


class RingSpacingDialog(QDialog, RingSpacingView):
    def __init__(self, parent, page, window, analysis):
        super().__init__(parent)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._page = page
        self._window = window
        self._analysis = analysis
        self._result = None
        self._failed = ""
        self._key = f"ring_spacing_{id(self)}"
        self.setup_ui()
        self._fill_peaks()
        self.peak_combo.currentIndexChanged.connect(self._run)
        self.save_button.clicked.connect(self.save_table)
        self.methods_button.clicked.connect(lambda: self.copy_methods_text())
        self.close_button.clicked.connect(self.close)
        self.finished.connect(self._finished)
        language_changed().connect(self._language)

    def _finished(self, *_):
        self._page.tasks.cancel(self._key)
        try:
            language_changed().disconnect(self._language)
        except (TypeError, RuntimeError):
            pass

    def _fill_peaks(self) -> None:
        index = max(0, self.peak_combo.currentIndex())
        with QSignalBlocker(self.peak_combo):
            self.peak_combo.clear()
            for number, peak in enumerate(self._window.fit.peaks, start=1):
                self.peak_combo.addItem(trf(PEAK_ITEM, number=number, q=f"{peak.center:.4f}"))
            self.peak_combo.setCurrentIndex(min(index, self.peak_combo.count() - 1))
        low, high = self._window.setup.window
        text = trf(SOURCE, source=self._window.source, low=f"{low:.3f}", high=f"{high:.3f}")
        geometry = getattr(self._analysis, "geometry", None)
        if geometry is not None:
            text += trf(BEAM_SOURCE, x=f"{geometry.beam_center_x_px:.2f}", y=f"{geometry.beam_center_y_px:.2f}")
        self.source_label.setText(text)

    def choose(self, index: int) -> None:
        """Peak ``index`` (0-based) of the window's fit."""
        index = min(max(0, int(index)), self.peak_combo.count() - 1)
        if index == self.peak_combo.currentIndex():
            self._run()
        else:
            self.peak_combo.setCurrentIndex(index)

    def _run(self, *_):
        index = self.peak_combo.currentIndex()
        self._result, self._failed = None, ""
        self.save_button.setEnabled(False)
        self.methods_button.setEnabled(False)
        self.plot.set_curves([])
        self.plot.set_empty_text(tr("Fitting the sectors…"))
        for label in (self.result_label, self.before_label, self.geometry_label, self.details_label, self.key_label):
            label.clear()
        analysis, fit = self._analysis, self._window.fit
        self._page.tasks.submit(self._key, lambda: ring_spacing(analysis, fit, index),
                                on_done=lambda result: self._done(index, result), on_error=self._error)

    def _error(self, reason, _details):
        self._failed = str(reason)
        self._show()

    def _done(self, index: int, result) -> None:
        if index != self.peak_combo.currentIndex():
            return  # another peak was chosen while it ran
        self._result = result
        self.save_button.setEnabled(True)
        self.methods_button.setEnabled(bool(self._spacing_paragraph("en")))
        self._show()

    # -- the answer ---------------------------------------------------------------------------------------------

    def _answer(self, result) -> str:
        if not result.determined:
            return trf(NOT_DETERMINED, reason=trf(result.reason, **result.values))
        values = {"perp": _value(result.d_perp, result.d_perp_err), "par": _value(result.d_par, result.d_par_err)}
        if refraction_matters(result):  # αc not set and refraction could move the answer much: a range, not a number
            ends = sorted((result.relative, result.relative + result.changes[REFRACTION]))
            return trf(RANGE, **values, low=_percent(ends[0]), high=_percent(ends[1]),
                       critical=result.values.get("critical", ""), error=f"{100 * result.relative_err:.2g}")
        if abs(result.relative) < 2 * result.relative_err:
            return trf(SAME, **values, change=_value(100 * result.relative, 100 * result.relative_err))
        return trf(DIFFERENT, **values, change=_value(100 * abs(result.relative), 100 * result.relative_err),
                   way=tr(WORDS[0] if result.relative > 0 else WORDS[1]))

    def _geometry(self, result) -> tuple[str, str]:
        """The effects of the geometry, and what to do before quoting the answer ("" when nothing)."""
        changes = result.changes
        lines = [trf(note, **result.values) for note in result.notes]
        parts = [trf(part, change=_percent(changes[name])) for name, part in
                 ((BEAM_Y, BEAM_PART), (CRITICAL, CRITICAL_PART), (INCIDENCE, INCIDENCE_PART))
                 if math.isfinite(changes.get(name, math.nan))]
        if parts:
            lines.append(trf(GEOMETRY, parts=tr("; ").join(parts)))
        shift = changes.get(BEAM_Y, math.nan)
        beam = (result.determined and math.isfinite(shift)
                and abs(shift) >= max(0.5 * abs(result.relative), 2 * result.relative_err))
        if REFRACTION in changes and math.isfinite(changes[REFRACTION]) and math.isfinite(result.relative):
            lines.append(trf(REFRACTION_LEFT, critical=result.values.get("critical", ""),
                             moved=_percent(result.relative + changes[REFRACTION]), now=_percent(result.relative)))
        steps = []
        if REFRACTION in changes and refraction_matters(result):
            steps.append(tr(STEP_CRITICAL))
        if beam:
            steps.append(tr(STEP_BEAM_Y))
        shift = beam_x_correction(result)
        if (SIDES in result.notes or result.reason in (SIDES_FAR, SIDES_UNPAIRED)) and math.isfinite(shift):
            steps.append(trf(STEP_BEAM_X, shift=pixels(shift)))
        return "\n".join(lines), trf(BEFORE, steps=tr("; ").join(steps)) if steps else ""

    def _details(self, result) -> str:
        lines = []
        if result.used and math.isfinite(result.chi2_red):
            sides = (trf(SIDES_VALUE, difference=_value(100 * result.sides, 100 * result.sides_err))
                     if math.isfinite(result.sides) else "—")
            lines.append(trf(USED, used=result.used, low=f"{result.span[0]:.2f}", high=f"{result.span[1]:.2f}",
                             chi2=f"{result.chi2_red:.2g}", sides=sides))
        left = Counter(sector.reason for sector in result.sectors if sector.reason)
        if left:
            parts = [trf(LEFT_PART, count=count, what=tr(LEFT_WORDS.get(reason, reason)))
                     for reason, count in left.most_common()]
            lines.append(trf(LEFT_OUT, parts=tr("; ").join(parts)))
        else:
            lines.append(tr(NONE_LEFT))
        lines.append(tr(ERRORS))
        if len(_in_line(result)) < sum(sector.used for sector in result.sectors):
            lines.append(tr(ONE_SIDE))
        if result.determined:
            lines += [tr(STRESS), tr(CAVEAT)]
        return "\n".join(lines)

    def _show(self) -> None:
        result = self._result
        if result is None:
            self.result_label.setText(trf(FAILED, reason=tr(self._failed)) if self._failed else "")
            self.plot.set_empty_text(tr("No sectors.") if self._failed else tr("Fitting the sectors…"))
            return
        self.result_label.setText(self._answer(result))
        set_role(self.result_label, None if result.determined else "warning")
        text, before = self._geometry(result)
        self.geometry_label.setText(text)
        self.before_label.setText(before)
        self.before_label.setVisible(bool(before))
        self.details_label.setText(self._details(result))
        self._draw(result)

    def _draw(self, result) -> None:
        import pyqtgraph as pg

        used = [sector for sector in result.sectors if sector.used]
        lined = _in_line(result)
        curves, colours, markers = [], [], []
        for name, side, hollow in (("+χ", 1, False), ("−χ", -1, True)):
            for inside, colour in ((True, CURVE_COLORS[0]), (False, ONE_SIDE_COLOUR)):
                sectors = [s for s in used if (s.chi_mid >= 0) == (side > 0) and (id(s) in lined) == inside]
                if sectors:
                    curves.append((name, np.array([s.sin2_psi for s in sectors]), np.array([s.d for s in sectors])))
                    colours.append(colour)
                    markers.append(Marker("o", 7.0, hollow))
        means = _means(result) if SIDES in result.notes else None
        if means is not None:
            curves.append((tr("Mean of the two sides"), *means))
            colours.append(MEAN_COLOUR)
            markers.append(Marker("d", 9.0, False))
        self.key_label.setText(tr(PLOT_KEY_MEANS if means is not None else PLOT_KEY))
        if result.determined:
            x = np.array([0.0, 1.0])
            curves.append((tr("Line"), x, result.line(x)))
            colours.append(CURVE_COLORS[4])
            markers.append(False)
        if not curves:
            self.plot.set_curves([])
            self.plot.set_empty_text(tr("No sector with the peak."))
            return
        self.plot.set_curves(curves, colors=colours, markers=markers, legend=[False] * len(curves))
        for inside, colour in ((True, CURVE_COLORS[0]), (False, ONE_SIDE_COLOUR)):  # bars the colour of their points
            points = [s for s in used if (id(s) in lined) == inside]
            if not points:
                continue
            error = np.array([s.d_err for s in points])
            bars = pg.ErrorBarItem(x=np.array([s.sin2_psi for s in points]), y=np.array([s.d for s in points]),
                                   top=error, bottom=error, beam=0.008, pen=pg.mkPen(colour, width=1))
            self.plot.plot.addItem(bars)
            self.plot.add_extra(bars)

    def _language(self, *_):
        self._fill_peaks()
        self._show()

    # -- saving -------------------------------------------------------------------------------------------------

    def _spacing_paragraph(self, language: str) -> str:
        if self._result is None or self._analysis is None or self._analysis.geometry is None:
            return ""
        record = ring_spacing_record(self._result, self._window, self._analysis.geometry)
        return spacing_methods_text(record, in_chinese if language == "zh" else str)

    def methods_text(self, language: Optional[str] = None) -> str:
        """How the frame was reduced (when it is still the frame shown), how the window was fitted and how d was
        measured along the ring, in ``language`` (``None``: the program's); "" while d⊥ and d∥ are not determined."""
        language = language or current_language()
        spacing = self._spacing_paragraph(language)
        if not spacing:
            return ""
        window = window_methods_text(self._window.record(), in_chinese if language == "zh" else str)
        shown = self._page.view_model.state.analysis is self._analysis
        frame = self._page.methods_text_of_frame(language) if shown else ""
        return "\n\n".join(part for part in (frame, window, spacing) if part)

    def copy_methods_text(self) -> None:
        language = current_language()
        text = self.methods_text(language)
        if not text:
            show_toast(self, tr(NO_SPACING_METHODS), level="warning")
            return
        QApplication.clipboard().setText(text)
        stem = Path(str(self._analysis.path)).stem if self._analysis is not None else "ring"
        name = f"{stem}_peak{self._result.peak + 1}_d_along_ring_methods.txt"
        show_toast(self, tr(COPIED["zh" if language == "zh" else "en"]), level="ok",
                   action=(tr("Show"), lambda: self._page.show_methods_text(text, name)))

    def save_table(self) -> None:
        if self._result is None:
            return
        analysis = self._analysis
        stem = Path(str(analysis.path)).stem if analysis is not None else "ring"
        folder = self._page.export_target() or (  # (gimap_analysis/, as the other exports)
            Path(str(analysis.path)).parent if analysis is not None else Path.home())
        name = f"{stem}_peak{self._result.peak + 1}_d_along_ring.csv"
        path, _ = QFileDialog.getSaveFileName(self, tr("Save d along the ring"), str(Path(folder) / name),
                                              tr("CSV files (*.csv)"))
        if not path:
            return
        try:
            saved = self._page.view_model.write_ring_spacing(Path(path), self._result, self._window,
                                                             analysis.geometry)
        except (OSError, ValueError) as exc:
            show_toast(self, str(exc), level="error")
            return
        show_toast(self, trf(SAVED, name=saved.name),
                   action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(saved.parent)))))


__all__ = ["RingSpacingDialog", "open_ring_spacing"]
