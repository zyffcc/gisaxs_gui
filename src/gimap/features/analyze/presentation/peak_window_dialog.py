"""Fit Peaks in a Window: several peaks and an amorphous halo fitted together in one q window of the frame's I(q),
with d, Scherrer sizes and the apparent crystallinity; the setup can go on to Batch Export."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import QSignalBlocker, Qt, QUrl
from PyQt5.QtGui import QDesktopServices, QKeySequence
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QShortcut, QTableWidgetItem

from src.gimap.app.presentation.components import return_enters_fields, show_toast
from src.gimap.app.presentation.components.disabled_reason import explain_disabled
from src.gimap.app.presentation.components.table_copy import enable_table_copy
from src.gimap.app.presentation.i18n import current_language, language_changed, tr, trf
from src.gimap.app.presentation.theme import set_role
from src.gimap.shared.crystallite_size import Footprint
from src.gimap.shared.numbers import format_number, size_text as bound_size
from src.gimap.app.presentation.components.curve_plot_parts import CURVE_COLORS

from ..application.peak_pixels import saturated_bins
from ..domain import GIWAXS
from ..domain.peak_window import AS_WIDE, AT_EDGE, NOT_SIGNIFICANT, WIDTH_BY_WINDOW
from ..application.peak_window_footprint import FOOTPRINT_RANGE, NO_INSTRUMENT
from src.gimap.shared.mesophase_text import IN_PLANE, fill, structure_text
from ..application.peak_window import (
    ACROSS_NOTE, AXIS_NAMES, SPACING_IS, split_values, AmorphousCurve, HALO_MIN_FWHM, NO_CURVES, WindowSetup,
    XC_MEANING, fit_peaks_in_window, no_peak_note, read_amorphous_curve, refraction_values, window_curves,
    XC_SATURATED,
)
from ..application.peak_window_batch import curve_named, window_sectors
from ..application.peak_window_seeds import default_window, seed_search
from ..application.peak_window_table import (
    SCATTERED, SCATTERED_CHI2, TIGHT, TIGHT_CHI2, STATISTICAL, relative_areas, with_saturation, saturated_pixels,
)
from ..application.peak_window_texture import sector_line
from ..application.window_methods import NO_FIT, window_methods_text
from ..application.window_reflections import (assign_window, assigned_reflections, peak_labels, reflection_cell,
                                              reflection_lines, under_peak)
from .bindings.methods_copy import COPIED, in_chinese
from .peak_orders_text import orders_line
from .peak_window_resolution import ResolutionMixin
from .peak_window_reflections import COLUMN_TIP, draw_reflection_lines, reflection_tip, under_peak_note
from .texts import curve_title, message_text
from .views.peak_window_view import AREA_COLUMN, REFLECTION_COLUMN, PeakWindowView

PEAKS_NONE = "No peaks yet: Find Peaks, or click the plot."
NONE_FOUND = ("Find Peaks found no peak above the background of this window. A peak needs background on both sides: "
              "widen the window, or click the plot at the peak.")
BROAD_FOUND = ("The maximum at q = {values} Å⁻¹ is as broad as an amorphous halo: choose Amorphous halo ▸ Broad "
               "Gaussian (or Measured amorphous curve) and Find Peaks again, so that it is fitted as the halo.")
HALO_CHOSEN = "Find Peaks again: the broad maximum is then fitted as the halo."
HALO_ONLY = ("Find Peaks found only the halo, at q = {values} Å⁻¹, and no peak standing 5σ above the curve beside it: "
             "click the plot at a peak to add one.")
PEAKS_LIST = "{count} starting peaks at {axis} = {values} Å⁻¹"
ONE_PEAK = "1 starting peak at {axis} = {values} Å⁻¹"
XC_VALUE = "Apparent crystallinity Xc = {value} ({meaning})"
XC_NONE = "Xc not determined: {reason}"
XC_POOR = ("the fit leaves χ²ᵣ = {chi2}: compare the curve and the fit before using Xc (a peak or a halo shape the fit "
           "misses changes it)")
"""Beside an Xc whose fit scatters far more than its σ (``SCATTERED_CHI2``): the ± are scaled, the shape is not."""
NO_HALO = "No halo: add one to get the apparent crystallinity."
AREA_TIP = ("The integrated intensity of each peak; in brackets, in % of the largest in the window. Intensities are as "
            "reduced: the corrections of Mask & corrections change them. The areas of two phases' peaks are not their "
            "amounts: each also carries its structure factor, multiplicity, texture and absorption.")
STRONGEST = "The strongest peak in the window: the largest area."
NOT_AMOUNTS = ("Peaks of {n} phases: their areas are not the phases' amounts (each carries its structure factor, "
               "multiplicity, texture and absorption).")
DETAILS = "χ²ᵣ = {chi2} · {points} points · {source}"
ETA = "η = {eta} (0: Gaussian, 1: Lorentzian)"
FOOTPRINT_REMOVED = ("Footprint removed: {length} mm lit at αi = {alpha}°; the FWHM in the table are the peaks' own, "
                     "without the footprint's broadening")
LOWER_BOUND = ("≥: a lower bound. The width the instrument adds is not removed: give Instrument FWHM (from a standard) "
               "under Crystallite size.")
PEAK_POSITIONS = "Peak positions: {text}"
NO_HALO_ON_QY = "A cut along qy has no amorphous halo to separate: no Xc"
LATERAL_SIZE = ("Lateral coherence length L∥ = 2πK / FWHM along qy: the in-plane extent of ordered domains (a lower "
                "bound without the instrument's width along qy)")
NO_HALO_IN_BOX = ("A q box holds a part of the rings: an amorphous halo cannot be separated in it (fit the full ring "
                  "for Xc)")
L_ALONG_HEADER = "L along {axis} (nm)"
L_ALONG_TIP = ("Coherence length 2πK / FWHM along {axis} (a lower bound without the instrument's width; and so is "
               "every L of a cut that runs far from |q|)")
NOT_ON_AXIS = ("The phases' reflections are positions in |q|: they are not drawn on a cut along {axis}, nor assigned "
               "(fit q box I(q) to assign the peaks).")
LIT = "Lit: {length} mm of the sample along the beam at αi = {alpha}° ({how})"
LIT_HOW = {
    "beam": "beam height / sin αi",
    "sample": "the sample's length",
    "beam inside": "beam height / sin αi, inside the sample",
    "sample cuts": "the sample's length: the beam is longer",
}
LIT_NO_ALPHA = "This curve's frame has no αi: the footprint cannot be removed"
NO_FOOTPRINT_IN_TRANSMISSION = "Not used in transmission: the beam crosses the sample instead of grazing along it."
RANGE_SUFFIX = FOOTPRINT_RANGE.rsplit("}", 1)[1]  # " nm for the footprint ±10 %": shown beside L instead
FITTED = "Fitted. Check the residual: a pattern in it means a peak is missing or the window is too wide."
FAILED = "Not fitted: {reason}"
FITTED_EDGE = ("Fitted, but peak {numbers} stopped at an edge of the window, so its position is not determined: "
               "move or widen the window, or remove that starting peak.")
FITTED_EDGES = ("Fitted, but peaks {numbers} stopped at an edge of the window, so their positions are not determined: "
                "move or widen the window, or remove those starting peaks.")
EDGE_POSITION = "not determined (window edge {value})"
POSITION_TIP = ("{axis} with its error in the last digits, 0.02508(8) = 0.02508 ± 0.00008: the fit's statistical error "
                "combined with how far the peak moves when one edge of the window moves 5 % in or out; when the window "
                "moves it more than the fit's error, its note gives both")
LENGTH_NM = ("2π/q of the fitted peak centre, in nm as every length of a GISAXS frame; with the straight background "
             "removed in the window, it differs a little from the in-plane length 2π/q* of Results, read at the cut's "
             "maximum")
NO_PEAK_POSITION = "not determined (no significant peak; the fit ended at {value})"
LIMIT_WIDTH = "not determined (limit {value})"
WINDOW_WIDTH = "not determined (depends on the window)"
FITTED_WIDE = ("Fitted, but the window holds more than the peaks: the width of peak {numbers} depends on it, so its "
               "FWHM and L are not determined. Narrow Window fits again in {low} to {high} Å⁻¹.")
FITTED_NOTE = "Fitted; {note}. Check the residual: a pattern in it means a peak is missing or the window is too wide."
NEAR_SEED = ("A starting peak is already at {value} Å⁻¹, within one point of the curve: two peaks there cannot be told "
             "apart. Drag its line to move it.")
NO_AMORPHOUS = "No amorphous curve"
NEED_AMORPHOUS = "Choose the amorphous curve first (Amorphous Curve…)."
SAVED = "Saved {name} and its settings record."
FOR_BATCH = "Batch Export ▸ Fitting ▸ Peaks in a window now fits these peaks in every frame."
STALE = "The frame changed: fit again for this frame."
WINDOW_RESET = "The window did not lie on this curve: it now spans the whole curve, with the peaks found on it."
AREA_TIP = ("The integral of the peak over {axis}, in the curve's intensity × Å⁻¹ (as reduced, after Mask & "
            "corrections); with several peaks, also in % of the largest in the window")
NOTE_LINES = 3
"""A row of the peak table is at most this many lines high: a long note wrapped in a narrow column hid the numbers."""
OUTSIDE = "Add a peak inside the window: click there, or type a position between its ends."
PEAK_COLOURS = ("#16a34a", "#9333ea", "#f97316", "#0891b2", "#b45309", "#be185d", "#4d7c0f", "#7c3aed")


def open_peak_window(page) -> Optional["PeakWindowDialog"]:
    """The dialog for the frame shown (one per page: opened again, it comes to the front with this frame)."""
    curves = window_curves(page.view_model.state.analysis)
    if not curves:
        show_toast(page.window(), tr(NO_CURVES), level="warning")
        return None
    dialog = getattr(page, "_peak_window_dialog", None)
    if dialog is None:
        dialog = PeakWindowDialog(page.window(), page)
        page._peak_window_dialog = dialog
        dialog.finished.connect(lambda _: _closed(page, dialog))
    dialog.load(curves)
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()
    return dialog


def _closed(page, dialog) -> None:
    """The dialog closes: its setup comes back when it is opened again (``PeakWindowDialog.load``), with the frame
    it was made on."""
    page._peak_window_dialog = None
    page._peak_window_last = dialog._setup_now()
    page._peak_window_last_frame = _frame_of(page)


def _frame_of(page) -> Optional[tuple]:
    """The frame shown, as ``(file, frame)`` (``None``: none)."""
    analysis = getattr(getattr(page.view_model, "state", None), "analysis", None)
    if analysis is None:
        return None
    return str(getattr(analysis, "path", "")), getattr(analysis, "frame_index", None)


def _rounded(value: float) -> str:
    """A size of a range, to the nanometre (two significant digits below 10 nm)."""
    return f"{value:.0f}" if value >= 10.0 else f"{value:.2g}"


def _share_text(share) -> str:
    """`` (34 %)`` of the largest area in the window; `` (<1 %)`` for a weak peak; nothing without a share."""
    if share is None:
        return ""
    return " (<1 %)" if share < 1 else f" ({share:.0f} %)"


def _with_error(value: float, error: float, *, compact: bool = False) -> str:
    """The value to the place of its error's two significant digits (``compact``: 0.87071(11))."""
    if error is not None and (not math.isfinite(error) or 0.0 < error < DEGENERATE * abs(value)):
        error = None  # (a degenerate covariance, e.g. a peak whose area went to 0: no error, not 13 digits)
    return format_number(value, error, compact=compact)


DEGENERATE = 1e-9
"""An error below this share of its value is no measurement of the error (the fit's covariance is degenerate)."""


class PeakWindowDialog(ResolutionMixin, QDialog, PeakWindowView):
    def __init__(self, parent, page):
        super().__init__(parent)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._page = page
        self._key = f"peak_window_{id(self)}"
        self._curves = []
        self._frame: Optional[tuple] = None
        """The frame of the curves loaded (``_frame_of``): a frame reduced again keeps its starting peaks."""
        self._seeds: list[float] = []
        self._added: list[float] = []
        """Starting peaks the person put (clicked, or a line dragged): Find Peaks keeps them."""
        self._lines: list = []
        self._reflection_lines: list = []
        self._amorphous: Optional[AmorphousCurve] = None
        self._result = None
        self._feedback = ("", {})
        self.setup_window_view()
        self._setup_resolution()
        return_enters_fields(self)  # (Return in an edge or a width: not Find Peaks, which replaces the peaks)
        enable_table_copy(self.peak_table)
        self.curve_combo.currentIndexChanged.connect(self._curve_changed)
        self.low_spin.valueChanged.connect(self._window_typed)
        self.high_spin.valueChanged.connect(self._window_typed)
        self.fit_plot.windowChanged.connect(self._window_dragged)
        self.fit_plot.positionClicked.connect(self._clicked)
        self.fit_plot.curvesRedrawn.connect(self._draw_lines)
        self.find_button.clicked.connect(self.find_peaks)
        self.clear_peaks_button.clicked.connect(self.clear_peaks)
        self.remove_peak_button.clicked.connect(self.remove_peak)
        self.add_peak_button.clicked.connect(self.add_typed_peak)
        self.add_peak_spin.lineEdit().returnPressed.connect(self.add_typed_peak)
        self.shape_combo.currentIndexChanged.connect(self._setup_changed)
        self.halo_combo.currentIndexChanged.connect(self._halo_changed)
        self.halo_width_spin.valueChanged.connect(self._setup_changed)
        self.shape_factor_spin.valueChanged.connect(self._setup_changed)
        self.instrument_spin.valueChanged.connect(self._setup_changed)
        self.beam_height_spin.valueChanged.connect(self._setup_changed)
        self.sample_length_spin.valueChanged.connect(self._setup_changed)
        self.amorphous_file_action.triggered.connect(self.choose_amorphous_file)
        self.amorphous_frame_action.triggered.connect(self.use_frame_as_amorphous)
        self.fit_button.clicked.connect(self.fit)
        self.save_button.clicked.connect(self.save_table)
        self.methods_button.clicked.connect(lambda: self.copy_methods_text())
        self.methods_english.triggered.connect(lambda: self.copy_methods_text("en"))
        self.methods_chinese.triggered.connect(lambda: self.copy_methods_text("zh"))
        self.batch_button.clicked.connect(self.use_in_batch)
        self.ring_button.clicked.connect(self.along_ring)
        self.narrow_button.clicked.connect(self.narrow_window)
        self.close_button.clicked.connect(self.close)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.fit)
        self.finished.connect(lambda _: self._page.tasks.cancel(self._key))
        page.analysisShown.connect(self._frame_shown)
        language_changed().connect(self._language)
        self._halo_changed()

    # -- the curve, the window and the peaks -------------------------------------------------------------------

    def load(self, curves, frame: Optional[tuple] = None) -> None:
        """The curves of the frame shown; the last setup of this page (of the dialog closed last, else the one used in
        Batch Export) comes back when its curve is there. Another frame (while the dialog is open, or since it was
        closed) keeps the window and the settings, so that the frames are fitted alike, and finds its starting peaks
        again: a peak that moved is not where it was in the frame before, and one that is not there gets none. The
        same frame reduced again (a mask, a correction) keeps the starting peaks as they are. ``frame``: the frame
        of ``curves`` (``None``: the one shown)."""
        frame = frame if frame is not None else _frame_of(self._page)
        last = getattr(self._page, "_peak_window_last", None)
        another_frame = (bool(self._curves) and frame != self._frame) or (  # (closed on one frame, opened on another)
            not self._curves and last is not None and getattr(self._page, "_peak_window_last_frame", None) != frame)
        self._frame = frame
        previous = self._setup_now() if self._curves else (last or self._page.view_model.peak_window_setup)
        had_fit = self._result is not None
        self._curves = list(curves)
        with QSignalBlocker(self.curve_combo):
            self.curve_combo.clear()
            for curve in self._curves:
                self.curve_combo.addItem(curve_title(curve.title), curve.key)
        if previous is not None and curve_named(self._curves, previous.curve) is None:
            previous = None  # a setup of a curve this frame does not have: start afresh
        index = 0 if previous is None else self.curve_combo.findData(previous.curve)
        self.curve_combo.setCurrentIndex(max(0, index))
        self._lateral_or_not()
        if previous is not None:
            self._restore(previous)
        else:
            self._whole_window()
            self.find_peaks()
        if had_fit:
            self._clear_result(STALE)
        if previous is not None and another_frame:
            self.find_peaks()  # (its feedback, when it finds none, replaces STALE)
        self._apply_resolution()
        self._draw()
        self._zoom_to_window()

    def _frame_shown(self, analysis) -> None:
        """Another frame on screen: its curves, with the same setup (the fit shown was of the frame before)."""
        curves = window_curves(analysis)
        if curves:
            self.load(curves, (str(getattr(analysis, "path", "")), getattr(analysis, "frame_index", None)))

    def _restore(self, setup: WindowSetup) -> None:
        for combo, value in ((self.shape_combo, setup.profile), (self.halo_combo, setup.halo)):
            with QSignalBlocker(combo):
                combo.setCurrentIndex(max(0, combo.findData(value)))
        for spin, value in ((self.halo_width_spin, setup.halo_min_fwhm), (self.shape_factor_spin, setup.shape_factor),
                            (self.instrument_spin, setup.instrument_fwhm), (self.beam_height_spin, setup.beam_height_mm),
                            (self.sample_length_spin, setup.sample_length_mm)):
            with QSignalBlocker(spin):
                spin.setValue(value)
        self._restore_resolution(setup)
        self._amorphous = setup.amorphous
        self._set_window(*setup.window)
        self._seeds = [seed for seed in setup.seeds]
        self._say_footprint()
        self._halo_changed()

    def _curve(self):
        return curve_named(self._curves, self.curve_combo.currentData())

    def _finite(self, curve):
        good = np.isfinite(curve.q) & np.isfinite(curve.intensity)
        return curve.q[good], curve.intensity[good]

    def _window_on_curve(self) -> bool:
        """At least half of the window lies on the curve shown (its finite points)."""
        curve = self._curve()
        if curve is None:
            return True
        q, _ = self._finite(curve)
        low, high = self._window()
        if q.size < 2 or not high > low:
            return False
        return min(high, float(q.max())) - max(low, float(q.min())) >= 0.5 * (high - low)

    def _whole_window(self) -> None:
        curve = self._curve()
        if curve is None:
            return
        window = default_window(curve)  # a cut along qy: qy > 0 beyond the central peak
        if window is not None:
            self._set_window(*window)

    def _set_window(self, low: float, high: float) -> None:
        low, high = sorted((float(low), float(high)))
        for spin, value in ((self.low_spin, low), (self.high_spin, high)):
            with QSignalBlocker(spin):
                spin.setValue(value)
        self.fit_plot.show_window(low, high)
        self._typed_in_window()

    def _typed_in_window(self) -> None:
        """Add Peak's box starts in the middle of a window it is not in."""
        low, high = self._window()
        if not low <= self.add_peak_spin.value() <= high:
            with QSignalBlocker(self.add_peak_spin):
                self.add_peak_spin.setValue(0.5 * (low + high))

    def _window(self) -> tuple[float, float]:
        return tuple(sorted((self.low_spin.value(), self.high_spin.value())))

    def _window_typed(self, *_):
        self.fit_plot.show_window(*self._window())
        self._typed_in_window()
        self._setup_changed()
        self._zoom_to_window()

    def _zoom_to_window(self) -> None:
        """The plot on the window and a tenth of it either side, its intensity scaled to what is in view (a window
        set on a curve to 4 Å⁻¹ was a sliver at one side); dragging the window's edges leaves the view."""
        low, high = self._window()
        if not high > low:
            return
        view = self.fit_plot.plot.getViewBox()
        pad = 0.1 * (high - low)
        view.setXRange(low - pad, high + pad, padding=0)
        view.setAutoVisible(y=True)
        view.enableAutoRange(axis=view.YAxis)

    def _window_dragged(self, low, high):
        self._set_window(low, high)
        self._setup_changed()

    def _curve_changed(self, *_):
        self._clear_result("")
        self._lateral_or_not()
        if not self._window_on_curve():  # (the full ring's 0.02–4.75 Å⁻¹ kept on a box cut of 0.93–1.06 Å⁻¹)
            self._whole_window()
            self._say(WINDOW_RESET)
            self.find_peaks()  # (says so when it finds none)
        self._say_footprint()
        self._draw()
        self._zoom_to_window()

    def _lateral_or_not(self) -> None:
        """A GISAXS cut along qy: no halo (no Xc), no footprint, L the lateral coherence length. A cut of a GIWAXS q
        box: no halo (it holds a part of the rings); along qz or q∥, the q, d and L columns named by the axis."""
        curve = self._curve()
        lateral = curve is not None and curve.lateral
        boxed = curve is not None and curve.box is not None
        axis = "" if curve is None else curve.axis
        if (lateral or boxed) and self.halo_combo.currentData() != "none":
            self.halo_combo.setCurrentIndex(max(0, self.halo_combo.findData("none")))
        self.halo_combo.setEnabled(not (lateral or boxed))
        self.halo_combo.setToolTip(tr(NO_HALO_ON_QY) if lateral else tr(NO_HALO_IN_BOX) if boxed else "")
        grazing = curve is None or bool(curve.grazing) or lateral  # (a cut along qy is GISAXS)
        for spin in (self.beam_height_spin, self.sample_length_spin):  # transmission: no footprint (despite any αi)
            explain_disabled(spin, None if grazing else NO_FOOTPRINT_IN_TRANSMISSION)
            spin.setEnabled(grazing and not lateral)
        for spin in (self.low_spin, self.high_spin):  # q∥ and qz are signed; |q| and the side qy > 0 are not
            with QSignalBlocker(spin):
                spin.setMinimum(-spin.maximum() if axis else 0.0)
        name = "qy" if lateral else AXIS_NAMES.get(axis, "q")
        self.fit_plot.set_labels(f"{name} (Å⁻¹)", "I")
        self.residual_plot.set_labels(f"{name} (Å⁻¹)", "(I − fit) / σ")
        small = bool(curve is not None and curve.small_angle)  # (a GISAXS frame: 2π/q in nm, Physics and Methods 7)
        spacing = ("2π/q (nm)", tr(LENGTH_NM)) if small else ("d (Å)", "")
        if lateral:
            headers = {1: ("qy (Å⁻¹)", ""), 2: spacing, 5: ("L∥ (nm)", tr(LATERAL_SIZE))}
        elif axis:
            headers = {1: (f"{name} (Å⁻¹)", ""), 2: (f"2π/|{name}| (Å)", trf(SPACING_IS, axis=name)),
                       5: (trf(L_ALONG_HEADER, axis=name), trf(L_ALONG_TIP, axis=name))}
        else:
            headers = {1: ("q (Å⁻¹)", ""), 2: spacing, 5: ("L (nm)", "")}  # (symbols and units)
        headers[AREA_COLUMN] = (tr("Area") + " (I·Å⁻¹)", trf(AREA_TIP, axis=name))  # (I: the curve's intensity)
        headers[1] = (headers[1][0], trf(POSITION_TIP, axis=name))
        for column, (text, tip) in headers.items():
            item = self.peak_table.horizontalHeaderItem(column)
            if item is not None:
                item.setText(text)
                item.setToolTip(tip)

    def find_peaks(self) -> None:
        """Starting peaks on the maxima of the window, and those the person put in it that none of them is near."""
        curve = self._curve()
        if curve is None:
            return
        low, high = self._window()
        halo = self.halo_combo.currentData() not in (None, "none")
        search = seed_search(curve, (low, high), halo=halo)
        found = list(search.seeds)
        q, _ = self._finite(curve)
        step = float(np.median(np.diff(np.sort(q)))) if q.size > 1 else 0.0
        kept = [seed for seed in self._added if low <= seed <= high
                and all(abs(seed - other) > max(3.0 * step, 0.005 * seed) for other in found)]
        self.set_seeds(found + kept)
        if not found:
            if search.broad and halo:
                self._say(HALO_ONLY, values=", ".join(f"{value:.3g}" for value in search.broad))
            else:
                self._say(NONE_FOUND)
        elif search.broad and not halo and self.halo_combo.isEnabled():  # (no halo on a qy cut or in a q box)
            self._say(BROAD_FOUND, values=", ".join(f"{value:.3g}" for value in search.broad))

    def clear_peaks(self) -> None:
        self._added = []
        self.set_seeds([])

    def set_seeds(self, seeds) -> None:
        self._seeds = sorted(float(seed) for seed in seeds)
        self._setup_changed()

    def add_typed_peak(self) -> None:
        """A starting peak at the position typed in the box beside Add Peak (as a click there on the plot)."""
        self._clicked(self.add_peak_spin.value(), None)

    def _clicked(self, x, _y):
        low, high = self._window()
        if not low < x < high:
            self._say(OUTSIDE)
            return
        curve = self._curve()
        q = np.sort(self._finite(curve)[0]) if curve is not None else np.empty(0)
        step = float(np.median(np.diff(q))) if q.size > 1 else 0.0
        near = [seed for seed in self._seeds if abs(seed - float(x)) < max(step, 1e-12)]
        if near:
            self._say(NEAR_SEED, value=f"{near[0]:.4f}")
            return
        self._added.append(float(x))
        self.set_seeds([*self._seeds, x])

    def _line_moved(self, line):
        index = self._lines.index(line) if line in self._lines else -1
        if 0 <= index < len(self._seeds):
            before = self._seeds[index]
            self._added = [seed for seed in self._added if seed != before] + [float(line.value())]
            self._seeds[index] = float(line.value())
            self._seeds.sort()
            self._setup_changed()

    def _line_clicked(self, line, event):
        if event.button() == Qt.RightButton and line in self._lines:
            event.accept()
            self._remove_seed(self._lines.index(line))

    def remove_peak(self) -> None:
        """The peak of the row selected in the table (the seed nearest its fitted q), else the one added last."""
        rows = sorted({index.row() for index in self.peak_table.selectedIndexes()})
        fitted = self._result.rows if self._result is not None else ()
        if rows and rows[0] < len(fitted) and self._seeds and fitted[rows[0]].q is not None:
            q = float(fitted[rows[0]].q)
            self._remove_seed(min(range(len(self._seeds)), key=lambda number: abs(self._seeds[number] - q)))
        elif self._seeds:
            last = self._added[-1] if self._added and self._added[-1] in self._seeds else self._seeds[-1]
            self._remove_seed(self._seeds.index(last))

    def _remove_seed(self, index: int) -> None:
        removed = self._seeds[index] if index < len(self._seeds) else None
        self._added = [seed for seed in self._added if seed != removed]
        self.set_seeds([seed for number, seed in enumerate(self._seeds) if number != index])

    # -- the halo ------------------------------------------------------------------------------------------------

    def _halo_changed(self, *_):
        halo = self.halo_combo.currentData()
        self.halo_width_label.setVisible(halo == "gaussian")
        self.halo_width_spin.setVisible(halo == "gaussian")
        self.amorphous_row.setVisible(halo == "reference")
        self._say_amorphous()
        said = self._feedback[0]  # (advice of the last Find Peaks about the halo no longer holds)
        if said == BROAD_FOUND and halo not in (None, "none"):
            self._say(HALO_CHOSEN)
        elif said in (HALO_ONLY, HALO_CHOSEN) and halo in (None, "none"):
            self._say("")
        self._setup_changed()

    def _say_amorphous(self):
        if self._amorphous is None:
            self.amorphous_label.setText(tr(NO_AMORPHOUS))
            self.amorphous_label.setToolTip("")
        else:
            self.amorphous_label.setText(Path(self._amorphous.source.split(", ")[0]).name)
            self.amorphous_label.setToolTip(self._amorphous.source)

    def choose_amorphous_file(self) -> None:
        folder = self._page.view_model.last_export_folder() or self._data_folder()
        path, _ = QFileDialog.getOpenFileName(self, tr("Amorphous curve"), str(folder),
                                              tr("Curve tables (*.csv *.txt *.dat);;All files (*)"))
        if not path:
            return
        try:
            self._amorphous = read_amorphous_curve(Path(path))
        except (OSError, ValueError) as exc:
            show_toast(self, message_text(str(exc)), level="error")
            return
        self._say_amorphous()
        self._setup_changed()

    def use_frame_as_amorphous(self) -> None:
        curve = self._curve()
        if curve is None:
            return
        q, intensity = self._finite(curve)
        self._amorphous = AmorphousCurve(q, intensity, f"{curve.source}, {curve.title}")
        self._say_amorphous()
        self._setup_changed()

    # -- the fit ------------------------------------------------------------------------------------------------

    def _setup_now(self) -> Optional[WindowSetup]:
        curve = self._curve()
        if curve is None:
            return None
        return WindowSetup(
            window=self._window(), seeds=tuple(self._seeds), profile=self.shape_combo.currentData(),
            halo=self.halo_combo.currentData(), amorphous=self._amorphous if self.halo_combo.currentData() == "reference"
            else None, halo_min_fwhm=self.halo_width_spin.value() or HALO_MIN_FWHM,
            shape_factor=self.shape_factor_spin.value(), instrument_fwhm=self.instrument_spin.value(),
            instrument_from=self._resolution_record(),
            beam_height_mm=self.beam_height_spin.value(), sample_length_mm=self.sample_length_spin.value(),
            curve=curve.key, curve_title=curve.title, sectors=curve.key == "radial" and bool(curve.grazing),
        )

    def _setup_changed(self, *_):
        self._apply_resolution()  # Instrument FWHM from a calibrant follows the window (``peak_window_resolution``)
        self._say_footprint()
        self._say_peaks()
        if self._result is not None:
            self._clear_result("")
        self._draw()

    def fit(self) -> None:
        curve, setup = self._curve(), self._setup_now()
        if curve is None or setup is None:
            return
        if setup.halo == "reference" and setup.amorphous is None:
            self._say(NEED_AMORPHOUS)
            return
        self.fit_button.setEnabled(False)
        self._say("Fitting…")
        analysis = self._page.view_model.state.analysis
        self._page.tasks.submit(
            self._key, lambda: with_saturation(fit_peaks_in_window(curve, setup,
                                                                   sectors=window_sectors(analysis, curve.key)),
                                               saturated_bins(analysis, curve.key), curve.q),
            on_done=self._fitted, on_error=self._fit_failed)

    def _fit_failed(self, reason, _details):
        self.fit_button.setEnabled(True)
        self._say(FAILED, reason=message_text(reason))

    def _fitted(self, result) -> None:
        self.fit_button.setEnabled(True)
        if result.setup != self._setup_now():  # changed while it ran: that fit is of another setup
            return
        if not result.ok:
            self._clear_result("")
            self._say(FAILED, reason=message_text(result.fit.message))
            return
        self._result = self._with_reflections(result)
        self.save_button.setEnabled(True)
        self.methods_button.setEnabled(True)
        self.batch_button.setEnabled(True)
        self.ring_button.setEnabled(self._along_ring_possible())
        edge = [str(row.number) for row in result.rows if AT_EDGE in row.note.split("; ")]
        wide = [str(row.number) for row in result.rows if WIDTH_BY_WINDOW in row.note.split("; ")]
        self.narrow_button.setVisible(bool(wide))
        if edge:
            self._say(FITTED_EDGE if len(edge) == 1 else FITTED_EDGES, numbers=", ".join(edge))
        elif wide:  # (the narrower window: peak_window_narrow)
            low, high = result.narrow["window"]
            self._say(FITTED_WIDE, numbers=", ".join(wide), low=f"{low:.4g}", high=f"{high:.4g}")
        elif result.fit.message:  # (starting peaks fitted as one)
            self._say(FITTED_NOTE, note=message_text(result.fit.message))
        else:
            self._say(FITTED)
        self._show_result()
        self._draw()

    def narrow_window(self) -> None:
        """The window of the narrower refit (``peak_window_narrow``), fitted again."""
        if self._result is None or not self._result.narrow:
            return
        low, high = self._result.narrow["window"]
        self._set_window(low, high)
        self._window_typed()  # (drawn, zoomed to, and the result of the wide window cleared)
        self.fit()

    def _clear_result(self, message: str) -> None:
        self._result = None
        self.save_button.setEnabled(False)
        self.methods_button.setEnabled(False)
        self.batch_button.setEnabled(False)
        self.ring_button.setEnabled(False)
        self.narrow_button.hide()
        self.peak_table.setRowCount(0)
        self.peak_table.setColumnHidden(REFLECTION_COLUMN, True)
        self.crystallinity_label.hide()
        self.details_label.clear()
        self.residual_plot.set_curves([])
        self._say(message)

    def _show_result(self) -> None:
        result = self._result
        fit = result.fit
        reflected = result.reflections.get("peaks", [])
        scale = 0.1 if result.small_angle and not result.axis else 1.0  # (a GISAXS frame: 2π/q in nm)
        shares = relative_areas(result.rows)
        strongest = max(range(len(shares)), key=lambda i: -1.0 if shares[i] is None else shares[i], default=None)
        several = sum(share is not None for share in shares) >= 2  # (a lone peak is no "strongest")
        strongest = strongest if several and strongest is not None and shares[strongest] is not None else None
        self.peak_table.setRowCount(len(result.rows))
        for index, row in enumerate(result.rows):
            if row.size_nm is None:
                size = "—"
            else:
                size = bound_size(row.size_nm, row.size_err_nm, row.size_lower_bound)
            if row.size_range_nm is not None and row.size_note.endswith(RANGE_SUFFIX):  # L moves by more than 5 %
                size += f" ({_rounded(row.size_range_nm[0])}–{_rounded(row.size_range_nm[1])})"
            sizes = [part for part in row.size_note.split("; ") if row.size_nm is None or (
                part != NO_INSTRUMENT and not part.endswith(RANGE_SUFFIX))]
            parts = [*row.note.split("; "), *sizes]  # (a lower bound without the instrument: said by "≥")
            assigned = reflected[index] if index < len(reflected) else None
            hidden = under_peak_note(under_peak(assigned)) if row.size_nm is not None else ""
            if assigned and assigned.get("not_indexed"):
                hidden = tr(assigned["not_indexed"])
            note = "; ".join([*(message_text(part) for part in parts if part), *([hidden] if hidden else [])])
            if AT_EDGE in row.note.split("; "):  # stopped on the window's edge: no position, no ± (AGENTS.md)
                position = (trf(EDGE_POSITION, value=format_number(row.q, digits=4)), "—", "—")
            elif NOT_SIGNIFICANT in row.note.split("; "):  # no peak there: where the fit ended, no d, ± or width
                position = (trf(NO_PEAK_POSITION, value=format_number(row.q, digits=4)), "—", "—")
            elif WIDTH_BY_WINDOW in row.note.split("; "):  # a narrower window gives another width: its note says
                position = (_with_error(row.q, row.q_err, compact=True),
                            _with_error(scale * row.d, scale * row.d_err, compact=True), tr(WINDOW_WIDTH))
            elif AS_WIDE in row.note.split("; "):  # the width ended at its limit: not determined, no ±
                position = (_with_error(row.q, row.q_err, compact=True),
                            _with_error(scale * row.d, scale * row.d_err, compact=True),
                            trf(LIMIT_WIDTH, value=format_number(row.fwhm, digits=3)))
            else:
                position = (_with_error(row.q, row.q_err, compact=True),
                            _with_error(scale * row.d, scale * row.d_err, compact=True),
                            _with_error(row.fwhm, row.fwhm_err, compact=True))
            cells = (str(row.number), *position,
                     _with_error(row.area, row.area_err) + _share_text(shares[index] if several else None),
                     size, reflection_cell(assigned), note)
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if index == strongest and column in (0, AREA_COLUMN):
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                    item.setToolTip(tr(STRONGEST))
                if column == 5 and (row.size_note or row.size_lower_bound or hidden):
                    said = [tr(LOWER_BOUND)] if row.size_lower_bound else []
                    item.setToolTip("\n".join(said + [message_text(part) for part in row.size_note.split("; ")
                                                       if part and part != NO_INSTRUMENT] + ([hidden] if hidden else [])))
                if column == REFLECTION_COLUMN:
                    item.setToolTip(reflection_tip(assigned, result.reflections.get("matched_by", "")))
                if column == REFLECTION_COLUMN + 1:
                    item.setToolTip(note)
                self.peak_table.setItem(index, column, item)
        self.peak_table.setColumnHidden(REFLECTION_COLUMN, not result.reflections)
        area_header = self.peak_table.horizontalHeaderItem(AREA_COLUMN)
        if area_header is not None:
            area_header.setToolTip(tr(AREA_TIP))
        header = self.peak_table.horizontalHeaderItem(REFLECTION_COLUMN)
        if header is not None:
            header.setText(tr("Reflection"))
            header.setToolTip(tr(COLUMN_TIP))
        self.peak_table.resizeRowsToContents()  # the notes wrap in their column, at most NOTE_LINES high
        tallest = NOTE_LINES * self.peak_table.fontMetrics().lineSpacing() + 8  # (the whole note: its tooltip)
        for number in range(self.peak_table.rowCount()):
            if self.peak_table.rowHeight(number) > tallest:
                self.peak_table.setRowHeight(number, tallest)
        if result.lateral or result.box:
            self.crystallinity_label.hide()
        elif fit.halo is None:
            self.crystallinity_label.setText(tr(NO_HALO))
            set_role(self.crystallinity_label, "muted")
        elif math.isfinite(fit.crystallinity):
            text = trf(XC_VALUE, value=_with_error(fit.crystallinity, fit.crystallinity_err), meaning=tr(XC_MEANING))
            amorphous = no_peak_note(fit)  # every peak below its significance: an upper bound says more
            if saturated_pixels(result):
                amorphous = "; ".join(part for part in (amorphous, XC_SATURATED) if part)
            sectors = sector_line(result.texture)  # textured (this Xc follows the texture too), alike, or why not
            poor = fit.weighted and math.isfinite(fit.chi2_red) and fit.chi2_red > SCATTERED_CHI2
            said = [trf(XC_POOR, chi2=f"{fit.chi2_red:.3g}")] if poor else []
            said += [message_text(amorphous)] if amorphous else []
            self.crystallinity_label.setText(text + (" — " + "; ".join(said) if said else "")
                                             + ("\n" + message_text(sectors) if sectors else "")
                                             + ("\n" + tr(result.substrate_note) if result.substrate_note else ""))
            set_role(self.crystallinity_label, "warning" if poor else None)
        else:
            reasons = "; ".join(message_text(part) for part in fit.crystallinity_note.split("; "))
            self.crystallinity_label.setText(trf(XC_NONE, reason=reasons))
            set_role(self.crystallinity_label, "warning")
        self.crystallinity_label.setVisible(not (result.lateral or result.box))
        details = trf(DETAILS, chi2=f"{fit.chi2_red:.3g}", points=fit.points, source=result.source)
        if result.setup.profile == "pseudo_voigt" and math.isfinite(fit.eta):
            eta = 0.0 if abs(fit.eta) < 1e-6 else fit.eta  # on its bound: 0, not 3.8e-19
            details += " · " + trf(ETA, eta=_with_error(eta, fit.eta_err))
        details += "\n" + tr(STATISTICAL)
        for template, values in result.calibration_lines:  # how far the calibration lets a q be trusted
            details += "\n" + trf(template, **values)
        phases = {phase for phase, _ in assigned_reflections(result.reflections)}
        if len(phases) > 1:  # (the column's tip says it too: said where two phases' areas sit side by side)
            details += "\n" + trf(NOT_AMOUNTS, n=len(phases))
        if fit.weighted and fit.chi2_red > SCATTERED_CHI2:
            details += "\n" + trf(SCATTERED, chi2=f"{fit.chi2_red:.3g}")
        elif fit.weighted and fit.chi2_red < TIGHT_CHI2:
            details += "\n" + trf(TIGHT, chi2=f"{fit.chi2_red:.3g}")
        footprint = result.footprint
        if footprint.get("removed"):
            details += "\n" + trf(FOOTPRINT_REMOVED, length=f"{footprint['lit_length_fwhm_mm']:.3g}",
                                   alpha=f"{footprint['incidence_deg']:.3g}")
        elif result.across_deg is not None:  # (said once, for the footprint and the instrument alike)
            details += "\n" + trf(ACROSS_NOTE, angle=f"{result.across_deg:.0f}", axis=result.axis_name)
        elif result.footprint_note:
            details += "\n" + message_text(result.footprint_note)
        if result.axis:
            name = AXIS_NAMES[result.axis]
            details += "\n" + trf(SPACING_IS, axis=name)
            if self._page_overlays():
                details += "\n" + trf(NOT_ON_AXIS, axis=name)
        refraction = refraction_values(result.refraction)  # q_z inside the film, or how far refraction can move it
        if refraction is not None:
            details += "\n" + trf(refraction[0], **refraction[1])
        split = split_values(result.split)  # a second peak of each reflection, from the wave the substrate reflects
        if split is not None:
            details += "\n" + trf(split[0], **split[1])
        if result.structure_said:
            ordered = result.structure
            said = structure_text(ordered, tr) if ordered.ok else fill(ordered.reason, ordered.reason_values, tr)
            details += "\n" + trf(PEAK_POSITIONS, text=said) + (" — " + tr(IN_PLANE) if result.in_plane else "")
        orders = orders_line(result)
        if orders:
            details += "\n" + orders
        self.details_label.setText(details)
        sigma = None
        curve = self._curve()
        if curve is not None and curve.sigma is not None:
            keep = np.isin(curve.q, fit.x)
            sigma = curve.sigma[keep] if keep.sum() == fit.x.size else None
        scale = sigma if sigma is not None and np.all(sigma > 0) else np.ones_like(fit.y)
        self.residual_plot.set_curves([("residual", fit.x, (fit.y - fit.fitted) / scale)], colors=["#555555"],
                                      markers=[True], legend=[False])

    # -- drawing ------------------------------------------------------------------------------------------------

    def _draw(self) -> None:
        curve = self._curve()
        if curve is None:
            self.fit_plot.set_curves([])
            return
        q, intensity = self._finite(curve)
        curves = [(curve_title(curve.title), q, intensity)]
        colours = [CURVE_COLORS[0]]
        markers, styles, legend = [True], [None], [True]
        if self._result is not None:
            fit = self._result.fit
            curves.append((tr("Fit"), fit.x, fit.fitted))
            colours.append(CURVE_COLORS[4])
            markers.append(False)
            legend.append(True)
            styles.append(None)
            for index, (name, values) in enumerate(fit.parts.items()):
                if name == "background":
                    part = values
                    colour = "#a3a3a3"
                else:
                    part = values + fit.parts["background"]
                    colour = "#78716c" if name == "halo" else PEAK_COLOURS[index % len(PEAK_COLOURS)]
                title = (tr("Amorphous halo") if name == "halo" else tr("Background") if name == "background"
                         else trf("Peak {number}", number=name[5:]))
                curves.append((title, fit.x, part))
                colours.append(colour)
                markers.append(False)
                legend.append(name in ("halo", "background"))
                styles.append(None)
        self.fit_plot.set_curves(curves, colors=colours, markers=markers, legend=legend, preserve_view=True)
        self.fit_plot.show_window(*self._window())
        self._draw_lines()

    def _draw_lines(self) -> None:
        import pyqtgraph as pg

        for line in self._lines + self._reflection_lines:
            self.fit_plot.plot.removeItem(line)
        self._lines = []
        self._reflection_lines = draw_reflection_lines(self.fit_plot.plot, self._phase_lines())
        fitted = self._result.fit.peaks if self._result is not None else ()
        for index, seed in enumerate(self._seeds):
            colour = PEAK_COLOURS[index % len(PEAK_COLOURS)]
            line = pg.InfiniteLine(pos=fitted[index].center if index < len(fitted) else seed, angle=90, movable=True,
                                   pen=pg.mkPen(colour, width=1.5, style=Qt.DashLine),
                                   hoverPen=pg.mkPen(colour, width=3))
            line.setToolTip(trf("Peak {number}: drag to move, right-click to remove", number=index + 1))
            line.setZValue(20)
            line.sigPositionChangeFinished.connect(self._line_moved)
            line.sigClicked.connect(self._line_clicked)
            self.fit_plot.plot.addItem(line, ignoreBounds=True)
            self._lines.append(line)

    # -- the phases shown (Phases window) ------------------------------------------------------------------------

    def _overlays(self):
        """The visible phases of the frame shown, or ``()`` (none, a GISAXS frame, a cut along qy, qz or q∥: their
        reflections are positions in |q|)."""
        curve = self._curve()
        if curve is None or curve.lateral or curve.axis:
            return ()
        return self._page_overlays()

    def _page_overlays(self):
        """The visible phases of the frame shown, whatever the curve."""
        return self._page.indexing_overlays() if hasattr(self._page, "indexing_overlays") else ()

    def _phase_lines(self):
        overlays = self._overlays()
        if not overlays:
            return ()
        labels = self._page.indexing.settings.label_fraction > 0
        assigned = assigned_reflections(self._result.reflections) if self._result is not None else ()
        return reflection_lines(overlays, self._window(), labels=labels, assigned=assigned)

    def _with_reflections(self, result):
        """``result`` with the reflection of the phases shown each peak lies on."""
        curve = self._curve()
        return replace(result, reflections=assign_window(
            result.rows, self._overlays(), lateral=bool(curve is not None and curve.lateral),
            sector=bool(curve is not None and curve.sector)))

    def phases_changed(self) -> None:
        """The Phases window changed the phases or their settings: lines and assignments again."""
        if self._result is not None:
            self._result = self._with_reflections(self._result)
            self._show_result()
        self._draw_lines()

    # -- texts ------------------------------------------------------------------------------------------------

    def _say_footprint(self) -> None:
        """How much of the sample the footprint given lights at this curve's αi (a height in µm typed as mm shows)."""
        footprint, curve = Footprint(self.beam_height_spin.value() or None,
                                     self.sample_length_spin.value() or None), self._curve()
        if not footprint.given or curve is None:
            self.footprint_label.hide()
            return
        alpha = curve.incidence_deg
        if not (math.isfinite(alpha) and alpha > 0.0):
            self.footprint_label.setText(tr(LIT_NO_ALPHA))
        else:
            spread, length = footprint.spread_mm(alpha), footprint.sample_length_mm
            how = ("sample" if spread is None else "beam" if not length
                   else "beam inside" if spread < length else "sample cuts")
            self.footprint_label.setText(trf(LIT, length=f"{footprint.fwhm_mm(alpha):.3g}", alpha=f"{alpha:.3g}",
                                             how=tr(LIT_HOW[how])))
        self.footprint_label.show()

    def _say_peaks(self) -> None:
        if not self._seeds:
            self.peaks_label.setText(tr(PEAKS_NONE))
        else:
            values = ", ".join(f"{seed:.4f}" for seed in self._seeds)
            curve = self._curve()
            axis = "q" if curve is None else "qy" if curve.lateral else AXIS_NAMES.get(curve.axis, "q")
            self.peaks_label.setText(trf(ONE_PEAK, values=values, axis=axis) if len(self._seeds) == 1 else
                                     trf(PEAKS_LIST, count=len(self._seeds), values=values, axis=axis))

    def _say(self, template: str, **values) -> None:
        self._feedback = (template, values)
        self.feedback.setText(trf(template, **values) if values else tr(template) if template else "")

    def _language(self, *_):
        self._lateral_or_not()
        self._apply_resolution()
        self._say_footprint()
        self._say_peaks()
        self._say_amorphous()
        self._say(*self._feedback[:1], **self._feedback[1])
        for index, curve in enumerate(self._curves):
            self.curve_combo.setItemText(index, curve_title(curve.title))
        if self._result is not None:
            self._show_result()
        self._draw()

    # -- saving and the batch ----------------------------------------------------------------------------------

    def _data_folder(self) -> Path:
        analysis = self._page.view_model.state.analysis
        return Path(str(analysis.path)).parent if analysis is not None else Path.home()

    def save_table(self) -> None:
        if self._result is None:
            return
        analysis = self._page.view_model.state.analysis
        stem = Path(str(analysis.path)).stem if analysis is not None else "peaks"
        curve = self._result.setup.curve or "curve"  # (fits of two curves of a frame do not overwrite each other)
        folder = self._page.export_target() or self._data_folder()  # (gimap_analysis/, as the other exports)
        path, _ = QFileDialog.getSaveFileName(self, tr("Save the peaks"),
                                              str(Path(folder) / f"{stem}_{curve}_peaks.csv"),
                                              tr("CSV files (*.csv)"))
        if not path:
            return
        try:
            saved = self._page.view_model.write_window_table(Path(path), self._result)
        except (OSError, ValueError) as exc:
            show_toast(self, str(exc), level="error")
            return
        show_toast(self, trf(SAVED, name=saved.name),
                   action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(saved.parent)))))

    def methods_text(self, language: Optional[str] = None) -> str:
        """How the frame's curve was made (Export ▸ Copy Methods Text) and how its peaks were fitted, in ``language``
        (``None``: the program's); "" without a fit."""
        if self._result is None:
            return ""
        language = language or current_language()
        fit = window_methods_text(self._result.record(), in_chinese if language == "zh" else str)
        frame = self._page.methods_text_of_frame(language) if fit else ""
        return "\n\n".join(part for part in (frame, fit) if part)

    def copy_methods_text(self, language: Optional[str] = None) -> None:
        """The two paragraphs on the clipboard, in ``language`` (``None``: the program's)."""
        language = language or current_language()
        text = self.methods_text(language)
        if not text:
            self._say(NO_FIT)
            return
        QApplication.clipboard().setText(text)
        analysis = self._page.view_model.state.analysis
        name = f"{Path(str(analysis.path)).stem if analysis is not None else 'peaks'}_peaks_methods.txt"
        show_toast(self, tr(COPIED["zh" if language == "zh" else "en"]), level="ok",
                   action=(tr("Show"), lambda: self._page.show_methods_text(text, name)))

    def _along_ring_possible(self) -> bool:
        """A fit of the full ring I(q) of a GIWAXS frame (``ring_spacing``)."""
        analysis = self._page.view_model.state.analysis
        result = self._result
        return bool(result is not None and result.fit.peaks and result.setup.curve == "radial"
                    and analysis is not None and analysis.kind == GIWAXS)

    def along_ring(self) -> None:
        """d Along the Ring for the peak selected in the table (else the strongest, else the first)."""
        if not self._along_ring_possible():
            return
        from .ring_spacing_dialog import open_ring_spacing

        row = self.peak_table.currentRow()
        if not 0 <= row < len(self._result.fit.peaks):
            shares = relative_areas(self._result.rows)
            row = max(range(len(shares)), key=lambda i: -1.0 if shares[i] is None else shares[i], default=0)
        open_ring_spacing(self, self._page, self._result, row)

    def use_in_batch(self) -> None:
        setup = self._setup_now()
        if setup is None:
            return
        if self._result is not None:  # a batch names its peaks by the phase and hkl assigned here
            setup = replace(setup, labels=peak_labels(self._result.reflections, len(setup.seeds)))
        self._page.view_model.peak_window_setup = setup
        self._page.view_model.peak_window_for_batch = True  # (Batch Export opens with Peaks in a window chosen)
        show_toast(self, tr(FOR_BATCH))
