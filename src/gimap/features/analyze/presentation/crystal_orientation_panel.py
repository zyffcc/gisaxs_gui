"""The phase-aware joint fit in Analyze's Pole Figure tab."""

from __future__ import annotations

import math
import weakref
from threading import Event
from typing import Optional

import numpy as np
from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtWidgets import QApplication

from src.gimap.app.presentation.components.curve_plot import LineStyle
from src.gimap.app.presentation.components.toast import show_toast
from src.gimap.app.presentation.i18n import current_language, tr, trf
from src.gimap.shared.numbers import format_number, fraction_at_bound, fraction_reach, fraction_text
from src.gimap.shared.orientation_methods import orientation_methods_text

from ..application.crystal_orientation import BAND_WINDOW
from ..application.export_record import export_stem
from .bindings.methods_copy import COPIED, in_chinese
from .indexing_texts import ring_text

CRYSTAL_MODE = "crystal_orientation"
CRYSTAL_LABEL = "Crystal orientation (from phase)"
FAMILY_COLORS = ("#148776", "#9764bd", "#bb7524", "#cc4772", "#578b31", "#5b80b9")
SHARED_RING_FREE = ("This ring holds {hkls}: reflections at nearly the same q, one peak in I(q). Their shares "
                    "(the % in the legend) come from where their poles lie in χ; 0 % means N(χ) does not need that "
                    "reflection.")
SPLIT_OPEN = ("share not determined (below 3σ): the {plane} orientation and its total share are determined, not the "
              "split between the two widths")
WINDOW_BAND = "This ring: q {low}–{high} Å⁻¹, the I(χ) band set on I(q)"
WINDOW_AUTOMATIC = "This ring: q {low}–{high} Å⁻¹, automatic (±max(0.75 FWHM, 2 bins) about the fitted peak)"
WINDOW_NOTE = "The oriented share depends on this window through the background under the ring."
NO_ORIENTATION_METHODS = "No methods text: fit the crystal orientation first."
SHARED_RING_KINEMATIC = ("This ring holds {hkls}: reflections at nearly the same q, one peak in I(q). Their "
                         "shares (the % in the legend) follow from their structure factors and multiplicities.")


def _axes(directions):
    if directions is None:
        return "—"
    return " + ".join("(" + " ".join(str(i) for i in axis) + ")" for axis in directions) or tr("Isotropic")


RUNNER_UP_WIDTHS = {1: "Runner-up {axes} with one mosaic width · ΔBIC {delta}",
                    2: "Runner-up {axes} with two mosaic widths · ΔBIC {delta}"}
"""The runner-up about the same axis as the best model, with another number of widths: said, so that the two do not
read as one model."""


def same_axes_widths(best, runner_up) -> int:
    """The number of widths of a runner-up about the same axes as ``best`` but with another count (0: not so)."""
    if not best or not runner_up:
        return 0
    same = {tuple(axis) for axis in best} == {tuple(axis) for axis in runner_up} and len(best) != len(runner_up)
    return len(runner_up) if same and len(runner_up) in RUNNER_UP_WIDTHS else 0


def _film_summary(optics):
    if not optics.get("available"):
        return tr("Film optical constants unavailable")
    constants = dict(delta=f"{optics['delta']:.3g}", beta=f"{optics['beta']:.3g}")
    if optics.get("model") == "frame corrected with refracted waves":
        return trf("Frame corrected for refracted film waves · δ {delta} · β {beta}", **constants)
    if optics.get("model") == "refracted waves":
        return trf("Refracted film waves · δ {delta} · β {beta}", **constants)
    # Older fit records contain only the reciprocal exit transmission.
    return trf("Film exit transmission |T|² from CIF composition · δ {delta} · β {beta}", **constants)


def _window_text(ring) -> str:
    """The q window of the ring and where it comes from: re-centring the I(χ) band changes the background under the
    ring, and with it the oriented share (Physics and Methods 7.11)."""
    low, high = ring["q_window"]
    template = WINDOW_BAND if ring.get("q_window_source") == BAND_WINDOW else WINDOW_AUTOMATIC
    return trf(template, low=f"{low:.4f}", high=f"{high:.4f}") + ". " + tr(WINDOW_NOTE)


CRYSTAL_F = ("Crystal Hermans f {crystal} (of {plane}) · measured ring f {ring} (of this ring's own poles, from the "
             "bins fitted, up to |χ| = {chi}°)")
CRYSTAL_F_OPEN = ("Crystal Hermans f not determined (the orientation is not) · measured ring f {ring} (of this "
                  "ring's own poles, without a model, from the bins fitted, up to |χ| = {chi}°)")
CRYSTAL_F_REACH_UNKNOWN = ("Crystal Hermans f {crystal} (of {plane}) · measured ring f {ring} (of this ring's own "
                           "poles)")
CRYSTAL_F_OPEN_REACH_UNKNOWN = ("Crystal Hermans f not determined (the orientation is not) · measured ring f {ring} "
                                "(of this ring's own poles, without a model)")
"""A record without the largest |χ| fitted (older than it; the whole profile would overstate it with Fit up to χ)."""


def _ring_reach(ring) -> str:
    """The largest |χ| of the bins the ring's measured f comes from (those fitted: Fit up to χ changes it); ``""``
    when the record does not say."""
    try:
        reach = float(ring.get("herman_measured_chi_max_deg"))
    except (TypeError, ValueError):
        return ""
    return f"{reach:.0f}" if math.isfinite(reach) else ""


AT_LOWER = "{value} % (at its lower bound, 1σ up to {reach} %)"
AT_UPPER = "{value} % (at its upper bound, 1σ down to {reach} %)"
AT_LOWER_ONLY, AT_UPPER_ONLY = "{value} % (at its lower bound)", "{value} % (at its upper bound)"


def _percent(value, error) -> str:
    """A fitted fraction in per cent with its error; on a bound, the bound, that it is one and how far 1σ reaches
    from it (no ± across the bound)."""
    text, bound = fraction_text(value, error, scale=100), fraction_at_bound(value, error)
    if bound is None:
        return f"{text} %"
    reach = fraction_reach(value, error, scale=100)
    if reach is None:
        return trf(AT_LOWER_ONLY if bound == 0 else AT_UPPER_ONLY, value=text)
    return trf(AT_LOWER if bound == 0 else AT_UPPER, value=text, reach=reach)


CUTOFF_HOLDS = "Holds with Fit up to χ {chis}°: the same planes, determined."
CUTOFF_FAILS = "With Fit up to χ {chi}° {what}: the planes and widths below rest on where the cut is made."
CUTOFF_UNDETERMINED = "the orientation is not determined"
CUTOFF_OTHER = "the planes are {axes}"
OWN_AXES = "each population's own plane"
"""What the crystal Hermans f is of when the populations lie about different planes (``herman_crystal_reference``)."""


def _cutoff_line(phase) -> str:
    """Whether a determined orientation fitted up to |χ| below 90° holds 5° either side (``cutoff_check``)."""
    checks = phase.get("cutoff_check") or ()
    if not checks:
        return ""
    if phase.get("cutoff_holds"):
        return trf(CUTOFF_HOLDS, chis=" / ".join(f"{item['chi_max_deg']:g}" for item in checks))
    item = next((item for item in checks if not item.get("same_axes")), checks[0])
    what = (trf(CUTOFF_OTHER, axes=_axes(list(dict.fromkeys(map(tuple, item["axes"])))))
            if item.get("determined") else tr(CUTOFF_UNDETERMINED))
    return trf(CUTOFF_FAILS, chi=f"{item['chi_max_deg']:g}", what=what)


def _crystal_plane(phase) -> str:
    """The plane the crystal Hermans f is of: the populations' one plane, else each population's own."""
    axes = list(dict.fromkeys(tuple(p["axis"]) for p in phase.get("populations") or ()))
    if not axes:
        return "—"
    return _axes([axes[0]]) if len(axes) == 1 else tr(OWN_AXES)


def _summary(phase, ring):
    status = tr("Orientation determined") if phase["determined"] else tr("Orientation not determined")
    reasons = [tr(reason) for reason in phase.get("reasons", [])]
    populations = [
        trf("{plane} ∥ substrate · mosaic FWHM {width}° · {fraction} of phase",
            plane=_axes([p["axis"]]), width=format_number(p["fwhm_deg"], p["fwhm_err_deg"]),
            fraction=_percent(p["fraction"], p["fraction_err"]))
        + ("" if p.get("share_determined", True) else " · " + trf(SPLIT_OPEN, plane=_axes([p["axis"]])))
        for p in phase["populations"]
    ]
    weights = tr("Free reflection weights") if phase.get("family_weights") == "free" else tr("Kinematic reflection weights")
    near_random, reach = phase.get("near_random", []), _ring_reach(ring)
    fraction_label = ("Resolved oriented {oriented} · isotropic including near-random {isotropic}"
                      if near_random else "Total oriented {oriented} · isotropic {isotropic}")
    stats = dict(delta=format_number(phase.get("delta_bic")), joint=format_number(phase["reduced_chi2"]),
                 ring=format_number(ring["reduced_chi2"]))
    # (the χ² are this fit's, not the runner-up's: a line of their own)
    if near_random:
        comparison = trf("Profile-model ΔBIC {delta}", delta=stats["delta"])
    else:
        widths = same_axes_widths(phase.get("axes"), phase.get("runner_up_axes"))
        runner_up = phase.get("runner_up_axes")
        comparison = (trf(RUNNER_UP_WIDTHS[widths], axes=_axes(list(dict.fromkeys(map(tuple, runner_up)))),
                          delta=stats["delta"]) if widths else
                      trf("Runner-up {axes} · ΔBIC {delta}", axes=_axes(runner_up), delta=stats["delta"]))
    comparison += "\n" + trf("This fit: joint χ²red {joint} · ring χ²red {ring}", joint=stats["joint"],
                              ring=stats["ring"])
    lines = [
        " · ".join((f"{phase['phase']} · {status}", *reasons)),
        *([line] if (line := _cutoff_line(phase)) else []),
        *([] if phase["determined"] else [tr("Parameters are conditional on the preferred candidate.")]),
        *populations,
        *[trf("Near-random · {reason}", reason=tr(p["reason"])) for p in near_random],
        trf(fraction_label,
            oriented=_percent(phase["oriented_fraction"], phase["oriented_fraction_err"]),
            isotropic=_percent(phase["fraction_iso"], phase["fraction_iso_err"])),
        comparison,
        _window_text(ring),
        (trf(CRYSTAL_F if reach else CRYSTAL_F_REACH_UNKNOWN, crystal=format_number(phase["herman_crystal"]),
             plane=_crystal_plane(phase),
             ring=format_number(ring["herman_measured"], ring.get("herman_measured_err")), chi=reach)
         if phase["determined"] else
         trf(CRYSTAL_F_OPEN if reach else CRYSTAL_F_OPEN_REACH_UNKNOWN,
             ring=format_number(ring["herman_measured"], ring.get("herman_measured_err")), chi=reach))
        + f" · {weights}",
        _film_summary(phase.get("film_optics", {})),
    ]
    families = [str(family["hkl"]) for family in ring.get("components") or ()]
    if len(families) > 1:
        shared = SHARED_RING_FREE if phase.get("family_weights") == "free" else SHARED_RING_KINEMATIC
        lines.append(trf(shared, hkls=", ".join(families)))
    if phase.get("search_settings", {}).get("noncollinear_poles_available") is False:
        lines.append(tr("Only one pole direction constrains this phase. Two distinct fibre axes cannot be established."))
    return "\n".join(lines)


def _plot(plot, phase, ring):
    chi = np.asarray(ring["chi_deg"], dtype=float)
    measured = np.asarray(ring["measured"], dtype=bool)
    used = np.asarray(ring.get("fit_mask", measured), dtype=bool)
    observed = np.asarray(ring["observed"], dtype=float)
    curves = [(tr("Measured N(χ)"), chi[used], observed[used])]
    colors = ["#4385d2"]
    styles = [LineStyle(z=3)]
    excluded = measured & ~used
    if excluded.any():
        curves.append((tr("not fitted"), chi[excluded], observed[excluded]))
        colors.append("#9ca3af")
        styles.append(LineStyle(z=3))
    markers = [True] * len(curves)
    curves.append((tr("Joint fit"), chi, np.asarray(ring["fitted"], dtype=float)))
    colors.append("#ea7526")
    styles.append(LineStyle(width=2.2, z=2))
    for i, family in enumerate(ring["components"]):
        label = f"{family['hkl']} ({100 * family['weight']:.1f}%)"
        curves.append((label, chi, np.asarray(family["values"], dtype=float)))
        colors.append(FAMILY_COLORS[i % len(FAMILY_COLORS)])
        styles.append(LineStyle(width=1.5, style=Qt.DashLine, z=2.5))
    angle = tr("Internal χ (°)") if ring.get("profile_settings", {}).get("pole_angle_coordinate") == "inside film" else "χ (°)"
    plot.set_labels(angle, tr("N(χ) = net intensity × sin χ"))
    low, high = ring["q_window"]
    plot.set_title(f"{phase['phase']} · q = {low:.3f}–{high:.3f} Å⁻¹")
    plot.legend.setColumnCount(1 if len(curves) <= 6 else 2)
    plot.set_curves(curves, colors, markers=markers + [False] * (len(curves) - len(markers)), line_styles=styles)


class CrystalOrientationMixin:
    def _setup_crystal_orientation(self):
        self._crystal_result = []
        self._crystal_key = None
        self._crystal_cancel = None
        self.crystal_ring_combo.currentIndexChanged.connect(self._show_crystal_ring)
        self.model_combo.currentIndexChanged.connect(self._model_chosen)
        self.chi_max_spin.valueChanged.connect(self._refresh_crystal_options)
        self.cancel_crystal_button.clicked.connect(self._cancel_crystal)
        self.orientation_methods_button.clicked.connect(lambda: self.copy_orientation_methods())
        self.finished.connect(self._cancel_crystal)

    def _crystal_mode(self):
        return self.model_combo.currentData() == CRYSTAL_MODE

    def _crystal_source(self):
        """What the fit shown was made on: the analysis (a weak reference: a new analysis can take the id of one
        freed), the phases and Fit up to χ (``_same_source``)."""
        analysis = self._page.view_model.state.analysis
        reference = None if analysis is None else weakref.ref(analysis)
        return reference, tuple(self.model.phases), self.chi_max_spin.value()

    def _same_source(self) -> bool:
        if self._crystal_key is None:
            return False
        reference, phases, chi = self._crystal_key
        analysis = None if reference is None else reference()
        return (analysis is self._page.view_model.state.analysis
                and (phases, chi) == (tuple(self.model.phases), self.chi_max_spin.value()))

    def _refresh_crystal_options(self, *_args):
        index = self.model_combo.findData(CRYSTAL_MODE)
        if self.model.active and index < 0:
            self.model_combo.addItem(tr(CRYSTAL_LABEL), CRYSTAL_MODE)
        elif not self.model.active and index >= 0:
            if self._crystal_mode():
                self.model_combo.setCurrentIndex(0)
            self.model_combo.removeItem(index)
        if self._crystal_key is not None and not self._same_source():
            self._cancel_crystal()
            self._crystal_key = None
            self._crystal_result = []
            self.crystal_ring_combo.clear()
            if self._crystal_mode():
                self._show_crystal_ring()
        if self._crystal_mode():
            self._crystal_controls()

    def _crystal_controls(self):
        crystal = self._crystal_mode()
        for widget in (self.direction_label, self.direction_combo, self.direction_spin,
                       self.background_label, self.background_check, self.background_spin):
            widget.setVisible(not crystal)
        for widget in (self.crystal_ring_label, self.crystal_ring_combo):
            widget.setVisible(crystal and self.crystal_ring_combo.count() > 0)
        self.cancel_crystal_button.setVisible(crystal and self._crystal_cancel is not None)
        self.orientation_methods_button.setVisible(crystal)
        self.orientation_methods_button.setEnabled(bool(orientation_methods_text(self._crystal_result)))
        self.fit_button.setEnabled(not crystal or self._crystal_cancel is None)
        self.fit_button.setText(tr("Fit Crystal Orientation") if crystal else tr("Fit Pole Figure"))
        self.export_button.setToolTip(tr("Export the displayed ring as CSV and the phase fits as JSON")
                                      if crystal else tr("The pole figure as CSV and the indexing record (.json) beside it"))
        if crystal:
            self.ring_label.setText(tr("Fit the assigned rings of each phase together, using each ring’s local background."))
            self.export_button.setEnabled(self._selected_crystal_ring() is not None)
        else:
            self.ring_label.setText(ring_text(self._page.view_model.state.analysis))
            self.export_button.setEnabled(True)

    def _model_chosen(self, *_args):
        self._crystal_controls()
        if self._crystal_mode():
            self._show_crystal_ring()
        else:
            self._cancel_crystal()
            self.pole_plot.legend.setColumnCount(1)
            if self._displayed_pole is not None:
                self._show_pole(self._displayed_pole)
            else:
                self._clear_crystal_plot()
                self.pole_plot.set_labels("χ (°)", tr("N(χ) ∝ crystallites per degree"))

    def _clear_crystal_plot(self):
        self.pole_plot.set_title("")
        self.pole_plot.set_curves([])
        self.result_label.clear()

    def forget_frame_results(self) -> None:
        """No frame (Clear, frames replaced): the pole figure and crystal orientations of the frame before go, so
        another sample's figure is never shown as this one's."""
        self._cancel_crystal()
        self._crystal_key = None
        self._crystal_result = []
        self.crystal_ring_combo.clear()
        self.model.last_pole = None
        self._displayed_pole = None
        self._clear_crystal_plot()
        self.forget_cells()  # (nor the Unit Cell of the frame before)

    def orientation_methods(self, language: Optional[str] = None) -> str:
        """The frame's Methods paragraph and the crystal orientation's after it, in ``language`` (``en``, ``zh``;
        ``None``: the program's); ``""`` before a fit."""
        translate = in_chinese if (language or current_language()) == "zh" else str
        orientation = orientation_methods_text(self._crystal_result, translate)
        if not orientation:
            return ""
        frame = self._page.methods_text_of_frame(language)
        return f"{frame}\n\n{orientation}" if frame else orientation

    def copy_orientation_methods(self, language: Optional[str] = None) -> None:
        language = language or current_language()
        text = self.orientation_methods(language)
        if not text:
            self.result_label.setText(tr(NO_ORIENTATION_METHODS))
            return
        QApplication.clipboard().setText(text)
        name = f"{export_stem(self._page.view_model.state.analysis)}_orientation_methods.txt"
        show_toast(self, tr(COPIED["zh" if language == "zh" else "en"]), level="ok",
                   action=(tr("Show"), lambda: self._page.show_methods_text(text, name)))

    def _fit_crystal_orientation(self):
        from ..application.crystal_orientation import checked_crystal_orientation

        analysis = self._page.view_model.state.analysis
        if analysis is None or analysis.reduction is None:
            self.result_label.setText(tr("Open a GIWAXS frame with a geometry first."))
            return
        cancelled = Event()
        self._crystal_cancel = cancelled
        self._crystal_key = self._crystal_source()
        self._crystal_result = []
        self.crystal_ring_combo.clear()
        self._clear_crystal_plot()
        self._crystal_controls()
        self.result_label.setText(tr("Fitting crystal orientations …"))
        phases = tuple(self.model.phases)
        cap = self.chi_max_spin.value()
        frames = self._page.view_model.frames

        def check_cancel():
            if cancelled.is_set():
                raise InterruptedError("Cancelled")

        self._page.tasks.submit(
            CRYSTAL_MODE,
            lambda: checked_crystal_orientation(analysis, phases, chi_max=cap, frame_source=frames,
                                                check_cancel=check_cancel),  # (below 90°: again at the cutoff ± 5°)
            on_done=self._crystal_ready, on_error=self._crystal_failed,
        )

    def _cancel_crystal(self, *_args):
        if self._crystal_cancel is not None:
            self._crystal_cancel.set()
            self._page.tasks.cancel(CRYSTAL_MODE)
            self._crystal_cancel = None
            self._crystal_controls()
            if self._crystal_mode():
                self.result_label.setText(tr("Cancelled"))

    def _crystal_failed(self, message, _details):
        self._crystal_cancel = None
        self._crystal_controls()
        self.result_label.setText(tr(message))

    def _crystal_ready(self, records):
        self._crystal_cancel = None
        if not self._same_source():
            self._refresh_crystal_options()
            return
        self._crystal_result = records
        self._refresh_cell()
        analysis = self._page.view_model.state.analysis
        window = analysis.reduction.markers.get("chi_q_window")
        center = np.mean(window) if window is not None else None
        distances = []
        combo = self.crystal_ring_combo
        with QSignalBlocker(combo):
            combo.clear()
            for i, phase in enumerate(records):
                for j, ring in enumerate(phase.get("rings", [])):
                    combo.addItem(f"{phase['phase']} · {ring['q']:.3f} Å⁻¹", (i, j))
                    distances.append(abs(ring["q"] - center) if center is not None else 0)
                if not phase.get("rings"):
                    combo.addItem(phase["phase"], (i, -1))
                    distances.append(float("inf"))
            if distances:
                combo.setCurrentIndex(int(np.argmin(distances)))
        self._crystal_controls()
        self._show_crystal_ring()
        if not records:
            self.result_label.setText(tr("No assigned rings could be fitted."))

    def _selected_crystal_ring(self):
        selection = self.crystal_ring_combo.currentData()
        if selection is None or not self._crystal_result:
            return None
        phase, ring = selection
        return self._crystal_result[phase]["rings"][ring] if ring >= 0 else None

    def _show_crystal_ring(self, *_args):
        if not self._crystal_mode():
            return
        ring = self._selected_crystal_ring()
        self.export_button.setEnabled(ring is not None)
        if ring is None:
            if self._crystal_cancel is None:
                self._clear_crystal_plot()
                selected = self.crystal_ring_combo.currentData()
                if selected is not None:
                    reasons = self._crystal_result[selected[0]].get("reasons", [])
                    self.result_label.setText("\n".join([tr("No assigned rings could be fitted."), *map(tr, reasons)]))
            return
        phase = self._crystal_result[self.crystal_ring_combo.currentData()[0]]
        _plot(self.pole_plot, phase, ring)
        self.result_label.setText(_summary(phase, ring))
