"""Which method the single-curve page recommends for a curve, and the line under the method that says why.

A GISAXS horizontal cut that has not been fitted yet gets Predict parameters (when GIMaP's network is there); every
other curve keeps the method chosen before. Also the texts of a fit's notes (``note_text``) and of its errors."""

from __future__ import annotations

import math
import re
from typing import Optional

from src.gimap.app.presentation.i18n import tr, trf

from ...application.single_fit import ONE_CURVE_METHODS, TOO_FEW_FOR_FREE
from ...application.fit_quality import (
    inside_layer, lost_peak, missed_peak, other_coupling, with_coupling, with_structure_from_peak,
)
from ...application.single_predict import predict_knows
from .predict import MISSING
from ..views.step_widgets import show_line

GISAXS_CUT = "native_detector_columns"
"""``observation["source"]`` of a GISAXS horizontal cut sent from Analyze."""
RECOMMENDED = "Recommended for this curve: a GISAXS cut not fitted yet."
STATE_WORDS = ("upper", "lower")
OUT_OF_MEMORY = "The computer ran out of memory. Close other programs and run it again."
_NO_MEMORY = re.compile(r"(Unable to allocate .* for an array with shape .*|\w*MemoryError)")
"""NumPy's message when an array cannot be had, or a bare MemoryError: the memory of the computer is used up
(a small array is often the one that fails)."""


def number(value: float) -> str:
    """Three significant digits, without an exponent for lengths up to 10⁶ nm."""
    return f"{value:.0f}" if 1000 <= abs(value) < 1e6 else f"{value:.3g}"


_TOO_FEW = re.compile(re.escape(TOO_FEW_FOR_FREE).replace(r"\{points\}", r"(?P<points>\d+)")
                      .replace(r"\{free\}", r"(?P<free>\d+)").replace(r"\{minimum\}", r"(?P<minimum>\d+)"))


def fit_error_text(message: str) -> str:
    """A fit's error in the interface language (the application's sentences; one carries numbers)."""
    if _NO_MEMORY.fullmatch(str(message)):
        return tr(OUT_OF_MEMORY)
    found = _TOO_FEW.fullmatch(str(message))
    if found:
        return trf(TOO_FEW_FOR_FREE, **found.groupdict())
    prefix = "The network record changed after loading: "
    if message.startswith(prefix):
        return trf("The network record changed after loading: {path}", path=message[len(prefix):])
    return tr(message)


def note_text(note: dict, name=None) -> str:
    """A note of the fit (``template`` and ``values``) in the interface language; ``name``: the name to show for
    ``values["path"]`` (a parameter of Fitting's model)."""
    values = dict(note.get("values") or {})
    if not values:
        return fit_error_text(note["template"])
    if values.get("side") in STATE_WORDS:
        values["side"] = tr(values["side"])
    if values.get("reason"):
        values["reason"] = tr(values["reason"])
    if name is not None and values.get("path"):
        values["name"] = name(tuple(values["path"]))
    return trf(note["template"], **values)


POOR_NEXT_PREDICT = ("Next: Predict parameters proposes particle shapes and start values from the curve; then check "
                     "the model (shape, structure factor) and the fitting range.")
POOR_NEXT_ANALYZE = ("Next: Predict parameters here, on this curve with this model: the solution comes from Analyze's "
                     "run, whose search can end elsewhere; then check the model (shape, structure factor, substrate) "
                     "and the fitting range.")
POOR_NEXT_MODEL = "Next: check the model (particle shape, structure factor) and the fitting range, or Search the ranges."
POOR_NEXT_SEARCHED = "Next: check the model (particle shape, structure factor) and the fitting range."
"""After Search the ranges: the search was the other thing to try."""
POOR_NEXT_PEAK = ("Next: the curve has a peak near q = {q} nm⁻¹ (2π/q = {d} nm) that the model misses: turn on S(q), "
                  "the interference between neighbours, and Refine; the button starts the distance from the peak.")
TURN_ON_SQ = "Turn On S(q) and Refine"
POOR_NEXT_LOST_PEAK = ("Next: the curve has a peak near q = {q} nm⁻¹ (2π/q = {d} nm) that the fitted S(q) does not "
                       "reproduce: the distance started too far from it. Start the distance from the peak and Refine.")
START_FROM_PEAK = "Start Distance from the Peak and Refine"
POOR_NEXT_COUPLING = ("Next: the sizes spread, and the curve near and below the interference peak depends on how they "
                      "sit among their neighbours (Model ▸ Coupling). This fit takes {current}; Refine with {other} "
                      "and compare χ²ᵣ.")
COUPLING_WORDS = {"lma": "LMA (each size among neighbours of its own size)",
                  "da": "DA (sizes independent of positions)"}
REFINE_WITH = "Refine with {coupling}"
POOR_NEXT_INSIDE = ("Next: the particles sit on the top surface of the coated substrate. If they are inside the layer "
                    "(nanoparticles in a polymer film, pores in an oxide), they scatter with the layer's own field: "
                    "place them inside it and Refine, then compare χ²ᵣ.")
PLACE_INSIDE = "Place Them Inside the Layer and Refine"
INSIDE_COMPARED = ("With the particles on the top surface the same model fitted with χ²ᵣ {chi2} (Undo returns to "
                   "that fit).")
COUPLING_COMPARED = "With {coupling} the same model fitted with χ²ᵣ {chi2} (Undo returns to that fit)."
"""What to try after a poor fit (``poor_fit_next``): a fit from the start values of Model (Refine, Search) is best
followed by the network's proposals; after them (also a Refine of a proposal), a peak the model misses without S(q)
(``fit_quality.missed_peak``) or with it (``fit_quality.lost_peak``: the distance restarted from the peak), the other
coupling of sizes that spread (``fit_quality.other_coupling``; once per
model: after it, its χ²ᵣ is shown with the new fit, ``coupling_compared_text``), or else the model itself."""


class MethodHintMixin:
    def poor_fit_next(self, result) -> tuple[str, Optional[tuple]]:
        """``(line, action)`` after a poor fit: the next step in words (translated) and, where one click does it, the
        button (Predict parameters on this curve; S(q) on and Refine). Not Predict for particles it does not propose
        (a hemispheroid): it would refuse them, or put spheres and cylinders in their place."""
        data = self._data()
        peak = missed_peak(self.session.model, data) if data is not None else None
        if peak is not None:  # (a peak the model misses: S(q) first, also before Predict)
            return (trf(POOR_NEXT_PEAK, q=f"{peak:.3g}", d=f"{2 * math.pi / peak:.3g}"),
                    (tr(TURN_ON_SQ), lambda: self._structure_after_poor_fit(peak)))
        run = self.session.predict_run or {}
        # Predict ran on this curve to the end (its record names the network; a solution Analyze proposed, Results ▸
        # Show in Fitting, carries only Analyze's recipe and asks for a run here)
        predicted = "network" in run and not run.get("stopped")
        if (getattr(result, "method", "") != "predict" and not predicted and self.predict_available()
                and predict_knows(self.session.model)):
            from_analyze = "reproduction" in run and "network" not in run  # (its shape is set: no shapes to propose)
            return (tr(POOR_NEXT_ANALYZE if from_analyze else POOR_NEXT_PREDICT),
                    (tr("Predict Parameters"), lambda: self._predict_after_poor_fit(keep_model=from_analyze)))
        lost = lost_peak(self.session.model, data) if data is not None else None
        if lost is not None:
            return (trf(POOR_NEXT_LOST_PEAK, q=f"{lost:.3g}", d=f"{2 * math.pi / lost:.3g}"),
                    (tr(START_FROM_PEAK), lambda: self._structure_after_poor_fit(lost)))
        inside = inside_layer(self.session.model)
        if inside is not None and not self._tried_for(result, "_inside_tried"):
            return tr(POOR_NEXT_INSIDE), (tr(PLACE_INSIDE), lambda: self._inside_after_poor_fit(inside, result))
        other = other_coupling(self.session.model)
        if other is not None and not self._coupling_tried_for(result):
            current = "da" if other == "lma" else "lma"
            return (trf(POOR_NEXT_COUPLING, current=tr(COUPLING_WORDS[current]), other=tr(COUPLING_WORDS[other])),
                    (trf(REFINE_WITH, coupling=other.upper()), lambda: self._coupling_after_poor_fit(other, result)))
        return tr(POOR_NEXT_SEARCHED if getattr(result, "method", "") == "global" else POOR_NEXT_MODEL), None

    def _predict_after_poor_fit(self, keep_model: bool = False) -> None:
        """Predict parameters on this curve; with ``keep_model``, on Model's particles (as POOR_NEXT_ANALYZE says)."""
        if keep_model:
            self.apply_predict_settings({"particles": "model"})
        self.set_method("predict")
        self.run_fit("predict")

    def _structure_after_poor_fit(self, peak: float) -> None:
        """S(q) on for every particle, its distance from the peak (``fit_quality.with_structure_from_peak``), and
        Refine."""
        self.set_model(with_structure_from_peak(self.session.model, peak), label=("S(q) turned on", {}))
        self.set_method("local")
        self.run_fit("local")

    def _coupling_after_poor_fit(self, coupling: str, result) -> None:
        """The other coupling for every population with S(q) and Refine; the fit it replaces is remembered for
        ``coupling_compared_text``."""
        model = with_coupling(self.session.model, coupling)
        self._coupling_tried = (self.session.curve, _shapes(model, coupling=False),
                                ("da" if coupling == "lma" else "lma").upper(), float(result.chi2_reduced))
        self.set_model(model, label=("Coupling changed", {}))
        self.set_method("local")
        self.run_fit("local")

    def _inside_after_poor_fit(self, model, result) -> None:
        """The particles inside the top layer (``fit_quality.inside_layer``) and Refine; the fit on the surface is
        remembered for ``coupling_compared_text``."""
        self._inside_tried = (self.session.curve, _shapes(model, coupling=False), float(result.chi2_reduced))
        self.set_model(model, label=("Particles placed inside the layer", {}))
        self.set_method("local")
        self.run_fit("local")

    def _tried_for(self, result, name: str) -> bool:
        """Whether the step remembered as ``name`` was tried on this curve with this model's particles."""
        tried = getattr(self, name, None)
        curve = self.session.curve
        same_curve = tried is not None and curve is not None and (tried[0] is curve or (
            getattr(tried[0], "path", None) is not None and tried[0].path == curve.path))
        return bool(same_curve and result is not None and _shapes(result.model, coupling=False) == tried[1])

    def coupling_compared_text(self, result) -> str:
        """After Refine with the other coupling (``poor_fit_next``), for a fit of the same model on the same curve:
        the χ²ᵣ the first coupling gave; "" otherwise."""
        inside = getattr(self, "_inside_tried", None)
        placed = getattr(getattr(result, "model", None), "substrate", None)
        if self._tried_for(result, "_inside_tried") and placed is not None and placed.placement != "surface":
            return trf(INSIDE_COMPARED, chi2=f"{inside[2]:.3g}")
        tried = getattr(self, "_coupling_tried", None)
        if not self._coupling_tried_for(result):
            return ""
        couplings = {c.coupling for c in result.model.components if c.structure}
        return "" if couplings == {tried[2].lower()} else trf(COUPLING_COMPARED, coupling=tried[2],
                                                                chi2=f"{tried[3]:.3g}")

    def _coupling_tried_for(self, result) -> bool:
        """Whether both couplings were fitted to this model (apart from its coupling) on this curve: the advice does
        not offer the first one back (after Undo, or a Refine with the other one)."""
        return self._tried_for(result, "_coupling_tried")

    def recommended_method(self) -> str:
        """``predict`` for a GISAXS horizontal cut not fitted yet when the network is there; else empty."""
        session = self.session
        unfitted = session.result is None and not session.solutions
        if session.curve is None or not getattr(self, "_gisaxs_cut", False) or not unfitted:
            return ""
        return "predict" if self.predict_available() else ""

    def _curve_opened_step(self, observation) -> None:
        """After a curve is opened: the method recommended for it and the step to show."""
        curve = self.session.curve
        # (a time read from a plain file's header says nothing of where the curve comes from)
        said = {key for key in (observation or {}) if key not in ("frame_time_s", "frame_time_from")}
        self._gisaxs_cut = (observation or {}).get("source") == GISAXS_CUT or (not said and curve.signed)
        if self.recommended_method():
            self.set_method("predict")
            self.show_step("fit")
        else:
            self.show_step("model")
        self._refresh_method_hint()

    def _refresh_method_hint(self) -> None:
        """The line under the method: why it is recommended for this curve, or that Predict's network is missing."""
        if not hasattr(self, "method_combo"):
            return
        method = self.method()
        hint = ""
        if method and method == self.recommended_method():
            hint = tr(RECOMMENDED)
        elif method == "predict" and not self.predict_available():
            from ...application.single_predict import network_file
            hint = trf(MISSING, name=network_file())
        curve = self.session.curve
        if method in ONE_CURVE_METHODS and curve is not None and curve.signed and self.session.side == "both":
            halves = tr("Predict uses the mean of both halves. To fit one side, choose it in Curve.")
            hint = "\n".join(filter(None, (hint, halves)))
        show_line(self.method_hint, hint)


def _shapes(model, coupling: bool = True) -> tuple:
    """What a model is apart from its values: each population's shape, S(q), sizes and (``coupling``) coupling."""
    return tuple((c.family, c.structure, c.interference, c.law) + ((c.coupling,) if coupling else ())
                 for c in model.components)


__all__ = ["GISAXS_CUT", "MethodHintMixin", "RECOMMENDED", "fit_error_text", "note_text", "number"]
