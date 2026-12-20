"""The background frame's scale against the dose of each frame (Physics and Methods 4.6; User Manual 5.2).

A background measured for 10 s and subtracted with Scale 1 from a 30 s frame removes a third of what the frame holds
of it, and the curves still look plausible. While Scale is the untouched 1 and the headers give another dose ratio,
the Mask step asks to look at it and offers the ratio in one click; an entered scale is the user's (with the ratio
shown beside it); with Auto the ratio is used and said, or why there is none. A frame in transmission scales the
background by T / T_B as well (the sample's and the background measurement's transmissions); without them (Auto or
Scale 1) the Mask step asks for them. A curve along q that lies well below zero after the background (``below_zero``)
is said with its q range and what to check.
"""

from __future__ import annotations

from PyQt5.QtCore import QSignalBlocker

from src.gimap.app.presentation.components.toast import show_toast
from src.gimap.app.presentation.i18n import tr, trf

from ...domain import TRANSMISSION
from ...domain.below_zero import first_below_zero
from ...domain.background_scale import (
    EXPOSURES,
    EXPOSURES_AND_MONITOR,
    MONITOR,
    NO_BACKGROUND_MONITOR,
    NO_SAMPLE_MONITOR,
)

RATIO_LINE = ("The background frame was measured with {background}, this frame with {sample}: Scale 1 subtracts "
              "{share} of the background this frame holds. <a href=\"auto\">Use the {what}</a>.")
SUM_LINE = ("This frame is a sum of {frames} frames and the headers give no exposure times: Scale 1 subtracts one "
            "background frame. Enter the background's Scale under Corrections (for example {frames}).")
RATIO_T_LINE = ("The background frame was measured with {background}, this frame with {sample}, and the transmissions "
                "are T = {sample_t}, T_B = {background_t}: Scale 1 subtracts {share} of the background this frame "
                "holds. <a href=\"auto\">Use the {what} times T / T_B</a>.")
NO_TRANSMISSIONS = ("This frame is in transmission and neither the sample's transmission T nor the background's T_B is "
                    "set: the background behind the sample is attenuated by T / T_B, which the scale leaves out. Enter "
                    "T under Mask & corrections ▸ Normalisation ▸ Transmission T and T_B in Background "
                    "transmission T_B below the background's Scale (1 for air or the empty beam, else the empty cell's or the buffer's); Auto then scales by the "
                    "dose ratio times T / T_B.")
NO_BACKGROUND_T = ("The sample's transmission T = {sample_t} is set, the background's T_B is not: enter it in "
                   "Background transmission T_B below the background's Scale (1 for air or the empty beam, else the empty cell's or the buffer's); Auto then "
                   "scales by the dose ratio times T / T_B.")
NO_SAMPLE_T = ("The background's transmission T_B = {background_t} is set, the sample's T is not: enter it under Mask "
               "& corrections ▸ Normalisation ▸ Transmission T; Auto then scales by the dose ratio times T / T_B.")
NO_RATIO_T = ("This frame is in transmission and the headers give no dose ratio: Scale 1 subtracts the background "
              "as if this frame and the background had the same dose and T = T_B. Enter Scale = dose ratio × T / T_B "
              "(T the sample's, T_B the background measurement's transmission, both against the empty beam).")
FACTOR_T = "With the transmissions entered, T / T_B = {factor}."
BELOW_ZERO = ("After the background, the curve {curve} lies below zero at {name} = {start}–{end}{unit} ({points} "
              "points in a row, down to {lowest} σ): the background subtracted holds more than this frame there. "
              "Check the background's Scale{what} and that the background was measured like this frame.")
BELOW_ZERO_WHAT = " (dose ratio, T and T_B)"
BELOW_ZERO_SOLVENT = (" Particles in a solvent displace some of it: a small negative constant at high q is real, and "
                      "Fitting's Background may then lie below zero.")
BELOW_ZERO_FILM = (" In grazing incidence the film attenuates the substrate's scattering, so a substrate frame "
                   "subtracted whole is too much; a different αi also moves the Yoneda band.")
STEP_BELOW_ZERO = "curve below zero after the background"
STEP_RATIO = "background scale 1, dose ratio {ratio}"
STEP_RATIO_T = "background scale 1, expected {ratio} (dose ratio × T / T_B)"
STEP_TRANSMISSION = "transmission T or T_B of the background not set"
STEP_SUM = "background scale 1 for a sum of {frames}"
STEP_TRANSMISSION_SCALE = "background scale 1 in transmission without a dose ratio"
AUTO_USED = "Background × {ratio} from the {what} ({detail})."
AUTO_USED_T = "Background × {ratio} from the {what} ({detail}) and the transmissions T / T_B = {sample_t} / {background_t}."
AUTO_MISSING = "Auto: no dose ratio, {why}: Scale {scale} is used."
ENTERED_HINT = "Dose ratio from the {what}: {ratio}."
ENTERED_HINT_T = "Dose ratio from the {what} times T / T_B = {sample_t} / {background_t}: {ratio}."
TURNED_ON = "The background is now scaled by each frame's dose ratio; this frame: × {ratio}."
TURNED_ON_T = "The background is now scaled by each frame's dose ratio times T / T_B; this frame: × {ratio}."
SCALE_TIP = "Scale applied to the background after its dark subtraction."
SCALE_AUTO_TIP = ("The scale Auto uses for this frame. Where the headers give no dose ratio, {scale} is used: untick "
                  "Auto to change it.")
WHAT = {EXPOSURES: "exposure ratio", MONITOR: "monitor ratio", EXPOSURES_AND_MONITOR: "exposure and monitor ratio"}
"""Templates (English: ``zh_analyze_runtime`` translates them)."""


def _what(source: str) -> str:
    """The kind of ratio of a ``BackgroundRatio.source`` (``monitor I0`` → ``monitor ratio``)."""
    for key in (EXPOSURES_AND_MONITOR, MONITOR):
        if source.startswith(key.split(" {")[0]):
            return tr(WHAT[key])
    return tr(WHAT[EXPOSURES])


def _dose(ratio, index: int) -> str:
    """What one side was measured with: ``10 s``, ``monitor I0 1.2e+06`` or both."""
    exposure, monitor = ratio.exposures[index], ratio.monitors[index]
    parts = []
    if exposure is not None and "exposure" in ratio.source:
        parts.append(f"{exposure:g} s")
    if monitor is not None and "monitor" in ratio.source:
        parts.append(f"{ratio.monitor_key} {monitor:.4g}")
    return ", ".join(parts)


def _why(ratio) -> str:
    """Why there is no ratio, in the interface's language (the monitor's name kept)."""
    for template in (NO_BACKGROUND_MONITOR, NO_SAMPLE_MONITOR):
        if ratio.monitor_key and ratio.why == template.format(key=ratio.monitor_key):
            return str(trf(template, key=ratio.monitor_key))
    return tr(ratio.why)


def _share(ratio: float) -> str:
    """``a third``-like words are hard to translate: the share as a percentage (``33 %``, ``250 %``, ``0.5 %``)."""
    share = 100.0 / ratio
    return f"{share:.0f} %" if share >= 1.0 else f"{share:.2g} %"


class BackgroundScaleMixin:
    """Needs ``background_scale_auto``, ``background_scale_spin``, ``background_ratio_label``,
    ``background_scale_label`` (the Mask step's line) and ``_apply_background``."""

    def _show_background_scale(self, analysis) -> str:
        """Show the Mask step's line and the hint beside Scale; the note for the step's header when the scale is to
        be looked at, else ``""``."""
        label, hint = self.background_scale_label, self.background_ratio_label
        used = getattr(analysis, "background_scale_used", None)
        label.hide()
        hint.hide()
        self._show_scale_used(analysis, used)
        if used is None:
            return ""
        ratio = used.ratio
        check = getattr(used, "check", "")
        sample_t, background_t = (None if t is None else f"{t:.4g}" for t in getattr(ratio, "transmissions", (None, None)))
        transmitted = bool(getattr(ratio, "transmitted", False))
        if used.auto:
            if transmitted:
                hint.setText(trf(AUTO_USED_T, ratio=f"{used.value:.4g}", what=_what(ratio.source),
                                 detail=f"{_dose(ratio, 0)} / {_dose(ratio, 1)}", sample_t=sample_t,
                                 background_t=background_t))
            else:
                hint.setText(trf(AUTO_USED, ratio=f"{used.value:.4g}", what=_what(ratio.source),
                                 detail=f"{_dose(ratio, 0)} / {_dose(ratio, 1)}"))
            hint.show()
        elif getattr(analysis.corrections, "background_scale_auto", False):  # Auto, but the headers give no ratio
            hint.setText(trf(AUTO_MISSING, why=_why(ratio), scale=f"{used.value:g}"))
            hint.show()
        elif ratio.value is not None and used.value != 1.0:
            hint.setText(trf(ENTERED_HINT_T, what=_what(ratio.source), ratio=f"{ratio.value:.4g}",
                             sample_t=sample_t, background_t=background_t) if transmitted else
                         trf(ENTERED_HINT, what=_what(ratio.source), ratio=f"{ratio.value:.4g}"))
            hint.show()
        if check == "transmission":
            label.setText(trf(NO_SAMPLE_T, background_t=background_t) if background_t is not None else
                          trf(NO_BACKGROUND_T, sample_t=sample_t) if sample_t is not None else tr(NO_TRANSMISSIONS))
            label.show()
            return tr(STEP_TRANSMISSION)
        if check == "ratio" and transmitted:
            label.setText(trf(RATIO_T_LINE, background=_dose(ratio, 1), sample=_dose(ratio, 0),
                              share=_share(ratio.value), what=_what(ratio.source), sample_t=sample_t,
                              background_t=background_t))
            label.show()
            return str(trf(STEP_RATIO_T, ratio=f"{ratio.value:.3g}"))
        if check == "ratio":
            label.setText(trf(RATIO_LINE, background=_dose(ratio, 1), sample=_dose(ratio, 0),
                              share=_share(ratio.value), what=_what(ratio.source)))
            label.show()
            return str(trf(STEP_RATIO, ratio=f"{ratio.value:.3g}"))
        if check == "sum":
            label.setText(trf(SUM_LINE, frames=used.summed))
            label.show()
            return str(trf(STEP_SUM, frames=used.summed))
        if check == "" and getattr(analysis.corrections, "background_path", None):
            return self._show_below_zero(analysis, used)
        if check == "transmission_scale":
            text = str(tr(NO_RATIO_T))
            if None not in ratio.transmissions:
                factor = ratio.transmissions[0] / ratio.transmissions[1]
                text += " " + str(trf(FACTOR_T, factor=f"{factor:.4g}"))
            label.setText(text)
            label.show()
            return tr(STEP_TRANSMISSION_SCALE)
        return ""

    def _show_below_zero(self, analysis, used) -> str:
        """The line for a curve well below zero after the background; the step's note unless, in transmission,
        Auto used the dose ratio and both transmissions (then a solvent the particles displace is the likely
        reason, and the line only informs)."""
        reduction = getattr(analysis, "reduction", None)
        found = first_below_zero(reduction.curves) if reduction is not None else None
        if found is None:
            return ""
        name, _, unit = found.x_label.partition(" (")
        transmission = analysis.kind == TRANSMISSION
        unit = unit.rstrip(")")
        text = str(trf(BELOW_ZERO, curve=tr(found.curve), name=name, unit=f" {unit}" if unit else "",
                       start=f"{found.x_from:.3g}", end=f"{found.x_to:.3g}", points=found.points,
                       lowest=f"{found.lowest:.1f}", what=tr(BELOW_ZERO_WHAT) if transmission else ""))
        text += str(tr(BELOW_ZERO_SOLVENT if transmission else BELOW_ZERO_FILM))
        self.background_scale_label.setText(text)
        self.background_scale_label.show()
        settled = transmission and used.auto and bool(getattr(used.ratio, "transmitted", False))
        return "" if settled else tr(STEP_BELOW_ZERO)

    _scale_tip_auto = False
    """Scale's tooltip is Auto's (``SCALE_AUTO_TIP``)."""

    def _show_scale_used(self, analysis, used) -> None:
        """Scale shows the value subtracted: with Auto and a ratio, that ratio, greyed out (the entered value stays
        in the corrections for a frame without one); otherwise (also with no frame) the entered value, editable."""
        spin = self.background_scale_spin
        corrections = analysis.corrections if analysis is not None else self.view_model.state.corrections
        entered = float(getattr(corrections, "background_scale", 1.0))
        auto = used is not None and used.auto
        with QSignalBlocker(spin):
            spin.setValue(used.value if auto else entered)
        spin.setEnabled(not auto)
        if auto:
            spin.setToolTip(str(trf(SCALE_AUTO_TIP, scale=f"{entered:g}")))
        elif self._scale_tip_auto:  # back to the view's tooltip (left alone until Auto changed it: the language
            spin.setToolTip(tr(SCALE_TIP))  # switch translates it there)
        self._scale_tip_auto = auto

    def _entered_background_scale(self) -> float:
        """The scale entered by the user: the spin's value, or while it shows Auto's ratio the one kept in the
        corrections."""
        spin = self.background_scale_spin
        if spin.isEnabled():
            return spin.value()
        return float(self.view_model.state.corrections.background_scale)

    def _use_background_ratio(self, _link: str = "") -> None:
        """Tick Auto: the frame is analysed again once and a notice gives the scale used."""
        with QSignalBlocker(self.background_scale_auto):
            self.background_scale_auto.setChecked(True)
        self.background_scale_label.hide()
        self._background_changed()
        used = getattr(self.view_model.state.analysis, "background_scale_used", None)
        ratio = None if used is None else used.ratio.value
        template = TURNED_ON_T if used is not None and getattr(used.ratio, "transmitted", False) else TURNED_ON
        if ratio is not None:
            show_toast(self.window(), lambda: str(trf(template, ratio=f"{ratio:.4g}")), level="ok")


__all__ = ["AUTO_MISSING", "AUTO_USED", "ENTERED_HINT", "RATIO_LINE", "SCALE_AUTO_TIP", "SCALE_TIP", "STEP_RATIO",
           "STEP_SUM", "SUM_LINE", "TURNED_ON", "WHAT", "BackgroundScaleMixin"]
