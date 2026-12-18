"""The background frame's scale against the dose of each frame (Physics and Methods 4.6; User Manual 5.2).

A background measured for 10 s and subtracted with Scale 1 from a 30 s frame removes a third of what the frame holds
of it, and the curves still look plausible. While Scale is the untouched 1 and the headers give another dose ratio,
the Mask step asks to look at it and offers the ratio in one click; an entered scale is the user's (with the ratio
shown beside it); with Auto the ratio is used and said, or why there is none.
"""

from __future__ import annotations

from PyQt5.QtCore import QSignalBlocker

from src.gimap.app.presentation.components.toast import show_toast
from src.gimap.app.presentation.i18n import tr, trf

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
STEP_RATIO = "background scale 1, dose ratio {ratio}"
STEP_SUM = "background scale 1 for a sum of {frames}"
AUTO_USED = "Background × {ratio} from the {what} ({detail}); the sample's transmission is not included."
AUTO_MISSING = "Auto: no dose ratio, {why}: Scale {scale} is used."
ENTERED_HINT = "Dose ratio from the {what}: {ratio}."
TURNED_ON = "The background is now scaled by each frame's dose ratio; this frame: × {ratio}."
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
        if used.auto:
            hint.setText(trf(AUTO_USED, ratio=f"{used.value:.4g}", what=_what(ratio.source),
                             detail=f"{_dose(ratio, 0)} / {_dose(ratio, 1)}"))
            hint.show()
            return ""
        if getattr(analysis.corrections, "background_scale_auto", False):  # Auto, but the headers give no ratio
            hint.setText(trf(AUTO_MISSING, why=_why(ratio), scale=f"{used.value:g}"))
            hint.show()
            return ""
        if ratio.value is not None and used.value != 1.0:
            hint.setText(trf(ENTERED_HINT, what=_what(ratio.source), ratio=f"{ratio.value:.4g}"))
            hint.show()
        check = used.check
        if check == "ratio":
            label.setText(trf(RATIO_LINE, background=_dose(ratio, 1), sample=_dose(ratio, 0),
                              share=_share(ratio.value), what=_what(ratio.source)))
            label.show()
            return str(trf(STEP_RATIO, ratio=f"{ratio.value:.3g}"))
        if check == "sum":
            label.setText(trf(SUM_LINE, frames=used.summed))
            label.show()
            return str(trf(STEP_SUM, frames=used.summed))
        return ""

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
        if ratio is not None:
            show_toast(self.window(), lambda: str(trf(TURNED_ON, ratio=f"{ratio:.4g}")), level="ok")


__all__ = ["AUTO_MISSING", "AUTO_USED", "ENTERED_HINT", "RATIO_LINE", "SCALE_AUTO_TIP", "SCALE_TIP", "STEP_RATIO",
           "STEP_SUM", "SUM_LINE", "TURNED_ON", "WHAT", "BackgroundScaleMixin"]
