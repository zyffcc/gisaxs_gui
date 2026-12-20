"""The Mask step says how much solid angle and polarisation, while they are off, would change the curves of a GIWAXS
frame (the only kind they are applied to), with a link that turns them on (Physics and Methods 5.1; User Manual 5.2).

The step stays green: positions, widths and the orientation f do not need these corrections. Only comparing peak
areas far apart in q, or in-plane with out-of-plane, does, and the line says so.
"""

from __future__ import annotations

from PyQt5.QtCore import QSignalBlocker

from src.gimap.app.presentation.components.toast import show_toast
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.numbers import change_text
from src.gimap.shared.orientation_notes import polarization_text

SPREAD_LINES = {
    ("solid_angle", "polarization"): (
        "Not corrected for solid angle and polarisation: they would change intensities by up to {change} between "
        "points of the curves here. Peak positions, widths and f are unaffected. To compare peak areas far apart in "
        "q, or in-plane with out-of-plane, <a href=\"on\">turn them on</a>."),
    ("solid_angle",): (
        "Not corrected for the solid angle: it would change intensities by up to {change} between points of the "
        "curves here. Peak positions, widths and f are unaffected. To compare peak areas far apart in q, "
        "<a href=\"on\">turn it on</a>."),
    ("polarization",): (
        "Not corrected for polarisation: it would change intensities by up to {change} between points of the curves "
        "here. Peak positions, widths and f are unaffected. To compare peak areas far apart in q, or in-plane with "
        "out-of-plane, <a href=\"on\">turn it on</a>."),
}
STEP_NOTE = "not corrected (up to {change})"
TURNED_ON = {
    ("solid_angle", "polarization"): "Now corrected for solid angle and polarisation, factor {factor}.",
    ("solid_angle",): "Now corrected for the solid angle.",
    ("polarization",): "Now corrected for polarisation, factor {factor}.",
}


def change_words(change: float) -> str:
    """``72 %``, or ``a factor of 2.1`` from 100 % on, in the interface's language."""
    return change_text(change, format_text=trf)


def polarization_factor_text(spread) -> str:
    """The polarisation factor assumed and why, in the words of the ring orientation."""
    settings = {"polarization": spread.polarization, "polarization_source": spread.source,
                "polarization_line": spread.line}
    return polarization_text(settings, format_text=lambda text, **values: str(trf(text, **values)), word=tr)


class CorrectionSpreadMixin:
    """Needs ``corrections_spread_label``, the intensity-correction checks and ``_intensity_changed``."""

    def _show_correction_spread(self, analysis) -> str:
        """Show or hide the Mask step's line; the note for the step's header, or ``""``."""
        label = self.corrections_spread_label
        spread = getattr(analysis, "correction_spread", None)
        if spread is None or not spread.shown:
            label.hide()
            return ""
        change = change_words(spread.change)
        label.setText(trf(SPREAD_LINES[spread.missing], change=change))
        label.show()
        return str(trf(STEP_NOTE, change=change))

    def _turn_on_corrections(self, _link: str = "") -> None:
        """Tick the corrections that are off (polarisation with the factor the line assumed); the frame is analysed
        again once, and a notice names the factor."""
        spread = getattr(self.view_model.state.analysis, "correction_spread", None)
        if spread is None or not spread.missing:
            return
        with QSignalBlocker(self.solid_angle_check), QSignalBlocker(self.polarization_check), \
                QSignalBlocker(self.polarization_spin):
            if "solid_angle" in spread.missing:
                self.solid_angle_check.setChecked(True)
            if "polarization" in spread.missing:
                self.polarization_check.setChecked(True)
                self.polarization_spin.setValue(float(spread.polarization))
                self._polarization_proposed = True  # (the source's factor, as when ticked)
        self._intensity_changed()
        self.corrections_spread_label.hide()
        polarised = "polarization" in spread.missing
        show_toast(self.window(), lambda: str(trf(
            TURNED_ON[spread.missing], factor=polarization_factor_text(spread) if polarised else "")), level="ok")


__all__ = ["SPREAD_LINES", "STEP_NOTE", "TURNED_ON", "CorrectionSpreadMixin", "change_words", "polarization_factor_text"]
