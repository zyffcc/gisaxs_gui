"""What “Distance from a known peak” does in the Detector geometry dialog (layout: ``views/known_peak_view.py``).

The dialog asks; the page finds the peaks and the distance (``bindings/known_peak.py``, ``application/known_peak.py``)
and hands back either the peaks to choose from or the distance. A distance found fills the distance field at full
precision and says how far it moved and how precisely; a profile saved while the field still shows it records where
it came from (``known_peak_record``). After the save the page finds the peak again and the dialog says where it now
lies: a check of the solution, not of the rest of the geometry.
"""

from __future__ import annotations

import math
from typing import Optional

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.theme import set_role

from .views.known_peak_view import CHOOSE

Q_LINE = "q = {q} Å⁻¹"
RESULT = "Distance {old} → {new} mm ({change}): the peak at {measured} Å⁻¹ is then at the known {known} Å⁻¹."
PRECISION = ("±{sigma} mm from the fitted peak position alone; errors of the beam centre, tilt, wavelength and of the "
             "beam footprint on the sample are not included.")
SAVE_NEXT = "Save Profile to use this distance."
LARGE = ("The distance changes by more than 10 %: check that this peak is the reflection you mean and that d is in Å.")
OUT_OF_PLANE = ("This peak lies mostly out of the sample plane, where refraction shifts q_z and no critical angle is "
                "set: an in-plane peak gives a distance free of that shift.")
SEVERAL = "{n} peaks lie within ±15 % of q = {q} Å⁻¹: choose the one that is this reflection, then Find Distance."
ONE_LIKELY = ("{n} peaks lie within ±15 % of q = {q} Å⁻¹. Chosen: the only one that changes the distance by 10 % or "
              "less. Check that it is this reflection, then Find Distance.")
NEED_D = "Enter the known spacing d first."
NEED_CHOICE = "Choose the peak to use first."
FINDING = "Finding the peak and the distance …"
CHECK = ("After the save the peak lies at {q} Å⁻¹ (known: {known} Å⁻¹; {apart} % apart): the distance is in use. This "
         "peak is now the calibration reference, not a measurement; the check says nothing about the beam centre, tilt "
         "or wavelength.")


class KnownPeakControls:
    """Needs the widgets of ``build_known_peak_section``, ``distance_spin``, ``_original_values`` and the signal
    ``knownPeakRequested(float, object)`` (the spacing in Å and the chosen peak, or ``None``)."""

    _known_peak: Optional[tuple[float, str, float]] = None
    """(distance in mm, its record line, q known) while the distance field shows the distance found."""

    def _setup_known_peak(self) -> None:
        self.known_d_spin.valueChanged.connect(self._known_spacing_changed)
        self.known_peak_button.clicked.connect(self._request_known_peak)
        self.known_peak_combo.currentIndexChanged.connect(lambda _index: self._known_peak_note("", None))
        self._known_spacing_changed(self.known_d_spin.value())

    def _known_spacing_changed(self, d: float) -> None:
        self.known_q_label.setText(trf(Q_LINE, q=f"{2 * math.pi / d:.5g}") if d > 0 else "")
        self.known_peak_combo.clear()
        self.known_peak_combo.hide()
        self.known_peak_choice_label.hide()
        self._known_peak_note("", None)

    def _known_peak_note(self, text: str, role: Optional[str]) -> None:
        self.known_peak_label.setText(text)
        set_role(self.known_peak_label, role)

    def _request_known_peak(self) -> None:
        self.known_d_spin.interpretText()
        d = self.known_d_spin.value()
        if d <= 0:
            self.known_d_spin.setFocus()
            self._known_peak_note(tr(NEED_D), "warning")
            return
        peak = None
        if self.known_peak_combo.count():  # several peaks were listed: one must be chosen
            peak = self.known_peak_combo.currentData()
            if peak is None:
                self._known_peak_note(tr(NEED_CHOICE), "warning")
                return
        self._known_peak_note(tr(FINDING), "info")
        self.knownPeakRequested.emit(float(d), peak)

    def show_known_peak_choices(self, peaks: list, texts: list[str], likely: Optional[int] = None) -> None:
        """Several peaks qualify: list them, none chosen, or ``likely`` (an index of ``peaks``) when only that one
        changes the distance by 10 % or less; nothing is applied before Find Distance."""
        self.known_peak_combo.blockSignals(True)
        self.known_peak_combo.clear()
        self.known_peak_combo.addItem(tr(CHOOSE), None)
        for peak, text in zip(peaks, texts):
            self.known_peak_combo.addItem(text, peak)
        self.known_peak_combo.setCurrentIndex(0 if likely is None else likely + 1)
        self.known_peak_combo.blockSignals(False)
        self.known_peak_combo.show()
        self.known_peak_choice_label.show()
        q = 2 * math.pi / self.known_d_spin.value()
        self._known_peak_note(trf(SEVERAL if likely is None else ONE_LIKELY, n=len(peaks), q=f"{q:.5g}"), "warning")

    def show_known_peak_distance(self, result, record: str) -> None:
        """Fill the distance field with the distance found and say what it means."""
        new_mm = result.distance_m * 1e3
        self.distance_spin.setValue(new_mm)
        self._original_values[self.distance_spin] = (self.distance_spin.value(), new_mm)
        self._known_peak = (new_mm, record, result.q_known)
        change = f"{100 * result.change:+.2f} %".replace("-", "−")
        lines = [trf(RESULT, old=f"{result.previous_m * 1e3:.2f}", new=f"{new_mm:.2f}", change=change,
                     measured=f"{result.q_measured:.5g}", known=f"{result.q_known:.5g}")]
        if result.sigma_m:
            lines.append(trf(PRECISION, sigma=f"{result.sigma_m * 1e3:.2g}"))
        warnings = []
        if result.large_change:
            warnings.append(tr(LARGE))
        if result.mostly_out_of_plane and not getattr(self, "_refraction_set", False):
            warnings.append(tr(OUT_OF_PLANE))
        lines += warnings
        lines.append(tr(SAVE_NEXT))
        self._known_peak_note("\n".join(lines), "warning" if warnings else "success")

    def show_known_peak_error(self, text: str) -> None:
        self._known_peak_note(text, "warning")

    def known_peak_record(self) -> str:
        """The record line of the distance found, while the distance field still shows it ("" otherwise)."""
        if self._known_peak is None:
            return ""
        found, record, _q = self._known_peak
        self.distance_spin.interpretText()
        return record if abs(self._value(self.distance_spin) - found) < 1e-9 else ""

    def known_peak_q(self) -> Optional[float]:
        """The known q (Å⁻¹) to look for after a save with the distance found."""
        return self._known_peak[2] if self.known_peak_record() else None

    def show_known_peak_check(self, q: float, known: float) -> None:
        apart = abs(q - known) / known * 100.0
        self._known_peak_note(trf(CHECK, q=f"{q:.5g}", known=f"{known:.5g}",
                                  apart="< 0.01" if apart < 0.01 else f"{apart:.2g}"), "success")


__all__ = ["CHECK", "FINDING", "KnownPeakControls", "LARGE", "NEED_CHOICE", "NEED_D", "ONE_LIKELY", "OUT_OF_PLANE",
           "PRECISION", "Q_LINE", "RESULT", "SAVE_NEXT", "SEVERAL"]
