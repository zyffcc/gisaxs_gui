"""Analyze ▸ Geometry ▸ Distance from a known peak, the page's side (the dialog's: ``known_peak_controls.py``).

Find Distance runs in the background (``TaskRunner``, key ``known-peak``): the peaks of the frame's I(q) within ±15 %
of the known spacing; one of them, or the one chosen, gives the distance (``application/known_peak.py``). Several peaks
and no choice: the dialog lists them, each with the distance it would give and how far that is from the distance now
(a change above 10 % marked unlikely; when only one is not, it is chosen), and nothing is applied before Find
Distance. After a profile is saved with the distance found, the
next results find the peak again and the dialog says where it lies.
"""

from __future__ import annotations

import math

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.numbers import format_number
from src.gimap.shared.radial_peaks import caveat

from ...application import GIWAXS, TRANSMISSION
from ...application.known_peak import NONE_NEAR, NoPeakNear, distance_from_known_peak, peaks_near, radial_peaks, record_text

PEAK = "q = {q} Å⁻¹ (d = {d} Å)"
GIVES = "→ {distance} mm ({change})"
UNLIKELY = "unlikely: a change above 10 %"


def peak_choice_text(peak, result=None) -> str:
    """A peak in the list to choose from: its q and d, the distance it would give (``result``, a
    ``KnownPeakDistance``) and the caveat of the peak table when it has one."""
    text = trf(PEAK, q=format_number(peak.q, peak.q_err, value_only=True), d=f"{2 * math.pi / peak.q:.4g}")
    if result is not None:
        change = f"{100 * result.change:+.1f} %".replace("-", "−")
        text = f"{text} {trf(GIVES, distance=f'{result.distance_m * 1e3:.1f}', change=change)}"
        if result.large_change:
            text = f"{text} — {tr(UNLIKELY)}"
    note = caveat(peak)
    return f"{text} — {tr(note.split(':')[0])}" if note else text


def known_peak_message(error: Exception) -> str:
    if isinstance(error, NoPeakNear):
        return trf(NONE_NEAR, **error.values)
    return tr(str(error))


def _solution(analysis, d: float, peak):
    """The distance ``peak`` would give, or ``None`` when it cannot be solved (the list still offers the peak)."""
    try:
        return distance_from_known_peak(analysis, d, peak)
    except ValueError:
        return None


class KnownPeakMixin:
    """Needs ``view_model``, ``tasks``, ``_geometry_dialog`` and ``_geometry_editor_is_current``."""

    def _connect_known_peak(self, dialog) -> None:
        analysis = self.view_model.state.analysis
        has_radial = analysis is not None and analysis.kind in (GIWAXS, TRANSMISSION)
        dialog.known_peak_section.setVisible(has_radial)
        dialog._refraction_set = bool(analysis is not None and analysis.geometry is not None
                                      and analysis.geometry.refraction)
        dialog._known_peak_check = None
        dialog.knownPeakRequested.connect(lambda d, peak: self._known_peak_requested(dialog, d, peak))

    def _known_peak_requested(self, dialog, d: float, peak) -> None:
        if not self._geometry_editor_is_current(dialog):
            dialog.close()
            return
        analysis = self.view_model.state.analysis

        def work():
            try:
                chosen = peak
                if chosen is None:
                    near = peaks_near(analysis, d)
                    if len(near) > 1:
                        return "choose", [(each, _solution(analysis, d, each)) for each in near]
                    chosen = near[0]
                return "distance", distance_from_known_peak(analysis, d, chosen)
            except ValueError as error:
                return "error", error

        self.tasks.submit("known-peak", work, on_done=lambda outcome: self._known_peak_done(dialog, outcome),
                          on_error=lambda message, _trace: self._known_peak_done(dialog, ("error", ValueError(message))))

    def _known_peak_done(self, dialog, outcome) -> None:
        if getattr(self, "_geometry_dialog", None) is not dialog:
            return
        kind, value = outcome
        if kind == "choose":
            likely = [index for index, (_peak, result) in enumerate(value)
                      if result is not None and not result.large_change]
            dialog.show_known_peak_choices([peak for peak, _result in value],
                                           [peak_choice_text(peak, result) for peak, result in value],
                                           likely[0] if len(likely) == 1 else None)
        elif kind == "distance":
            dialog.show_known_peak_distance(value, record_text(value))
        else:
            dialog.show_known_peak_error(known_peak_message(value))

    def _known_peak_saved(self, dialog) -> None:
        """A profile was saved from ``dialog``: look for the known peak in the next results."""
        dialog._known_peak_check = dialog.known_peak_q()

    def _known_peak_after_results(self, analysis) -> None:
        dialog = getattr(self, "_geometry_dialog", None)
        known = getattr(dialog, "_known_peak_check", None) if dialog is not None else None
        if known is None or analysis is None or analysis.geometry is None:
            return
        dialog._known_peak_check = None

        def work():
            try:
                peaks = radial_peaks(analysis)
            except ValueError:
                return None
            return min(peaks, key=lambda peak: abs(peak.q - known)) if peaks else None

        def done(peak):
            if peak is not None and getattr(self, "_geometry_dialog", None) is dialog:
                dialog.show_known_peak_check(peak.q, known)

        self.tasks.submit("known-peak-check", work, on_done=done)


__all__ = ["GIVES", "KnownPeakMixin", "UNLIKELY", "known_peak_message", "peak_choice_text"]
