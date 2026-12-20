"""Two Yoneda bands in a GISAXS frame, said in the Cuts step with a link that moves the horizontal cut to the other
(Physics and Methods 6.7; User Manual, GISAXS: horizontal and vertical cut).

A film on a substrate can show a band at the critical angle of each (``domain/yoneda_bands``). The automatic cut takes
the brighter one; structures inside a film scatter most at the film's band, which is the lower one for a polymer or
hybrid film on silicon and the upper one for a dense film on glass. The link sets the horizontal cut rows on the other
band (as Set horizontal cut rows… would) and analyses the frame again; Auto Cuts goes back to the brighter.
"""

from __future__ import annotations

from html import escape
from typing import Optional

from src.gimap.app.presentation.i18n import tr, trf

from ...application import GISAXS

TWO_BANDS = ("Two Yoneda bands, at αf = {low}° and {high}°: layers of lower and higher electron density, such as a film "
             "and its substrate. Without a film, the lower can be an interference maximum of particles some 15 nm tall "
             "or more.")
CUT_ON = "The horizontal cut is on the band at {angle}°."
CUT_ELSEWHERE = "The horizontal cut is set by hand, on neither band."
CUT_BOTH = "The horizontal cut covers both bands."
CUT_AT = "Cut at {angle}°"
"""A link (the markup is added around the translated words)."""
BANDS_TIP = ("Structures inside a film scatter most at the film's band. The lower band belongs to the layer of lower "
             "electron density (αc grows with it): a polymer or hybrid film on silicon, or the substrate under a dense "
             "film (a perovskite, a metal) on glass. Particles some 15 nm tall or more on a substrate can give a "
             "maximum below its band (an interference of the scattering paths): without a film, keep the cut on the "
             "brighter band. Auto Cuts goes back to the brighter band.")


def _angle(value: float) -> str:
    return f"{value:.3f}"


class YonedaBandsMixin:
    """Needs ``cuts_yoneda_label``, ``view_model``, ``run_analysis`` and the cut-table state of ``GisaxsCutsMixin``."""

    def _bands_found(self, analysis) -> Optional[tuple]:
        """``((row, αf), (row, αf))`` of the two bands, lower exit angle first; ``None`` with one or none."""
        reduction = getattr(analysis, "reduction", None)
        if reduction is None or getattr(analysis, "kind", None) != GISAXS or analysis.incidence_preview:
            return None
        band = (reduction.markers or {}).get("yoneda")
        if band is None or band.other_row is None or band.other_alpha_f_deg is None:
            return None
        return tuple(sorted(((float(band.row), float(band.alpha_f_deg)),
                            (float(band.other_row), float(band.other_alpha_f_deg))), key=lambda item: item[1]))

    def _show_yoneda_bands(self, analysis) -> None:
        label = self.cuts_yoneda_label
        bands = self._bands_found(analysis)
        if bands is None:
            label.hide()
            return
        low, high = sorted(analysis.reduction.markers.get("horizontal_band") or (0.0, 0.0))
        on = [band for band in bands if low <= band[0] <= high]
        text = trf(TWO_BANDS, low=_angle(bands[0][1]), high=_angle(bands[1][1])) + " "
        if len(on) == 1:
            text += trf(CUT_ON, angle=_angle(on[0][1]))
        else:
            text += tr(CUT_BOTH if on else CUT_ELSEWHERE)
        links = [f'<a href="{row:.1f}">{escape(trf(CUT_AT, angle=_angle(angle)))}</a>'
                 for row, angle in bands if len(on) != 1 or (row, angle) not in on]
        text = escape(text)
        label.setText(" ".join([text, *links]))
        label.setToolTip(tr(BANDS_TIP))
        label.show()

    def _cut_at_band(self, link: str) -> None:
        """Move the horizontal cut, with its height, onto the band at row ``link`` and analyse the frame again."""
        analysis = self.view_model.state.analysis
        if self._bands_found(analysis) is None:
            return
        row = float(link)
        half = float(self.view_model.state.gisaxs.horizontal_half_height_px)
        self._hidden_cuts.discard("horizontal")
        self._cut_table_state = None
        self._pending_cut_key = "horizontal"
        self.view_model.set_horizontal_band(row - half, row + half)
        self.run_analysis()


__all__ = ["BANDS_TIP", "CUT_AT", "CUT_BOTH", "CUT_ELSEWHERE", "CUT_ON", "TWO_BANDS", "YonedaBandsMixin"]
