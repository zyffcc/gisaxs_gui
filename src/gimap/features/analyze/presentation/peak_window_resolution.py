"""Fit Peaks in a Window: Instrument FWHM from a calibrant's rings (``shared/instrument_resolution``).

**Use as Instrument Resolution** in the Results of a powder run gives the page the FWHM(q) of a calibrant's rings
(``AnalyzePage.use_instrument_resolution``). The dialog then fills Instrument FWHM at the window's centre when the
frame shown has the calibrant's distance, wavelength and pixel size, says where the value came from, and follows the
window as it moves; on a frame of another set-up, or on a GISAXS cut along qy, it says why the calibrant is not used
and leaves the field as it is. A value typed over it is the person's: the calibrant is not used again in this dialog
until another is given. A calibrant given after a value was typed replaces that value where it applies (the person
asked for it). Clear forgets the calibrant.

A calibrant given in an earlier session (``SessionMemoryMixin.saved_resolution_for``) is offered, with the date it was
given, when none is given in this one, the frame has its set-up and Instrument FWHM is not known: **Use Them** gives
it to the page. It is never taken unasked, since the beam size and the slits change the widths too."""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import QSignalBlocker

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.instrument_resolution import DIFFERENCES, INTERPOLATED

RESOLUTION_TAKEN = ("Fit Peaks in a Window removes the ring widths of {name} from the peaks of frames with the same "
                    "distance, wavelength and pixel size; later sessions offer them for such frames.")
OFFER = ("The rings of {name}, given as the instrument's resolution on {date}, match this frame's distance, wavelength "
         "and pixel size. Use them only if the beam size and the slits are as they were then.")
OFFER_UNDATED = ("The rings of {name}, given as the instrument's resolution in an earlier session, match this frame's "
                 "distance, wavelength and pixel size. Use them only if the beam size and the slits are as they were "
                 "then.")
FROM_RINGS = "Instrument FWHM from the rings of {name}: interpolated at q = {q} Å⁻¹ between its rings at {low} and {high} Å⁻¹."
FROM_RING = "Instrument FWHM from the ring of {name} at q = {ring} Å⁻¹, its ring nearest to this window."
NOT_USED = "The ring widths of {name} are not used: this frame was measured with another {differences}."
NOT_ON_QY = ("The ring widths of {name} are not used on a cut along qy: they are radial widths at the rings' q, not "
             "the resolution along qy.")
AND = " and "
COMMA = ", "
"""Between the set-up values that differ (translated): "distance, wavelength and pixel size"."""


def _q(value: float) -> str:
    """A q as the Peaks line writes it (four decimals of Å⁻¹)."""
    return f"{value:.4f}"


def _listed(items: list[str]) -> str:
    """distance; distance and wavelength; distance, wavelength and pixel size (translated)."""
    words = [tr(item) for item in items]
    return words[0] if len(words) == 1 else tr(COMMA).join(words[:-1]) + tr(AND) + words[-1]


class ResolutionMixin:
    """Needs ``_page``, ``instrument_spin``, ``resolution_label``, ``resolution_row``, ``resolution_clear``,
    ``size_section``, ``_window`` and ``_setup_changed`` (``PeakWindowDialog``)."""

    _resolution_filled: Optional[float] = None
    """The value put in Instrument FWHM from the calibrant (``None``: none put, or typed over)."""
    _resolution_off = False
    """A value was typed over the calibrant's: it is not used again in this dialog until another is given."""
    _resolution_new = False
    """A calibrant was just given: it replaces a value typed before, once it applies."""

    def _setup_resolution(self) -> None:
        self.resolution_clear.clicked.connect(lambda: self._page.use_instrument_resolution(None))
        self.resolution_use.clicked.connect(self._use_offered)

    def _offered(self):
        """A calibrant kept from an earlier session for the frame shown, when it can be offered (else ``None``)."""
        finder = getattr(self._page, "saved_resolution_for", None)
        curve = self._curve()
        if finder is None or self.instrument_spin.value() > 0 or (curve is not None and curve.lateral):
            return None
        return finder(getattr(self._page.view_model.state.analysis, "geometry", None))

    def _use_offered(self) -> None:
        offered = self._offered()
        if offered is not None:
            self._page.use_instrument_resolution(offered[0])

    def resolution_changed(self) -> None:
        """Another calibrant was given (or none): it is used, from now on, wherever it applies."""
        self._resolution_off = False
        self._resolution_new = self._resolution() is not None
        self._setup_changed()

    def _resolution(self):
        return getattr(self._page, "instrument_resolution", None)

    def _apply_resolution(self) -> None:
        resolution, spin = self._resolution(), self.instrument_spin
        if self._resolution_filled is not None and abs(spin.value() - self._resolution_filled) > 0.5 * 10 ** -spin.decimals():
            self._resolution_filled, self._resolution_off = None, True  # typed over: the person's value
        if resolution is None or self._resolution_off:
            if resolution is None and self._resolution_filled is not None:
                self._set_instrument(0.0)
                self._resolution_filled = None
            offered = self._offered() if resolution is None else None
            if offered is None:
                self._say_resolution("")
                return
            name, given = offered[0].source, offered[1]
            self._say_resolution(trf(OFFER, name=name, date=given) if given else trf(OFFER_UNDATED, name=name),
                                 offer=True)
            return
        if self._resolution_filled is None and spin.value() > 0 and not self._resolution_new:
            self._say_resolution("")  # a value of the person's, typed after the calibrant was given
            return
        curve = self._curve()
        geometry = getattr(self._page.view_model.state.analysis, "geometry", None)
        differences = list(DIFFERENCES) if geometry is None else resolution.differences(
            geometry.distance_m, geometry.wavelength_angstrom, (geometry.pixel_size_x_m, geometry.pixel_size_y_m))
        if differences or (curve is not None and curve.lateral):
            if self._resolution_filled is not None:
                self._set_instrument(0.0)
                self._resolution_filled = None
            if differences:
                self._say_resolution(trf(NOT_USED, name=resolution.source, differences=_listed(differences)))
            else:
                self._say_resolution(trf(NOT_ON_QY, name=resolution.source))
            return
        self._resolution_new = False
        low, high = self._window()
        taken = resolution.at(0.5 * (low + high))
        if self._resolution_filled is None:  # first filled: the Scherrer settings open, so the value is seen
            self.size_section.set_expanded(True)
        self._set_instrument(taken.fwhm)
        self._resolution_filled = spin.value()
        if taken.how == INTERPOLATED and len(taken.rings) == 2:
            text = trf(FROM_RINGS, name=resolution.source, q=_q(taken.q), low=_q(taken.rings[0]), high=_q(taken.rings[1]))
        else:
            text = trf(FROM_RING, name=resolution.source, ring=_q(taken.rings[0]))
        self._say_resolution(text)

    def _set_instrument(self, value: float) -> None:
        with QSignalBlocker(self.instrument_spin):
            self.instrument_spin.setValue(value)

    def _say_resolution(self, text: str, offer: bool = False) -> None:
        self.resolution_label.setText(text)
        self.resolution_row.setVisible(bool(text))
        self.resolution_use.setVisible(offer)
        self.resolution_clear.setVisible(not offer)

    def _resolution_record(self) -> Optional[dict]:
        """The calibrant Instrument FWHM came from, as the record states it (``None``: typed or not given)."""
        resolution = self._resolution()
        if resolution is None or self._resolution_filled is None or self._resolution_off:
            return None
        low, high = self._window()
        return resolution.record(0.5 * (low + high))

    def _restore_resolution(self, setup) -> None:
        """A setup restored (the dialog opened again): a value it took from the calibrant is followed again; a
        calibrant given while the dialog was closed replaces a value typed before."""
        self._resolution_filled = setup.instrument_fwhm if setup.instrument_from and setup.instrument_fwhm else None
        if getattr(self._page, "instrument_resolution_new", False):
            self._page.instrument_resolution_new = False
            self._resolution_off, self._resolution_new = False, self._resolution() is not None


__all__ = ["AND", "COMMA", "FROM_RING", "FROM_RINGS", "NOT_ON_QY", "NOT_USED", "OFFER", "OFFER_UNDATED",
           "RESOLUTION_TAKEN", "ResolutionMixin"]
