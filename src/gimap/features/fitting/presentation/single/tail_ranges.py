"""The beam tail's ranges follow the curve on the page (Physics and Methods, section 9.6).

When a curve is opened, the tail's ranges that nobody chose — those of the starting model, or those this page set
for the previous curve — are set for this curve (``single_fit.tail_for_curve``: A up to 10× the largest intensity, w
from 0.3 q_min to min(30 q_min, q_max), ν from 1 to 6); a starting model also takes w and ν from the curve's first
points. Ranges the person typed are left as they are. Like the scales of a starting model (``fit_scales``), this is
part of opening the curve, not a step of Undo.
"""

from __future__ import annotations

from src.gimap.app.presentation.i18n import trf

from ...application.single_fit import INFO, tail_for_curve

TAIL = ("res_amplitude", "res_width", "res_exponent")
TIED = ("The beam tail's ranges were set from this curve: A ≤ {amplitude}, w {low}–{high} nm⁻¹, ν ≤ {exponent} "
        "(Ranges shows them in Model).")
TAIL_OFF = ("Beam tail off (Tail A = 0; A, w and ν fixed): Analyze subtracted a background frame from this curve, and "
            "the frame held the beam's tail. To fit a tail anyway, tick fit on Tail A, w and ν in Model.")
TAIL_ON = "Beam tail fitted again (Tail A, w and ν as before): no background frame was subtracted from this curve."


def _ranges(model) -> tuple:
    return tuple((model.globals[key].lower, model.globals[key].upper) for key in TAIL)


def _generic(model):
    for key in TAIL:
        info = INFO[key]
        value = min(max(model.globals[key].value, info.lower), info.upper)
        model = model.with_parameter(("globals", key), lower=info.lower, upper=info.upper, value=value)
    return model


class TailRangesMixin:
    """Needs ``session``."""

    _tail_auto = None
    """The tail's ranges this page set for the last curve (they follow the next curve too)."""
    _tail_before_off = None
    """Tail A, w and ν as they were before this page switched the tail off for a background-subtracted curve (a
    ``Parameter`` for each key of ``TAIL``)."""

    def tail_for_background(self, observation):
        """``TAIL_OFF``, ``TAIL_ON`` or ``None``: what opening this curve did to the beam tail.

        A curve Analyze made with a background frame subtracted opens with the starting model's tail off (A = 0, and
        A, w and ν fixed, as the diffuse term is off): the frame was measured with the same beam and held its tail, so
        a free A only sits at its zero bound and trades with the scales, and w and ν change nothing without it
        (Physics and Methods, section 9.6). A model the person edited is left alone. The next curve without a
        subtracted background gets the tail back as it was, unless the person changed Tail A since (fitting other
        parameters does not count)."""
        model = self.session.model
        tail = model.globals["res_amplitude"]
        subtracted = bool((observation or {}).get("background_subtracted"))
        before, self._tail_before_off = self._tail_before_off, None
        if before is not None:
            if tail.free or tail.value != 0.0:
                return None  # the person changed Tail A: theirs now
            if subtracted:
                self._tail_before_off = before
                return TAIL_OFF
            for key in TAIL:
                model = model.with_parameter(("globals", key), value=before[key].value, free=before[key].free)
            self.session.model = model
            return TAIL_ON
        if self.session.edited or not subtracted or not tail.free:
            return None
        self._tail_before_off = {key: model.globals[key] for key in TAIL}
        model = model.with_parameter(("globals", "res_amplitude"), value=0.0, free=False)
        for key in TAIL[1:]:
            model = model.with_parameter(("globals", key), free=False)
        self.session.model = model
        return TAIL_OFF

    def hold_tail_off(self, model):
        """``model`` (a solution of Predict parameters) with the tail held off as this page set it for the curve: Tail A,
        w and ν fixed where A is 0 in it, unless the person has ticked fit on Tail A in Model since. Predict fits a tail
        of its own; one it found stays, as do all values."""
        held = self.session.model.globals["res_amplitude"]
        if (self._tail_before_off is None or held.free or held.value != 0.0
                or model.globals["res_amplitude"].value != 0.0):
            return model
        for key in TAIL:
            model = model.with_parameter(("globals", key), free=False)
        return model

    def follow_tail(self, data) -> None:
        model = self.session.model
        auto = self._tail_auto is not None and _ranges(model) == self._tail_auto
        if self.session.edited and not auto:
            return  # the person's model stays as it is; generic ranges are tied when it is fitted (fit_resolving)
        if auto:
            model = _generic(model)
        followed = tail_for_curve(model, data, start=not self.session.edited)
        if followed is not model:
            self.session.model = followed
            self._tail_auto = _ranges(followed)

    def tie_tail_before_fit(self, data) -> None:
        """Before Refine or Search: a tail still with the generic ranges gets this curve's, in Model (a step of Undo,
        said in the status line), so that the fit keeps exactly the ranges Model shows."""
        model = self.session.model
        followed = tail_for_curve(model, data)
        if followed is model:
            return
        self._tail_auto = _ranges(followed)
        g = followed.globals
        self.set_model(followed, message=lambda: trf(
            TIED, amplitude=f"{g['res_amplitude'].upper:.3g}", low=f"{g['res_width'].lower:.3g}",
            high=f"{g['res_width'].upper:.3g}", exponent=f"{g['res_exponent'].upper:g}"))


__all__ = ["TailRangesMixin"]
