"""A background-subtracted curve lets the constant background go below zero (Physics and Methods, section 9.6).

After a background frame is subtracted, the constant left in the curve can lie below zero: the particles displace
solvent, and the transmission of sample and background differ slightly. A starting model's Background (range 0 to ∞)
would only sit at its lower bound there. When such a curve is opened, the Background of a model nobody edited gets the
lower limit −10ⁿ, the power of ten above the largest |I| of the curve: as good as unlimited, but a number Model can
show; the next curve without a
subtracted background gets the limit back, unless the person changed it since. Like the tail (``tail_ranges``), this
is part of opening the curve, not a step of Undo.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

BACKGROUND = ("globals", "background")
BELOW_ZERO = ("Background may be negative (lower limit {lower}): after a background frame is subtracted, the constant "
              "left in the curve can lie below zero.")
ZERO_AGAIN = "Background ≥ 0 again: no background frame was subtracted from this curve."


class BackgroundSignMixin:
    """Needs ``session``."""

    _background_lower = None
    """The lower limit of Background this page set for the last curve (``None``: it set none)."""
    _background_before = None
    """Background's lower limit before this page lowered it."""

    def background_for_subtraction(self, observation, data) -> Optional[tuple]:
        """``(text, values)`` for the status line (``BELOW_ZERO`` or ``ZERO_AGAIN``), or ``None``: what opening this
        curve did to the lower limit of Background."""
        model = self.session.model
        background = model.globals["background"]
        subtracted = bool((observation or {}).get("background_subtracted"))
        set_here = self._background_lower is not None
        if set_here and background.lower != self._background_lower:
            self._background_lower = self._background_before = None  # the person changed it: theirs now
            return None
        if set_here and not subtracted:
            lower = self._background_before
            self._background_lower = self._background_before = None
            self.session.model = model.with_parameter(BACKGROUND, lower=lower, value=max(background.value, lower))
            return ZERO_AGAIN, {}
        if not subtracted or data is None or not data.intensity.size:
            return None
        if not set_here and (self.session.edited or not background.free or background.lower < 0):
            return None
        top = float(np.nanmax(np.abs(data.intensity)))
        if not np.isfinite(top) or top <= 0:
            return None
        if not set_here:
            self._background_before = background.lower
        lower = -10.0 ** math.ceil(math.log10(top))
        self.session.model = model.with_parameter(BACKGROUND, lower=lower, value=max(background.value, lower))
        self._background_lower = lower
        return BELOW_ZERO, {"lower": f"{lower:g}"}

    def hold_background_lower(self, model):
        """``model`` (a solution of Predict parameters, whose constant is never below zero) with Background's lower
        limit as this page set it for the curve, unless the person has changed it in Model since; the values stay."""
        if (self._background_lower is None or model.globals["background"].lower <= self._background_lower
                or self.session.model.globals["background"].lower != self._background_lower):
            return model
        return model.with_parameter(BACKGROUND, lower=self._background_lower)


__all__ = ["BELOW_ZERO", "BackgroundSignMixin", "ZERO_AGAIN"]
