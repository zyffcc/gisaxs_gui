"""Frames of another incidence angle in an In-situ series.

A run can switch the incidence angle between frames (a reference angle, and a few others between spray pulses).
Analyze writes the αi a cut was computed with into the ``# observation:`` line of its fit input (``alpha_i_deg``).
A series fits the frames of one angle: that of the model set up in Single analysis (Model ▸ Geometry). A frame
measured at another angle is not fitted and not chained — its curve would be fitted with the wrong angle, and a
chain would carry the result of one angle into the start of another. The frame is listed with the reason
(state ``other angle``). Frames whose file states no αi, and models without an αi (0), are fitted as before.

The exit angle is the frame's own. A horizontal cut found again in every frame follows the Yoneda band, which moves
when the film's critical angle changes as it forms, so every frame has its own αf; the model's (Model ▸ Geometry) is
that of the frame Single analysis was set up on. Each frame is fitted at the αf of its own cut (``alpha_f_deg`` of its
observation, ``at_frame_exit``) when the model has a grazing geometry with a fixed αf. A held cut gives every frame
the αf it had, and the fit is as before.
"""

from __future__ import annotations

import math
import re
from typing import Mapping, Optional

TOLERANCE_DEG = 0.005
"""Two angles closer than this are the same (the αi of one motor position, written to four digits)."""
EXIT_TOLERANCE_DEG = 1e-4
"""Two exit angles closer than this are the same (a held cut gives every frame one αf, computed the same way)."""
OWN_EXIT = "Each frame is fitted at the exit angle of its own cut: frame {frame} at αf {exit}°, the model's is {model}°."
OTHER_ANGLE = ("measured at αi {frame}°, the model's αi is {model}°: frames of another angle are not fitted in "
               "this series (set the model up on a frame of that angle for a series of its own)")
_PATTERN = re.compile(re.escape(OTHER_ANGLE).replace(r"\{frame\}", r"(?P<frame>.+?)").replace(
    r"\{model\}", r"(?P<model>.+?)"), re.DOTALL)


def _angle(value) -> Optional[float]:
    try:
        angle = float(value)
    except (TypeError, ValueError):
        return None
    return angle if math.isfinite(angle) and 0.0 < angle < 90.0 else None


def frame_incidence(observation: Optional[Mapping]) -> Optional[float]:
    """The αi a curve file states (``alpha_i_deg`` of its observation), or ``None``."""
    return _angle(observation.get("alpha_i_deg")) if isinstance(observation, Mapping) else None


def model_incidence(model) -> Optional[float]:
    """The model's αi (Model ▸ Geometry), or ``None`` when it has none (0)."""
    try:
        return _angle(model.globals["alpha_i"].value)
    except (AttributeError, KeyError, TypeError):
        return None


def frame_exit(observation: Optional[Mapping]) -> Optional[float]:
    """The exit angle αf of the horizontal cut a curve file states (``alpha_f_deg``), or ``None``."""
    if not isinstance(observation, Mapping) or observation.get("cut", "horizontal") != "horizontal":
        return None
    return _angle(observation.get("alpha_f_deg"))


def model_exit(model) -> Optional[float]:
    """The model's αf (Model ▸ Geometry), or ``None`` when it has none (0)."""
    try:
        return _angle(model.globals["alpha_f"].value)
    except (AttributeError, KeyError, TypeError):
        return None


def exit_used(model, exit_deg: Optional[float]) -> Optional[float]:
    """``exit_deg``, the αf of a frame's own cut, when ``model`` is fitted at it: a grazing geometry (αi and αf
    both set, so that the kind of geometry stays) with a fixed αf (a free one is fitted); otherwise ``None``."""
    if exit_deg is None or model_incidence(model) is None or model_exit(model) is None:
        return None
    return None if model.globals["alpha_f"].free else float(exit_deg)


def at_frame_exit(model, exit_deg: Optional[float]):
    """``model`` at the αf of the frame's own cut (``exit_used``); the same model when the two agree. The limits of
    the fixed αf widen to hold it."""
    used = exit_used(model, exit_deg)
    if used is None or abs(used - model_exit(model)) <= EXIT_TOLERANCE_DEG:
        return model
    held = model.globals["alpha_f"]
    return model.with_parameter(("globals", "alpha_f"), value=used, lower=min(held.lower, used),
                                upper=max(held.upper, used))


def other_angle(model, observation: Optional[Mapping]) -> str:
    """Why a curve is not fitted with ``model`` (``OTHER_ANGLE``), or ``""`` when its angle is the model's or
    either is not known."""
    frame, wanted = frame_incidence(observation), model_incidence(model)
    if frame is None or wanted is None or abs(frame - wanted) <= TOLERANCE_DEG:
        return ""
    return OTHER_ANGLE.format(frame=f"{frame:.4g}", model=f"{wanted:.4g}")


def other_angle_values(message: str) -> Optional[dict]:
    """The values of an ``OTHER_ANGLE`` reason (to say it again in another language), or ``None``."""
    found = _PATTERN.fullmatch(str(message))
    return found.groupdict() if found else None


__all__ = ["EXIT_TOLERANCE_DEG", "OTHER_ANGLE", "OWN_EXIT", "TOLERANCE_DEG", "at_frame_exit", "exit_used",
           "frame_exit", "frame_incidence", "model_exit", "model_incidence", "other_angle", "other_angle_values"]
