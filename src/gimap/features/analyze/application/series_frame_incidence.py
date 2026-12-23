"""αi measured in each frame of a grazing-incidence series, and the frames it says were taken at another αi
(Physics and Methods 11.17).

αi is entered once for a series, or comes from the instrument profile. A frame taken at another angle (an alignment
frame left in the folder, a stage that slipped) is cut and converted with the wrong αi: its exit angles and qz corrected
for refraction are off by the difference. Each frame is therefore measured as Measure from frame does, from the
specular spot and the shadow edge only (the Yoneda band needs the film's critical angle, which may change during the
run), and the estimate is kept with the frame's row of the map. It is never applied: the map says which frames differ
and what to do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.gimap.shared.geometry.incidence_support import leading_feature
from src.gimap.shared.numbers import format_number

from ..domain import GISAXS, GIWAXS
from ..domain.frame_incidence import measure_incidence
from ..domain.intensity import film_absorption_on
from .incidence_record import nominal_incidence
from .series_drift import runs

SIGMAS = 5.0
LEAST_DEG = 0.03
"""A frame's αi differs when its estimate lies farther than ``SIGMAS`` of its error and ``LEAST_DEG`` from the angle
entered (in a series of hundreds of frames three errors would be crossed by chance, and a well-lit specular spot has an
error of a few thousandths of a degree, less than the jitter of a goniometer)."""
LEAST_FOR_MEDIAN = 3
"""Frames with an estimate needed for their median to speak for the series."""
RUN_FRAMES, RUN_SIGMAS, RUN_LEAST_DEG, RUN_GAP = 3, 2.5, 0.02, 2
"""A run of at least ``RUN_FRAMES`` consecutive frames (numbers at most ``RUN_GAP`` apart), each more than
``RUN_SIGMAS`` of its error from the angle entered on the same side, differs together when its weighted mean lies
farther than ``SIGMAS`` of the mean's error and ``RUN_LEAST_DEG`` from the angle entered and from the median of the
other frames: a stage that slipped and stayed, which a goniometer's jitter (one frame up, the next down) or a slow
wander of 0.01° does not make, and which each frame alone may not show. A run of every frame is no run: the series
as a whole is judged by its median (``SERIES_OFF``)."""
NOMINAL_SOURCES = ("entered", "profile")
"""αi measured only when it was entered or comes from the profile: an angle of each frame's header or name is that
frame's own."""

FEATURE_WORDS = {"specular": "the specular spot", "horizon": "the shadow edge"}
SERIES_OFF = ("The frames give αi = {median}° (median of {n} frames, from {feature}), not the {nominal}° set in "
              "Geometry: if the logbook agrees, enter {median}° there and build the map again")
FRAME_OFF = ("Frame {frames} gives αi = {estimate}° (from {feature}), not the {nominal}° set in Geometry: if the "
             "logbook agrees, leave it out of the map (Remove frame; Choose Frames… for a file of several frames) and "
             "analyse it on its own at that αi")
FRAMES_OFF = ("Frames {frames} give αi = {low}–{high}° (from {feature}), not the {nominal}° set in Geometry: if the "
              "logbook agrees, leave them out of the map (Remove frame; Choose Frames… for a file of several frames) "
              "and analyse them on their own at their αi")
FRAMES_OFF_ONE = ("Frames {frames} give αi = {estimate}° together (from {feature}), not the {nominal}° set in "
                  "Geometry: if the logbook agrees, leave them out of the map (Remove frame; Choose Frames… for a file "
                  "of several frames) and analyse them on their own at that αi")
"""``FRAMES_OFF`` for frames whose estimates agree (one value: their weighted mean and its error)."""


def frame_estimate(analysis) -> Optional[tuple]:
    """``(αi in °, its error, feature)`` measured in a grazing-incidence frame whose αi was entered or comes from the
    profile (``None``: another frame, an angle of its own, or nothing to measure it by)."""
    if getattr(analysis, "kind", None) not in (GISAXS, GIWAXS) or getattr(analysis, "resolution", None) is None:
        return None
    if getattr(analysis, "geometry", None) is None or getattr(analysis, "data", None) is None:
        return None
    nominal, source = nominal_incidence(analysis)
    if nominal is None or source not in NOMINAL_SOURCES:
        return None
    if (getattr(analysis, "incidence_measurement", None) or {}).get("applied_deg") is not None:
        return None  # (the angle used was measured in this frame)
    settings = analysis.corrections
    if analysis.kind == GIWAXS and (settings.lorentz or settings.mirror_fill or film_absorption_on(settings)):
        return None  # (these hide or change the pixels the measurement needs)
    try:
        result = measure_incidence(analysis.data, analysis.geometry, valid=analysis.valid, technique=analysis.kind,
                                   roll_deg=analysis.geometry.sample_roll_deg, critical_angle_deg=0.)
    except (ValueError, FloatingPointError):
        return None
    record = result.as_dict()
    deg, error = record.get("deg"), record.get("error_deg")
    if deg is None or error is None or not (math.isfinite(deg) and math.isfinite(error)):
        return None
    return float(deg), float(error), str(leading_feature(record) or "")


def estimate_of(value) -> Optional[tuple]:
    """A kept estimate as ``(deg, error, feature)`` (``None``: none, or not one)."""
    try:
        deg, error, feature = value
        deg, error = float(deg), float(error)
    except (TypeError, ValueError):
        return None
    return (deg, error, str(feature)) if math.isfinite(deg) and math.isfinite(error) and error >= 0 else None


@dataclass(frozen=True)
class IncidenceOffsets:
    """The frames of a map whose measured αi differs from the angle entered."""

    nominal: float
    measured: int
    """Frames with an estimate."""
    median: Optional[float]
    """The median of the estimates (``None``: fewer than ``LEAST_FOR_MEDIAN``)."""
    whole: bool
    """The median itself differs: the angle entered is off for the series."""
    frames: tuple[tuple[int, float, float, str], ...] = ()
    """``(frame, deg, error, feature)`` of the frames that differ from the angle entered and from the others."""
    features: tuple[str, ...] = ()
    """The features the estimates of a series that differs as a whole rest on."""

    @staticmethod
    def _features(features) -> str:
        """“the specular spot and the shadow edge”: the features in a fixed order."""
        used = set(features)
        return " and ".join([FEATURE_WORDS[name] for name in FEATURE_WORDS if name in used]
                            + (["the frame"] if used - set(FEATURE_WORDS) else []))

    def notice(self) -> tuple[str, dict]:
        """The sentence for the person: a template and its values."""
        nominal = f"{self.nominal:g}"
        if self.whole:
            return SERIES_OFF, {"median": f"{self.median:.2f}", "n": self.measured, "nominal": nominal,
                                "feature": self._features(self.features)}
        numbers = [frame for frame, *_rest in self.frames]
        feature = self._features(feature for *_rest, feature in self.frames)
        if len(self.frames) == 1:
            _frame, deg, error, _feature = self.frames[0]
            return FRAME_OFF, {"frames": numbers[0], "estimate": format_number(deg, error), "feature": feature,
                               "nominal": nominal}
        degs = [deg for _frame, deg, *_rest in self.frames]
        if f"{min(degs):.2f}" == f"{max(degs):.2f}":  # (one angle: “0.38–0.38°” says nothing)
            weights = 1.0 / np.maximum([error for _frame, _deg, error, _feature in self.frames], 1e-6) ** 2
            mean, error = float(np.sum(weights * np.array(degs)) / np.sum(weights)), float(np.sum(weights) ** -0.5)
            return FRAMES_OFF_ONE, {"frames": runs(numbers), "estimate": format_number(mean, error),
                                    "feature": feature, "nominal": nominal}
        return FRAMES_OFF, {"frames": runs(numbers), "low": f"{min(degs):.2f}", "high": f"{max(degs):.2f}",
                            "feature": feature, "nominal": nominal}

    def line(self) -> str:
        """The ``#`` line of the exports (English)."""
        if self.whole:
            return (f"median {self.median:.4f} deg of {self.measured} frames measured "
                    f"({self._features(self.features)}), entered {self.nominal:g} deg; not applied")
        found = "; ".join(f"frame {frame} {deg:.4f} +- {error:.4f} deg ({FEATURE_WORDS.get(feature, feature)})"
                          for frame, deg, error, feature in self.frames[:40])
        more = f"; and {len(self.frames) - 40} more" if len(self.frames) > 40 else ""
        return f"{found}{more}; entered {self.nominal:g} deg; {self.measured} frames measured; not applied"

    def record(self) -> dict:
        return {"entered_deg": self.nominal, "frames_measured": self.measured, "median_deg": self.median,
                "series_differs": self.whole, "applied": False,
                "frames": [{"frame": frame, "deg": deg, "error_deg": error, "from": feature}
                           for frame, deg, error, feature in self.frames]}


def incidence_offsets(series) -> Optional[IncidenceOffsets]:
    """The frames of a map whose αi, measured in the frame, differs from the angle entered (``None``: none differ,
    no frame was measured, or the rows hold several angles)."""
    found = [(fact, estimate) for fact in getattr(series, "facts", ())
             if (estimate := estimate_of(getattr(fact, "incidence_estimate", None))) is not None
             and getattr(fact, "incidence_deg", None) is not None]
    if not found:
        return None
    if len({round(float(fact.incidence_deg), 4) for fact, _estimate in found}) > 1:
        return None
    nominal = float(found[0][0].incidence_deg)
    degs = np.array([estimate[0] for _fact, estimate in found])
    errors = np.array([estimate[1] for _fact, estimate in found])
    median = float(np.median(degs)) if len(found) >= LEAST_FOR_MEDIAN else None
    if median is not None and abs(median - nominal) > max(SIGMAS * float(np.median(errors)), LEAST_DEG):
        return IncidenceOffsets(nominal, len(found), median, True,
                                features=tuple(dict.fromkeys(estimate[2] for _fact, estimate in found)))
    differ = []
    for fact, (deg, error, feature) in found:
        least = max(SIGMAS * error, LEAST_DEG)
        if abs(deg - nominal) > least and (median is None or abs(deg - median) > least):
            differ.append((int(fact.number), deg, error, feature))
    named = {frame for frame, *_rest in differ}
    differ += [(int(fact.number), *estimate) for fact, estimate in _runs(found, nominal)
               if int(fact.number) not in named]
    differ.sort()
    return IncidenceOffsets(nominal, len(found), median, False, tuple(differ)) if differ else None


def _runs(found, nominal: float) -> list:
    """The ``(fact, estimate)`` of the runs of frames that differ together (``RUN_FRAMES``)."""
    ordered = sorted(found, key=lambda item: int(item[0].number))
    runs_found, run, side = [], [], 0
    for item in [*ordered, None]:
        offset = 0.0 if item is None else item[1][0] - nominal
        here = 0 if item is None or abs(offset) <= RUN_SIGMAS * item[1][1] else (1 if offset > 0 else -1)
        if here and here == side and int(item[0].number) - int(run[-1][0].number) <= RUN_GAP:
            run.append(item)
            continue
        if len(run) >= RUN_FRAMES:
            runs_found.append(run)
        run, side = ([item], here) if here else ([], 0)
    kept = []
    for run in runs_found:
        degs = np.array([estimate[0] for _fact, estimate in run])
        weights = 1.0 / np.maximum([estimate[1] for _fact, estimate in run], 1e-6) ** 2
        mean, error = float(np.sum(weights * degs) / np.sum(weights)), float(np.sum(weights) ** -0.5)
        numbers = {int(fact.number) for fact, _estimate in run}
        others = [estimate[0] for fact, estimate in ordered if int(fact.number) not in numbers]
        least = max(SIGMAS * error, RUN_LEAST_DEG)
        if others and abs(mean - nominal) > least and abs(mean - float(np.median(others))) > least:
            kept += run
    return kept


__all__ = ["FRAMES_OFF", "FRAMES_OFF_ONE", "FRAME_OFF", "IncidenceOffsets", "LEAST_DEG", "LEAST_FOR_MEDIAN",
           "RUN_FRAMES", "RUN_GAP", "RUN_LEAST_DEG", "RUN_SIGMAS", "SERIES_OFF", "SIGMAS", "estimate_of",
           "frame_estimate",
           "incidence_offsets"]
