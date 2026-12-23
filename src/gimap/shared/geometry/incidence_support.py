"""Which detector features support an incidence angle measured from a frame.

The frame estimate of αi combines the specular spot, the sample's shadow edge and, for GISAXS, the Yoneda band
(``features/analyze/domain/frame_incidence.py``). One misidentified feature — a spot on the edge of a beamstop
shadow, a hot row, a Bragg spot on the specular axis — can carry almost all of its weight. The estimate replaces a
nominal angle only when two features of the agreeing group each, on their own, resolve the angle (it lies more
than three of their own standard errors above zero) and exclude the nominal angle (it lies more than three of
their own standard errors away). The rule reads the measurement record (``IncidenceMeasurement.as_dict``).
"""

from __future__ import annotations

from typing import Optional

FEATURES = ("horizon", "specular", "yoneda")
FRAME_SOURCE = "frame estimate"
"""The source of an αi entered from the frame's own estimate (Review αi ▸ Use frame αi): kept like a typed angle, but
measured, so a record names it and the nominal angle it replaced (``replaced_deg``, ``replaced_source``)."""


def adopted_from_frame(record: Optional[dict]) -> bool:
    """The αi the record compares with is the frame's estimate, entered by request. An ``override_source`` of
    ``None`` is a nominal angle removed since the measurement (not the reference's: no fall-back to it)."""
    record = record or {}
    return record.get("override_source", record.get("reference_source")) == FRAME_SOURCE


def supporting_features(record: dict, reference_deg: Optional[float] = None) -> tuple[str, ...]:
    """The features of the agreeing group that resolve the angle and, for a positive ``reference_deg``, exclude it."""
    base = reference_deg if reference_deg is not None and reference_deg > 0 else 0.
    found = []
    for name in (record or {}).get("used_estimators") or ():
        estimate = (record or {}).get(name) or {}
        value, error = estimate.get("deg"), estimate.get("error_deg")
        if value is None or not error or error <= 0:
            continue
        if value > 3 * error and abs(value - base) > 3 * error:
            found.append(name)
    return tuple(found)


def corroborated(record: dict, reference_deg: Optional[float] = None) -> bool:
    """Two or more features support the frame estimate against ``reference_deg`` (zero without one)."""
    return len(supporting_features(record, reference_deg)) >= 2


def leading_feature(record: dict) -> Optional[str]:
    """The feature with the largest share of the estimate's weight (``None`` without an estimate)."""
    weights = (record or {}).get("estimator_weights") or {}
    if not weights:
        used = (record or {}).get("used_estimators") or ()
        return used[0] if len(used) == 1 else None
    return max(weights, key=weights.get)


__all__ = ["FEATURES", "FRAME_SOURCE", "adopted_from_frame", "corroborated", "leading_feature",
           "supporting_features"]
