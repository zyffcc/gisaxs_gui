"""The Methods sentence on where the incidence angle of a grazing-incidence frame came from (Physics and Methods 14.12).

It reads the frame's αi record (``incidence_measurement``: the frame's own estimate from the specular reflection, the
sample horizon and the Yoneda band, the nominal angle and the decision, ``analyze/application/incidence_record.py``)
and says the one thing that limits q_z: the angle was measured on the frame (with its ±), it agrees with the frame's
estimate, or it differs from it. Without a frame estimate nothing is said.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional

from src.gimap.shared.geometry.incidence_support import adopted_from_frame, leading_feature, supporting_features

FEATURE_WORDS = {"specular": "the specular reflection", "horizon": "the sample horizon",
                 "yoneda": "the Yoneda band"}
YONEDA_AT = "the Yoneda band taken at the critical angle of {material} ({critical}°)"
"""The band gives αi only with a critical angle: the material it was taken for is said with it."""
MEASURED = "The incidence angle was measured on the frame from {features} ({value}°)."
MEASURED_REPLACED = ("The incidence angle was measured on the frame from {features} ({value}°) and used in place of "
                     "the nominal {nominal}°.")
AGREES = "The frame's own estimate from {features}, {value}°, agrees with it."
DIFFERS = ("The frame's own estimate from {features}, {value}°, differs from it by more than three standard errors; "
           "q_z depends on which angle is right.")
TEMPLATES = (MEASURED, MEASURED_REPLACED, AGREES, DIFFERS, YONEDA_AT, *FEATURE_WORDS.values())


def _number(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) \
        else None


def _features(record: Mapping[str, Any]):
    from src.gimap.shared.methods_text import Listing, Phrase

    names = list(supporting_features(dict(record))) or list(record.get("used_estimators") or ())
    if not names and leading_feature(dict(record)):
        names = [leading_feature(dict(record))]
    names = [name for name in names if name in FEATURE_WORDS]
    material, critical = record.get("yoneda_material"), _number(record.get("critical_angle_deg"))
    phrases = tuple(Phrase(YONEDA_AT, {"material": Phrase(str(material)), "critical": f"{critical:.3g}"})
                    if name == "yoneda" and material and critical is not None
                    else Phrase(FEATURE_WORDS[name]) for name in names)
    return Listing(phrases) if names else None


def incidence_sentences(record: Mapping[str, Any], used_deg: Optional[float]) -> list:
    """The sentence for the frame's αi record and the angle used (``[]``: no frame estimate, or no feature named)."""
    from src.gimap.shared.methods_text import Phrase
    from src.gimap.shared.numbers import format_number

    record = record or {}
    value, error, used = _number(record.get("deg")), _number(record.get("error_deg")), _number(used_deg)
    features = _features(record)
    if value is None or error is None or error <= 0 or used is None or features is None:
        return []
    values = {"features": features, "value": format_number(value, error)}  # (“0.501 ± 0.012”)
    decision = record.get("decision")
    measured = decision in ("measured", "disagreement") and record.get("applied_deg") is not None
    adopted = decision == "user_override" and adopted_from_frame(dict(record))
    if measured or adopted:
        nominal = _number(record.get("replaced_deg")) if adopted else _number(
            record.get("override_deg", record.get("reference_deg"))) if decision == "disagreement" else None
        if nominal is not None and nominal > 0:
            return [Phrase(MEASURED_REPLACED, {**values, "nominal": f"{nominal:g}"})]
        return [Phrase(MEASURED, values)]
    if abs(value - used) > 3 * error:
        return [Phrase(DIFFERS, values)]
    return [Phrase(AGREES, values)]


__all__ = ["TEMPLATES", "incidence_sentences"]
