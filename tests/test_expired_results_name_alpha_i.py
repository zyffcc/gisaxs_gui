"""After the automatic analysis ran, typing αi changes only the geometry's incidence angle: "Previous results
expired" names αi, not "the geometry" (which reads as if the calibration had changed)."""

from __future__ import annotations

from dataclasses import dataclass, replace

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.assistant.presentation.guided_expiry import GEOMETRY_PARTS, changed_parts
from src.gimap.shared.geometry.detector_geometry import DetectorGeometry


@dataclass(frozen=True)
class _Request:
    mode: str = "gisaxs"


GEOMETRY = DetectorGeometry(172e-6, 172e-6, 3.0, 380.0, 960.0, 1.0332).with_incidence(0.2)


def test_typing_alpha_i_names_alpha_i_and_a_new_distance_names_the_geometry() -> None:
    before = (_Request(), GEOMETRY, None)
    assert changed_parts(before, (_Request(), GEOMETRY.with_incidence(0.25), None)) == ["αi"]
    assert changed_parts(before, (_Request(), replace(GEOMETRY, distance_m=2.5), None)) == ["the geometry"]
    both = replace(GEOMETRY.with_incidence(0.25), sample_roll_deg=0.4)
    assert changed_parts(before, (_Request(), both, None)) == ["αi", "the sample roll"]
    assert all(translate(word, "zh") != word for word in GEOMETRY_PARTS.values() if word != "αi")
