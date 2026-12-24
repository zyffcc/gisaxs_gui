"""The least exit angle of a ring's orientation pixels: twice αc when it is given; without it twice αi, but not below
twice the critical angle of the least dense common films (0.10° per Å of wavelength), where the exit transmission and
the Yoneda band raise the intensity next to the horizon at an αi below αc."""

import pytest

from src.gimap.features.analyze.domain.orientation_reduction import EXIT_FLOOR, minimum_exit
from src.gimap.shared.geometry.detector_geometry import DetectorGeometry
from src.gimap.shared.orientation_methods import EXIT_SOURCES


def _geometry(incidence_deg, critical_deg=0.0, wavelength=1.0):
    return DetectorGeometry(172e-6, 172e-6, 0.2, 500.0, 900.0, wavelength, incidence_deg,
                            critical_angle_deg=critical_deg)


def test_below_the_critical_angle_of_light_films_the_floor_holds() -> None:
    assert minimum_exit(_geometry(0.06), None) == (pytest.approx(0.20), EXIT_FLOOR)
    assert minimum_exit(_geometry(0.06, wavelength=1.5), None) == (pytest.approx(0.30), EXIT_FLOOR)
    assert EXIT_FLOOR in EXIT_SOURCES


def test_twice_the_incidence_angle_above_it_and_twice_a_given_critical_angle() -> None:
    assert minimum_exit(_geometry(0.30), None) == (pytest.approx(0.60), "2 × αi")
    assert minimum_exit(_geometry(0.06, critical_deg=0.13), None) == (pytest.approx(0.26), "2 × αc")
    assert minimum_exit(_geometry(0.06), 0.05) == (0.05, "user setting")


def test_the_decision_names_the_floor_in_the_interface_language() -> None:
    from types import SimpleNamespace

    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.application.giwaxs_decisions import horizon_decision
    from src.gimap.features.assistant.presentation.guided_words import words

    settings = {"min_exit_deg": 0.207, "exit_angle_source": EXIT_FLOOR, "polarization": 0.99,
                "polarization_source": "synchrotron", "polarization_line": None}
    decision = horizon_decision([SimpleNamespace(orientation_settings=settings)])["decision"]
    assert decision.startswith("Exclude pixels with αf < 0.207° (2 × αc of the least dense films).")
    try:
        apply_language("zh")
        assert words(decision).startswith("排除 αf < 0.207° 的像素（最不致密的常见薄膜 αc 的 2 倍）。")
    finally:
        apply_language("en")
