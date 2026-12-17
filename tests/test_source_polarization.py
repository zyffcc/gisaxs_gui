"""Ring orientation divides by the polarisation of the source the wavelength says: none for a laboratory Kα line,
a synchrotron's horizontal polarisation otherwise, and the report says which it assumed."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.domain import GiwaxsSettings, intensity_factor, reduce_giwaxs
from src.gimap.features.analyze.domain.corrections import Corrections
from src.gimap.features.analyze.domain.intensity import assumed_polarization, laboratory_line
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.orientation_notes import polarization_text

SHAPE = (400, 600)
WINDOW = (1.6, 1.8)  # Å⁻¹: 2θ ≈ 23–26° at Cu Kα, out to the sample plane on this detector


def _geometry(wavelength: float):
    """The detector and the ring window at the same 2θ for every wavelength."""
    window = tuple(q * 1.5406 / wavelength for q in WINDOW)
    return DetectorGeometry(172e-6, 172e-6, 0.1, 300.0, 380.0, wavelength, 0.2), window


def _ring_profile(wavelength: float, source_factor: float):
    """The nominal I(χ) of an isotropic ring measured with a source of polarisation ``source_factor``."""
    geometry, window = _geometry(wavelength)
    measured = 100.0 * intensity_factor(SHAPE, geometry, polarization=source_factor)
    reduction = reduce_giwaxs(measured, np.ones(SHAPE, bool), geometry, GiwaxsSettings(chi_q_window=window),
                              with_map=False, corrections=Corrections(orientation_min_exit_deg=0.0))
    return reduction.orientation_profiles[1.0], geometry, window


@pytest.mark.parametrize("wavelength,line", [(1.5406, "Cu Kα"), (1.5419, "Cu Kα"), (1.54, "Cu Kα"),
                                             (1.3414, "Ga Kα"), (0.7107, "Mo Kα"), (0.5594, "Ag Kα"),
                                             (1.0, None), (0.6888, None), (1.24, None), (1.5498, None)])
def test_a_laboratory_k_alpha_wavelength_is_taken_as_an_unpolarised_source(wavelength, line):
    assert laboratory_line(wavelength) == line
    assert assumed_polarization(wavelength) == ((0.0, "laboratory", line) if line else (0.99, "synchrotron", None))


def test_an_isotropic_ring_from_a_laboratory_source_stays_isotropic():
    curve, geometry, window = _ring_profile(1.5406, 0.0)
    measured = curve.pixels > 0
    assert measured.sum() > 30 and curve.x[measured].max() > 80  # out to the sample plane
    np.testing.assert_allclose(curve.intensity[measured], 100.0, rtol=1e-6)
    assert curve.region["polarization"] == 0.0
    assert (curve.region["polarization_source"], curve.region["polarization_line"]) == ("laboratory", "Cu Kα")
    # Divided by a synchrotron's factor instead, the same ring would look 15–25 % stronger in the plane of the
    # sample than along its normal: a texture that is not there.
    lab = intensity_factor(SHAPE, geometry, polarization=0.0)
    synchrotron = intensity_factor(SHAPE, geometry, polarization=0.99)
    ratio = lab / synchrotron
    horizontal, vertical = ratio[380, 300 + 255], ratio[380 - 250, 300]
    assert 1.15 < horizontal / vertical < 1.25


def test_an_isotropic_ring_from_a_synchrotron_stays_isotropic():
    curve, _, _ = _ring_profile(1.0, 0.99)
    measured = curve.pixels > 0
    np.testing.assert_allclose(curve.intensity[measured], 100.0, rtol=1e-6)
    assert (curve.region["polarization"], curve.region["polarization_source"]) == (0.99, "synchrotron")


def test_a_frame_polarisation_correction_is_named_as_the_source_of_the_factor():
    geometry, window = _geometry(1.5406)
    corrected = np.full(SHAPE, 100.0)  # the frame is divided by its factor before the reduction
    reduction = reduce_giwaxs(corrected, np.ones(SHAPE, bool), geometry, GiwaxsSettings(chi_q_window=window),
                              with_map=False, corrections=Corrections(polarization=0.95, orientation_min_exit_deg=0.0))
    region = reduction.orientation_profiles[1.0].region
    assert (region["polarization"], region["polarization_source"], region["polarization_line"]) == (0.95, "frame", None)
    off = reduce_giwaxs(corrected, np.ones(SHAPE, bool), geometry, GiwaxsSettings(chi_q_window=window), with_map=False,
                        corrections=Corrections(orientation_polarization=False, orientation_min_exit_deg=0.0))
    assert off.orientation_profiles[1.0].region["polarization"] is None
    assert polarization_text(off.orientation_profiles[1.0].region) == "off"
    assert polarization_text(region) == "0.95 (the frame's polarisation correction)"
    assert polarization_text({"polarization": 0.99}) == "0.99"  # a report saved before the source was recorded


def test_the_report_says_which_source_it_assumed_in_both_languages():
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.application.giwaxs_decisions import horizon_decision
    from src.gimap.features.assistant.presentation.guided_words import words

    settings = {"min_exit_deg": 0.47, "exit_angle_source": "2 × αi", "polarization": 0.0,
                "polarization_source": "laboratory", "polarization_line": "Cu Kα"}
    decision = horizon_decision([SimpleNamespace(orientation_settings=settings)])["decision"]
    assert decision == ("Exclude pixels with αf < 0.47° (2 × αi). Polarisation: factor 0 (unpolarised laboratory "
                        "source assumed: the wavelength is the Cu Kα line).")
    synchrotron = dict(settings, polarization=0.99, polarization_source="synchrotron", polarization_line=None)
    assert "factor 0.99 (horizontally polarised synchrotron beam assumed)" in horizon_decision(
        [SimpleNamespace(orientation_settings=synchrotron)])["decision"]
    try:
        apply_language("zh")
        assert words(decision) == "排除 αf < 0.47° 的像素（2 × αi）。偏振：因子 0（假定为非偏振的实验室光源：波长是 Cu Kα 线）。"
    finally:
        apply_language("en")


def test_ticking_the_frame_polarisation_proposes_the_factor_of_the_source(qt_application):
    from PyQt5.QtWidgets import QDoubleSpinBox

    from src.gimap.features.analyze.presentation.bindings.options import OptionsMixin

    spin = QDoubleSpinBox()
    spin.setRange(-1.0, 1.0)
    spin.setDecimals(3)
    spin.setValue(0.99)

    def page(wavelength):
        geometry = SimpleNamespace(wavelength_angstrom=wavelength)
        state = SimpleNamespace(analysis=SimpleNamespace(geometry=geometry))
        return SimpleNamespace(polarization_spin=spin, view_model=SimpleNamespace(state=state))

    OptionsMixin._propose_polarization(page(1.5419), True)
    assert spin.value() == 0.0
    OptionsMixin._propose_polarization(page(1.0), True)
    assert spin.value() == pytest.approx(0.99)
    spin.setValue(0.95)  # a factor entered by the user stays
    OptionsMixin._propose_polarization(page(1.5419), True)
    assert spin.value() == pytest.approx(0.95)
