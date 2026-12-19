"""Solid angle and polarisation are off by default. For a GIWAXS frame the Mask step says how much they would change
the curves against q, turns them on with one click, and the record and the automatic report say the same; peak
positions, widths and the ring orientation do not depend on them."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.domain import GiwaxsSettings, intensity_factor, reduce_giwaxs
from src.gimap.features.analyze.domain import correction_spread as spread_module
from src.gimap.features.analyze.domain import giwaxs
from src.gimap.features.analyze.domain.correction_spread import CorrectionSpread, correction_spread, missing_corrections
from src.gimap.features.analyze.domain.corrections import Corrections
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.numbers import change_text

SHAPE = (300, 400)
"""172 µm pixels at 0.15 m, the direct beam near the bottom edge: 2θ out to about 22°."""


def _geometry(*, tilt_deg: float = 0.0, wavelength: float = 1.0, distance: float = 0.15) -> DetectorGeometry:
    return DetectorGeometry(172e-6, 172e-6, distance, 200.0, 290.0, wavelength, 0.2, rot1_rad=math.radians(tilt_deg))


def _spread(geometry, corrections, *, maps=None, settings=None):
    maps = maps or giwaxs.giwaxs_maps(SHAPE, geometry)
    valid = np.ones(SHAPE, bool)
    return correction_spread(geometry, corrections, valid, maps,
                             lambda image, mask, coarse: giwaxs.q_curves(image, mask, coarse, settings))


def _two_theta(q: float, wavelength: float) -> float:
    return 2.0 * math.asin(q * wavelength / (4.0 * math.pi))


def test_the_solid_angle_alone_changes_the_curves_by_cos3_2theta_between_their_ends():
    geometry = _geometry()
    spread = _spread(geometry, Corrections(polarization=0.99))
    assert spread.missing == ("solid_angle",) and spread.polarization is None
    low, high = (_two_theta(q, 1.0) for q in spread.q_range)
    assert spread.change == pytest.approx(math.cos(low) ** 3 / math.cos(high) ** 3 - 1.0, rel=0.02)
    assert spread.shown and 0.15 < spread.change < 0.4
    # Between two q of the radial curve: cos³ 2θ at each (a ratio of two peaks 0.1 Å⁻¹ apart barely changes).
    q_a, q_b = 1.0, 1.1
    expected = math.cos(_two_theta(q_a, 1.0)) ** 3 / math.cos(_two_theta(q_b, 1.0)) ** 3 - 1.0
    assert spread.between(q_a, q_b) == pytest.approx(expected, rel=0.05, abs=2e-4) and spread.between(q_a, q_b) < 0.01


def test_on_a_tilted_detector_the_spread_is_what_turning_the_correction_on_does_to_a_uniform_frame():
    """6° tilt: the spread is the largest over the smallest bin of the curves of a uniform frame divided by its
    factor, as turning the correction on would make them."""
    geometry = _geometry(tilt_deg=6.0)
    maps = giwaxs.giwaxs_maps(SHAPE, geometry)
    spread = _spread(geometry, Corrections(polarization=0.99), maps=maps)
    corrected = 1.0 / intensity_factor(SHAPE, geometry, solid_angle=True)
    curves = giwaxs.q_curves(corrected, np.ones(SHAPE, bool), maps)
    levels = np.concatenate([curve.intensity[curve.pixels >= 0.1 * np.median(curve.pixels[curve.pixels > 0])]
                             for curve in curves])
    assert spread.change == pytest.approx(levels.max() / levels.min() - 1.0, rel=1e-5)
    untilted = _spread(_geometry(), Corrections(polarization=0.99))
    assert abs(spread.change - untilted.change) > 0.01  # the tilt is in the factor, not cos³2θ alone


def test_a_large_frame_binned_at_every_second_pixel_gives_the_spread_of_all_of_them(monkeypatch):
    shape = (2048, 2048)  # 4.2 million pixels: every second row and column
    geometry = DetectorGeometry(200e-6, 200e-6, 0.8, 545.5, 1826.9, 0.6888, 0.5, rot1_rad=math.radians(6.0))
    maps, valid = giwaxs.giwaxs_maps(shape, geometry), np.ones(shape, bool)
    assert spread_module.pixel_step(shape) == 2

    def spread():
        return correction_spread(geometry, Corrections(), valid, maps, giwaxs.q_curves)

    thinned = spread()
    monkeypatch.setattr(spread_module, "PIXELS_BINNED", 10**12)
    every = spread()
    assert thinned.change == pytest.approx(every.change, rel=3e-3) and 0.5 < every.change < 0.7


def test_polarisation_is_assumed_from_the_source_and_a_gisaxs_like_frame_says_nothing():
    synchrotron = _spread(_geometry(), Corrections(solid_angle=True))
    assert (synchrotron.missing, synchrotron.polarization, synchrotron.source) == (("polarization",), 0.99,
                                                                                   "synchrotron")
    laboratory = _spread(_geometry(wavelength=1.5406), Corrections(solid_angle=True))
    assert (laboratory.polarization, laboratory.source, laboratory.line) == (0.0, "laboratory", "Cu Kα")
    small_angles = _spread(_geometry(wavelength=1.3414, distance=3.0), Corrections())  # 2θ < 1.2°: GISAXS
    assert small_angles.missing == ("solid_angle", "polarization")
    assert small_angles.change < 0.01 and not small_angles.shown
    assert _spread(_geometry(), Corrections(solid_angle=True, polarization=0.99)) is None
    assert missing_corrections(Corrections(solid_angle=True)) == ("polarization",)


def test_only_a_giwaxs_frame_says_it_since_only_giwaxs_applies_these_corrections():
    from src.gimap.features.analyze.application import AnalyzeFrame
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from tests.test_analyze_frames_and_center import FakeFrames

    use_case = AnalyzeFrame(FakeFrames({}), InMemoryInstrumentProfileRepository([]))
    valid, geometry = np.ones(SHAPE, bool), _geometry()
    for kind in ("transmission", "gisaxs"):
        assert use_case._correction_spread(kind, geometry, valid, GiwaxsSettings(), Corrections()) is None
    assert use_case._correction_spread("giwaxs", geometry, valid, GiwaxsSettings(), Corrections()).shown


def test_the_change_is_said_in_percent_and_from_100_percent_on_as_a_factor():
    assert change_text(0.724) == "72 %"
    assert change_text(1.1) == "a factor of 2.1"
    assert change_text(120.4) == "a factor of 121"
    record = CorrectionSpread(("solid_angle",), 0.3, (0.5, 2.0)).record()
    assert record == {"missing": ["solid_angle"], "change": 0.3, "q_range": [0.5, 2.0], "polarization": None,
                      "polarization_source": None, "laboratory_line": None, "limit": 0.1}


def _textured_ring(geometry, maps):
    """A ring at q = 1.2 Å⁻¹ (2θ = 11°, all on the detector) ten times stronger along the normal than in the plane,
    as measured: times the solid angle and the synchrotron's polarisation."""
    q0, width = 1.2, 0.03
    ring = np.exp(-0.5 * ((maps.q - q0) / width) ** 2) * (1.0 + 9.0 * np.cos(np.radians(maps.chi_deg)) ** 2)
    return (1000.0 * ring + 5.0) * intensity_factor(SHAPE, geometry, solid_angle=True, polarization=0.99)


def test_the_ring_orientation_is_the_same_with_the_frame_corrections_off_and_on():
    from src.gimap.features.assistant.domain import Profile
    from src.gimap.features.assistant.domain.orientation import ring_orientation

    geometry = _geometry()
    maps = giwaxs.giwaxs_maps(SHAPE, geometry)
    measured = _textured_ring(geometry, maps)
    window = (1.1, 1.3)
    settings, valid = GiwaxsSettings(chi_q_window=window), np.ones(SHAPE, bool)
    off = reduce_giwaxs(measured, valid, geometry, settings, with_map=False,
                        corrections=Corrections(orientation_min_exit_deg=0.0))
    corrected = measured / intensity_factor(SHAPE, geometry, solid_angle=True, polarization=0.99)
    on = reduce_giwaxs(corrected, valid, geometry, settings, with_map=False,
                       corrections=Corrections(solid_angle=True, polarization=0.99, orientation_min_exit_deg=0.0))
    results = []
    for reduction, source in ((off, "synchrotron"), (on, "frame")):
        profile = reduction.orientation_profiles[1.0]
        assert profile.region["polarization_source"] == source and profile.x.max() > 85  # out to the sample plane
        results.append(ring_orientation(Profile.of(profile.x, profile.intensity, profile.sigma, profile.pixels),
                                        q_window=window))
    assert results[0].herman > 0.25  # along the normal
    assert abs(results[0].herman - results[1].herman) < 0.05 * results[0].herman_err


def test_the_automatic_report_says_what_the_corrections_left_off_would_change_in_both_languages():
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.application.giwaxs_decisions import correction_spread_decision
    from src.gimap.features.assistant.application.run_record import record_lines
    from src.gimap.features.assistant.presentation.guided_words import words

    record = CorrectionSpread(("solid_angle", "polarization"), 0.724, (0.3, 2.9), 0.99, "synchrotron").record()
    decision = correction_spread_decision({"correction_spread": record})
    assert decision["what"] == "intensity corrections"
    assert decision["decision"] == "solid angle and polarisation not corrected"
    assert decision["why"] == (
        "Peak positions, widths and Hermans f are unaffected; relative peak areas across q, or between the in-plane "
        "and out-of-plane curves, would change by up to 72 %. Polarisation: factor 0.99 (horizontally polarised "
        "synchrotron beam assumed). To compare such areas, tick them under Analyze ▸ Mask & corrections ▸ Intensity "
        "corrections (GIWAXS).")
    small = CorrectionSpread(("solid_angle", "polarization"), 0.02, (0.01, 0.2), 0.0, "laboratory", "Ga Kα").record()
    assert correction_spread_decision({"correction_spread": small}) is None
    assert correction_spread_decision({}) is None
    lines = record_lines({"software_version": "GIMaP 0.2.0", "analysis_record": {"corrections": {},
                                                                                  "correction_spread": record}})
    assert any("those left off would change intensities by up to 72 % between points of the curves" in line
               for line in lines)
    try:
        apply_language("zh")
        assert words(decision["decision"]) == "未做立体角和偏振校正"
        assert words(decision["why"]) == (
            "峰位、峰宽和 Hermans f 不受影响；q 相距较远的峰、或面内与面外曲线之间的相对峰面积最多会改变 72 %。"
            "偏振：因子 0.99（假定为水平偏振的同步辐射光束）。"
            "若要比较这类面积，请在 分析 › 掩膜与校正 › 强度校正（GIWAXS）中勾选这两项。")
        factor = CorrectionSpread(("solid_angle",), 1.4, (0.3, 4.0)).record()
        assert "2.4 倍" in words(correction_spread_decision({"correction_spread": factor})["why"])
    finally:
        apply_language("en")


def _page(tmp_path, frame, geometry):
    from src.gimap.features.analyze.application import AnalyzeFrame, ExportAnalysis, SaveInstrumentProfile
    from src.gimap.features.analyze.infrastructure.adapters import CsvCurveWriter
    from src.gimap.features.analyze.presentation import AnalyzePage, AnalyzeViewModel
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository, InMemorySettingsRepository
    from src.gimap.shared.geometry import InstrumentProfile
    from tests.test_analyze_frames_and_center import FakeFrames

    frames = FakeFrames({"ring.cbf": [frame]})
    profiles = InMemoryInstrumentProfileRepository([InstrumentProfile("Test", geometry, "Test", SHAPE)])
    settings = InMemorySettingsRepository({})
    model = AnalyzeViewModel(analyze_frame=AnalyzeFrame(frames, profiles), export_analysis=ExportAnalysis(CsvCurveWriter()),
                             save_profile=SaveInstrumentProfile(profiles), frames=frames, profiles=profiles,
                             read_setting=settings.get, settings=settings)
    model.set_mode("giwaxs")
    page = AnalyzePage(model)
    page.add_paths([tmp_path / "ring.cbf"])
    assert page.tasks.wait(20)
    return page


def test_the_mask_step_says_it_and_turn_on_ticks_only_what_was_off(tmp_path, qt_application, monkeypatch):
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    from src.gimap.features.analyze.presentation.bindings import correction_spread as binding

    toasts = []
    monkeypatch.setattr(binding, "show_toast", lambda parent, text, level="": toasts.append(text()))
    geometry = _geometry()
    page = _page(tmp_path, _textured_ring(geometry, giwaxs.giwaxs_maps(SHAPE, geometry)).astype(np.float32), geometry)
    try:
        analysis = page.view_model.state.analysis
        assert analysis.correction_spread.missing == ("solid_angle", "polarization")
        label = page.corrections_spread_label
        assert not label.isHidden() and "Not corrected for solid angle and polarisation" in label.text()
        percent = change_text(analysis.correction_spread.change)
        assert f"up to {percent}" in label.text()
        assert f"not corrected (up to {percent})" in page.step_rail.detail("mask")
        label.linkActivated.emit("on")
        for _ in range(200):  # the options settle, then the frame is analysed again
            QTest.qWait(20)
            if page.view_model.state.analysis is not analysis and page.tasks.wait(0):
                break
        assert page.tasks.wait(20)
        QApplication.processEvents()
        assert page.solid_angle_check.isChecked() and page.polarization_check.isChecked()
        assert page.polarization_spin.value() == pytest.approx(0.99) and page.polarization_spin.isEnabled()
        analysis = page.view_model.state.analysis
        assert analysis.corrections.solid_angle and analysis.corrections.polarization == pytest.approx(0.99)
        assert analysis.correction_spread is None and label.isHidden()
        assert "not corrected" not in page.step_rail.detail("mask")
        assert toasts == ["Now corrected for solid angle and polarisation, factor 0.99 (horizontally polarised "
                          "synchrotron beam assumed)."]
    finally:
        page.dispose()
        assert page.tasks.wait(10)
