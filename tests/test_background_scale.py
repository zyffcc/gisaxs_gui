"""The background frame's scale against the dose of each frame (invented frames and headers)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application import AnalyzeFrame, Corrections
from src.gimap.features.analyze.application.export_record import intensity_lines
from src.gimap.features.analyze.application.settings_file import AnalyzeSettings, settings_from_record, settings_record
from src.gimap.features.analyze.domain import Normalisation
from src.gimap.features.analyze.domain.background_scale import (
    EXPOSURES,
    MISMATCH,
    BackgroundRatio,
    background_ratio,
    background_scale,
)
from tests.test_detector_reference_errors import References, correct


def _header(exposure=None, **monitors):
    return {"exposure_time_s": exposure, "monitors": dict(monitors)}


# -- the ratio -----------------------------------------------------------------------------

def test_without_a_monitor_the_ratio_is_that_of_the_exposure_times():
    ratio = background_ratio(_header(30.0), _header(10.0), Normalisation())
    assert ratio.value == pytest.approx(3.0) and ratio.source == EXPOSURES
    assert ratio.exposures == (30.0, 10.0)


def test_an_integrated_monitor_alone_is_the_dose():
    norm = Normalisation(monitor="header", monitor_key="I0")
    ratio = background_ratio(_header(30.0, I0=3.6e6), _header(10.0, I0=1.8e6), norm)
    assert ratio.value == pytest.approx(2.0) and ratio.source == "monitor I0"  # not × 3: the count is the dose


def test_a_monitor_divided_out_with_the_exposure_is_a_rate_times_the_exposure():
    norm = Normalisation(exposure="header", monitor="header", monitor_key="Flux")
    ratio = background_ratio(_header(30.0, Flux=1.0e12), _header(10.0, Flux=1.0e12), norm)
    assert ratio.value == pytest.approx(3.0)  # constant flux: the exposure ratio, not 1
    assert ratio.source == "exposure times and monitor Flux"
    decayed = background_ratio(_header(30.0, Flux=0.9e12), _header(10.0, Flux=1.0e12), norm)
    assert decayed.value == pytest.approx(2.7)
    summed = background_ratio(_header(90.0, Flux=2.7e12), _header(10.0, Flux=1.0e12), norm, frames=3)
    assert summed.value == pytest.approx(8.1)  # a sum of three: its mean rate 0.9e12 over 90 s
    assert summed.monitors == (pytest.approx(0.9e12), 1.0e12)  # what is shown is what the ratio used


def test_a_missing_header_value_gives_no_ratio_and_says_why():
    none = background_ratio(_header(30.0), _header(None), Normalisation())
    assert none.value is None and none.why == "the background frame's header gives no exposure time"
    assert background_ratio(_header(None), _header(10.0)).why == "this frame's header gives no exposure time"
    norm = Normalisation(monitor="header", monitor_key="I0")
    without = background_ratio(_header(30.0, I0=3.0e6), _header(10.0), norm)
    assert without.value == pytest.approx(3.0) and without.source == EXPOSURES  # the exposure, and which monitor
    assert without.why == "the background frame's header has no monitor I0"
    typed = Normalisation(exposure="value", exposure_s=20.0)
    assert background_ratio(_header(None), _header(10.0), typed).value == pytest.approx(2.0)
    assert background_ratio(_header(None), _header(10.0), typed, frames=3).value == pytest.approx(6.0)  # per frame
    assert background_ratio(_header(30.0), _header(0.0)).value is None  # never divided by zero


def test_scale_one_is_to_be_checked_only_while_untouched_and_the_ratio_differs():
    ratio = BackgroundRatio(3.0, EXPOSURES, exposures=(30.0, 10.0))
    assert background_scale(Corrections(), ratio).check == "ratio"
    assert background_scale(Corrections(background_scale=0.72), ratio).check == ""  # entered: the user's decision
    auto = background_scale(Corrections(background_scale_auto=True), ratio)
    assert auto.value == pytest.approx(3.0) and auto.check == "" and auto.source == EXPOSURES
    close = BackgroundRatio(1.0 + MISMATCH / 2, EXPOSURES, exposures=(10.1, 10.0))
    assert background_scale(Corrections(), close).check == ""
    unknown = BackgroundRatio(None, why="the background frame's header gives no exposure time")
    assert background_scale(Corrections(), unknown, summed=3).check == "sum"
    assert background_scale(Corrections(), unknown).check == ""
    fallback = background_scale(Corrections(background_scale=0.8, background_scale_auto=True), unknown)
    assert fallback.value == pytest.approx(0.8) and not fallback.auto and fallback.source == "entered"


# -- the reduction ------------------------------------------------------------------------

def _exposed(sample, exposure):
    sample = np.asarray(sample)
    return {"metadata": {"stored_dtype": sample.dtype.str, "exposure_time_s": exposure}}


def test_auto_subtracts_the_ratio_and_propagates_it_into_the_error(tmp_path):
    refs = References(tmp_path)
    background = np.array([[20, 40, 0]])
    path = refs.add("background", background, 10)
    analyze = AnalyzeFrame(refs, None)
    sample = np.array([[100, 150, 30]])
    options = Corrections(bad_pixels=False, background_path=path, background_scale_auto=True, error_model="poisson")
    common = correct(analyze, sample, options, exposure=30)
    np.testing.assert_allclose(common["data"], sample - 3 * background)
    np.testing.assert_allclose(common["extra_variance"], 9 * np.maximum(background, 0))
    used = common["background_scale_used"]
    assert used.value == pytest.approx(3.0) and used.auto and used.record()["source"] == EXPOSURES
    entered = correct(analyze, sample, Corrections(bad_pixels=False, background_path=path, error_model="poisson"),
                      exposure=30)
    np.testing.assert_allclose(entered["data"], sample - background)
    assert entered["background_scale_used"].check == "ratio"
    np.testing.assert_allclose(entered["extra_variance"], np.maximum(background, 0))


def test_a_sum_of_three_frames_uses_the_summed_exposure_and_the_dark_follows_the_scale(tmp_path):
    refs = References(tmp_path)
    dark = refs.add("dark", [[2, 2]], 10)
    path = refs.add("background", [[12, 22]], 10)
    analyze = AnalyzeFrame(refs, None)
    sample = np.array([[300, 400]])
    options = Corrections(bad_pixels=False, dark_path=dark, background_path=path, background_scale_auto=True,
                          error_model="poisson")
    common = correct(analyze, sample, options, summed=2, header=_header(30.0))
    k = np.array([[2, 2]])
    expected = sample - 1.0 * k - 3.0 * (np.array([[12, 22]]) - 1.0 * k)
    np.testing.assert_allclose(common["data"], expected)
    assert common["background_scale_used"].summed == 3
    variance = 9 * np.array([[12, 22]]) + (1.0 - 3.0 * 1.0)**2 * k
    np.testing.assert_allclose(common["extra_variance"], variance)


def test_the_curve_header_says_the_scale_and_where_it_came_from(tmp_path):
    refs = References(tmp_path)
    path = refs.add("background", [[20, 40]], 10)
    analyze = AnalyzeFrame(refs, None)
    sample = np.array([[100, 150]])
    used = correct(analyze, sample, Corrections(bad_pixels=False, background_path=path, background_scale_auto=True),
                   exposure=30)["background_scale_used"]
    record = {"corrections": {"background_path": path, "background_frame": 0, "background_scale_used": used.record()}}
    assert intensity_lines(record)[0] == ("background frame: background.edf (index 0) x 3 (dose ratio: exposure "
                                          "times 30 s / 10 s), subtracted after the dark frame")
    entered = correct(analyze, sample, Corrections(bad_pixels=False, background_path=path, error_model="poisson"),
                      exposure=30)
    record["corrections"]["background_scale_used"] = entered["background_scale_used"].record()
    assert intensity_lines(record)[0] == ("background frame: background.edf (index 0) x 1 (entered; dose ratio 3 "
                                          "from exposure times 30 s / 10 s), subtracted after the dark frame")


def test_auto_is_kept_in_a_settings_file():
    record = settings_record(AnalyzeSettings(corrections=Corrections(background_path="b.cbf", background_scale_auto=True)))
    assert record["corrections"]["background_scale_auto"] is True
    assert settings_from_record(json.loads(json.dumps(record))).corrections.background_scale_auto
    del record["corrections"]["background_scale_auto"]  # a file written before: as before
    assert not settings_from_record(record).corrections.background_scale_auto


# -- the Mask step ------------------------------------------------------------------------

class _ExposedFrames:
    """In-memory frames with an exposure time in their header."""

    def __init__(self, frames: dict[str, tuple[np.ndarray, float]]):
        self.frames = frames

    def load(self, path, frame_index=0):
        data, exposure = self.frames[Path(path).name]
        return SimpleNamespace(data=data, mask=None, detector_name="Test",
                               metadata={"exposure_time_s": exposure, "stored_dtype": data.dtype.str})

    def frame_count(self, path) -> int:
        return 1

    def describe(self, path):
        return None

    def expand(self, paths):
        return [Path(path) for path in paths]

    def settled_size(self, path) -> int:
        return 1


def _page(tmp_path):
    from src.gimap.features.analyze.application import ExportAnalysis, SaveInstrumentProfile
    from src.gimap.features.analyze.infrastructure.adapters import CsvCurveWriter
    from src.gimap.features.analyze.presentation import AnalyzePage, AnalyzeViewModel
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository, InMemorySettingsRepository
    from src.gimap.shared.geometry import InstrumentProfile
    from tests.test_correction_spread import SHAPE, _geometry

    rng = np.random.default_rng(3)
    for name in ("film.cbf", "substrate.cbf"):
        (tmp_path / name).write_bytes(b"x")
    frames = _ExposedFrames({"film.cbf": (rng.poisson(300, SHAPE).astype(np.int32), 30.0),
                             "substrate.cbf": (rng.poisson(100, SHAPE).astype(np.int32), 10.0)})
    geometry = _geometry()
    profiles = InMemoryInstrumentProfileRepository([InstrumentProfile("Test", geometry, "Test", SHAPE)])
    settings = InMemorySettingsRepository({})
    model = AnalyzeViewModel(analyze_frame=AnalyzeFrame(frames, profiles), export_analysis=ExportAnalysis(CsvCurveWriter()),
                             save_profile=SaveInstrumentProfile(profiles), frames=frames, profiles=profiles,
                             read_setting=settings.get, settings=settings)
    model.set_mode("giwaxs")
    return AnalyzePage(model)


def test_the_mask_step_asks_to_look_at_scale_one_and_one_click_uses_the_ratio(tmp_path, qt_application, monkeypatch):
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    from src.gimap.features.analyze.presentation.bindings import background_scale as binding

    toasts = []
    monkeypatch.setattr(binding, "show_toast", lambda parent, text, level="": toasts.append(text()))
    page = _page(tmp_path)
    try:
        page.add_paths([tmp_path / "film.cbf"])
        assert page.tasks.wait(20)
        page._apply_background(str(tmp_path / "substrate.cbf"))

        def settled(previous):
            for _ in range(200):
                QTest.qWait(20)
                if page.view_model.state.analysis is not previous and page.tasks.wait(0):
                    break
            assert page.tasks.wait(20)
            QApplication.processEvents()
            return page.view_model.state.analysis

        analysis = settled(page.view_model.state.analysis)
        assert analysis.background_scale_used.check == "ratio"
        label = page.background_scale_label
        assert not label.isHidden()
        assert "measured with 10 s, this frame with 30 s" in label.text() and "33 %" in label.text()
        assert page.step_rail.state("mask") == "warn"
        assert "background scale 1, dose ratio 3" in page.step_rail.detail("mask")
        label.linkActivated.emit("auto")
        analysis = settled(analysis)
        assert page.background_scale_auto.isChecked() and analysis.corrections.background_scale_auto
        assert analysis.background_scale_used.value == pytest.approx(3.0) and label.isHidden()
        assert page.step_rail.state("mask") == "ok"
        assert page.background_ratio_label.text() == (
            "Background × 3 from the exposure ratio (30 s / 10 s).")
        assert toasts == ["The background is now scaled by each frame's dose ratio; this frame: × 3."]
        spin = page.background_scale_spin  # shows the scale subtracted, greyed out; the entered 1 is kept
        assert spin.value() == pytest.approx(3.0) and not spin.isEnabled() and "1 is used" in spin.toolTip()
        assert analysis.corrections.background_scale == 1.0
        page.background_scale_auto.setChecked(False)
        analysis = settled(analysis)
        assert not analysis.corrections.background_scale_auto and analysis.corrections.background_scale == 1.0
        assert spin.value() == 1.0 and spin.isEnabled() and analysis.background_scale_used.value == 1.0
        assert spin.toolTip() == "Scale applied to the background after its dark subtraction."  # the entered one's
        page.background_scale_auto.setChecked(True)
        settled(analysis)
        assert not spin.isEnabled()
        page.clear_files()  # no frame, no ratio: the scale entered shows again, and can be typed
        QApplication.processEvents()
        assert spin.value() == 1.0 and spin.isEnabled()
    finally:
        page.dispose()
        assert page.tasks.wait(10)


def test_a_series_of_different_exposures_says_the_background_is_subtracted_with_one_scale(tmp_path, qt_application):
    page = _page(tmp_path)
    try:
        page.view_model.set_background(str(tmp_path / "substrate.cbf"))
        page._series_exposures = lambda: {10.0, 30.0}
        page._series_check_exposures()
        note = page.series_exposure_label
        assert not note.isHidden()
        assert "different exposure times (10, 30 s)" in note.text()  # not divided by them, either
        assert "subtracted with scale 1 from each" in note.text() and 'href="background"' in note.text()
        page.series_scale_background()  # no map yet: only the setting and the note
        assert page.background_scale_auto.isChecked() and page.view_model.state.corrections.background_scale_auto
        assert not note.isHidden() and "scale 1" not in note.text()  # the exposure note still applies
    finally:
        page.dispose()
        assert page.tasks.wait(10)


# -- the transmissions of a frame in transmission ----------------------------------------------------------------

def _in_transmission(ratio, sample=None, background=None, **corrections):
    return background_scale(Corrections(normalisation=Normalisation(transmission=sample),
                                        background_transmission=background, **corrections),
                            ratio, in_transmission=True)


def test_in_transmission_auto_scales_by_t_over_t_b_and_asks_for_the_one_missing():
    from src.gimap.features.analyze.application.settings_file import (AnalyzeSettings, settings_from_record,
                                                                      settings_record)
    from src.gimap.features.analyze.domain.background_scale import with_transmissions

    ratio = BackgroundRatio(3.0, EXPOSURES, exposures=(30.0, 10.0))
    air = _in_transmission(ratio, 0.5, 1.0, background_scale_auto=True)  # an empty-beam background
    assert air.value == pytest.approx(1.5) and air.check == "" and air.ratio.transmitted
    buffer = _in_transmission(ratio, 0.39, 0.40, background_scale_auto=True)  # a dilute sample in its buffer
    assert buffer.value == pytest.approx(3.0 * 0.975) and buffer.check == ""
    solvent = _in_transmission(ratio, 0.5, 0.4, background_scale_auto=True)  # the solute absorbs less: above 1
    assert solvent.value == pytest.approx(3.75)
    grazing = background_scale(Corrections(background_scale_auto=True, background_transmission=0.4,
                                           normalisation=Normalisation(transmission=0.5)), ratio)
    assert grazing.value == pytest.approx(3.0) and not grazing.ratio.transmitted  # not used in grazing incidence
    for sample, background in ((None, None), (0.39, None), (None, 0.4)):  # one missing: not T alone
        used = _in_transmission(ratio, sample, background, background_scale_auto=True)
        assert used.value == pytest.approx(3.0) and used.check == "transmission"
        assert used.ratio.transmissions == (sample, background)
    same_dose = BackgroundRatio(1.0, EXPOSURES, exposures=(10.0, 10.0))
    assert _in_transmission(same_dose).check == "transmission"  # scale 1 leaves T / T_B out
    assert _in_transmission(same_dose, background_scale=0.6).check == ""  # an entered scale is the user's
    untouched = _in_transmission(same_dose, 0.5, 1.0)
    assert untouched.check == "ratio" and untouched.ratio.value == pytest.approx(0.5)
    no_ratio = BackgroundRatio(None, why="no exposure time in this frame's header")
    entered = _in_transmission(no_ratio, 0.5, 1.0, background_scale_auto=True)  # T is set: not "T is not set"
    assert entered.ratio.transmissions == (0.5, 1.0) and entered.value == 1.0 and not entered.auto
    assert entered.check == "transmission_scale"  # no dose ratio is invented: Scale is the user's to enter
    assert _in_transmission(no_ratio, 0.5, 1.0, background_scale=0.5).check == ""
    assert with_transmissions(ratio, 1.5, 1.0).transmissions == (None, 1.0)  # not a transmission
    record = air.record()
    assert record["ratio"]["transmissions"] == [0.5, 1.0] and record["ratio"]["transmitted"] is True
    assert record["in_transmission"] is True
    with pytest.raises(ValueError, match="T_B must be above 0"):
        Corrections(background_transmission=1.2)
    saved = settings_from_record(settings_record(AnalyzeSettings(corrections=Corrections(background_transmission=0.8))))
    assert saved.corrections.background_transmission == 0.8


def test_a_frame_in_transmission_subtracts_the_background_times_t_over_t_b_and_says_so(tmp_path):
    from src.gimap.features.analyze.domain import TRANSMISSION
    from src.gimap.shared.methods_text import methods_text

    refs = References(tmp_path)
    background = np.array([[20, 40, 10]])
    path = refs.add("background", background, 10)
    analyze = AnalyzeFrame(refs, None)
    sample = np.array([[100, 150, 30]])
    options = Corrections(bad_pixels=False, background_path=path, background_scale_auto=True, error_model="poisson",
                          background_transmission=0.8, normalisation=Normalisation(transmission=0.4))
    common = {"metadata": {"stored_dtype": sample.dtype.str, "exposure_time_s": 30}, "summed_frames": ()}
    analyze.correct_pixels(common, sample.astype(np.float32), np.ones(sample.shape, bool), options, None, TRANSMISSION)
    np.testing.assert_allclose(common["data"], sample - 1.5 * background)
    np.testing.assert_allclose(common["extra_variance"], 2.25 * background)
    used = common["background_scale_used"]
    record = {"corrections": {"background_path": path, "background_frame": 0, "background_scale_used": used.record()}}
    assert intensity_lines(record)[0] == ("background frame: background.edf (index 0) x 1.5 (dose ratio: exposure "
                                          "times 30 s / 10 s, transmissions T = 0.4, T_B = 0.8), subtracted after "
                                          "the dark frame")
    from tests.test_methods_text import GIWAXS as RECORD

    text = methods_text({**RECORD, "measurement": "transmission",
                         "corrections": {**RECORD["corrections"], **record["corrections"]}})
    assert ("ratio of the two frames' exposure times times the ratio of the sample's to the background's "
            "transmission, T / T_B = 0.4 / 0.8 (1.5), was subtracted") in text


def test_the_mask_step_asks_for_the_transmission_of_a_frame_in_transmission(tmp_path, qt_application):
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication

    page = _page(tmp_path)
    try:
        page.view_model.set_mode("transmission")
        page.add_paths([tmp_path / "film.cbf"])
        assert page.tasks.wait(20)
        page.background_scale_auto.setChecked(True)
        page._apply_background(str(tmp_path / "substrate.cbf"))

        def settled(previous):
            for _ in range(200):
                QTest.qWait(20)
                if page.view_model.state.analysis is not previous and page.tasks.wait(0):
                    break
            assert page.tasks.wait(20)
            QApplication.processEvents()
            return page.view_model.state.analysis

        analysis = settled(page.view_model.state.analysis)
        used = analysis.background_scale_used
        assert used.auto and used.value == pytest.approx(3.0) and used.check == "transmission"
        assert not page.background_transmission_row.isHidden()  # T_B: offered in transmission
        label = page.background_scale_label
        assert not label.isHidden() and label.text().startswith("This frame is in transmission and neither the "
                                                                "sample's transmission T nor the background's T_B")
        assert page.step_rail.state("mask") == "warn"
        assert "transmission T or T_B of the background not set" in page.step_rail.detail("mask")
        page.transmission_check.setChecked(True)
        page.transmission_spin.setValue(0.5)
        page._options_timer.stop()
        page.run_analysis()
        analysis = settled(analysis)
        assert analysis.background_scale_used.value == pytest.approx(3.0)  # T alone is not used
        assert label.text().startswith("The sample's transmission T = 0.5 is set, the background's T_B is not")
        page.background_transmission_check.setChecked(True)
        assert page.background_transmission_spin.isEnabled()
        page.background_transmission_spin.setValue(0.8)
        analysis = settled(analysis)
        assert analysis.corrections.background_transmission == pytest.approx(0.8)
        assert analysis.background_scale_used.value == pytest.approx(1.875) and label.isHidden()
        assert page.background_ratio_label.text() == ("Background × 1.875 from the exposure ratio (30 s / 10 s) and "
                                                      "the transmissions T / T_B = 0.5 / 0.8.")
        assert page.step_rail.state("mask") == "ok"
    finally:
        page.dispose()
        assert page.tasks.wait(10)


# -- a curve well below zero after the background -----------------------------------------------------------------

def _curve(intensity, x_label="q (Å⁻¹)", title="Radial"):
    from src.gimap.features.analyze.domain.models import Curve

    intensity = np.asarray(intensity, dtype=float)
    x = np.linspace(0.1, 1.0, intensity.size)
    return Curve("radial", title, x, intensity, np.ones_like(intensity), np.full(intensity.size, 50), x_label)


def test_five_points_in_a_row_below_minus_three_sigma_are_found_with_their_q_range():
    from src.gimap.features.analyze.domain.below_zero import below_zero, first_below_zero

    noise = np.random.default_rng(3).normal(5.0, 1.0, 200)
    assert below_zero(_curve(noise)) is None
    low = noise.copy()
    low[150:156] = -4.0  # six points at −4σ
    found = below_zero(_curve(low))
    x = np.linspace(0.1, 1.0, 200)
    assert found.points == 6 and found.x_from == pytest.approx(x[150]) and found.x_to == pytest.approx(x[155])
    assert found.lowest == pytest.approx(-4.0)
    four = noise.copy()
    four[150:154] = -4.0
    assert below_zero(_curve(four)) is None  # four in a row: noise can do that over many curves
    edge = noise.copy()
    edge[:3] = np.nan  # no data under the beam stop
    edge[3:9] = -4.0  # the first bins with data: the beam stop's edge, not looked at
    assert below_zero(_curve(edge)) is None
    gap = low.copy()
    gap[153] = np.nan  # a bin without data (a gap) ends a run: 3 and 2 points
    assert below_zero(_curve(gap)) is None
    signed = np.random.default_rng(4).normal(5.0, 1.0, 201)  # a signed cut, q_y from −1 to 1
    q_y = np.linspace(-1.0, 1.0, 201)
    signed[97:104] = np.nan  # the beam stop at q_y = 0
    signed[94:97] = signed[104:107] = -4.0  # three points on each side of it: its edge
    from src.gimap.features.analyze.domain.models import Curve

    cut = Curve("horizontal", "Horizontal", q_y, signed, np.ones(201), np.full(201, 50), "qy (Å⁻¹)")
    assert below_zero(cut) is None
    signed[0:5] = -4.0  # the high-|q_y| end of a signed cut is looked at
    found = below_zero(cut)
    assert found.points == 5 and found.x_from == pytest.approx(-1.0)
    assert first_below_zero([_curve(low, "χ (°)", "Azimuthal")]) is None  # angular profiles are not looked at
    assert first_below_zero([_curve(noise), _curve(low, title="Out-of-plane")]).curve == "Out-of-plane"


def test_the_mask_step_says_where_the_curve_lies_below_zero_and_why(qt_application):
    from types import SimpleNamespace

    from PyQt5.QtWidgets import QLabel

    from src.gimap.features.analyze.presentation.bindings.background_scale import (STEP_BELOW_ZERO,
                                                                                    BackgroundScaleMixin)

    class Host(BackgroundScaleMixin):
        background_scale_label = None

    host = Host()
    host.background_scale_label = QLabel()
    low = np.full(100, 5.0)
    low[60:66] = -4.0
    curves = SimpleNamespace(curves=[_curve(low)])
    film = SimpleNamespace(kind="giwaxs", reduction=curves)
    manual = SimpleNamespace(auto=False, ratio=BackgroundRatio(None))
    assert host._show_below_zero(film, manual) == STEP_BELOW_ZERO
    text = host.background_scale_label.text()
    assert "the curve Radial lies below zero at q = 0.645–0.691 Å⁻¹ (6 points in a row, down to -4.0 σ)" in text
    assert "the film attenuates the substrate's scattering" in text
    solution = SimpleNamespace(kind="transmission", reduction=curves)
    assert host._show_below_zero(solution, manual) == STEP_BELOW_ZERO
    assert "(dose ratio, T and T_B)" in host.background_scale_label.text()
    assert "displace some of it" in host.background_scale_label.text()
    settled = SimpleNamespace(auto=True, ratio=BackgroundRatio(1.2, transmitted=True))
    assert host._show_below_zero(solution, settled) == ""  # said, but the step stays ok
    assert not host.background_scale_label.isHidden()
    clean = SimpleNamespace(kind="giwaxs", reduction=SimpleNamespace(curves=[_curve(np.full(100, 5.0))]))
    host.background_scale_label.hide()
    assert host._show_below_zero(clean, manual) == "" and host.background_scale_label.isHidden()
