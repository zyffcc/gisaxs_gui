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
            "Background × 3 from the exposure ratio (30 s / 10 s); the sample's transmission is not included.")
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
