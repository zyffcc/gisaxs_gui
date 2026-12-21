"""A monitor column of the run's log divides every frame: the column matched to the rows of the Series map, each
frame divided by its value over the median, the map built again, the frame shown and Batch Export divided alike.
Frames and logs are synthetic."""

from __future__ import annotations

import pickle
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.models import AnalysisRequest
from src.gimap.features.analyze.application.series_map import series_header
from src.gimap.features.analyze.application.series_monitor import (
    NO_BEAM_AT_ALL, NO_MATCH, NOT_POSITIVE, TOO_FEW, MonitorRefused, counts_over_exposure, job_request, monitor_columns,
    monitor_table,
)
from src.gimap.features.analyze.domain.normalisation import (
    LOG_NO_BEAM, NO_LOG_VALUE, Normalisation, intensity_unit, normalisation_use,
)
from src.gimap.shared.quantity_log import read_quantity_log

FRAMES = 8
CURRENT = [100.0, 90.0, 81.0, 72.9, 99.5, 89.6, 80.6, 72.6]
"""A ring current that falls by a tenth a frame and is topped up after the fourth: 30 % from its top."""

FIO = """!
%c
timescan 8 1.0
!
%d
 Col 1 petra_beamcurrent DOUBLE
 Col 2 ion1 DOUBLE
 Col 3 temperature DOUBLE
{points}
"""


def _fio(path: Path, current=CURRENT, ion=None) -> Path:
    ion = [value * 12.0 for value in current] if ion is None else ion
    points = "\n".join(f"    {c:g} {i:g} {25.0 + row:g}" for row, (c, i) in enumerate(zip(current, ion)))
    path.write_text(FIO.format(points=points), encoding="utf-8")
    return path


def _series(rows: int = FRAMES, exposures=None):
    exposures = exposures or [1.0] * rows
    facts = tuple(SimpleNamespace(source=f"/run/frame_{row:03d}.edf", frame_index=0, exposure_s=exposures[row])
                  for row in range(rows))
    return SimpleNamespace(rows=rows, numbers=tuple(range(1, rows + 1)), built_with={"listed": rows}, times=None,
                           facts=facts)


def test_a_log_monitor_divides_a_frame_by_its_value_over_the_median() -> None:
    norm = Normalisation(monitor="log", monitor_log="ion1 of scan.fio", monitor_median=1000.0)
    use = normalisation_use(norm, {}, "frame_001.edf", log_value=(800.0, 1))
    assert use.factor == pytest.approx(1.25) and use.term("monitor")[0] == pytest.approx(0.8)
    assert use.term("monitor")[1] == "log (ion1 of scan.fio: 800, over its median 1000)"
    assert use.log_value == (800.0, 1)
    # A sum of two frames: the sum of their values, over the median.
    use = normalisation_use(norm, {}, "frame_001.edf", log_value=(1600.0, 2))
    assert use.factor == pytest.approx(0.625) and "over the 2 frames summed" in use.term("monitor")[1]
    # A ratio: the unit stays counts per pixel (and second, with the exposure).
    assert intensity_unit(norm) == "counts/pixel"
    with pytest.raises(ValueError) as missing:
        normalisation_use(norm, {}, "frame_009.edf", log_value=(None, 1))
    assert str(missing.value) == NO_LOG_VALUE.format(log="ion1 of scan.fio", name="frame_009.edf")
    with pytest.raises(ValueError) as dark:
        normalisation_use(norm, {}, "frame_002.edf", log_value=(0.0, 1))
    assert str(dark.value) == LOG_NO_BEAM.format(log="ion1 of scan.fio", name="frame_002.edf")
    with pytest.raises(ValueError):
        Normalisation(monitor="log", monitor_log="ion1 of scan.fio")  # (no median)
    with pytest.raises(ValueError):
        Normalisation(exposure="log")  # (an exposure never comes from the log)


def test_the_column_is_matched_to_the_rows_and_refused_when_it_cannot_be_a_monitor(tmp_path: Path) -> None:
    log = read_quantity_log(_fio(tmp_path / "scan_00012.fio"))
    assert monitor_columns(log) == ["petra_beamcurrent", "ion1", "temperature"]  # (named like a monitor first)
    # A clock and a point counter are never offered (the walkthrough was offered the time column); an exposure time,
    # named like a clock but not rising, is.
    from types import SimpleNamespace

    clocked = SimpleNamespace(names=lambda: ["time_s", "pt_no", "exposure_time", "ion1"], quantities={
        "time_s": [0.0, 10.0, 20.0], "pt_no": [1, 2, 3], "exposure_time": [0.5, 0.5, 0.5], "ion1": [9.0, 8.0, 9.5]})
    assert monitor_columns(clocked) == ["ion1", "exposure_time"]
    stepped = SimpleNamespace(names=lambda: ["exposure_time"], quantities={"exposure_time": [0.5, 0.5, 1.0, 1.0]})
    assert monitor_columns(stepped) == ["exposure_time"]  # stepped up during the run: an exposure, not a clock
    table = monitor_table(_series(), log, "petra_beamcurrent")
    assert (table.name, table.matched, table.total, table.dark) == ("petra_beamcurrent of scan_00012.fio", 8, 8, ())
    assert table.median == pytest.approx(np.median(CURRENT))
    assert table.value_of("/run/frame_004.edf", 0) == pytest.approx(99.5)
    assert table.value_of("/run//./frame_004.edf", 0) == pytest.approx(99.5)  # (the same file written otherwise)
    assert table.value_of("/run/frame_009.edf", 0) is None
    assert table.record["median"] == pytest.approx(table.median) and table.record["column"] == "petra_beamcurrent"
    # A sum of frames: the sum of their values; a row of a map built with sums: its value times their number.
    assert table.frames_value("/run/frame_000.edf", 0, (("/run/frame_001.edf", 0),)) == pytest.approx(190.0)
    assert table.frames_value("/run/frame_000.edf", 0, (("/run/other.edf", 3),)) == pytest.approx(200.0)
    # A job sent to a worker process carries the values of its own frames alone.
    request = AnalysisRequest(path=Path("/run/frame_002.edf"), log_monitor=table)
    slim = job_request(request).log_monitor
    assert slim.values == ((str(Path("/run/frame_002.edf")), 0, pytest.approx(81.0)),) and slim.median == table.median
    assert len(pickle.dumps(slim)) < len(pickle.dumps(table))
    assert job_request(AnalysisRequest(path=Path("a"))).log_monitor is None
    # Zero or negative values: no monitor; fewer than half of the frames with a value: not divided.
    with pytest.raises(MonitorRefused) as refused:
        monitor_table(_series(), read_quantity_log(_fio(tmp_path / "bad.fio", ion=[5.0, -1.0] + [5.0] * 6)), "ion1")
    assert (refused.value.template, refused.value.values) == (NOT_POSITIVE, {"column": "ion1", "n": 1})
    with pytest.raises(MonitorRefused) as refused:
        sparse = [float("nan")] * 5 + [5.0] * 3
        monitor_table(_series(), read_quantity_log(_fio(tmp_path / "sparse.fio", ion=sparse)), "ion1")
    assert (refused.value.template, refused.value.values) == (TOO_FEW, {"column": "ion1", "n": 3, "total": 8})
    with pytest.raises(MonitorRefused) as refused:  # (a log matched by its rows, with fewer rows than frames)
        monitor_table(_series(rows=10), read_quantity_log(_fio(tmp_path / "short.fio")), "ion1")
    assert refused.value.template == NO_MATCH and refused.value.quantity.why_none


def test_a_frame_without_beam_is_not_divided_and_a_monitor_counting_over_the_exposure_is_told(tmp_path: Path) -> None:
    current = [100.0, 1.0, 98.0, 0.0, 96.0, 95.0, 94.0, 93.0]  # (little beam at the second, the shutter shut at the fourth)
    table = monitor_table(_series(), read_quantity_log(_fio(tmp_path / "dark.fio", current=current)), "ion1")
    assert table.dark == (2, 4) and table.value_of("/run/frame_001.edf", 0) == 0.0
    assert table.median == pytest.approx(12.0 * 95.0)  # (the median of the values above zero)
    assert table.record["frames_without_beam"] == [2, 4]
    with pytest.raises(MonitorRefused) as refused:  # (zero at most frames: no beam to divide by)
        monitor_table(_series(), read_quantity_log(_fio(tmp_path / "off.fio", ion=[0.0] * 5 + [5.0] * 3)), "ion1")
    assert refused.value.template == NO_BEAM_AT_ALL
    # An ion chamber counting over each exposure: its value follows the exposure time.
    exposures = [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]
    counted = [1000.0 * t * (1 + 0.01 * row) for row, t in enumerate(exposures)]
    series = _series(exposures=exposures)
    log = read_quantity_log(_fio(tmp_path / "counted.fio", ion=counted))
    assert counts_over_exposure(monitor_table(series, log, "ion1"), series)
    assert not counts_over_exposure(monitor_table(series, log, "petra_beamcurrent"), series)
    assert not counts_over_exposure(monitor_table(_series(), log, "ion1"), _series())  # (one exposure: no telling)
    steady = read_quantity_log(_fio(tmp_path / "steady.fio", current=[100.0] * FRAMES))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # (a steady ring current: no correlation to compute, and no warning)
        assert not counts_over_exposure(monitor_table(series, steady, "petra_beamcurrent"), series)


# -- the page ------------------------------------------------------------------------------------------------------


def _page(tmp_path: Path, exposures=(1.0,) * FRAMES):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
    from tests.test_analyze_workspace import _app, _context
    from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH
    from tests.test_normalisation import _save_edf
    from tests.test_series_map import _ring_frame

    _app()
    base = _ring_frame(0.0, seed=0)  # (only the expected counts: each frame is drawn from them times its current)
    expected = np.clip(base, 1.0, None)
    rng = np.random.default_rng(7)
    for row, current in enumerate(CURRENT):
        frame = rng.poisson(200.0 * expected * exposures[row] * current / 100.0).astype(np.int32)
        _save_edf(tmp_path / f"film_{row:03d}.edf", frame, {"count_time": f"{exposures[row]:g}"})
    profile = InstrumentProfile("synthetic", DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1],
                                                              WAVELENGTH, 0.2), None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.set_mode_choice("giwaxs")
    page.add_paths([str(tmp_path / f"film_{row:03d}.edf") for row in range(FRAMES)])
    page.tasks.wait(60)
    page.show_right("series")
    _app().processEvents()
    return page


@pytest.fixture
def page(tmp_path: Path):
    page = _page(tmp_path)
    yield page
    page.dispose()
    time.sleep(0.05)


def _areas(page) -> np.ndarray:
    image = np.asarray(page._series_map.image, dtype=float)
    return np.nanmean(image, axis=1)


def _build(page, rows: int = FRAMES) -> None:
    from tests.test_analyze_workspace import _app
    from tests.test_series_map import _wait

    _wait(page, lambda: not page.batch_running())
    page.series_build_button.click()
    _wait(page, lambda: page._series_map is not None and page._series_map.rows == rows and not page.batch_running())
    _app().processEvents()


def _choose(page, column: str) -> None:
    from tests.test_analyze_workspace import _app
    from tests.test_series_map import _wait

    combo = page.series_monitor_combo
    combo.setCurrentIndex(combo.findData(column))
    page._series_monitor_chosen()  # (what choosing it in the list does)
    _wait(page, lambda: not page.batch_running() and page._series_map is not None)
    _app().processEvents()


def test_dividing_by_the_ring_current_of_the_log_flattens_the_map_and_reaches_batch_export(page, tmp_path) -> None:
    from tests.test_series_map import _wait

    _build(page)
    before = _areas(page)
    assert before.max() / before.min() > 1.3  # (the current fell by 30 %)
    assert page.load_series_log(_fio(tmp_path / "scan_00012.fio"))
    assert not page.series_monitor_row.isHidden()
    combo = page.series_monitor_combo
    assert [combo.itemData(index) for index in range(combo.count())] == ["", "petra_beamcurrent", "ion1", "temperature"]
    _choose(page, "petra_beamcurrent")
    after = _areas(page)
    assert page._series_map.rows == FRAMES and after.max() / after.min() < 1.01
    norm = page.view_model.state.corrections.normalisation
    assert (norm.monitor, norm.monitor_log) == ("log", "petra_beamcurrent of scan_00012.fio")
    median = f"{np.median(CURRENT):.6g}"
    assert page.series_monitor_label.text() == (
        f"Every frame divided by petra_beamcurrent over its median {median}: 8 of 8 frames have a value.")
    assert page.monitor_combo.currentData() == "log"  # (Mask & corrections ▸ Normalisation ▸ Monitor says it)
    # The frame shown is divided alike (analysed again); its record says by what.
    _wait(page, lambda: getattr(page.view_model.state.analysis, "normalisation", None) is not None, 30)
    analysis = page.view_model.state.analysis
    assert analysis.normalisation.term("monitor")[1].startswith("log (petra_beamcurrent of scan_00012.fio: ")
    assert f"monitor: each frame divided by petra_beamcurrent of scan_00012.fio over its median {median}" in \
        series_header(page._series_map)
    # A Batch Export takes the same factor for every frame.
    requests = page.view_model.batch_requests()
    factors = []
    for request in requests:
        result = page.view_model.analyze(request)
        factors.append(result.normalisation.factor)
    assert factors == pytest.approx([float(np.median(CURRENT)) / value for value in CURRENT])
    # Settings kept for another run do not carry the values of this one.
    from src.gimap.features.analyze.application import settings_from_record, settings_record

    notes = page.view_model.apply_settings(settings_from_record(settings_record(page.view_model.current_settings())))
    assert page.view_model.state.corrections.normalisation.monitor == "off"
    assert any(note.startswith("The frames are not divided by petra_beamcurrent of scan_00012.fio") for note in notes)


def test_turning_the_monitor_off_or_another_log_builds_the_map_without_it(page, tmp_path) -> None:
    _build(page)
    assert page.load_series_log(_fio(tmp_path / "scan_00012.fio"))
    _choose(page, "ion1")
    assert page.view_model.state.corrections.normalisation.monitor == "log"
    # Mask & corrections ▸ Normalisation ▸ Monitor ▸ Off: the Series combo follows.
    page.monitor_combo.setCurrentIndex(page.monitor_combo.findData("off"))
    page._normalisation_changed()
    assert page.series_monitor_combo.currentData() == "" and page.series_monitor_label.isHidden()
    _choose(page, "ion1")
    assert page.view_model.state.corrections.normalisation.monitor == "log"
    _choose(page, "")
    assert page.view_model.state.corrections.normalisation.monitor == "off"
    before = _areas(page)
    assert before.max() / before.min() > 1.3
    # A monitor that is negative somewhere is refused, and the combo says what is in force.
    assert page.load_series_log(_fio(tmp_path / "bad.fio", ion=[-1.0] + [5.0] * 7))
    _choose(page, "ion1")
    assert page.view_model.state.corrections.normalisation.monitor == "off"
    assert page.series_monitor_combo.currentData() == ""
    assert page.series_monitor_label.text() == "⚠ ion1 cannot be a monitor: 1 of its values at the frames are negative"
    # Chosen, then another log: off again.
    assert page.load_series_log(_fio(tmp_path / "scan_00012.fio"))
    _choose(page, "ion1")
    assert page.view_model.state.corrections.normalisation.monitor == "log"
    page.clear_series_log()
    from tests.test_series_map import _wait

    _wait(page, lambda: not page.batch_running())
    assert page.view_model.state.corrections.normalisation.monitor == "off" and page.series_monitor_row.isHidden()


def test_a_monitor_counting_over_the_exposure_is_told_while_the_exposure_is_divided_too(tmp_path) -> None:
    exposures = (1.0, 2.0) * (FRAMES // 2)
    page = _page(tmp_path, exposures)
    try:
        _build(page)
        counted = [12.0 * current * seconds for current, seconds in zip(CURRENT, exposures)]
        assert page.load_series_log(_fio(tmp_path / "scan_00013.fio", ion=counted))
        _choose(page, "ion1")
        assert "⚠" not in page.series_monitor_label.text()  # (Exposure off: divided once)
        assert _areas(page).max() / _areas(page).min() < 1.01
        page.exposure_combo.setCurrentIndex(page.exposure_combo.findData("header"))
        page._normalisation_changed()
        assert "ion1 grows with the exposure time" in page.series_monitor_label.text()
        page.exposure_combo.setCurrentIndex(page.exposure_combo.findData("off"))
        page._normalisation_changed()
        assert "⚠" not in page.series_monitor_label.text()
    finally:
        page.dispose()
        time.sleep(0.05)


def test_the_monitor_texts_have_their_chinese() -> None:
    from src.gimap.app.presentation.i18n import ZH
    from src.gimap.features.analyze.application import series_monitor as application
    from src.gimap.features.analyze.presentation.bindings import series_monitor as binding

    for module in (application, binding):
        for name in dir(module):
            value = getattr(module, name)
            if name.isupper() and isinstance(value, str) and name not in ("DARK_SHARE",):
                assert value in ZH and ZH[value] != value, name
