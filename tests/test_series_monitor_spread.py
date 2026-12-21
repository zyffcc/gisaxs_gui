"""A beam monitor of the file headers that changes over a Series map whose frames are not divided by a monitor."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.gimap.features.analyze.application.series_map import RowLabel
from src.gimap.features.analyze.application.series_monitor import header_monitor_spread
from tests.test_analyze_workspace import _app, _context
from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH
from tests.test_normalisation import _save_edf
from tests.test_series_map import _ring_frame, _wait


def _rows(*values, name="Monitor"):
    return [RowLabel(f"frame {i}", monitors=((name, value),) if value is not None else ())
            for i, value in enumerate(values)]


def test_the_monitor_that_changes_most_is_found_when_most_frames_hold_it() -> None:
    found = header_monitor_spread(_rows(1000.0, 980.0, 800.0, 760.0))
    assert found.name == "Monitor" and (found.low, found.high) == (760.0, 1000.0)
    assert round(found.spread, 3) == round(240.0 / 890.0, 3)
    assert header_monitor_spread(_rows(1000.0, 990.0, 960.0, 950.0)) is None  # 5 %: within the beam's drift
    assert header_monitor_spread(_rows(1000.0, None, None, 500.0, None)) is None  # 2 of 5 frames hold it
    assert header_monitor_spread(_rows(0.0, 0.0, 1000.0)) is None  # (zero: a closed shutter, no beam)
    both = _rows(1000.0, 900.0, 700.0) + _rows(1.0, 1.02, 0.99, name="Flux")
    assert header_monitor_spread(both).name == "Monitor"


def test_the_series_tab_says_the_beam_changed_and_divides_by_the_monitor(tmp_path: Path) -> None:
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile

    _app()
    monitors = (1000.0, 980.0, 800.0, 760.0)
    paths = []
    for index, monitor in enumerate(monitors):
        counts = (_ring_frame(100.0, seed=index) * monitor / 1000.0).astype(np.int32)  # the sample does not change
        paths.append(_save_edf(tmp_path / f"film_{index:05d}.edf", counts,
                               {"count_time": "1.0", "Monitor": f"{monitor:.1f}"}))
    profile = InstrumentProfile("synthetic", DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1],
                                                              WAVELENGTH, 0.4), None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(path) for path in paths])
        page.tasks.wait(60)
        _app().processEvents()
        page.series_build_button.click()
        _wait(page, lambda: page._series_map is not None and not page._series_queue and not page.batch_running()
              and len(page._series_rows) == len(monitors))
        note = page.series_exposure_label
        assert not note.isHidden()
        said = "The beam monitor Monitor of the file headers changes by 27 % over these frames (760–1000)"
        assert said in note.text()
        assert 'href="monitor"' in note.text() and "Divide by Monitor of the file header" in note.text()
        page.series_divide_by_monitor()
        normalisation = page.view_model.state.corrections.normalisation
        assert (normalisation.monitor, normalisation.monitor_key) == ("header", "Monitor")
        _wait(page, lambda: not page.batch_running() and page._series_map is not None
              and page._series_map.rows == len(monitors))
        assert note.isHidden()
    finally:
        page.dispose()


def test_a_monitor_that_counts_over_each_exposure_is_judged_by_its_rate() -> None:
    def rows(pairs):
        return [RowLabel(f"frame {i}", exposure_s=t, monitors=(("I0", m),)) for i, (m, t) in enumerate(pairs)]

    steady = rows([(1000.0, 1.0), (2010.0, 2.0), (4950.0, 5.0), (995.0, 1.0)])  # counts ∝ exposure, beam steady
    assert header_monitor_spread(steady) is None
    decaying = rows([(1000.0, 1.0), (1700.0, 2.0), (3500.0, 5.0), (600.0, 1.0)])  # the rate falls from 1000 to 600
    found = header_monitor_spread(decaying)
    assert found.per_second and (found.low, found.high) == (600.0, 1000.0)
    rate = rows([(1000.0, 1.0), (1000.0, 2.0), (700.0, 5.0), (690.0, 1.0)])  # a rate (a ring current): its own values
    found = header_monitor_spread(rate)
    assert not found.per_second and (found.low, found.high) == (690.0, 1000.0)
    assert header_monitor_spread(steady, limit=-1.0, name="I0").per_second  # (the monitor chosen: does it count?)


def test_a_counting_monitor_replaces_the_exposure_and_the_exposure_note_goes(tmp_path: Path) -> None:
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile

    _app()
    plan = ((1.0, 1000.0), (2.0, 1700.0), (5.0, 3500.0), (1.0, 600.0))  # (exposure s, counts of I0): a falling beam
    paths = []
    for index, (exposure, monitor) in enumerate(plan):
        counts = (_ring_frame(100.0, seed=index) * monitor / 1000.0).astype(np.int32)
        paths.append(_save_edf(tmp_path / f"film_{index:05d}.edf", counts,
                               {"count_time": f"{exposure:.1f}", "Monitor": f"{monitor:.1f}"}))
    profile = InstrumentProfile("synthetic", DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1],
                                                              WAVELENGTH, 0.4), None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(path) for path in paths])
        page.tasks.wait(60)
        _app().processEvents()
        page.series_build_button.click()
        _wait(page, lambda: page._series_map is not None and not page._series_queue and not page.batch_running()
              and len(page._series_rows) == len(plan))
        note = page.series_exposure_label
        said = "counts over each exposure, and its rate changes by 52 % over these frames (600–1000 per s)"
        assert said in note.text()  # (1000, 850, 700, 600 per s: 400 / 775)
        assert "different exposure times" in note.text()  # (both notes: not yet divided by anything)
        page.series_divide_by_monitor()
        normalisation = page.view_model.state.corrections.normalisation
        chosen = (normalisation.monitor, normalisation.monitor_key, normalisation.exposure)
        assert chosen == ("header", "Monitor", "off")
        _wait(page, lambda: not page.batch_running() and page._series_map is not None
              and page._series_map.rows == len(plan))
        assert note.isHidden()  # (divided by the counts: neither note applies)
    finally:
        page.dispose()
