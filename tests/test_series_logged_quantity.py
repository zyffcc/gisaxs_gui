"""A quantity logged during the run (a stage temperature) as the frame axis of the Series tab: a ramp is the axis of
the map and of the trace; heating and cooling keep the map in time order, the trace drawn against the quantity with
arrows; the clock offset and the exports. Frames and logs are synthetic."""

from __future__ import annotations

import csv
import os
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from tests.test_analyze_workspace import _app, _context
from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH
from tests.test_normalisation import _save_edf
from tests.test_series_map import _ring_frame, _wait

START = datetime(2027, 1, 20, 14, 0, 0)
ROWS = 8


@pytest.fixture
def page(tmp_path: Path):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository

    _app()
    paths = []
    for index in range(ROWS):  # a frame each second, its ring growing
        moment = START + timedelta(seconds=index)
        path = _save_edf(tmp_path / f"anneal_{index:05d}.edf", _ring_frame(40.0 * index, seed=index).astype(np.int32),
                         {"count_time": "1", "Date": moment.strftime("%a %b %d %H:%M:%S %Y")})
        written = (moment + timedelta(seconds=0.4)).timestamp()
        os.utime(path, (written, written))
        paths.append(path)
    profile = InstrumentProfile("synthetic", DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1],
                                                              WAVELENGTH, 0.2), None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.resize(1600, 1000)  # (shown: the arrows are turned along the steps on the screen)
    page.show()
    page.set_mode_choice("giwaxs")
    page.add_paths([str(path) for path in paths])
    page.tasks.wait(60)
    page.show_right("series")
    _app().processEvents()
    yield page
    page.dispose()
    time.sleep(0.05)


def _log(path: Path, columns: dict) -> Path:
    """A stage log: a sample every second from the first frame's time, ``columns`` its values."""
    names = list(columns)
    lines = ["time," + ",".join(names)]
    for row in range(len(columns[names[0]])):
        stamp = (START + timedelta(seconds=row)).isoformat()
        lines.append(stamp + "," + ",".join(f"{columns[name][row]:g}" for name in names))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _build(page) -> None:
    page.series_build_button.click()
    _wait(page, lambda: page._series_map is not None and page._series_map.rows == ROWS and not page.batch_running())
    _app().processEvents()


def _choose(page, column: str) -> None:
    combo = page.series_axis_combo
    combo.setCurrentIndex(combo.findData(f"log:{column}"))
    page._series_axis_chosen()  # (what choosing it in the list does)
    _app().processEvents()


def test_a_temperature_ramp_is_the_axis_of_the_map_and_the_trace(page, tmp_path: Path) -> None:
    ramp = [25.0 + 10.0 * second for second in range(ROWS)]
    log = _log(tmp_path / "stage.csv", {"temperature (°C)": ramp, "setpoint (°C)": [150.0] * ROWS})
    assert page.load_series_log(log)
    assert page.series_log_label.text() == "stage.csv: temperature (°C), setpoint (°C). Choose one under Frame axis."
    assert page.series_axis_combo.currentData() == "log:temperature (°C)"
    assert not page.series_log_offset_row.isHidden()
    _build(page)
    series = page._series_map
    assert page.series_log_label.text() == "temperature (°C) from stage.csv: 8 of 8 frames"
    assert page._series_axis_values(series) == pytest.approx(ramp)
    assert page.series_map_view.plot.getAxis("left").labelText == "temperature (°C)"
    assert page.series_trace_plot.plot.getAxis("bottom").labelText == "temperature (°C)"
    values, whole = page._series_ticks
    assert not whole and values == pytest.approx(ramp) and page._series_arrows == []
    # The log's clock 2 s ahead of the detector's: each frame takes the sample 2 s later; the last two have none.
    page.series_log_offset_spin.setValue(2.0)
    _app().processEvents()
    assert page.series_log_label.text() == "temperature (°C) from stage.csv: 6 of 8 frames (2 after the log)"
    shifted = page._series_axis_values(series)
    assert shifted[:6] == pytest.approx([45.0 + 10.0 * second for second in range(6)]) and np.isnan(shifted[6:]).all()
    # The trace's table and its record carry the logged value of every frame.
    target = page.export_series_trace_table(tmp_path / "trace.csv")
    with open(target, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.reader(handle) if row and not row[0].startswith("#")]
    # (the table's header in ASCII, as every table header GIMaP writes)
    assert rows[0][-1] == "temperature (degC)" and float(rows[1][-1]) == pytest.approx(45.0) and rows[-1][-1] == ""
    record = series.built_with["log"]
    assert (record["file"], record["column"], record["clock_offset_s"], record["matched"], record["after_log"]) == \
        ("stage.csv", "temperature (°C)", 2.0, 6, 2)
    # One figure: the map with the temperature along x, the trace under it (the six frames with a value).
    figure = page.export_series_map_and_trace(tmp_path / "map_trace.png")
    assert figure is not None and figure.stat().st_size > 1000
    # Cleared: frame numbers again, and the exports name no logged quantity.
    page.clear_series_log()
    assert page.series_axis_combo.currentData() == "frame" and page.series_log_label.text() == "No log file"
    assert page.series_axis_combo.findData("log:temperature (°C)") < 0 and "log" not in series.built_with


def test_heating_then_cooling_keeps_the_map_in_time_order_and_draws_the_trace_with_arrows(page, tmp_path: Path) -> None:
    cycle = [25.0, 50.0, 75.0, 100.0, 75.0, 50.0, 25.0, 0.0]
    assert page.load_series_log(_log(tmp_path / "cycle.csv", {"T_C": cycle}))
    _build(page)
    series = page._series_map
    assert page.series_axis_combo.currentData() == "log:T_C"
    assert page.series_map_view.plot.getAxis("left").labelText == "time (s)"  # the map: its rows in time order
    assert not page.series_clock_label.isHidden() and "goes up and down" in page.series_clock_label.text()
    assert page.series_trace_plot.plot.getAxis("bottom").labelText == "T_C"
    assert len(page._series_arrows) >= 3
    for arrow, start, end in page._series_arrows:  # each along its step of the run, on the screen
        box = page.series_trace_plot.plot.getViewBox()
        from PyQt5.QtCore import QPointF

        first, second = box.mapViewToScene(QPointF(*start)), box.mapViewToScene(QPointF(*end))
        tip = arrow.mapToScene(QPointF(0.0, 0.0))  # (the tip of the arrow lies at its position …)
        back = arrow.mapToScene(arrow.boundingRect().center())  # (… its head behind the tip)
        assert (tip.x() - back.x()) * (second.x() - first.x()) + (tip.y() - back.y()) * (second.y() - first.y()) > 0
    # At 50 °C the run passed twice: a click on the cooling branch picks the frame measured while cooling.
    values = page._series_trace_values()[1]
    page._series_trace_clicked(50.0, float(values[5]))
    _wait(page, lambda: not page.tasks.is_busy())
    assert page._series_row == 5
    _choose(page, "T_C")
    assert page._series_map is series
