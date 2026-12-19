"""Quantities the file names of a series give (``film_T120C_0003.tif``) as its frame axis: what a name gives and what
it does not, which quantities a map offers, the frame-axis items, the note under them and the exports. Names and
frames are synthetic."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.series_names import (
    LEAST_SHARE, NAME_PREFIX, name_quantities, name_values,
)
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from tests.test_analyze_workspace import _app, _context
from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH
from tests.test_normalisation import _save_edf
from tests.test_series_map import _ring_frame, _wait


@pytest.mark.parametrize("name, expected", [
    ("film_120C_0003.tif", {("Temperature (°C)", "°C"): 120.0}),
    ("film_T25degC_0001.edf", {("Temperature (°C)", "°C"): 25.0}),
    ("film_T25deg_C_0001.edf", {("Temperature (°C)", "°C"): 25.0}),
    ("PS_300K.cbf", {("Temperature (K)", "K"): 300.0}),
    ("anneal_t30min_00001.tif", {("Time (min)", "min"): 30.0}),
    ("anneal_2h.tif", {("Time (h)", "h"): 2.0}),
    ("anneal_0p5s.tif", {("Time (s)", "s"): 0.5}),
    ("cell_-0.2V_001.tif", {("Potential (V)", "V"): -0.2}),
    ("cell_E=150mV_001.tif", {("Potential (mV)", "mV"): 150.0}),
    ("cell_E-0.2V_001.tif", {("Potential (V)", "V"): -0.2}),
    ("vac_5mbar_001.tif", {("Pressure (mbar)", "mbar"): 5.0}),
    ("map_x12.5mm_y3mm.tif", {("x (mm)", "mm"): 12.5, ("y (mm)", "mm"): 3.0}),
    ("scan_pos_250um.tif", {("Position (µm)", "µm"): 250.0}),
    ("Au_5nm_0001.tif", {("Thickness (nm)", "nm"): 5.0}),
    ("film_RH60_0001.tif", {("Relative humidity (%)", "%"): 60.0}),
    ("film_RH60pct_0001.tif", {("Relative humidity (%)", "%"): 60.0}),
    ("film_60RH_0001.tif", {("Relative humidity (%)", "%"): 60.0}),
    ("film_8keV.tif", {("Energy (keV)", "keV"): 8.0}),
    ("film_T120C_t30min_0003.tif", {("Temperature (°C)", "°C"): 120.0, ("Time (min)", "min"): 30.0}),
    ("film-25C_0003.tif", {("Temperature (°C)", "°C"): 25.0}),  # (a hyphen joined to a word is no sign)
    ("sample-T-30C-01.tif", {("Temperature (°C)", "°C"): 30.0}),  # (words joined with hyphens)
    ("sample_T-30C_01.tif", {("Temperature (°C)", "°C"): -30.0}),
    ("sample-T_-30C-01.tif", {("Temperature (°C)", "°C"): -30.0}),
    ("sample-T-300K-01.tif", {("Temperature (K)", "K"): 300.0}),
    ("run-t-30min-01.tif", {("Time (min)", "min"): 30.0}),
    ("film_-5nm.tif", {("Thickness (nm)", "nm"): 5.0}),  # (no negative thickness)
    ("vac-p-5mbar-01.tif", {("Pressure (mbar)", "mbar"): 5.0}),
    ("map_x-2.5mm.tif", {("x (mm)", "mm"): -2.5}),
    ("film_25C.25C.tif", {("Temperature (°C)", "°C"): 25.0}),  # (written twice alike)
])
def test_a_name_gives_the_numbers_written_with_their_units(name: str, expected: dict) -> None:
    assert {key: value for key, (value, _word) in name_values(name).items()} == pytest.approx(expected)


@pytest.mark.parametrize("name", [
    "P3HT_PCBM60_00031.tif", "PC71BM_0001.tif", "PEG2K_film.tif", "Si100_ai0.2.tif",  # sample names, counters
    "P08_run7_0001.cbf", "scan5c_0001.tif", "film_25c_0001.tif",  # beamline, lower-case c is no Celsius
    "ramp_25-80C.tif",  # the end of a range
    "film_25C_to_80C.tif",  # two temperatures
    "film_120Cel.tif", "film_2Kfold.tif", "film_10sec2.tif",  # the unit runs on into a word
    "film_ai0.12_00031.tif", "S3_0.4deg_0005.cbf",  # angles are the incidence angle's (User Manual 4.1)
    "PbI2_10mM_0001.tif", "QD_50uM_0001.tif", "dye_100nM_0001.tif", "film_8KEV.tif",  # concentrations, upper case
])
def test_a_name_without_a_number_written_with_its_unit_gives_nothing(name: str) -> None:
    assert name_values(name) == {}


def _series(names) -> SimpleNamespace:
    rows = len(names)
    facts = tuple(SimpleNamespace(source=f"/data/{name}") for name in names)
    return SimpleNamespace(rows=rows, facts=facts, refs=(), numbers=tuple(range(1, rows + 1)), built_with={})


def test_a_map_offers_a_quantity_of_most_of_its_names_that_changes() -> None:
    names = [f"film_T{25 + 5 * row}C_1s_{row:05d}.tif" for row in range(6)] + ["dark_00006.tif", "dark_00007.tif"]
    found = name_quantities(_series(names))
    assert [quantity.name for quantity in found] == ["Temperature (°C)"]  # (the exposure is the same in every name)
    temperature = found[0]
    assert temperature.values[:6] == pytest.approx([25, 30, 35, 40, 45, 50]) and np.isnan(temperature.values[6:]).all()
    assert temperature.named == 6 and temperature.example == ("film_T25C_1s_00000.tif", "T25C", 25.0)
    record = temperature.record()
    assert record["from"] == "the file names" and record["example"] == "film_T25C_1s_00000.tif: T25C = 25 °C"
    assert record["values"][-1] is None and record["named"] == 6
    quantity = temperature.quantity((1, 2, 3, 4, 5, 6, 7, 8))
    assert quantity.name == "Temperature (°C)" and quantity.unit == "°C" and quantity.direction == 1
    assert quantity.matched.matched == 6 and quantity.matched.untimed == 2
    # Fewer than half of the rows: not offered; a sample name that does not change: not offered either.
    assert LEAST_SHARE == 0.5
    assert name_quantities(_series(names[:3] + ["dark.tif"] * 4)) == ()
    assert name_quantities(_series([f"Au_5nm_{row:04d}.tif" for row in range(5)])) == ()
    assert name_quantities(_series(["film_T25C.tif"])) == ()


# -- in the Series tab -------------------------------------------------------------------------------------------

ROWS = 6
STEPS = [30.0 + 20.0 * row for row in range(ROWS)]


@pytest.fixture
def page(tmp_path: Path):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository

    _app()
    paths = [_save_edf(tmp_path / f"film_T{temperature:g}C_{index:05d}.edf",
                       _ring_frame(40.0 * index, seed=index).astype(np.int32), {"count_time": "1"})
             for index, temperature in enumerate(STEPS)]
    profile = InstrumentProfile("synthetic", DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1],
                                                              WAVELENGTH, 0.2), None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.resize(1600, 1000)
    page.show()
    page.set_mode_choice("giwaxs")
    page.add_paths([str(path) for path in paths])
    page.tasks.wait(60)
    page.show_right("series")
    _app().processEvents()
    yield page
    page.dispose()
    time.sleep(0.05)


def _build(page) -> None:
    page.series_build_button.click()
    _wait(page, lambda: page._series_map is not None and page._series_map.rows == ROWS and not page.batch_running())
    _app().processEvents()


def test_the_temperature_of_the_names_is_a_choice_of_the_frame_axis(page, tmp_path: Path) -> None:
    from src.gimap.app.presentation.i18n import apply_language

    _build(page)
    series = page._series_map
    combo = page.series_axis_combo
    index = combo.findData(f"{NAME_PREFIX}Temperature (°C)")
    assert index >= 0 and combo.itemText(index) == "Temperature (°C) · file names"
    assert combo.itemData(index, 3) == "From the file names, as in film_T30C_00000.edf → 30 °C"  # (Qt.ToolTipRole)
    assert combo.currentData() == "frame"  # (offered, not chosen)
    combo.setCurrentIndex(index)
    page._series_axis_chosen()
    _app().processEvents()
    assert page._series_axis_values(series) == pytest.approx(STEPS)
    assert page.series_map_view.plot.getAxis("left").labelText == "Temperature (°C)"
    assert page.series_trace_plot.plot.getAxis("bottom").labelText == "Temperature (°C)"
    assert page.series_clock_label.text() == ("Temperature (°C) from the file names: 6 of 6 frames, as in "
                                              "film_T30C_00000.edf → 30 °C")
    assert page.series_log_label.text() == "No log file"
    # The trace's table carries the temperature of every frame; the record says where it is from.
    target = page.export_series_trace_table(tmp_path / "trace.csv")
    with open(target, newline="", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    assert any(line.startswith("# frame axis: Temperature (degC) from the file names, 6 of 6 rows (e.g. "
                               "film_T30C_00000.edf: T30C = 30 degC;") for line in lines)  # (headers in ASCII)
    rows = [row for row in csv.reader(lines) if row and not row[0].startswith("#")]
    assert rows[0][-1] == "Temperature (degC)" and float(rows[1][-1]) == pytest.approx(30.0)
    assert series.built_with["name_axis"]["column"] == "Temperature (°C)" and "log" not in series.built_with
    # In Chinese.
    apply_language("zh")
    try:
        page._series_draw_frame_axis(series)
        assert combo.itemText(combo.findData(f"{NAME_PREFIX}Temperature (°C)")) == "温度 (°C) · 文件名"
        assert page.series_clock_label.text().startswith("温度 (°C) 取自文件名：6 帧中有 6 帧")
    finally:
        apply_language("en")
    # Frame numbers again: the exports name no quantity of the names.
    combo.setCurrentIndex(combo.findData("frame"))
    page._series_axis_chosen()
    assert "name_axis" not in series.built_with
    assert page._series_axis_values(series) == pytest.approx(range(1, ROWS + 1))


def test_the_names_quantity_is_offered_before_the_map_and_named_while_frames_are_the_axis(page) -> None:
    combo = page.series_axis_combo
    data = f"{NAME_PREFIX}Temperature (°C)"
    assert page._series_map is None and combo.findData(data) >= 0  # (offered once the frames are listed)
    combo.setCurrentIndex(combo.findData(data))
    page._series_axis_chosen()
    assert page.series_clock_label.text() == ("Temperature (°C) from the file names: 6 of 6 frames, as in "
                                              "film_T30C_00000.edf → 30 °C")
    _build(page)
    assert combo.currentData() == data and page._series_axis_values(page._series_map) == pytest.approx(STEPS)
    # Frame numbers: the names' temperature is named as a choice.
    combo.setCurrentIndex(combo.findData("frame"))
    page._series_axis_chosen()
    assert page.series_clock_label.text().endswith(
        "The file names also give Temperature (°C): choose it under Frame axis.")


def test_the_texts_have_chinese() -> None:
    from src.gimap.app.presentation.i18n.zh_series_map import SERIES_MAP_ZH
    from src.gimap.features.analyze.application import series_names as application
    from src.gimap.features.analyze.presentation.bindings import series_names

    for text in (series_names.NAME_ITEM, series_names.NAME_TIP, series_names.NAME_LINE, series_names.NAME_OFFER):
        assert text in SERIES_MAP_ZH
    for kind in application._KINDS:
        assert kind.name in SERIES_MAP_ZH, kind.name


def test_a_series_whose_names_share_part_of_a_number_is_named_without_it() -> None:
    """film_ai0.06_00001 … film_ai0.50_00010 share “film_ai0.”: the series is film_ai, not film_ai0."""
    from pathlib import Path

    from src.gimap.features.analyze.presentation.bindings.series_stages import series_name

    stems = [f"film_ai{angle:.2f}_{index:05d}" for index, angle in enumerate((0.06, 0.08, 0.1, 0.5), start=1)]
    assert series_name([Path(f"{stem}.tif") for stem in stems], stems) == "film_ai"
    stems = ["sample_T25_00001", "sample_T25_00002"]
    assert series_name([Path(f"{stem}.tif") for stem in stems], stems) == "sample_T25"
