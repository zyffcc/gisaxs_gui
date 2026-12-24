"""A batch fit is a function of what the Series map's frame axis counts (a temperature in the file names, a logged
quantity, the time): its table carries that column and its plot is drawn against it; frames that are not rows of
the map leave the cell blank and the plot on frame numbers. The Parameter trend saves as a figure or a table."""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.batch_fit import FitTable
from src.gimap.features.analyze.application.series_map import frame_axis, frame_key
from tests.test_series_names import NAME_PREFIX, STEPS, _build, page  # noqa: F401  (the fixture)
from tests.test_series_map import _app, _wait


class _Writer:
    def write_table(self, path, lines, columns, rows):
        self.lines, self.columns, self.rows = list(lines), list(columns), [list(row) for row in rows]
        return Path(path)


def _axis(values: dict):
    return SimpleNamespace(column="Temperature (degC)", line="Temperature (degC) from the file names", values=values)


def test_a_fit_table_carries_the_frame_axis_and_its_trend_is_drawn_against_it() -> None:
    table = FitTable("orientation")
    for number, temperature in enumerate((30.0, 50.0, 70.0), 1):
        table.add({"frame": f"f{number}", "f measured": 0.1 * number, "note": ""}, number, (f"/d/f{number}.tif", 0))
    table.axis = _axis({frame_key(f"/d/f{n}.tif", 0): t for n, t in ((1, 30.0), (2, 50.0), (3, 70.0))})
    writer = _Writer()
    table.write(writer, Path("t.csv"), ["comment"])
    assert writer.columns[:3] == ["frame", "frame number", "Temperature (degC)"] and writer.columns[-1] == "note"
    assert [row[2] for row in writer.rows] == [30.0, 50.0, 70.0]
    assert any(line.startswith("Temperature (degC): the frame axis of the Series map (Temperature (degC) from the "
                               "file names)") for line in writer.lines)
    assert table.x_label() == "Temperature (degC)"
    (name, x, values, _errors), = table.trend("f measured")
    assert list(x) == [30.0, 50.0, 70.0] and values == pytest.approx([0.1, 0.2, 0.3])


def test_a_frame_outside_the_map_leaves_its_cell_blank_and_the_trend_on_frame_numbers() -> None:
    table = FitTable("orientation")
    table.add({"frame": "a", "f measured": 0.2}, 1, ("/d/a.tif", 0))
    table.add({"frame": "b", "f measured": 0.3}, 2, ("/d/b.tif", 0))
    table.axis = _axis({frame_key("/d/a.tif", 0): 30.0})
    writer = _Writer()
    table.write(writer, Path("t.csv"))
    assert [row[2] for row in writer.rows] == [30.0, ""]
    assert table.x_label() == "" and list(table.trend("f measured")[0][1]) == [1.0, 2.0]
    table.axis = None  # no axis: the table as before
    table.write(writer, Path("t.csv"))
    assert writer.columns == ["frame", "frame number", "f measured"]


def test_a_depth_scan_without_a_map_axis_is_drawn_against_the_incidence_angle() -> None:
    from src.gimap.features.analyze.application.batch_fit import INCIDENCE_COLUMN, incidence_axis

    def table_of(angles):
        table = FitTable("orientation")
        for number, _angle in enumerate(angles, 1):
            table.add({"frame": f"f{number}", "f measured": 0.1 * number, "note": ""}, number, (f"/d/f{number}.tif", 0))
        return table, {frame_key(f"/d/f{n}.tif", 0): angle for n, angle in enumerate(angles, 1)}

    table, incidence = table_of((0.08, 0.10, 0.15, 0.30))
    table.axis = incidence_axis(table, incidence)
    writer = _Writer()
    table.write(writer, Path("t.csv"), [])
    assert table.x_label() == INCIDENCE_COLUMN and list(table.trend_x()) == [0.08, 0.10, 0.15, 0.30]
    assert writer.columns[:3] == ["frame", "frame number", INCIDENCE_COLUMN]
    assert any(line.startswith(f"{INCIDENCE_COLUMN}: the incidence angle of each frame") for line in writer.lines)
    assert not any("Series map" in line for line in writer.lines)
    for angles in ((0.1, 0.1, 0.1), (0.1, 0.2), (0.1, 0.3, 0.1, 0.3), (0.1, 0.2, 0.3, 0.3, 0.15)):
        table, incidence = table_of(angles)  # one angle, two, switching back and forth: frames stay the x
        assert incidence_axis(table, incidence) is None
    table, incidence = table_of((0.1, 0.2, 0.3))
    incidence[frame_key("/d/f2.tif", 0)] = None  # (a frame without αi)
    assert incidence_axis(table, incidence) is None


def test_the_axis_of_a_map_names_the_quantity_on_it() -> None:
    built = {"name_axis": {"column": "Temperature (°C)", "unit": "°C", "named": 2, "rows": 2},
             "log": {"column": "T_sample", "unit": "K", "file": "run.fio", "matched": 2, "rows": 2}}
    series = SimpleNamespace(refs=((Path("/d/a.tif"), 0), (Path("/d/b.tif"), 3)), time_from="header", built_with=built)
    axis = frame_axis(series, [30.0, 50.0], source="name_axis")
    assert axis.column == "Temperature (°C)" and axis.line == "from the file names, 2 of 2 rows"
    assert axis.values == {frame_key(Path("/d/a.tif"), 0): 30.0, frame_key(Path("/d/b.tif"), 3): 50.0}  # (Paths: on Windows \d\a.tif)
    logged = frame_axis(series, [300.0, 320.0], source="log")  # the log's column, not the names' (both recorded)
    assert logged.column == "T_sample (K)" and logged.line == "logged in run.fio, 2 of 2 rows"
    assert frame_axis(series, [np.nan, np.nan], source="name_axis") is None
    assert frame_axis(series, [30.0, 50.0], source="depth_axis") is None  # (no such record)
    assert frame_axis(SimpleNamespace(refs=(), built_with={}), [], source="time") is None
    assert frame_axis(series, [0.0, 12.5], source="time").column == "time (s)"


def test_a_batch_fit_on_a_map_of_temperatures_is_written_and_drawn_against_them(page, tmp_path: Path) -> None:  # noqa: F811
    from src.gimap.features.analyze.application import FIT_ORIENTATION, BatchChoices
    from src.gimap.features.analyze.application.batch_orientation import OrientationSetup

    _build(page)
    combo = page.series_axis_combo
    combo.setCurrentIndex(combo.findData(f"{NAME_PREFIX}Temperature (°C)"))
    page._series_axis_chosen()
    _app().processEvents()
    page.view_model.orientation_setup = OrientationSetup((1.04, 1.16))
    page.view_model.set_chi_window(1.04, 1.16)
    target = tmp_path / "out"
    page.run_batch(target, BatchChoices(tables=False, fit=FIT_ORIENTATION), stem="film")
    _wait(page, lambda: not page.batch_running() and (target / "README.txt").exists(), timeout_s=300.0)
    with open(target / "film_orientation_fits.csv", newline="", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    assert "# Temperature (degC): the frame axis of the Series map (from the file names, 6 of 6 rows); blank: the " \
           "frame is not a row of the map" in lines
    rows = [row for row in csv.reader(lines) if row and not row[0].startswith("#")]
    assert rows[0][:3] == ["frame", "frame number", "Temperature (degC)"]
    assert [float(row[2]) for row in rows[1:]] == pytest.approx(STEPS)
    # The Parameter trend: against the temperature on screen, and saved as a table of it.
    _wait(page, lambda: page.series_fit_parameter.count() > 0)
    page.series_fit_parameter.setCurrentIndex(page.series_fit_parameter.findData("rDoC"))
    assert page.series_fit_trend_plot.plot.getAxis("bottom").labelText == "Temperature (°C)"
    saved = page.save_series_fit_trend(tmp_path / "trend.csv")
    with open(saved, newline="", encoding="utf-8") as handle:
        table = [row for row in csv.reader(handle) if row and not row[0].startswith("#")]
    assert table[0] == ["frame", "frame number", "Temperature (degC)", "rDoC", "rDoC err"]
    assert [float(row[2]) for row in table[1:]] == pytest.approx(STEPS)
    assert page.series_fit_trend_plot.save_button is not None
    page.series_fit_parameter.setCurrentIndex(page.series_fit_parameter.findData("f measured"))
    if page.series_fit_parameter.currentData() == "f measured":  # (an isotropic ring may give no f)
        with open(page.save_series_fit_trend(tmp_path / "f.csv"), newline="", encoding="utf-8") as handle:
            header = next(row for row in csv.reader(handle) if row and not row[0].startswith("#"))
        assert header[3:] == ["f measured", "f measured err", "f sys low", "f sys high"]


def test_the_texts_have_chinese() -> None:
    from src.gimap.app.presentation.i18n import translate

    assert translate("Save the Parameter Trend", "zh") != "Save the Parameter Trend"
