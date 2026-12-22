"""Batch Export ▸ Numbers without a model: d⊥, 2π/q* and the Yoneda band of every GISAXS frame, one row per frame
(``application/batch_gisaxs_numbers.py``). Invented film frames of growing thickness for the numbers; the three
public P03 frames of the repository for the batch itself (its table, figure, record, README, Series ▸ Results and
the dialog)."""

from __future__ import annotations

import csv
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application import FIT_NUMBERS, BatchChoices, FitTable
from src.gimap.features.analyze.application.batch_gisaxs_numbers import (
    MIN_SPAN,
    NOT_GISAXS,
    NUMBER_KEYS,
    found_numbers,
    numbers_comments,
    numbers_end_text_values,
    numbers_panels,
    numbers_plot_text,
    numbers_row,
    numbers_state,
    row_lines,
)
from tests.test_analyze_workspace import requires_data
from tests.test_batch_halves import _batch, _close, _dialog, cbf_page  # noqa: F401 (a fixture)
from tests.test_gisaxs_model_free import _film_frame


def _analysis(thickness_nm: float, given: bool):
    from src.gimap.features.analyze.domain import reduce_gisaxs, valid_pixels

    image, geometry = _film_frame(thickness_nm, given=given)
    return SimpleNamespace(reduction=reduce_gisaxs(image, valid_pixels(image), geometry), path=f"film_{thickness_nm:.0f}.tif",
                           frame_index=0, geometry=geometry, incidence_preview=False, incidence_measurement=None)


@pytest.mark.parametrize("given", [True, False])
def test_each_frame_of_a_growing_film_gives_its_thickness_and_in_plane_length(given) -> None:
    table = FitTable(FIT_NUMBERS)
    found = []
    for number, thickness in enumerate((40.0, 60.0, 80.0), start=1):
        result = numbers_row(_analysis(thickness, given), f"film {number}")
        table.add(result["row"], number)
        found.append(result)
    rows = [result["row"] for result in found]
    for row, thickness in zip(rows, (40.0, 60.0, 80.0)):
        assert row["alpha_i (deg)"] == pytest.approx(0.4)
        assert row["2pi/q* (nm)"] == pytest.approx(2 * math.pi / 0.030 / 10, rel=0.03)
        assert row["2pi/q* kind"] == "broad_maximum" and math.isnan(row["2pi/q* err"])  # no ± for a broad peak
        if given:  # one value, with the αc it was read at and how much it moves with αc
            assert row["d_perp (nm)"] == pytest.approx(thickness, rel=0.01) and row["d_perp err"] > 0
            assert row["film ac (deg)"] == pytest.approx(0.15) and row["d_perp drop per +0.01 deg ac (nm)"] > 0
            assert math.isnan(row["d_perp low (nm)"]) and math.isnan(row["d_perp high (nm)"])
        else:  # a range that holds the truth, and no single value
            assert math.isnan(row["d_perp (nm)"]) and math.isnan(row["film ac (deg)"])
            assert row["d_perp low (nm)"] - 2 * row["d_perp low err"] <= thickness
            assert thickness <= row["d_perp high (nm)"] + 2 * row["d_perp high err"]
            assert row["ac for d_perp low (deg)"] > 0
        assert row["fringes"] >= 3
        assert "2pi/q*: " in row["note"]  # a broad peak needs a look: said in the note
    summaries = [result["summary"] for result in found]
    assert [summary["d_perp"] for summary in summaries] == ["value" if given else "range"] * 3
    assert all(summary["state"] == "ok" and isinstance(summary["fringes"]["extrema"], int) for summary in summaries)
    angles, intensity = found[0]["vertical"]
    assert len(angles) == len(intensity) > 50  # the vertical cut against αf, for Series ▸ Results
    # the figure: d⊥ (a value, or the two ends of the range) and 2π/q* against frame, with their 1σ where they have one
    panels = {panel[0]: panel[1:] for panel in numbers_panels(table)}
    if given:
        name, x, values, errors = panels["d⊥ (nm)"][0][0]
        assert list(x) == [1, 2, 3] and np.all(np.diff(values) > 15) and np.all(errors > 0)
    else:  # the two ends, each with its bars: no line between them reads as a measurement
        (upper_name, x, upper, upper_err), (lower_name, _x, lower, lower_err) = panels["d⊥ range (nm)"][0]
        assert np.all(lower < upper) and np.all(upper_err > 0) and np.all(lower_err > 0)
        assert "αc = 0" in upper_name and "lower end" in lower_name
    curves, options = panels["≈ 2π/q* (nm), no error"]  # a broad peak: no bars, an axis at least ±5 % wide
    assert options == {"min_span": MIN_SPAN}
    assert all(found_numbers(row) for row in rows)
    assert all(list(row)[1:len(NUMBER_KEYS) + 1] == list(NUMBER_KEYS) for row in rows)  # the same columns every time
    comments = numbers_comments(rows)
    assert "alpha_i: 0.4 deg in every frame" in comments
    assert any(line.startswith("film ac: 0.15 deg") for line in comments) is given
    assert any("d_perp is a range" in line for line in comments) is not given


def test_a_row_below_the_horizon_puts_the_frame_to_be_checked_everywhere_it_is_counted() -> None:
    from src.gimap.features.analyze.application import batch_gisaxs_numbers as numbers

    analysis = _analysis(60.0, True)
    report = numbers.gisaxs_model_free_report(analysis)
    below = replace(report, yoneda={"found": True, "alpha_f_deg": -0.08, "alpha_f_error_deg": 0.001})
    original = numbers.gisaxs_model_free_report
    try:
        numbers.gisaxs_model_free_report = lambda _analysis: below
        found = numbers.numbers_row(analysis, "low")
    finally:
        numbers.gisaxs_model_free_report = original
    assert math.isnan(found["row"]["Yoneda alpha_f (deg)"]) and found["summary"]["below_horizon"] is True
    assert "alpha_i or the beam centre is likely off" in found["row"]["note"]
    frames = [found["summary"], {**found["summary"], "below_horizon": False}]
    assert numbers_end_text_values(frames)["below"] == 1
    assert any(line.startswith("CHECK: in 1 of 2 frames") for line in numbers_comments([found["row"]] * 2, frames))
    assert not found_numbers({"frame": "b", "2pi/q* (nm)": math.nan, "d_perp (nm)": math.nan})
    # the state: to check first, also where the frame gave nothing else
    assert numbers_state({"below_horizon": True, "2pi/q* (nm)": math.nan}) == "Check geometry"
    assert numbers_state({"2pi/q* (nm)": 12.0}) == "Done" and numbers_state({"2pi/q* (nm)": math.nan}) == "No numbers"


def test_a_next_step_follows_its_row_after_a_stop_of_its_language() -> None:
    from src.gimap.features.analyze.application.model_free import CHECK, Row

    row = Row("yoneda", "Yoneda band", CHECK, "at αf = {angle}°", {"angle": "-0.08"}, next="Check αi.")
    assert row_lines([row]) == ["Yoneda band: at αf = -0.08°. Check αi."]
    chinese = {"Yoneda band": "Yoneda 带", "at αf = {angle}°": "在 αf = {angle}°", "Check αi.": "αi 请检查。"}
    assert row_lines([row], lambda text: chinese.get(text, text)) == ["Yoneda 带: 在 αf = -0.08°。αi 请检查。"]


def test_a_cut_without_fringes_gives_zero_fringes_a_result_not_a_failure() -> None:
    from src.gimap.features.analyze.application.batch_gisaxs_numbers import _thickness
    from src.gimap.features.analyze.domain.film_fringes import NO_FRINGES

    columns, state = _thickness(SimpleNamespace(ok=False, reason=NO_FRINGES), None)
    assert columns == {"fringes": 0} and state == "none"
    assert _thickness(SimpleNamespace(ok=False, reason="other"), None) == ({}, "not determined")


def test_a_frame_whose_band_has_no_exit_angle_is_counted_without_one() -> None:
    from src.gimap.features.analyze.application import batch_gisaxs_numbers as numbers

    analysis = _analysis(60.0, True)
    report = numbers.gisaxs_model_free_report(analysis)
    odd = replace(report, yoneda={"found": True, "alpha_f_deg": None})
    original = numbers.gisaxs_model_free_report
    try:
        numbers.gisaxs_model_free_report = lambda _analysis: odd
        found = numbers.numbers_row(analysis, "odd")
    finally:
        numbers.gisaxs_model_free_report = original
    assert math.isnan(found["row"]["Yoneda alpha_f (deg)"]) and found["summary"]["yoneda"] is False


def test_a_frame_that_is_not_gisaxs_says_so_and_gives_no_numbers() -> None:
    from src.gimap.features.analyze.domain.models import GIWAXS, Reduction

    analysis = SimpleNamespace(reduction=Reduction(GIWAXS, ()), geometry=SimpleNamespace(), path="ring.tif",
                               frame_index=0, incidence_preview=False, incidence_measurement=None)
    found = numbers_row(analysis, "ring")
    assert found["row"] == {"frame": "ring", "note": NOT_GISAXS} and found["summary"]["state"] == "failed"


def test_the_dialog_offers_the_numbers_for_gisaxs_only_and_names_their_files() -> None:
    gisaxs = _dialog(choices=BatchChoices(fit=FIT_NUMBERS, fit_curves=True))
    giwaxs = _dialog(gisaxs=False, choices=BatchChoices(fit=FIT_NUMBERS))
    try:
        assert not gisaxs.fit_numbers_radio.isHidden() and gisaxs.fit_numbers_radio.isChecked()
        choices = gisaxs.choices()
        assert choices.fit == FIT_NUMBERS and not choices.writes_fit_curves  # nothing is fitted: no curve per frame
        assert gisaxs.fit_curves_check.isHidden() and "d⊥ from the fringes" in gisaxs.fit_targets_label.text()
        assert "run_gisaxs_numbers.csv" in gisaxs.fit_file_label.text()
        assert giwaxs.fit_numbers_radio.isHidden() and giwaxs.choices().fit == "none"  # a GIWAXS frame has no cuts
        assert gisaxs.fit_try_label.isHidden()  # no empty line before a try says something
        gisaxs._show_try("Thickness or height d⊥: none", "warning")
        assert not gisaxs.fit_try_label.isHidden()
    finally:
        _close(gisaxs, giwaxs)


@requires_data
def test_the_readme_names_the_panels_drawn_and_the_numbers_no_frame_gave() -> None:
    assert numbers_plot_text(["d⊥ (nm)", "2π/q* (nm)", "Yoneda αf (°)"]) == (
        "d_perp, 2pi/q* and the Yoneda band's exit angle against frame, with 1 sigma bars where they have them")
    text = numbers_plot_text(["≈ 2π/q* (nm), no error"])
    assert text.startswith("2pi/q* (without an error) against frame; no panel")
    assert text.endswith("; no panel for d_perp or the Yoneda band's exit angle: no frame gave a value")


def test_a_gisaxs_batch_writes_the_numbers_of_every_frame(cbf_page, tmp_path) -> None:
    from src.gimap.features.analyze.presentation.bindings.batch_export import fit_summary

    from src.gimap.app.presentation.i18n import apply_language

    page = cbf_page
    page.refresh_language()  # before any batch the first tab is a fit curve's
    assert page.series_fit_tabs.tabText(0) == "Fit curve"
    target = tmp_path / "numbers"
    record = _batch(page, target, BatchChoices(tables=False, fit=FIT_NUMBERS, fit_curves=True))
    lines = (target / "run_gisaxs_numbers.csv").read_text(encoding="utf-8").splitlines()
    header = [line for line in lines if line.startswith("#")]
    assert "numbers without a model of the GISAXS cuts of every frame" in header[0]
    assert any(line.startswith("# alpha_i: ") for line in header) and any("film ac: " in line for line in header)
    rows = list(csv.DictReader(line for line in lines if not line.startswith("#")))
    assert len(rows) == 3 and [row["frame number"] for row in rows] == ["1", "2", "3"]
    assert list(rows[0])[:3] == ["frame", "frame number", "alpha_i (deg)"] and list(rows[0])[-1] == "note"
    assert list(rows[0])[3:3 + len(NUMBER_KEYS) - 1] == list(NUMBER_KEYS[1:])  # the same columns in every batch
    assert all(row["fringes"] == "0" for row in rows)  # no fringes: a result
    assert any(line.startswith("# alpha_i: 0.4 deg in every frame (instrument profile)") for line in header)
    assert any(line.startswith("# CHECK: in 3 of 3 frames") for line in header)  # the test profile's αi is off
    numbers = record["gisaxs_numbers"]
    assert len(numbers["frames"]) == 3 and all(frame["state"] == "ok" for frame in numbers["frames"])
    assert record["fit_failed"] == [] and not (target / "fits").exists()  # nothing fitted, no curve per frame
    readme = (target / "README.txt").read_text(encoding="utf-8")
    assert "run_gisaxs_numbers.csv" in readme and "the numbers without a model of the GISAXS cuts" in readme
    assert "CHECK: in 3 of 3 frames the brightest diffuse row" in readme
    plot_line = next(line for line in readme.splitlines() if line.startswith("run_gisaxs_numbers.png"))
    assert plot_line.endswith("no panel for d_perp or the Yoneda band's exit angle: no frame gave a value")
    status = page.status_text()
    assert "numbers without a model: " in status and "no fringes along the vertical cut in 3" in status
    assert "below the sample horizon in 3: check αi and the beam centre" in status
    # Series ▸ Results lists the frames as done and draws the vertical cut of the one picked
    table = page.series_fit_table
    columns = [table.horizontalHeaderItem(index).text() for index in range(table.columnCount())]
    assert table.rowCount() == 3 and table.item(0, columns.index("State")).text() == "Check geometry"
    assert page.series_fit_plot.plot.getAxis("bottom").labelText == "αf (°)"
    assert page.series_fit_tabs.tabText(0) == "Vertical cut"
    import pyqtgraph as pg

    guides = {item.label.toPlainText(): item.value() for item in page.series_fit_plot.plot.items
              if isinstance(item, pg.InfiniteLine)}  # where the cut is read, so the frame to check shows why
    assert guides["sample horizon"] == 0.0 and guides["brightest row"] <= 0.0  # at or below it: check the geometry
    trend = [page.series_fit_parameter.itemData(index) for index in range(page.series_fit_parameter.count())]
    assert "below_horizon" not in columns + trend and "2pi/q* (nm)" in trend  # a state, not a number to plot
    try:  # and the tab keeps its name for this run in the other language
        apply_language("zh", [page])
        page.refresh_language()
        assert page.series_fit_tabs.tabText(0) == "垂直切线"
        assert table.item(0, columns.index("State")).text() == "检查几何"
    finally:
        apply_language("en", [page])
        page.refresh_language()
    summary = page.series_fit_summary.text()
    assert "3 with numbers · 0 without · 0 failed" in summary and "3 to check" in summary  # nothing fitted
    note = page.series_fit_note.text().splitlines()  # the frame's three rows, as Results ▸ Without a model says them
    assert note[0].startswith("Thickness or height d⊥: ") and note[1].startswith("In-plane length 2π/q*: ≈ ")
    assert "at or below the sample horizon: αi or the beam centre is likely off" in note[2]
    assert note[2].endswith("Check αi and the beam centre (Geometry).")  # with its next step
    # Try on This Frame: the three rows of Results ▸ Without a model
    text, _level = fit_summary(page.view_model.try_fit(page.view_model.state.analysis, BatchChoices(fit=FIT_NUMBERS)),
                               BatchChoices(fit=FIT_NUMBERS))
    assert text.splitlines()[0].startswith("Thickness or height d⊥: ") and len(text.splitlines()) == 3


def test_a_peak_beyond_the_end_of_the_cut_is_a_bound_in_the_note_not_a_length_in_the_column() -> None:
    """A cut that rises to its end (PM 8.4): ``2pi/q* kind`` is ``beyond_end``, the length column stays blank so that
    no trend draws a bound as a value, the note gives the bound, and the frame is not counted as giving 2π/q*."""
    from src.gimap.features.analyze.application import batch_gisaxs_numbers as numbers
    from src.gimap.features.analyze.application.gisaxs_model_free import _in_plane_row
    from src.gimap.shared.cut_spacing import CutSpacing

    analysis = _analysis(60.0, True)
    report = numbers.gisaxs_model_free_report(analysis)
    beyond = CutSpacing(None, None, (), "both", "", 0.0025, (0.02, 0.0545, 0.06, 40.0))
    rows = list(report.rows)
    rows[1] = _in_plane_row(beyond)
    odd = replace(report, spacing=beyond, rows=tuple(rows))
    original = numbers.gisaxs_model_free_report
    try:
        numbers.gisaxs_model_free_report = lambda _analysis: odd
        found = numbers.numbers_row(analysis, "beyond")
    finally:
        numbers.gisaxs_model_free_report = original
    row = found["row"]
    assert row["2pi/q* kind"] == "beyond_end" and math.isnan(row["2pi/q* (nm)"])
    assert "so 2π/q* is at most 11.5 nm" in row["note"]
    assert numbers.numbers_end_text_values([found["summary"]])["in_plane"] == 0
