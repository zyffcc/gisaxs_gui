"""An explicitly unmeasured peak interval cannot be evidence for a difference between two samples."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.compare.bootstrap import create_compare_service
from src.gimap.features.compare.domain import SeriesData, compare, on_grid

X = np.arange(401) / 2000 + .01
Y = 18 + 20 * np.exp(-((X - .155) / .003)**2)
GAP = slice(282, 299)


def _series(name, rows=8):
    return SeriesData(name, X, np.tile(Y, (rows, 1)), tuple(str(i) for i in range(rows)))


@pytest.mark.parametrize("large", [False, True])
def test_an_absent_peak_interval_does_not_count_even_if_the_other_sample_supplies_95_percent(tmp_path, large):
    a, b = _series("A", 200 if large else 8), _series("B")
    b.image[:, GAP] = np.nan
    with pytest.raises(ValueError, match="B has no data"):
        compare([a, b], q_range=(.152, .158))
    r = compare([a, b], q_range=(.145, .165), end_frames=1)
    assert r.distance[0, 1] == pytest.approx(0, abs=1e-8)
    assert r.compared.size == 24 and not np.isin(X[GAP], r.compared).any()
    assert np.isnan(r.results[1].end_curve[GAP]).all()
    np.testing.assert_array_equal(r.results[0].end_curve, Y)
    service = create_compare_service()
    for export in (service.export_series_table, service.export_frames_table):
        p = export([a, b], r, tmp_path / "out.csv")
        assert "17 excluded" in p.read_text(encoding="utf-8")
        record = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        assert record["excluded_x"] == list(X[GAP])
        assert record["compared_points"] == 24
        assert record["x_requested"] == [.145, .165]


def test_loss_of_points_in_one_file_and_resampling_preserve_the_boundary_measurements(tmp_path):
    a = _series("A")
    keep = np.ones(401, bool)
    keep[GAP] = False
    grid, values = X[keep], Y[keep]
    b = SeriesData("B", grid, np.tile(values, (8, 1)), a.labels)
    aligned = on_grid(b, X)
    np.testing.assert_array_equal(aligned[:, keep], a.image[:, keep])
    assert np.isnan(aligned[:, GAP]).all()
    paths = []
    for i, (x, y) in enumerate([(X, Y), (grid, values)]):
        p = tmp_path / f"curve_{i}.dat"
        np.savetxt(p, np.c_[x, y], header="q (A^-1) I")
        paths.append(p)
    sample = create_compare_service().series_from_files(paths)
    np.testing.assert_array_equal(sample.image[1], aligned[0])


def test_blank_intensity_never_takes_the_uncertainty_column(tmp_path):
    paths = []
    for i in range(2):
        p = tmp_path / f"frame{i}.csv"
        p.write_text("q (A^-1),I,sigma\n.1,10,1\n.2,,2\n.3,30,3\n.4,40,4\n", encoding="utf-8")
        paths.append(p)
    s = create_compare_service().series_from_files(paths)
    assert np.isnan(s.image[:, 1]).all()


def test_no_stale_plot_or_export_after_zooming_into_a_missing_peak(tmp_path):
    from tests.test_compare import _close, _idle, _shown_page, _wait

    page = _shown_page()
    try:
        for name in ("A", "B"):
            s = _series(name)
            if name == "B":
                s.image[:, GAP] = np.nan
            page.add_map(s, name)
        _wait(page, lambda: _idle(page) and page.comparison_current())
        assert "17" in page.summary_label.text()
        page.q_low_spin.setValue(.152)
        _wait(page, lambda: _idle(page) and page.comparison_current())
        assert page.q_low_spin.value() == .152
        assert page.comparison.compared.min() > .158
        warning = page.window_warning.text()  # (where, as one run of the grid's points)
        assert "15 points left out, where the series do not all have data (q (Å⁻¹) = 0.152–0.159)" in warning
        page.q_high_spin.setValue(.158)
        _wait(page, lambda: _idle(page))
        assert not page.comparison_current() and "B has no data" in page.failure_reason()
        assert not page.end_plot.figure_state()["curves"]
        assert not page.save_button.isEnabled() and page.save_frames_table(tmp_path / "wrong.csv") is None
        page.whole_range()
        _wait(page, lambda: _idle(page) and page.comparison_current())
        assert page.comparison.compared.size == 384
    finally:
        _close(page)


def test_smooth_log_spacing_is_not_a_missing_segment():
    x = np.geomspace(.0001, 100, 160)
    grid = np.sqrt(x[:-1] * x[1:])
    a = SeriesData("A", x, np.array([3*x + 1, 3*x + 1]), ("1", "2"))
    np.testing.assert_allclose(on_grid(a, grid)[0], 3*grid + 1)


def test_one_missing_value_and_no_extrapolation():
    x = np.arange(5.)
    grid = np.arange(-.5, 5., .5)
    y = [2., 4., np.nan, 3., 1.]
    s = SeriesData("A", x, np.array([y, y]), ("1", "2"))
    np.testing.assert_allclose(on_grid(s, grid)[0], [np.nan, 2, 3, 4, np.nan, np.nan, np.nan, 3, 2, 1, np.nan])


def test_mixed_legacy_delimiters_preserve_the_peak_and_report_the_original_counts(tmp_path):
    service = create_compare_service()
    for name in "AB":
        folder = tmp_path / name
        folder.mkdir()
        for i in range(3):
            lines = ["# columns: q (1/A) I sigma", "; acquisition 10 20", "; 23 seconds"]
            for n, (q, intensity) in enumerate(zip(X, Y)):
                row = f"{q} {intensity} 1"
                if name == "B" and n in range(282, 299):
                    row = f";{q};\t {intensity};1"
                lines.append(row)
            (folder / f"curve_{i}.dat").write_text("\n".join(lines), encoding="utf-8")
    series = [service.series_from_folder(tmp_path / name) for name in "AB"]
    assert [s.image.shape for s in series] == [(3, 401)] * 2
    np.testing.assert_array_equal(series[0].image, series[1].image)
    c = compare(series, q_range=(.152, .158), end_frames=1, shape_only=False)
    assert c.compared.size == 13 and not c.excluded_x
    assert c.distance[0, 1] == pytest.approx(0, abs=1e-8)
    record = service.record(series, c)
    for i, sample in enumerate(record["series"]):
        for row in sample["inputs"]:
            assert row["finite_points"] == 401
            assert row["mixed_separators"] == bool(i)


@pytest.mark.parametrize("ext,other", [("dat", ".3 30 3"), ("dat", ".3,30,3"), ("csv", ".3,30,3")])
def test_an_empty_field_is_not_an_intensity_even_when_the_legacy_reader_can_find_two_numbers(tmp_path, ext, other):
    for i in range(2):
        (tmp_path / f"c{i}.{ext}").write_text(f"q (1/A),I,sigma\n.1,10,1\n.2,,2\n{other}\n.4,40,4\n", encoding="utf-8")
    s = create_compare_service().series_from_folder(tmp_path)
    assert np.isnan(s.image[:, 1]).all()
    assert s.file_points == (3, 3)


def test_semicolon_table_with_decimal_commas_preserves_columns(tmp_path):
    for i in range(2):
        (tmp_path / f"c{i}.csv").write_text("q (1/A);I;sigma\n0,1;10,2;1\n0,2;;2\n0,3;30;3\n0,4;40;4\n", encoding="utf-8")
    s = create_compare_service().series_from_folder(tmp_path)
    np.testing.assert_allclose(s.x, [.1, .2, .3, .4])
    np.testing.assert_allclose(s.image[0], [10.2, np.nan, 30, 40])


def test_compare_shows_source_count_before_resampling_and_flags_mixed_delimiters(tmp_path):
    from src.gimap.app.presentation.i18n import apply_language
    from tests.test_compare import _close, _idle, _shown_page, _wait

    page = _shown_page()
    try:
        for i in range(5):
            lines = ["# q (1/A) I", "; comment 2 3"]
            for j in range(1, 21):
                row = f";{j};\t {i+j}" if j == 10 else f"{j} {i+j}"
                lines.append(f"{j} nan" if j == 6 and i == 2 else row)
            (tmp_path / f"curve{i}.dat").write_text("\n".join(lines), encoding="utf-8")
        page.add_series(page.service.series_from_folder(tmp_path))
        _wait(page, lambda: _idle(page) and page.comparison_current())
        assert "19–20 input points per frame" in page.window_frames.text()
        assert "Mixed separators" in page.summary_label.text()
        apply_language("zh")
        page.refresh_language()
        assert "19–20" in page.window_frames.text() and "混合分隔符" in page.summary_label.text()
    finally:
        apply_language("en")
        _close(page)


def test_end_difference_uses_no_sigma_weights_and_is_not_a_significance_test(tmp_path):
    from tests.test_compare import _close, _idle, _shown_page, _wait
    page = _shown_page()
    try:
        for i, name in enumerate("AB"):
            folder = tmp_path / name
            folder.mkdir()
            extra = 1.2 * i * np.exp(-((X - .155) / .003)**2)
            for frame in range(3):
                sigma = np.where(np.abs(X - .155) < .002, 5 + frame, 1)
                np.savetxt(folder / f"curve{frame}.dat", np.c_[X, Y + extra, sigma], header="q (1/A) I sigma")
            page.add_series(page.service.series_from_folder(folder))
        page.end_spin.setValue(1)
        page.shape_check.setChecked(False)
        page.q_low_spin.setValue(.152)
        page.q_high_spin.setValue(.158)
        _wait(page, lambda: _idle(page) and page.comparison_current())
        use = (X >= .152) & (X <= .158)
        rms = np.sqrt(np.mean(np.log10((Y + extra)[use] / Y[use])**2))
        assert page.comparison.distance[0, 1] == pytest.approx((10**rms - 1)*100)
        assert "significance" in page.summary_label.text() and "σ" in page.summary_label.text()
        for export in (page.save_frames_table, page.save_series_table):
            path = export(tmp_path / "audit.csv")
            assert "no statistical significance test" in path.read_text(encoding="utf-8")
            record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            assert record["uncertainty_weighted"] is False
            assert record["significance_test"] is False
        assert "no statistical significance test" in page._end_description()
    finally:
        _close(page)


def _short_gap_files(tmp_path, *, last_half=False):
    items = []
    for name in "AB":
        folder = tmp_path / name
        folder.mkdir()
        for row in range(8):
            data = np.column_stack((X, Y))
            if name == "B" and (not last_half or row >= 4):
                data = np.delete(data, np.s_[288:293], axis=0)
            np.savetxt(folder / f"curve{row}.dat", data, header="q (1/A) I", fmt="%.9g")
        items.append(create_compare_service().series_from_folder(folder))
    return items


@pytest.mark.parametrize("last_half", [False, True])
def test_shorter_sampling_is_interpolated_onto_the_first_series_grid(tmp_path, last_half):
    a, b = _short_gap_files(tmp_path, last_half=last_half)
    service = create_compare_service()
    result = compare([a, b], q_range=(.152, .158), end_frames=1, shape_only=False)
    assert result.compared.size == 13 and not result.excluded_x
    assert result.distance[0, 1] == pytest.approx(6.27328)
    for export in (service.export_series_table, service.export_frames_table):
        path = export([a, b], result, tmp_path / f"{export.__name__}.csv")
        record = json.loads(path.with_suffix(".json").read_bytes())
        assert "reference_grid_series" not in record and "end_sampling" not in record["series"][0]
    reverse = compare([b, a], q_range=(.152, .158), end_frames=1, shape_only=False)
    if last_half:
        assert reverse.compared.size == 13
    else:
        assert reverse.distance[0, 1] == 0 and reverse.compared.size == 8


def test_explicitly_missing_points_are_excluded_but_coarser_sampling_is_not():
    a = _series("A")
    half = SeriesData("half", X[::2], a.image[:, ::2], a.labels)
    assert not compare([a, half], q_range=(.152, .158), end_frames=1).excluded_x
    empty = _series("blank")
    empty.image[:, 288:293] = np.nan
    assert len(compare([a, empty], q_range=(.152, .158)).excluded_x) == 5


def test_the_end_state_uses_the_frames_actually_kept(tmp_path):
    a, b = _short_gap_files(tmp_path)
    for path in sorted((tmp_path / "B").glob("*.dat"))[:-1]:
        np.savetxt(path, np.c_[X, Y], header="q (1/A) I", fmt="%.9g")
    b = create_compare_service().series_from_folder(tmp_path / "B")
    result = compare([a, b], q_range=(.152, .158), end_frames=1)
    assert result.results[1].end_frame_numbers == (7,)
    assert result.results[1].odd[0].row == 7
    assert result.distance[0, 1] == pytest.approx(0)


def test_a_second_export_gets_a_number_while_the_table_or_its_record_is_there(tmp_path):
    from tests.test_compare import _close, _idle, _shown_page, _wait

    page = _shown_page()
    try:
        for item in _short_gap_files(tmp_path):
            page.add_series(item)
        _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current())
        first = page.save_series_table(tmp_path / "compare_series.csv")
        second = Path(page._suggest_export("compare_series.csv"))
        assert second == tmp_path / "compare_series_2.csv"
        first.unlink()
        assert Path(page._suggest_export("compare_series.csv")) == second  # its JSON record is still there
    finally:
        _close(page)
