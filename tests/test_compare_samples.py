"""Compare ▸ Add ▸ Samples (One Curve per File)…: curve files of different samples, one curve each, compared with each
other — what the page shows for them, the notes the percentages rest on, Offset Curves, Save All and a project."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.compare.bootstrap import create_compare_service
from tests.test_compare import Q, _close, _idle, _run, _shown_page, _wait, _write_curves


def _sphere(radius_nm: float, q=Q) -> np.ndarray:
    """An invented sphere curve (q in Å⁻¹, radius in nm) on a flat background."""
    x = q * radius_nm * 10.0 / 10.0
    return 1e4 * (3 * (np.sin(x) - x * np.cos(x)) / x ** 3) ** 2 + 0.5


def _sample(path: Path, values, *, q=Q, observation=None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# GIMaP Analyze fit input (q in 1/A)"]
    if observation is not None:
        lines.append(f"# observation: {json.dumps(observation, sort_keys=True)}")
    lines.append("# columns: q (Å⁻¹)  I  sigma  pixels")
    lines += [f"{a:.8g} {b:.8g} {np.sqrt(abs(b)):.4g} 10" for a, b in zip(q, values)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_a_sample_is_one_curve_named_after_its_file(tmp_path: Path) -> None:
    from src.gimap.features.compare.application.use_cases import SAMPLE_UNREAD
    from src.gimap.features.compare.presentation.series_input import sample_names

    service = create_compare_service()
    path = _sample(tmp_path / "film_A" / "radial.dat", _sphere(3.0), observation={"background_subtracted": True,
                                                                                   "intensity_unit": "counts_per_pixel"})
    sample = service.series_from_files([path], one_curve=True)
    assert sample.rows == 1 and sample.name == "radial" and sample.image.shape == (1, Q.size)
    assert sample.observation == {"background_subtracted": True, "intensity_unit": "counts_per_pixel"}
    plain = tmp_path / "plain.txt"
    plain.write_text("\n".join(f"{a} {b}" for a, b in zip(Q, _sphere(3.0))), encoding="utf-8")
    assert service.series_from_files([plain], one_curve=True).observation is None  # not a curve Analyze wrote
    broken = tmp_path / "broken.dat"
    broken.write_text("q I\n1 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match=SAMPLE_UNREAD.split("{")[0]):
        service.series_from_files([broken], one_curve=True)
    with pytest.raises(ValueError, match="one curve file"):
        service.series_from_files([path, plain], one_curve=True)
    # Two files of the same name: each with its folder; a name already on the page too.
    paths = [tmp_path / "film_A" / "radial.dat", tmp_path / "film_B" / "radial.dat", tmp_path / "x" / "ref.dat"]
    assert sample_names(paths) == ["film_A / radial", "film_B / radial", "ref"]
    assert sample_names(paths[2:], taken=["ref"]) == ["x / ref"]


def test_samples_alone_show_their_curves_how_far_apart_and_what_that_rests_on(tmp_path: Path, monkeypatch) -> None:
    from src.gimap.features.compare.presentation import page as page_module
    from src.gimap.features.compare.presentation.samples import SAMPLE_COLUMNS

    monkeypatch.setattr(page_module, "show_toast", lambda *args, **kw: None)
    wide = np.linspace(0.05, 6.0, 400)
    paths = [_sample(tmp_path / "A" / "radial.dat", _sphere(3.0), observation={"background_subtracted": True,
                                                                                "alpha_i_deg": 0.15}),
             _sample(tmp_path / "B" / "radial.dat", _sphere(3.1), observation={"alpha_i_deg": 0.4}),
             _sample(tmp_path / "C" / "big.dat", _sphere(5.0, wide), q=wide, observation={})]
    page = _shown_page()
    try:
        page.add_samples([str(path) for path in paths])
        _wait(page, lambda: _idle(page) and not page._reading and page.comparison_current()
              and len(page.comparison.results) == 3)
        assert [item.name for item in page.series] == ["A / radial", "B / radial", "big"]
        assert page.chip.text() == "3 samples" and page.step_rail.detail("series") == "3 samples"
        # What samples have, over the whole side: no change, paths, frames used, Start and end or stages.
        for widget in (page.change_plot, page.paths_plot, page.end_spin, page.end_label, page.details_section,
                       page.distance_combo, page.window_frames):
            assert widget.isHidden(), widget
        assert not page.end_plot.isHidden() and page.end_plot.title_label.text() == "Curves"
        # Not every file states its intensity unit (big says nothing): the axis does not claim one.
        assert page.end_plot.plot.getAxis("left").labelText == "Intensity (as in the files)"
        assert all(page.results_table.isColumnHidden(column) for column in SAMPLE_COLUMNS)
        assert not page.results_table.isHidden()  # two groups: the table gives them
        assert not page.save_frames_action.isVisible() and page.save_end_action.text() == "Curves Plot…"
        summary = page.summary_label.text()
        assert "changed from its start" not in summary and "Start and end" not in summary
        assert "big differs most from the others" in summary or "Group" in summary
        low, high = page.comparison.compared[[0, -1]]
        assert f"Compared on q {low:.4g}–{high:.4g} Å⁻¹, where every curve has data." in summary
        assert "Only part of these curves lies in this range (big: 47 % of its points)" in summary  # (its wide range)
        assert "Background subtracted for A / radial but not for B / radial, big" in summary
        assert "Measured at different incidence angles (A / radial 0.15°, B / radial 0.4°)" in summary
        assert "x % apart" in page.summary_label.toolTip() and "beam stop" in page.summary_label.toolTip()
        # Offset Curves: each curve 10 times above the one before; Copy Data keeps the measured values.
        drawn = [item.yData.copy() for item in page.end_plot._items[:3]]
        page.offset_check.setChecked(True)
        names = [name for name, _x, _y in page.end_plot.copy_source()]
        assert names == ["A / radial", "B / radial", "big"]
        shifted = page.end_plot._items[:3]
        assert shifted[1].yData[0] == pytest.approx(10 * drawn[1][0])
        assert page.end_plot.copy_source()[1][2][0] == pytest.approx(drawn[1][0])
        assert [item.name() for item in shifted] == ["A / radial", "B / radial (× 10)", "big (× 100)"]
        # Save All: the table of every sample and the curves; no frames, changes or paths.
        folder = page.save_all(tmp_path / "out")
        written = sorted(path.name for path in folder.iterdir())
        assert written == ["README.txt", "compare_curves.png", "compare_series.csv", "compare_series.json"]
        readme = (folder / "README.txt").read_text(encoding="utf-8")
        assert readme.splitlines()[2] == "Samples: A / radial, B / radial, big."
        assert "\nCompared range: " in readme  # (the result depends on it)
        table = (folder / "compare_series.csv").read_text(encoding="utf-8")
        assert table.startswith("# GIMaP Compare: samples of one curve each") and "# Compared range: " in table
        assert "Start and end" not in table and "Shared frames" not in table
        record = json.loads((folder / "compare_series.json").read_text(encoding="utf-8"))
        assert record["series"][0]["sample"] is True and record["series"][0]["background_subtracted"] is True
        assert record["series"][0]["alpha_i_deg"] == 0.15 and "alpha_i_deg" not in record["series"][2]
    finally:
        _close(page)


def test_the_intensity_axis_gives_the_unit_every_file_states() -> None:
    from types import SimpleNamespace

    from src.gimap.features.compare.presentation.samples import intensity_label

    def said(unit):
        return SimpleNamespace(observation=None if unit is None else {"intensity_unit": unit})

    assert intensity_label([said("counts_per_pixel")] * 2) == "Intensity (counts/pixel)"
    assert intensity_label([said("counts/(s·pixel)"), said("counts/(s·pixel)")]) == "Intensity (counts/(s·pixel))"
    assert intensity_label([said("counts_per_pixel"), said("counts/(s·pixel)")]) == "Intensity (as in the files)"
    assert intensity_label([said("counts_per_pixel"), said(None)]) == "Intensity (as in the files)"


def test_one_sample_waits_for_another_and_a_mix_keeps_the_series_parts(tmp_path: Path, monkeypatch) -> None:
    from src.gimap.features.compare.presentation import page as page_module

    monkeypatch.setattr(page_module, "show_toast", lambda *args, **kw: None)
    page = _shown_page()
    try:
        page.add_samples([str(_sample(tmp_path / "ref.dat", _run(1, seed=9)[0]))])
        _wait(page, lambda: len(page.series) == 1 and _idle(page) and not page._reading)
        assert page.comparison is None and page.empty_state.title_label.text() == "One curve"
        assert page.chip.text() == "1 sample"
        assert page.step_rail.detail("compare") == "Add another sample"
        _write_curves(tmp_path / "run_A", _run(12, seed=1))
        page.add_folder(tmp_path / "run_A")
        _wait(page, lambda: _idle(page) and not page._reading and page.comparison_current()
              and len(page.comparison.results) == 2)
        # A series and a sample: everything a series has, “—” where the sample has nothing.
        assert not page.change_plot.isHidden() and not page.end_spin.isHidden()
        row = [page.results_table.item(0, column).text() for column in range(page.results_table.columnCount())]
        assert row[0] == "ref" and row[2:] == ["—"] * 5
        summary = page.summary_label.text()
        assert "(curves about x % apart): run_A " in summary and "ref " not in summary.split("x % apart):")[1]
        assert "Start and end use the same frames" not in summary
        assert "Compared on q " in summary
        assert page.chip.text() == "2 series · 13 frames"
    finally:
        _close(page)


def test_a_sample_comes_back_with_its_project(tmp_path: Path, monkeypatch) -> None:
    from src.gimap.features.compare.presentation import page as page_module

    monkeypatch.setattr(page_module, "show_toast", lambda *args, **kw: None)
    paths = [_sample(tmp_path / "a.dat", _sphere(3.0)), _sample(tmp_path / "b.dat", _sphere(3.4))]
    page = _shown_page()
    try:
        page.add_samples([str(path) for path in paths])
        _wait(page, lambda: _idle(page) and not page._reading and page.comparison_current())
        project = tmp_path / "p.gimap"
        state = json.loads(json.dumps(page.project_state(project)))
    finally:
        _close(page)
    page = _shown_page()
    try:
        page.apply_project_state(state, project)
        _wait(page, lambda: _idle(page) and not page._reading and page.comparison_current())
        assert [(item.name, item.rows) for item in page.series] == [("a", 1), ("b", 1)]
        assert page.end_plot.title_label.text() == "Curves"
    finally:
        _close(page)


def test_a_sample_among_series_is_a_level_on_the_change_plot_and_a_point_on_the_paths(tmp_path: Path, monkeypatch) -> None:
    from PyQt5.QtCore import Qt

    from src.gimap.features.compare.presentation import page as page_module
    from src.gimap.features.compare.presentation import time_axis

    monkeypatch.setattr(page_module, "show_toast", lambda *args, **kw: None)
    asked = []
    monkeypatch.setattr(time_axis.QInputDialog, "getDouble",
                        staticmethod(lambda parent, title, text, *args: (asked.append(text), (2.0, True))[1]))
    page = _shown_page()
    try:
        _write_curves(tmp_path / "run_A", _run(12, seed=1))
        _write_curves(tmp_path / "run_B", _run(12, seed=2, extra=1.0))
        page.add_folder(tmp_path / "run_A")
        after = _sample(tmp_path / "after.dat", _run(12, seed=3, extra=1.0)[-1])
        page.add_dropped([tmp_path / "run_B", after])  # a folder and one curve file: a series and a sample
        _wait(page, lambda: _idle(page) and not page._reading and page.comparison_current()
              and len(page.comparison.results) == 3)
        level = next(item for item in page.change_plot._items if item.name() == "after")
        assert level.xData.tolist() == [1.0, 12.0] and level.yData[0] == level.yData[1]
        assert level.opts["pen"].style() == Qt.DashLine
        point = next(item for item in page.paths_plot._items if item.name() == "after")
        assert len(point.xData) == 1 and point.opts["symbol"] == "d"
        page.x_axis_combo.setCurrentIndex(page.x_axis_combo.findData("time"))
        assert len(asked) == 2 and not any("after" in text for text in asked)  # a sample needs no seconds per frame
        level = next(item for item in page.change_plot._items if item.name() == "after")
        assert level.xData.tolist() == [0.0, 22.0]  # across the series, now in seconds
    finally:
        _close(page)


def test_curve_files_of_one_name_dropped_from_their_own_folders_are_samples(tmp_path: Path, monkeypatch) -> None:
    """The same export of four annealing temperatures (``RT/radial.dat``, ``80C/radial.dat``, …) dropped together is
    four samples, said with the menu item that reads them as one series; numbered frames of one folder stay a series."""
    from src.gimap.features.compare.presentation import page as page_module
    from src.gimap.features.compare.presentation.series_input import DROPPED_AS_SAMPLES, dropped_samples

    toasts = []
    monkeypatch.setattr(page_module, "show_toast", lambda *args, **kw: toasts.append(args))
    folders = ("RT", "80C", "120C", "160C")
    paths = [_sample(tmp_path / folder / "radial.dat", _sphere(3.0 + 0.2 * index)) for index, folder in enumerate(folders)]
    frames = [_sample(tmp_path / "series" / f"frame_{index:03d}.dat", _sphere(3.0)) for index in range(3)]
    assert dropped_samples(paths) and not dropped_samples(frames) and not dropped_samples(paths[:1])
    assert not dropped_samples([paths[0], tmp_path / "RT" / "other.dat"])
    page = _shown_page()
    try:
        page.add_dropped(paths)
        _wait(page, lambda: _idle(page) and not page._reading and len(page.series) == 4)
        assert [item.name for item in page.series] == [f"{folder} / radial" for folder in folders]
        assert all(item.rows == 1 for item in page.series)
        said = DROPPED_AS_SAMPLES.format(n=4, name="radial.dat")
        assert any(said in map(str, args) for args in toasts)  # (the comparison's own line follows on the status line)
    finally:
        _close(page)
