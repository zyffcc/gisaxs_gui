"""Empty frames keep their labels but carry no measured shape into a comparison."""
import csv
import json

import numpy as np
import pytest

from src.gimap.app.presentation.stage_text import odd_reason
from src.gimap.features.compare.bootstrap import create_compare_service
from src.gimap.features.compare.domain import SeriesData, compare
from tests.test_series_stages import Q, _peak, _series


def _sample(name, image, skip=()):
    keep = [i for i in range(len(image)) if i not in skip]
    return SeriesData(name, Q, image[keep], tuple(f"frame_{i:03d}" for i in keep))


@pytest.mark.parametrize("blank", [0.0, np.nan, -1.0])
def test_blank_tail_agrees_with_truncating_the_series_and_keeps_source_labels(tmp_path, blank):
    reference = _sample("reference", _series(seed=2))
    other = _sample("other", _series(seed=3) * 10 ** (np.arange(120)[:, None] / 120 * _peak(1.6)))
    image = 3 * _series(seed=1)
    image[100] *= np.exp(-Q)
    image[-10:] = blank
    skip = (17, 48, 95)
    inputs = [reference, _sample("test", image, skip), other]
    trimmed = compare([reference, _sample("test", image[:-10], skip), other])
    result = compare(inputs)
    np.testing.assert_allclose(result.distance, trimmed.distance, atol=1e-10)
    np.testing.assert_allclose(result.distance, result.distance.T)
    assert np.all(result.distance.diagonal() == 0)
    assert result.groups == (1, 1, 2)
    item = result.results[1]
    assert item.stages.count == 3
    assert [int(inputs[1].labels[i].split("_")[1]) for i in item.stages.boundaries[3]] == pytest.approx([40, 80], abs=3)
    assert np.isnan(item.scores[-10:]).all()
    assert np.isnan(item.stages.level[-10:]).all()
    assert np.all(np.isfinite(item.end_curve))
    assert "positive" in odd_reason(item.odd[-1])
    service = create_compare_service()
    path = service.export_frames_table(inputs, result, tmp_path / "frames.csv")
    odd = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["series"][1]["odd_frames"]
    assert [e["file"] for e in odd] == ["frame_100"] + [f"frame_{i}" for i in range(110, 120)]
    assert odd[0]["frame"] == 98 and all("positive" in e["why"] for e in odd[1:])
    with path.open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(line for line in handle if not line.startswith("#")) if r["series"] == "test"]
    assert len(rows) == 117
    assert all(r["component_1"] == "" and "positive" in r["why"] for r in rows[-10:])


def test_many_blank_frames_do_not_shrink_the_bins_measured_by_the_others():
    # Three of eight frames empty (a project's files moved away): the other frames decide which bins are measured.
    image = 3 * _series(seed=1)[:8]
    image[[1, 4, 5]] = np.nan
    blank = _sample("test", image)
    trimmed = _sample("test", image, skip=(1, 4, 5))
    reference = _sample("reference", _series(seed=2)[:8])
    result, expected = compare([reference, blank]), compare([reference, trimmed])
    assert result.compared.size == expected.compared.size == Q.size
    np.testing.assert_allclose(result.distance, expected.distance, atol=1e-10)
    assert [frame.row for frame in result.results[1].odd if frame.q is None] == [1, 4, 5]


def test_empty_series_cannot_use_other_samples_as_its_end_state():
    # The good sample alone passes the 95% bin coverage rule in the stacked matrix.
    with pytest.raises(ValueError, match="empty has no data"):
        compare([_sample("reference", _series()), _sample("empty", np.zeros((3, len(Q))))])


def test_page_lists_blank_frames_in_both_languages_and_saves_the_plot(tmp_path):
    from tests.test_compare import _close, _idle, _map, _shown_page, _wait
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language

    page = _shown_page()
    try:
        sample = _map(3, rows=120)
        sample.image[:4] = np.nan
        page.add_map(sample, "run")
        _wait(page, lambda: _idle(page))
        assert page.comparison is not None
        assert page._details().count("no finite positive intensity") == 4
        apply_language("zh", [page])
        page.refresh_language()
        assert page._details().count("比较范围内没有有限的正强度值") == 4
        target = tmp_path / "change.png"
        assert page._save_plot(page.change_plot, "change", path=str(target))
        assert target.stat().st_size > 0
    finally:
        apply_language(DEFAULT_LANGUAGE)
        _close(page)


@pytest.mark.parametrize("start", [1, 35, 55, 78, 100])
def test_neighbour_checks_stop_at_gaps_and_keep_partial_curves(start):
    image = _series(seed=1)
    image[start:start + 7] = 0
    image[20, :3] = -1.0  # Some background-subtracted intensities can be negative.
    sample = _sample("test", image)
    result = compare([_sample("reference", _series(seed=2)), sample, _sample("other", _series(seed=3))])
    item = result.results[1]
    assert [frame.row for frame in item.odd] == list(range(start, start + 7))
    assert np.isfinite(item.scores[20]).all()
    np.testing.assert_array_equal(sample.image, image)
    assert np.isfinite(result.distance).all()
    assert item.stages.count == 3
    assert not set(range(start, start + 7)).intersection(item.stages.stage_representatives())


def test_first_and_last_use_actual_frame_numbers_after_exclusions(tmp_path):
    image = _series(seed=3)[:7].copy()
    image[[0, 3, 6]] = np.nan
    inputs = [_sample("A", image), _sample("B", _series(seed=4)[:60])]
    result = compare(inputs, end_frames=3)
    service = create_compare_service()
    for export in (service.export_frames_table, service.export_series_table):
        path = export(inputs, result, tmp_path / "short.csv")
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(line for line in stream if not line.startswith("#")))
        first = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["series"][0]
        assert first["start_frame_numbers"] == [2]  # (3 asked: a fifth of the 4 usable frames, at least one)
        assert first["end_frame_numbers"] == [6]
        assert first["overlap_frame_numbers"] == []
        if export == service.export_frames_table:
            assert [int(r["frame"]) for r in rows if r["series"] == "A" and r["in_start"] == "True"] == [2]
            assert [int(r["frame"]) for r in rows if r["series"] == "A" and r["in_end"] == "True"] == [6]
        else:
            assert rows[0]["start_frame_numbers"] == "2" and rows[0]["end_frame_numbers"] == "6"
            assert rows[0]["group"] == ""  # (groups only for three or more series)
            assert rows[0]["overlap_frame_numbers"] == ""
    np.testing.assert_allclose(result.results[0].end_curve, image[5])
    assert result.results[1].start_frame_numbers == (1, 2, 3) and result.results[1].end_frame_numbers == (58, 59, 60)


def test_short_series_use_a_fifth_of_their_usable_frames_for_each_state(tmp_path):
    """Each state of a series averages a fifth of its usable frames (at least one, at most Start and end): the start
    and the end of a short series, not its two halves, and never a frame of both states."""
    from tests.test_compare import _close, _idle, _map, _shown_page, _wait
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language

    page = _shown_page()
    try:
        sample = _map(2, rows=7)
        sample.image[[0, 3, 6]] = np.nan
        page.add_map(sample, "A")
        page.add_map(_map(1, rows=60), "B")
        _wait(page, lambda: _idle(page))
        assert page.end_spin.value() == 10 and "same frames" not in page.summary_label.text()
        assert "A · 2 → 6" in page.window_frames.text() and "B · 1–10 → 51–60" in page.window_frames.text()
        assert "same frames" not in page.window_warning.text() and "overlap" not in page.window_warning.text()
        page.end_spin.setValue(3)
        _wait(page, lambda: _idle(page))
        assert "A · 2 → 6" in page.window_frames.text() and "B · 1–3 → 58–60" in page.window_frames.text()
        assert page.results_table.item(0, 1).text() == "—"  # (groups only for three or more series)
        apply_language("zh", [page])
        page.refresh_language()
        assert "2 → 6" in page.window_frames.text() and "重叠" not in page.summary_label.text()
        page.shape_check.setChecked(False)
        _wait(page, lambda: _idle(page))
        project = tmp_path / "sample.gimap"
        state = json.loads(json.dumps(page.project_state(project)))
        page.clear_all()
        page.end_spin.setValue(10)
        page.shape_check.setChecked(True)
        page.apply_project_state(state, project)
        _wait(page, lambda: _idle(page) and page.comparison is not None)
        assert page.comparison.end_frames == 3 and not page.comparison.shape_only
        assert "B · 1–3 → 58–60" in page.window_frames.text()
    finally:
        apply_language(DEFAULT_LANGUAGE)
        _close(page)


def test_single_usable_frame_cannot_be_split():
    from tests.test_compare import _close, _idle, _map, _shown_page, _wait

    page = _shown_page()
    try:
        sample = _map(2, rows=3)
        sample.image[:2] = np.nan
        page.add_map(sample, "A")
        page.add_map(_map(1), "B")
        _wait(page, lambda: _idle(page))
        assert "two usable frames" in page.window_warning.text()
        assert "3 → 3" in page.window_frames.text()
        page.end_spin.setValue(1)
        _wait(page, lambda: _idle(page))
        assert "Last usable frame" in page.end_plot.title_label.text()
    finally:
        _close(page)
