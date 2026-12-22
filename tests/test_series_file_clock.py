"""A group of copied files must not create subsecond acquisition times."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from src.gimap.features.analyze.application.series_times import RowTimes, series_times
from src.gimap.features.analyze.domain.series_map import RowFacts


def _facts(stamps, spacing, exposure):
    first = datetime(2026, 1, 1)
    return [RowFacts(number=i+1, source=f"frame{i}.edf", exposure_s=exposure,
                     timestamp=(first + timedelta(seconds=t)).isoformat(),
                     file_time=(first + timedelta(seconds=i * spacing)).isoformat())
            for i, t in enumerate(stamps)]


@pytest.mark.parametrize("stamps,spacing,exposure,source", [
    ([0] * 6, .002, .1, ""),
    ([0] * 6, .1, .1, ""),
    ([0] * 6, .1, None, ""),
    ([0, 0, 0, 1, 1, 1], .002, .1, "timestamps"),
    ([0, 0, 0, 1, 1, 1], .1, .1, "file_times"),
    ([0, 0, 0, 1, 1, 1], .1, .097, "file_times"),
])
def test_file_clock_must_have_independent_support(stamps, spacing, exposure, source):
    rows = _facts(stamps, spacing, exposure)
    for split in (1, 3, 5):
        live = RowTimes(rows[:split])
        live.extend(rows[split:])
        for times, label in (live.times(), series_times(rows)):
            assert label == source
            if label == "timestamps":
                np.testing.assert_array_equal(times, stamps)
            elif label:
                np.testing.assert_allclose(times, np.arange(len(rows)) * spacing, atol=1e-6)
            else:
                assert times is None

def test_copied_times_stay_out_of_series_files_and_reopened_projects(tmp_path):
    import json
    from src.gimap.features.analyze.application.series_map import RowLabel, build_series_map, series_header, series_record
    from src.gimap.features.analyze.presentation.bindings.project import _row_record, _row_from
    x = np.arange(10.)
    rows = []
    for fact in _facts([0] * 6, .002, .1):
        path = tmp_path / fact.source
        label = RowLabel(path.name, timestamp=fact.timestamp, file_time=fact.file_time,
                         exposure_s=fact.exposure_s, incidence_deg=.23)
        rows.append((x, x + 1, "q", label, (path, 0)))
    restored = [_row_from(json.loads(json.dumps(_row_record(row, False)))) for row in rows]
    for items in (rows, restored):
        series = build_series_map(items, "radial")
        assert "No reliable time intervals" in "\n".join(series_header(series))
        saved = series_record(series)
        assert not saved["time_from"] and "acquisition log" in saved["time_check"]
        for row, original in zip(saved["rows"], rows):
            assert row["time_s"] is None and row["file_time"] == original[3].file_time and row["incidence_deg"] == .23


def test_time_chosen_before_first_frame_returns_when_a_clock_becomes_available(tmp_path):
    import h5py
    from tests.test_series_map_display import _page, _context, _profiles, _done, _build, _close, _ring_stack
    page = _page(_context(_profiles()))
    stack = _ring_stack(tmp_path / "stack.h5", 6)
    with h5py.File(stack, "a") as f:
        f.create_dataset("/entry/instrument/detector/count_time", data=np.asarray([100.])).attrs["units"] = "ms"
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(stack)])
        _done(page)
        combo = page.series_axis_combo
        combo.setCurrentIndex(combo.findData("time"))
        combo.activated.emit(combo.currentIndex())
        _build(page, 6)
        assert combo.currentData() == "time"
        assert "frame × exposure" in page.series_clock_label.text()
        assert page.series_trace_plot.plot.getAxis("bottom").labelText == "time (s)"
        np.testing.assert_allclose(page._series_map.times, np.arange(6)*.1)
    finally:
        _close(page)


def test_time_chosen_for_frames_without_a_clock_says_why_the_axis_shows_frames(tmp_path, monkeypatch):
    """Time (s) chosen before the map and refused when the frames carry no time: the line under the axis says so
    and points to a log of the run, instead of the axis quietly going back to frame numbers."""
    from tests.test_series_map_display import _page, _context, _profiles, _done, _build, _close, _ring_stack
    from src.gimap.features.analyze.presentation.series_texts import TIME_UNAVAILABLE
    page = _page(_context(_profiles()))
    stack = _ring_stack(tmp_path / "stack.h5", 6)
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(stack)])
        _done(page)
        combo = page.series_axis_combo
        combo.setCurrentIndex(combo.findData("time"))
        combo.activated.emit(combo.currentIndex())
        _build(page, 6)
        assert page._series_map.times is None and combo.currentData() == "frame"
        assert page.series_clock_label.text() == TIME_UNAVAILABLE and not page.series_clock_label.isHidden()
        assert not combo.model().item(combo.findData("time")).isEnabled()
        # Frames that state an exposure time: the line names it as no interval, and Time Step offers no step (a guess
        # gives every rate wrong) but names the exposure as the least; no step entered changes nothing.
        from dataclasses import replace
        from src.gimap.features.analyze.presentation.bindings import series_log
        series = page._series_map
        page._series_map = replace(series, facts=tuple(replace(fact, exposure_s=10.0) for fact in series.facts))
        page._series_draw_frame_axis(page._series_map)
        # One of two files states a frame period, the other none: the line says so (no time rather than a wrong one).
        halves = tuple(replace(fact, exposure_s=10.0, source=("a.h5" if n < 3 else "b.h5"),
                               frame_period_s=(12.0 if n < 3 else None)) for n, fact in enumerate(series.facts))
        page._series_map = replace(series, facts=halves)
        page._series_draw_frame_axis(page._series_map)
        assert "1 of its 2 files state a frame period, the others none." in page.series_clock_label.text()
        page._series_map = replace(series, facts=tuple(replace(fact, exposure_s=10.0) for fact in series.facts))
        page._series_draw_frame_axis(page._series_map)
        assert page.series_clock_label.text().endswith("Their exposure time (10 s) is not the time from one frame to "
                                                       "the next: read-out and pauses are not in the files.")
        asked = []
        monkeypatch.setattr(series_log.QInputDialog, "getDouble", lambda _parent, _title, text, value, low, *_a:
                            asked.append((text, value, low)) or (0, True))
        page.choose_series_time_step()
        assert asked[-1][1:] == (0.0, 0.0) and "The frames state an exposure of 10 s" in asked[-1][0]
        assert page.status_label.text() == series_log.STEP_NONE and combo.currentData() == "frame"
        page._series_map = series
        # Frames taken every 150 s: the step gives the time axis, in minutes for a run of 10 min or more.
        assert page.use_series_time_step(150.0)
        assert combo.currentData() == "log:time (min)" and combo.findData("log:time (s)") >= 0
        assert combo.currentText() == "time (min) · Δt = 150 s"  # not to be taken for the frames' own Time (s)
        assert page._series_axis_values(page._series_map) == pytest.approx([0.0, 2.5, 5.0, 7.5, 10.0, 12.5])
        assert "a constant time step of 150 s per frame" in page.series_log_label.text()
        assert page._series_map.built_with["log"]["clock"] == "frame"  # (the exports say where the time comes from)
        time_row = combo.findData("time")
        assert combo.view().isRowHidden(time_row)  # (no greyed “Time (s)” beside the step's “time (s)”)
        from src.gimap.features.analyze.application.series_map import series_header
        comments = series_header(page._series_map)
        assert "time check: the time comes from the constant time step given; the frames carry no clock" in comments
        assert not any("Use frame numbers" in line for line in comments)
        assert not page.use_series_time_step(0.0)  # no step: nothing changes
        assert combo.currentData() == "log:time (min)"
        page.clear_series_log()
        assert combo.currentData() == "frame" and combo.findData("log:time (s)") < 0
        assert not combo.view().isRowHidden(combo.findData("time"))  # (greyed, with why, while nothing else is offered)
        # The interval belongs to one run: Replace and reset (another sample) forgets it, Replace keeps it.
        assert page.use_series_time_step(150.0)
        page._reset_sample_choices()
        assert page._series_time_step is None and combo.findData("log:time (s)") < 0
        assert not page.use_series_time_step(float("inf"))
        # Time Step before any map, and the map gone again (Clear): never “Time (s)” beside “time (s)”.
        page._reset_series()
        assert page.use_series_time_step(150.0) and page._series_map is None
        assert combo.view().isRowHidden(combo.findData("time"))
        page._reset_series()
        assert combo.findData("log:time (s)") >= 0 and combo.view().isRowHidden(combo.findData("time"))
    finally:
        _close(page)


def test_a_map_built_with_other_settings_says_which() -> None:
    """“Built with other settings” named nothing: after the automatic analysis saved its calibration as a profile,
    the geometry had changed under the map without a word."""
    from src.gimap.features.analyze.application.settings_file import settings_changes
    from src.gimap.features.analyze.presentation.series_texts import changes_text

    before = {"profile_name": "a.poni beside the frame", "profile": {"d": 1}, "incidence_deg": 0.5,
              "corrections": {"mask_path": None, "solid_angle": True}, "giwaxs": {"bins": 500}}
    after = {**before, "profile_name": 'profile "Detector"', "profile": {"d": 2},
             "corrections": {"mask_path": "m.npy", "solid_angle": False}}
    changes = settings_changes(before, after)
    assert changes == [("geometry", 'a.poni beside the frame → profile "Detector"'), ("mask", ""), ("corrections", "")]
    assert changes_text(changes) == 'geometry: a.poni beside the frame → profile "Detector"; mask; corrections'
    assert settings_changes(before, dict(before, giwaxs={"bins": 800})) == [("cuts", "")]
    assert settings_changes(before, before) == []
