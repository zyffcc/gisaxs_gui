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
