"""Compare's time axis: a series carries the time of its frames (Analyze's map, a results database), a series without
one is asked for its seconds per frame once, and the time goes into the frames table, the record and the project."""

import csv
import json
from types import SimpleNamespace

import numpy as np
from PyQt5.QtWidgets import QInputDialog

from tests.test_compare import _close, _idle, _shown_page, _wait

Q = np.linspace(0.2, 3.0, 120)


def _map(seed, *, times=None, time_from="", rows=30):
    peak = np.exp(-0.5 * ((Q - 1.0) / 0.05) ** 2)
    frames = np.arange(rows)[:, None]
    log = np.log10(40.0 * Q ** -2)[None, :] + 0.8 * (frames >= rows // 2) * peak
    image = 10 ** log * (1 + 0.01 * np.random.default_rng(seed).normal(size=log.shape))
    return SimpleNamespace(x=Q, image=image, labels=tuple(f"f{i}" for i in range(rows)), x_label="q (Å⁻¹)",
                           times=times, time_from=time_from)


def _add(page, series_map, name, count):
    page.add_map(series_map, name)
    _wait(page, lambda: _idle(page) and page.comparison is not None and len(page.comparison.results) == count)


def _x_of(page, name):
    return np.asarray(next(curve[1] for curve in page.change_plot.figure_state()["curves"] if curve[0] == name))


def test_the_time_axis_uses_the_frames_time_and_asks_for_the_rest(tmp_path, monkeypatch):
    asked = []
    answers = iter([(2.0, True)])
    monkeypatch.setattr(QInputDialog, "getDouble", lambda _parent, title, text, *_a: asked.append(text) or next(answers))
    page = _shown_page()
    try:
        _add(page, _map(1, times=np.arange(30) * 0.5, time_from="timestamps"), "fast", 1)
        _add(page, _map(2), "slow", 2)
        page.x_axis_combo.setCurrentIndex(page.x_axis_combo.findData("time"))
        assert asked == ["slow has no time in its frames. Seconds from one frame to the next:"]
        assert np.allclose(_x_of(page, "fast")[:3], [0.0, 0.5, 1.0])
        assert np.allclose(_x_of(page, "slow")[:3], [0.0, 2.0, 4.0])
        assert page.change_plot.figure_state()["x_label"] == "time (s)"
        assert page.status_label.text() == "Time of slow: from the seconds per frame you entered."
        assert page.comparison_current()  # entering a time compares nothing again
        table = page.save_frames_table(tmp_path / "frames.csv")
        rows = [row for row in csv.reader(line for line in table.open(encoding="utf-8") if not line.startswith("#"))]
        header = rows[0]
        times = {(row[0], row[1]): row[header.index("time_s")] for row in rows[1:]}
        assert times[("fast", "3")] == "1.0" and times[("slow", "3")] == "4.0"
        record = json.loads(table.with_suffix(".json").read_text(encoding="utf-8"))
        assert [item["time_from"] for item in record["series"]] == ["timestamps", "entered: 2 s per frame"]
        # The project keeps both times; a reopened page needs no question.
        state = page.project_state(tmp_path / "p.gimap")
        assert state["series"][1]["time_from"] == "entered: 2 s per frame"
        page.apply_project_state(json.loads(json.dumps(state)), tmp_path / "p.gimap")
        _wait(page, lambda: _idle(page) and page.comparison is not None and len(page.comparison.results) == 2)
        assert all(item.times is not None for item in page.series)
    finally:
        _close(page)


def test_cancelling_the_question_keeps_the_frame_axis_and_a_new_series_without_time_goes_back(monkeypatch):
    answers = iter([(0.0, False), (1.5, True)])
    monkeypatch.setattr(QInputDialog, "getDouble", lambda *_a: next(answers))
    page = _shown_page()
    try:
        _add(page, _map(1), "a", 1)
        page.x_axis_combo.setCurrentIndex(page.x_axis_combo.findData("time"))
        assert page.x_axis_combo.currentData() == "frame" and _x_of(page, "a")[0] == 1.0
        page.x_axis_combo.setCurrentIndex(page.x_axis_combo.findData("time"))
        assert page.x_axis_combo.currentData() == "time" and np.isclose(_x_of(page, "a")[1], 1.5)
        _add(page, _map(3), "b", 2)  # no time: the plot goes back to frames and says why
        assert page.x_axis_combo.currentData() == "frame"
        assert page.status_label.text() == ("2 series compared. Back to frames: b has no time. Choose Time (s) to "
                                            "enter its seconds per frame.")
    finally:
        _close(page)


def test_a_frame_without_time_is_nan_and_one_time_is_no_axis():
    from src.gimap.features.compare.application.use_cases import _times

    times = _times([None, 0.0, 2.0])
    assert np.isnan(times[0]) and times[1:] == (0.0, 2.0)
    assert _times([None, 1.0]) is None and _times(None) is None
