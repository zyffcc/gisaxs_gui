"""A logged quantity (a stage temperature, a potential) read from a CSV log and matched to the frames of a series:
linear interpolation inside the log, nothing outside it or across a logger gap, a clock offset, the unit from the
column name. The logs are invented."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.series_quantity import NO_FRAME_TIME, row_quantity
from src.gimap.shared.quantity_log import (
    ABSOLUTE, ELAPSED, FRAME, NO_CLOCK, NO_QUANTITY, match_quantity, monotonic, read_quantity_log, unit_of,
)

START = datetime(2027, 1, 20, 14, 0, 0)


def _write(path: Path, lines: list[str]) -> Path:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _series(times, *, numbers=None, stamp=START):
    """The parts of a series map the matching reads: the rows' seconds since row 1, frame numbers, row 1's stamp."""
    rows = len(times) if times is not None else len(numbers)
    facts = (SimpleNamespace(timestamp=stamp.isoformat() if stamp else "", file_time=""),) + tuple(
        SimpleNamespace(timestamp="", file_time="") for _ in range(rows - 1))
    return SimpleNamespace(times=None if times is None else np.asarray(times, dtype=float), rows=rows,
                           numbers=tuple(numbers or range(1, rows + 1)), facts=facts, time_from="timestamps")


def test_an_iso_log_is_interpolated_linearly_at_each_frame_and_not_beyond_its_end(tmp_path: Path) -> None:
    # The stage logs every 5 s for 150 s while the detector takes a frame every 2 s for 200 s.
    lines = ["time,temperature (°C),setpoint (°C)"]
    lines += [f"{(START + timedelta(seconds=5 * k)).isoformat()},{25 + 0.5 * 5 * k},{100}" for k in range(31)]
    log = read_quantity_log(_write(tmp_path / "stage.csv", lines))
    assert log.clock == ABSOLUTE and log.names() == ("temperature (°C)", "setpoint (°C)")
    assert log.units["temperature (°C)"] == "°C"
    frames = np.arange(100) * 2.0
    found = row_quantity(_series(frames), log, "temperature (°C)")
    inside = frames <= 150
    assert found.values[inside] == pytest.approx(25 + 0.5 * frames[inside], abs=1e-6)
    assert np.isnan(found.values[~inside]).all()
    assert (found.matched.matched, found.matched.after, found.matched.before) == (int(inside.sum()), 24, 0)
    assert found.direction == 1 and found.record()["matched"] == 76 and found.record()["file"] == "stage.csv"


def test_seconds_from_the_first_frame_with_a_clock_offset_and_a_logger_gap(tmp_path: Path) -> None:
    # A potentiostat log in seconds, its clock 5 s ahead of the detector's; it stops between 100 s and 250 s.
    seconds = [*range(0, 101), *range(250, 301)]
    lines = ["time_s;potential_mV"] + [f"{t};{str(2.0 * t).replace('.', ',')}" for t in seconds]  # a decimal comma
    log = read_quantity_log(_write(tmp_path / "echem.csv", lines))
    assert log.clock == ELAPSED and log.units["potential_mV"] == "mV"
    frames = np.arange(0, 310, 10.0)
    matched = match_quantity(log, "potential_mV", frames, offset_s=5.0)
    # On the detector's clock the log runs from −5 s to 95 s and from 245 s to 295 s.
    for row, moment in enumerate(frames):
        if moment <= 95 or 245 <= moment <= 295:
            assert matched.values[row] == pytest.approx(2.0 * (moment + 5.0), abs=1e-9)
        else:
            assert np.isnan(matched.values[row])
    assert (matched.gap, matched.after, matched.before) == (15, 1, 0)
    assert matched.matched == 10 + 5  # 0–90 s and 250–290 s


def test_a_short_logger_pause_is_bridged_but_not_a_long_one(tmp_path: Path) -> None:
    # Samples every 10 s with one missing (a 20 s step): bridged; a 100 s pause is not (more than 60 s and 3 steps).
    seconds = [0, 10, 20, 40, 50, 60, 160, 170]
    log = read_quantity_log(_write(tmp_path / "t.csv", ["elapsed_s,T [K]"] + [f"{t},{300 + t}" for t in seconds]))
    matched = match_quantity(log, "T [K]", np.array([30.0, 100.0, 165.0]))
    assert matched.values[0] == pytest.approx(330.0) and np.isnan(matched.values[1])
    assert matched.values[2] == pytest.approx(465.0) and matched.gap == 1


def test_a_frame_column_matches_frame_numbers(tmp_path: Path) -> None:
    log = read_quantity_log(_write(tmp_path / "f.csv", ["frame,humidity_pct"] + [f"{n},{40 + n}" for n in range(1, 21, 2)]))
    assert log.clock == FRAME and log.units["humidity_pct"] == "%"
    found = row_quantity(_series(None, numbers=list(range(5, 25))), log, "humidity_pct")
    assert found.values[0] == pytest.approx(45.0) and found.values[1] == pytest.approx(46.0)  # 6: between 5 and 7
    assert np.isnan(found.values[-1]) and found.matched.after == 5  # frames 20–24 lie after frame 19


def test_frames_without_a_time_get_no_value_and_say_why(tmp_path: Path) -> None:
    log = read_quantity_log(_write(tmp_path / "s.csv", ["time_s,T_C", "0,20", "100,30"]))
    found = row_quantity(_series(None, numbers=[1, 2, 3]), log, "T_C")
    assert np.isnan(found.values).all() and found.why_none == NO_FRAME_TIME and found.matched.untimed == 3


def test_a_heating_and_cooling_cycle_is_no_monotonic_axis() -> None:
    assert monotonic([25, 50, 75, 100]) == 1 and monotonic([100, 80, np.nan, 60]) == -1
    assert monotonic([25, 100, 150, 100, 25]) is None and monotonic([30, 30, 30]) is None


@pytest.mark.parametrize("column, unit", [("temperature (°C)", "°C"), ("T [K]", "K"), ("temperature_C", "°C"),
                                          ("potential_mV", "mV"), ("humidity", ""), ("flow_sccm", "sccm"),
                                          ("sample_name", "")])
def test_the_unit_comes_from_the_column_name(column: str, unit: str) -> None:
    assert unit_of(column) == unit


def test_a_log_without_a_clock_or_without_numbers_says_what_is_missing(tmp_path: Path) -> None:
    with pytest.raises(ValueError) as caught:
        read_quantity_log(_write(tmp_path / "a.csv", ["sample,T_C", "x,20"]))
    assert str(caught.value) == NO_CLOCK.format(name="a.csv")
    with pytest.raises(ValueError) as caught:
        read_quantity_log(_write(tmp_path / "b.csv", ["time_s,comment", "0,start", "5,stop"]))
    assert str(caught.value) == NO_QUANTITY.format(name="b.csv")
