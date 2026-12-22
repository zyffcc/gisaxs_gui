"""A multi-frame file without a time stamp per frame is timed by the frame period it states (an EIGER's
``frame_time``: exposure + read-out), not by its exposure: frame × exposure would make every rate too fast."""
import h5py
import numpy as np
import pytest

from src.gimap.features.analyze.application.series_map import TIME_WORDS
from src.gimap.features.analyze.application.series_times import series_times
from src.gimap.features.analyze.domain.series_map import RowFacts
from src.gimap.features.analyze.presentation.series_texts import MAP_TIME
from src.gimap.shared.detector_io.loading import load_detector_image


def _master(path, *, frame_time=1.0, count_time=0.5, triggers=None, unit="s", mode=None, stamps=False):
    with h5py.File(path, "w") as handle:
        handle.require_group("entry").attrs["NX_class"] = "NXentry"
        handle.require_group("entry/data").attrs["NX_class"] = "NXdata"
        handle.create_dataset("entry/data/data", data=np.ones((5, 64, 48), dtype=np.uint32))
        detector = handle.require_group("entry/instrument/detector")
        detector["count_time"] = count_time
        detector["count_time"].attrs["units"] = "s"
        if frame_time is not None:
            detector["frame_time"] = frame_time
            detector["frame_time"].attrs["units"] = unit
        if triggers is not None:
            detector["detectorSpecific/ntrigger"] = triggers
        if mode is not None:
            detector["detectorSpecific/trigger_mode"] = mode
        if stamps:  # a clock of each frame
            detector.create_dataset("timestamps", data=np.arange(5) * 2.0)
    return path


def test_the_frame_period_of_the_header_is_read_beside_the_exposure(tmp_path):
    metadata = load_detector_image(_master(tmp_path / "run_master.h5"), frame_idx=2).metadata
    assert metadata["exposure_time_s"] == pytest.approx(0.5)
    assert metadata["frame_period_s"] == pytest.approx(1.0)
    assert metadata["frame_period_source"].endswith("detector/frame_time")
    in_ms = load_detector_image(_master(tmp_path / "ms_master.h5", frame_time=1000.0, unit="ms"), frame_idx=0).metadata
    assert in_ms["frame_period_s"] == pytest.approx(1.0)
    series = load_detector_image(_master(tmp_path / "ext_master.h5", mode="exts", triggers=1), frame_idx=0).metadata
    assert series["frame_period_s"] == pytest.approx(1.0)  # (one external trigger starts a series at the period)


@pytest.mark.parametrize("settings", [{"triggers": 3}, {"triggers": 0}, {"mode": "exte"}, {"mode": "extg"},
                                      {"frame_time": 0.2}, {"frame_time": None}, {"frame_time": -1.0},
                                      {"stamps": True}])
def test_no_frame_period_between_triggers_shorter_than_the_exposure_or_missing(tmp_path, settings):
    metadata = load_detector_image(_master(tmp_path / "run_master.h5", **settings), frame_idx=1).metadata
    assert "frame_period_s" not in metadata
    assert metadata["exposure_time_s"] == pytest.approx(0.5)


def _rows(period, exposure=0.5, sources=("run_master.h5",), frames=4):
    return [RowFacts(number=i + 1, source=source, frame_index=i, frame_count=frames, exposure_s=exposure,
                     frame_period_s=period, timestamp=f"2026-06-10T14:00:{10 * k:02d}" if len(sources) > 1 else "")
            for k, source in enumerate(sources) for i in range(frames)]


def test_a_series_is_timed_by_the_frame_period_and_says_so():
    times, way = series_times(_rows(1.0))
    assert way == "frame_period" and times.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert "frame period" in TIME_WORDS[way] and "read-out" in TIME_WORDS[way]
    assert "frame period" in MAP_TIME[way]
    times, way = series_times(_rows(None))
    assert way == "exposure" and times.tolist() == [0.0, 0.5, 1.0, 1.5]


def test_rows_of_one_file_that_disagree_on_the_period_have_no_time_and_unstated_periods_take_the_exposure():
    rows = _rows(1.0)
    rows[2] = RowFacts(number=3, source=rows[2].source, frame_index=2, frame_count=4, exposure_s=0.5,
                       frame_period_s=2.0)
    assert series_times(rows) == (None, "")  # (the exposure would be known to be wrong)
    for bad in (float("nan"), 0.0):
        assert series_times(_rows(bad))[1] == "exposure"
    # One file states its period, the other (gated triggers) does not: no time rather than the exposure.
    rows = _rows(1.0, sources=("a_master.h5", "b_master.h5"), frames=2)
    rows[2:] = [RowFacts(number=f.number, source=f.source, frame_index=f.frame_index, frame_count=2, exposure_s=0.5,
                         timestamp=f.timestamp) for f in rows[2:]]
    assert series_times(rows) == (None, "")


def test_several_files_with_a_period_add_it_to_each_file_start():
    times, way = series_times(_rows(1.0, sources=("a_master.h5", "b_master.h5"), frames=2))
    assert way == "start_frame_period" and times.tolist() == [0.0, 1.0, 10.0, 11.0]
    assert "frame period" in TIME_WORDS[way] and "frame period" in MAP_TIME[way]
    # The rate changed between the files: each file at its own period, never the exposure (known to be wrong).
    rows = _rows(1.0, sources=("a_master.h5", "b_master.h5"), frames=3)
    rows[3:] = [RowFacts(number=f.number, source=f.source, frame_index=f.frame_index, frame_count=3, exposure_s=0.5,
                         frame_period_s=2.0, timestamp=f.timestamp) for f in rows[3:]]
    times, way = series_times(rows)
    assert way == "start_frame_period" and times.tolist() == [0.0, 1.0, 2.0, 10.0, 12.0, 14.0]
    unstarted = [RowFacts(number=f.number, source=f.source, frame_index=f.frame_index, frame_count=3, exposure_s=0.5,
                          frame_period_s=f.frame_period_s) for f in rows]
    assert series_times(unstarted) == (None, "")


def test_a_fit_input_of_such_a_frame_takes_its_time_from_the_frame_period():
    from pathlib import Path
    from types import SimpleNamespace

    from src.gimap.features.analyze.application import fit_input_observation
    from src.gimap.features.analyze.domain import Corrections

    def frame(metadata, index=7, count=20, summed=()):
        return SimpleNamespace(kind="gisaxs", corrections=Corrections(gap_guard_px=3), path=Path("run_master.h5"),
                               metadata=metadata, intensity_scale=None, frame_total=1 + len(summed),
                               frame_index=index, frame_count=count, summed_frames=list(summed))

    observation = fit_input_observation(frame({"frame_period_s": 1.5}))
    assert observation["frame_time_s"] == pytest.approx(10.5) and "frame period" in observation["frame_time_from"]
    # With the start time of its file the frames of several files of one run line up.
    first = fit_input_observation(frame({"frame_period_s": 1.5, "timestamp": "2026-06-10T14:00:00"}, index=7))
    second = fit_input_observation(frame({"frame_period_s": 1.5, "timestamp": "2026-06-10T14:01:00"}, index=0))
    assert second["frame_time_s"] - first["frame_time_s"] == pytest.approx(60 - 10.5)
    assert "start time of the file" in first["frame_time_from"]
    # A sum of frames 6-8 is timed at its middle; a sum with frames of another file has no time.
    total = fit_input_observation(frame({"frame_period_s": 1.5}, index=6,
                                        summed=[(Path("run_master.h5"), 7), (Path("run_master.h5"), 8)]))
    assert total["frame_time_s"] == pytest.approx(10.5) and "mean of the 3 summed frames" in total["frame_time_from"]
    mixed = fit_input_observation(frame({"frame_period_s": 1.5}, summed=[(Path("other_master.h5"), 0)]))
    assert "frame_time_s" not in mixed
    clocked = fit_input_observation(frame({"frame_period_s": 1.5, "frame_time_s": 3.0}))
    assert clocked["frame_time_s"] == 3.0 and "frame_time_from" not in clocked  # a clock of the frame wins
    for metadata, count in (({"frame_period_s": 1.5}, 1), ({"frame_period_s": float("nan")}, 20), ({}, 20)):
        assert "frame_time_s" not in fit_input_observation(frame(metadata, count=count))
