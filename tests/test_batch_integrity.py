"""Frame identity in a local Analyze batch: sources of the same name keep their own files and values."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.application import BatchChoices
from src.gimap.features.analyze.application.batch_names import source_suffixes
from src.gimap.features.analyze.infrastructure.adapters import DetectorIoFrameSource
from tests.test_assistant_calibration import giwaxs_frame, save_tiff
from tests.test_batch_flow import _close, _open, _wait
from tests.test_batch_parallel import ThreadWorkers

CHOICES = BatchChoices(tables=True, curves=("radial",), per_frame=True, fit_input=True, speed="gentle")


def _record(out):
    data = json.loads((out / "test_batch.json").read_text(encoding="utf-8"))
    actual = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert actual == set(data["files"]) and len(actual) == data["summary"]["files"]
    assert all((out / name).stat().st_size for name in actual)
    with (out / "test_radial_frames.csv").open(encoding="utf-8") as handle:
        header = next(csv.reader(line for line in handle if not line.startswith("#")))
    assert header[1:] == data["frames"]
    return data


def test_equal_numeric_names_and_parent_names_have_stable_order(tmp_path):
    files = []
    for group in ("first", "second"):
        for number in ("10", "02", "2"):
            f = tmp_path / group / "day" / f"run_2026_{number}.tif"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.touch()
            files.append(f)
    reader = DetectorIoFrameSource()
    result = reader.expand(files)
    assert result == reader.expand(files[::-1])
    assert [int(f.stem.split("_")[-1]) for f in result] == [2, 2, 2, 2, 10, 10]


def test_only_sources_of_the_same_name_get_a_suffix_from_their_folders():
    paths = [Path(name) for name in ("beam/a/run.tif", "beam/b/RUN.tif", "c/src0001__run.tif", "d/run_frame0001.nxs",
                                     "x/run_sum3.cbf", "normal.tif", "A/é.tif", "B/e\u0301.tif",
                                     "one/day/film.tif", "two/day/film.tif", "same/z.tif", "same/z.cbf")]
    suffixes = source_suffixes(paths, lambda _: None)
    assert suffixes[paths[0]] == "_a" and suffixes[paths[1]] == "_b"  # the nearest folder that tells them apart
    assert suffixes[paths[8]] == "_one_day" and suffixes[paths[9]] == "_two_day"
    assert suffixes[paths[10]] == "_1" and suffixes[paths[11]] == "_2"  # one folder: a number, in list order
    assert paths[3] in suffixes and paths[4] in suffixes  # generated frame names of “run” would be the same
    assert suffixes[paths[6]] != suffixes[paths[7]]  # the same name in another Unicode form
    assert paths[2] not in suffixes and paths[5] not in suffixes  # every other source keeps its name
    assert source_suffixes([paths[2], paths[5]], lambda _: None) == {}
    names = [(p.stem + suffixes.get(p, "")).casefold() for p in paths]
    assert len(set(names)) == len(paths)


def test_same_name_in_two_folders_keeps_both_values_in_parallel_and_on_retry(tmp_path, monkeypatch):
    from src.gimap.features.analyze.presentation.bindings import batch_run

    first = save_tiff(tmp_path / "left" / "scan_2.tif", giwaxs_frame(seed=3))
    second = save_tiff(tmp_path / "right" / "scan_2.tif", 3 * giwaxs_frame(seed=3))
    save_tiff(first.parent / "scan_10.tif", giwaxs_frame(seed=4))
    page = _open(first.parent, monkeypatch)
    try:
        page.add_paths([second])
        assert page.tasks.wait(30)
        monkeypatch.setattr(batch_run, "frames_at_once", lambda *a, **k: 2)
        page.view_model.frame_workers = lambda count, *a, **kw: ThreadWorkers(page, count, delays={0: .3})
        out = tmp_path / "out"
        for attempt in range(2):
            page.run_batch(out, CHOICES, stem="test", replace_earlier=bool(attempt))
            _wait(page)
            data = _record(out)
            assert data["frames"] == ["scan_2.tif (left)", "scan_10.tif", "scan_2.tif (right)"]
            assert sorted(data["source_suffixes"].values()) == ["_left", "_right"]
            from src.gimap.features.fitting.infrastructure.adapters.local_files import (
                DiscoverInSituFramesRequest, LocalInSituFrameRepository,
            )
            request = DiscoverInSituFramesRequest(root=out / "fit_input", pattern="*_fit_input.dat")
            reopened = LocalInSituFrameRepository().discover_insitu_frames(request)
            assert sorted(f.path.name for f in reopened) == ["scan_10_fit_input.dat", "scan_2_left_fit_input.dat",
                                                             "scan_2_right_fit_input.dat"]
            assert len(list((out / "curves").glob("*.csv"))) == 3
            curves = []
            for source in map(str, page.view_model.state.files):
                stem = Path(source).stem + data["source_suffixes"].get(source, "")
                for group, ext in (("curves", "_analysis.json"), ("fit_input", "_fit_input.json")):
                    info = json.loads((out / group / (stem + ext)).read_text(encoding="utf-8"))
                    assert info["source_file"] == source
                    assert info["geometry"]["incidence_deg"] is not None
                if source.endswith("scan_10.tif"):
                    continue
                curves.append(np.loadtxt(out / "fit_input" / (stem + "_fit_input.dat")))
            np.testing.assert_allclose(curves[0][:, 0], curves[1][:, 0])
            np.testing.assert_allclose(curves[0][:, 1] * 3, curves[1][:, 1], rtol=2e-6)
    finally:
        _close(page)


def test_first_frame_unreadable_does_not_shift_first_metadata(tmp_path, monkeypatch):
    folder = tmp_path / "input"
    frames = [save_tiff(folder / f"scan_{n}.tif", giwaxs_frame(seed=n)) for n in (1, 2, 10)]
    page = _open(folder, monkeypatch)
    try:
        # The first listed file becomes unreadable between opening the folder and starting the export.
        frames[0].write_bytes(b"")
        target = tmp_path / "out"
        page.run_batch(target, CHOICES, stem="test")
        _wait(page)
        data = _record(target)
        assert data["frame_numbers"] == [2, 3]
        assert data["failed"][0]["frame"] == frames[0].name
        assert data["settings_of_first_frame"]["source_file"] == str(frames[1].resolve())
    finally:
        _close(page)


def test_failed_summary_never_opens_fitting_and_retry_rebuilds_it(tmp_path, monkeypatch):
    folder = tmp_path / "input"
    save_tiff(folder / "scan_1.tif", giwaxs_frame(seed=3))
    save_tiff(folder / "scan_2.tif", giwaxs_frame(seed=4))
    page = _open(folder, monkeypatch)
    try:
        target = tmp_path / "out"
        writer = page.view_model._export.writer
        original = writer.write_record
        opened = []

        def partial(path, data):
            if path.name.endswith("_batch.json"):
                path.write_bytes(b"{")
                raise OSError("test summary failure")
            return original(path, data)

        monkeypatch.setattr(writer, "write_record", partial)
        page.run_batch(target, CHOICES, stem="test", then=opened.append)
        _wait(page)
        assert not opened and page.status_level() == "error"
        assert len(list((target / "fit_input").glob("*.dat"))) == 2
        monkeypatch.setattr(writer, "write_record", original)
        page.run_batch(target, CHOICES, stem="test", then=opened.append, replace_earlier=True)
        _wait(page)
        assert _record(target)["frame_numbers"] == [1, 2]
        assert opened == [target / "fit_input"]
    finally:
        _close(page)


def test_cancel_with_frames_in_flight_then_repeat_in_the_same_directory(tmp_path, monkeypatch):
    from src.gimap.features.analyze.presentation.bindings import batch_run
    from tests.test_giwaxs_workspace import _settle

    folder = tmp_path / "input"
    for n in range(8):
        save_tiff(folder / f"scan_{n}.tif", giwaxs_frame(seed=n))
    page = _open(folder, monkeypatch)
    try:
        monkeypatch.setattr(batch_run, "frames_at_once", lambda *a, **k: 2)
        page.view_model.frame_workers = lambda count, *a, **kw: ThreadWorkers(page, count, delays={1: .6, 2: .6})
        target = tmp_path / "out"
        page.run_batch(target, CHOICES, stem="test")
        _settle(page, lambda: bool(page._batch_run.frames))
        page.cancel_batch()
        _wait(page)
        stopped = _record(target)
        assert stopped["stopped"] and stopped["not_started"]
        assert len(stopped["frames"]) + len(stopped["not_started"]) == 8
        page.run_batch(target, CHOICES, stem="test", replace_earlier=True)
        _wait(page)
        complete = _record(target)
        assert complete["frame_numbers"] == list(range(1, 9))
        assert not complete["stopped"] and not complete["not_started"]
    finally:
        _close(page)


def test_same_name_in_two_experiments_uses_each_local_calibration(tmp_path, monkeypatch):
    from dataclasses import replace
    from src.gimap.features.analyze.application.geometry_files import write_poni_file
    from tests.test_batch_flow import GEOMETRY, SHAPE

    distances = {}
    for group, scale in (("near", 1.0), ("far", 1.5)):
        path = save_tiff(tmp_path / group / "film.tif", giwaxs_frame(seed=3))
        distances[path.resolve()] = GEOMETRY.distance_m * scale
        write_poni_file(replace(GEOMETRY, distance_m=distances[path.resolve()]), path.with_suffix(".poni"), shape=SHAPE)
    first, second = distances
    page = _open(first.parent, monkeypatch)
    try:
        page.add_paths([second])
        assert page.tasks.wait(30)
        out = tmp_path / "out"
        page.run_batch(out, CHOICES, stem="test")
        _wait(page)
        record = _record(out)
        assert len(record["frames"]) == 2
        assert sorted(record["source_suffixes"].values()) == ["_far", "_near"]
        for source, name in record["source_suffixes"].items():
            for kind, suffix in (("curves", "analysis"), ("fit_input", "fit_input")):
                data = json.loads((out / kind / f"film{name}_{suffix}.json").read_text(encoding="utf-8"))
                assert data["source_file"] == source
                assert data["geometry"]["distance_m"] == pytest.approx(distances[Path(source)])
    finally:
        _close(page)

