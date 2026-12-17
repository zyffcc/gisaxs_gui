"""The files and processes of the spray analysis: a run's folder, frames on the cells, networks, records, and the
whole way through real worker processes. The run is the simulated example (nothing measured)."""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.gimap.app.jobs import JobError, JobResult
from src.gimap.features.prediction.application.analysis import LANES
from src.gimap.features.prediction.application.messages import (FRAME_WITHOUT_ANGLE, NETWORK_OTHER, NETWORK_RECORD,
                                                                NO_ANGLE)
from src.gimap.features.prediction.application.models import RunSettings
from src.gimap.features.prediction.application.ports import WorkerFailed, WorkerStopped
from src.gimap.features.prediction.application.use_cases import SprayService
from src.gimap.features.prediction.domain.spray import family, network
from src.gimap.features.prediction.domain.spray.grid import default_grid
from src.gimap.features.prediction.infrastructure import example_run, frames, worker
from src.gimap.features.prediction.infrastructure.networks import NetworkFileError, NetworkLibrary, load_network
from src.gimap.features.prediction.infrastructure.payloads import (cells_from_dict, cells_to_dict, pack_mask, unpack,
                                                                   unpack_mask)
from src.gimap.features.prediction.infrastructure.processes import ProcessWorkers
from src.gimap.features.prediction.infrastructure.run_files import (LIVE_S, LocalRecords, LocalRunFolder, spray_log)
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from src.gimap.shared.geometry.instrument_profile import InstrumentProfile
from tools.benchmarks.spray_network import write_network

GRID = default_grid()


@pytest.fixture(scope="module")
def example(tmp_path_factory) -> Path:
    """The example run (a few seconds); tests that change it copy what they need."""
    return Path(example_run.write_example(tmp_path_factory.mktemp("example")))


def copied(example: Path, target: Path, numbers) -> Path:
    """Some frames of the example with their side files, the geometry and the spray log."""
    target.mkdir(parents=True, exist_ok=True)
    for number in numbers:
        for suffix in (".edf", ".txt"):
            shutil.copy2(example / f"example_{number:04d}{suffix}", target)
    for name in ("geometry.poni", "spray_log.csv"):
        shutil.copy2(example / name, target)
    return target


class Here:
    """A job runner that runs the handlers in this process."""

    def __init__(self):
        self.names, self.cancelled = [], []

    def run(self, request, on_progress=None):
        name = request.handler.split(":")[1]
        self.names.append(name)
        json.dumps(request.payload, allow_nan=False)
        value = getattr(worker, name)(request.payload, lambda *_args: None, lambda: False)
        return JobResult(request.job_id, "succeeded", json.loads(json.dumps(value, allow_nan=False)))

    def cancel(self, job):
        self.cancelled.append(job)
        return True

    def shutdown(self):
        self.names.append("shutdown")


def service(workers, *, profiles=None, networks=None) -> SprayService:
    return SprayService(LocalRunFolder(profiles), NetworkLibrary(networks, Path("no such folder")), workers,
                        LocalRecords(), lambda report: "")


# -- what a folder says ------------------------------------------------------------------------------------------------


def test_the_example_run_says_all_that_is_needed(example) -> None:
    found = LocalRunFolder(None).overview(str(example), time.time())
    assert found.ready and not found.live and len(found.frames) == len(example_run.schedule()) == 36
    assert found.geometry.profile == "geometry.poni" and found.geometry.energy_kev == pytest.approx(10.0, rel=1e-6)
    assert found.pulse_file == "spray_log.csv" and len(found.pulses.times) == example_run.PULSES
    assert found.first_frame_end is not None and found.first_frame_end < found.pulses.times[0]
    assert found.before_first_pulse == 8  # two frames of the bare substrate at four angles
    again = example_run.write_example(example.parent)
    assert again == str(example)  # made once
    recent = LocalRunFolder(None).overview(str(example), Path(found.frames[-1]).stat().st_mtime + LIVE_S / 2)
    assert recent.live


def test_what_is_missing_is_said(example, tmp_path) -> None:
    folder = LocalRunFolder(InMemoryInstrumentProfileRepository())
    empty = folder.overview(str(tmp_path), time.time())
    assert not empty.ready and not empty.problem and empty.frames == ()
    run = copied(example, tmp_path / "run", [1, 9])
    (run / "geometry.poni").unlink()
    found = folder.overview(str(run), time.time())
    assert not found.ready and "No geometry for this detector" in found.problem and "487 × 619" in found.problem
    (run / "geometry.poni").write_text("Distance: 1.0\n", encoding="utf-8")
    assert "geometry.poni cannot be used" in folder.overview(str(run), time.time()).problem
    (run / "geometry.poni").write_text((example / "geometry.poni").read_text(encoding="utf-8").replace(
        '"max_shape": [619, 487]', '"max_shape": [1679, 1475]'), encoding="utf-8")
    assert "it is for 1475 × 1679 pixels" in folder.overview(str(run), time.time()).problem
    (run / "example_0001.edf").write_bytes(b"{ not a frame }")
    assert "example_0001.edf cannot be read" in folder.overview(str(run), time.time()).problem
    gone = service(None).overview(str(tmp_path / "gone"))
    assert not gone.ready and "folder cannot be read" in gone.problem


def test_a_saved_profile_is_used_without_a_poni_and_the_incidence_angle_must_come_from_somewhere(example, tmp_path) -> None:
    shape, geometry = example_run.detector()
    profiles = InMemoryInstrumentProfileRepository(
        [InstrumentProfile(name="Made up", geometry=geometry, detector_shape=shape)])
    run = copied(example, tmp_path / "run", [1, 2])
    (run / "geometry.poni").unlink()
    found = LocalRunFolder(profiles).overview(str(run), time.time())
    assert found.ready and found.geometry.profile == "Made up"
    (run / "example_0001.txt").unlink()
    found = LocalRunFolder(profiles).overview(str(run), time.time())
    assert found.problem == NO_ANGLE.format(file="example_0001.edf", profile="Made up")
    reader, values = frames.FrameReader(), frames.geometry_record(geometry)
    with pytest.raises(ValueError, match="states no incidence angle"):
        reader.read(str(run / "example_0001.edf"), values, None)
    assert "{file}" in FRAME_WITHOUT_ANGLE
    facts, *_rest = reader.read(str(run / "example_0001.edf"), dict(values, incidence_deg=0.2), None)
    assert (facts.alpha_deg, facts.alpha_source) == (0.2, "instrument profile")


def test_the_spray_log_is_found_beside_the_frames_or_above_and_followed_as_it_grows(tmp_path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "notes.csv").write_text("time\n2026-01-01T12:00:00\n", encoding="utf-8")  # no such word in its name
    assert spray_log(run) == (None, spray_log(run)[1]) and spray_log(run)[1].times == ()
    (tmp_path / "events.csv").write_text("time,label\n2026-01-01T12:00:05,second\n2026-01-01T12:00:00,first\n", encoding="utf-8")
    path, pulses = spray_log(run)
    assert path.name == "events.csv" and pulses.labels == ("first", "second")
    (run / "Spray_Log.csv").write_text("pulse,time\nnot a time,\n", encoding="utf-8")  # not a usable log yet
    assert spray_log(run)[0].name == "events.csv"


def test_the_pulses_of_a_live_run_are_read_again(example, tmp_path) -> None:
    run = copied(example, tmp_path / "run", range(1, 12))
    log = (run / "spray_log.csv").read_text(encoding="utf-8").splitlines()
    (run / "spray_log.csv").unlink()
    folder = LocalRunFolder(None)
    found = folder.overview(str(run), time.time())
    assert not found.pulses.times and found.before_first_pulse is None and folder.pulses(found) is found
    (run / "spray_log.csv").write_text("\n".join(log[:2]) + "\n", encoding="utf-8")
    newer = folder.pulses(found)
    assert len(newer.pulses.times) == 1 and newer.before_first_pulse == 8 and folder.pulses(newer) is newer


def test_frames_are_listed_by_number_in_the_format_most_of_them_have(tmp_path) -> None:
    for name in ("f_10.tif", "f_9.tif", "f_2.TIF", "thumbnail.edf", "readme.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert [Path(p).name for p in frames.list_frames(tmp_path)] == ["f_2.TIF", "f_9.tif", "f_10.tif"]


def test_a_new_frame_waits_for_its_side_file_where_the_others_have_one(example, tmp_path) -> None:
    run = copied(example, tmp_path / "run", [1, 2, 3])
    known = frozenset(frames.list_frames(run)[:1])
    assert [(Path(e.path).name, e.complete) for e in frames.look(run, known)] == [
        ("example_0002.edf", True), ("example_0003.edf", True)]
    (run / "example_0003.txt").unlink()
    assert [e.complete for e in frames.look(run, known)] == [True, False]
    (run / "example_0003.txt").write_text("Motors: 6\nSample X", encoding="ascii")  # still being written
    assert [e.complete for e in frames.look(run, known)] == [True, False]
    data = (run / "example_0002.edf").read_bytes()
    (run / "example_0002.edf").write_bytes(data[: len(data) // 2])
    assert frames.look(run, known)[0].complete is False
    for path in run.glob("*.txt"):
        path.unlink()
    assert [e.complete for e in frames.look(run, known)] == [False, True]  # no frame has one: only its own size counts


# -- frames on the cells -------------------------------------------------------------------------------------------------


def prepared(example: Path, mask: str = "") -> tuple[dict, dict]:
    found = LocalRunFolder(None).overview(str(example), time.time())
    values = found.geometry.values
    out = worker.prepare_run({"frames": list(found.frames[:8]), "geometry": values, "mask": mask},
                             lambda *_args: None, lambda: False)
    return values, out


def test_the_first_frames_give_the_bare_substrate_at_every_angle(example) -> None:
    _values, out = prepared(example)
    assert [one["alpha_deg"] for one in out["angles"]] == [0.1, 0.25, 0.4, 0.6] and out["failed"] == []
    for one in out["angles"]:
        cells = cells_from_dict(one["cells"])
        assert len(cells.frames) == 2 and cells.seconds == 2.0 and cells.frames[0].sha256
        assert np.array_equal(cells.exposure, 2.0 * cells.pixels) and cells.counts.sum() > 1e5
        assert one["left_out"]["gaps_and_mask"] > 10000 and one["left_out"]["shadow"] == 0


def test_a_frame_is_put_on_the_cells_without_its_specular_spot_gaps_codes_and_mask(example, tmp_path) -> None:
    values, _out = prepared(example)
    path = str(example / "example_0012.edf")
    plain = cells_from_dict(worker.read_frame({"path": path, "geometry": values, "mask": "", "shadows": []}, None, None)["cells"])
    assert plain.alpha_deg == 0.4 and plain.frames[0].time == pytest.approx(
        example_run.BEGAN.timestamp() + example_run.schedule()[11][0])
    assert plain.frames[0].alpha_source.startswith("side file") and plain.frames[0].monitors["I1"] == 50000.0
    assert plain.counts.max() < 50000  # the specular spot holds 20 000 in every pixel of it
    shape, _geometry = example_run.detector()
    mask = np.zeros(shape, bool)
    mask[:, : shape[1] // 2] = True
    np.save(tmp_path / "mask.npy", mask)
    half = cells_from_dict(worker.read_frame({"path": path, "geometry": values, "mask": str(tmp_path / "mask.npy"),
                                              "shadows": [{"alpha_deg": 0.4, "mask": pack_mask(~mask)},
                                                          {"alpha_deg": 0.1, "mask": pack_mask(mask)}]}, None, None)["cells"])
    assert half.pixels.sum() == 0  # masked on one side, the shadow of the nearest angle on the other
    np.save(tmp_path / "small.npy", mask[:10])
    with pytest.raises(ValueError, match="The mask has 487 × 10 pixels"):
        worker.read_frame({"path": path, "geometry": values, "mask": str(tmp_path / "small.npy"), "shadows": []}, None, None)
    with pytest.raises(ValueError, match="another size"):
        worker.read_frame({"path": path, "geometry": values, "mask": "", "shadows": [
            {"alpha_deg": 0.4, "mask": pack_mask(mask[:10])}]}, None, None)


def test_arrays_and_masks_survive_the_way_to_a_process_and_back(example) -> None:
    _values, out = prepared(example)
    cells = cells_from_dict(out["angles"][0]["cells"])
    again = cells_from_dict(cells_to_dict(cells), np.float32)
    assert again.counts.dtype == np.float32 and np.array_equal(again.counts, cells.counts) and again.frames == cells.frames
    mask = np.random.default_rng(1).random((31, 17)) < 0.2
    assert np.array_equal(unpack_mask(pack_mask(mask)), mask)


# -- networks ----------------------------------------------------------------------------------------------------------------


def test_a_network_must_match_its_record_and_this_model(tmp_path) -> None:
    path = write_network(tmp_path / "ok")
    loaded = load_network(path)
    assert loaded.substrate == "si" and loaded.slot(0.42) == 2 and loaded.slot(0.5) is None and loaded.fits_energy(10.05)
    cases = {"version": ({"version": family.VERSION + 1}, network.OTHER_MODEL.split("{")[0]),
             "parameters": ({"parameters": [{"name": "R_small", "low": 3.0, "high": 9.0, "log": False}]},
                            network.OTHER_PARAMETERS),
             "cells": ({"grid": {"kz_edges": list(GRID.kz_edges[:-1]), "qy_edges": list(GRID.qy_edges)}},
                       network.OTHER_CELLS)}
    for name, (changes, reason) in cases.items():
        with pytest.raises(NetworkFileError) as error:
            load_network(write_network(tmp_path / name, **changes))
        assert reason in str(error.value) and "cannot be used" in str(error.value), name
    path.write_bytes(path.read_bytes()[:-1] + b"?")
    with pytest.raises(NetworkFileError) as error:
        load_network(path)
    assert str(error.value) == NETWORK_OTHER.format(file="spray_si.npz", record="spray_si.json")
    path.with_suffix(".json").unlink()
    with pytest.raises(NetworkFileError) as error:
        load_network(path)
    assert str(error.value) == NETWORK_RECORD.format(file="spray_si.npz", record="spray_si.json")


def test_an_installed_network_is_found_for_its_substrate_and_photon_energy(example, tmp_path) -> None:
    folder = tmp_path / "user" / "networks"
    spray = service(None, networks=folder)
    geometry = LocalRunFolder(None).overview(str(example), time.time()).geometry
    assert spray.network("si", geometry) == (None, "")
    info = spray.install_network(str(write_network(tmp_path / "download")))
    assert Path(info.path) == folder / "spray_si.npz" and (folder / "spray_si.json").is_file()
    assert spray.network("si", geometry)[0] == info and spray.network("cnf", geometry) == (None, "")
    found, problem = spray.network("si", replace(geometry, energy_kev=11.9))
    assert found is None and "10 keV" in problem and "11.9 keV" in problem
    (folder / "spray_si.json").write_text("{}", encoding="utf-8")
    os.utime(folder / "spray_si.npz", (1.0, 1.0))
    assert "is not the file its record" in spray.network("si", geometry)[1]
    with pytest.raises(NetworkFileError):
        NetworkLibrary(None).install(write_network(tmp_path / "other"))


def test_the_network_is_asked_with_the_frames_at_its_angles_that_have_bare_frames(example, tmp_path) -> None:
    values, out = prepared(example)
    bare = {one["alpha_deg"]: one["cells"] for one in out["angles"]}
    shadows = [{"alpha_deg": one["alpha_deg"], "mask": one["mask"]} for one in out["angles"]]
    shown = [worker.read_frame({"path": str(example / f"example_{n:04d}.edf"), "geometry": values, "mask": "",
                                "shadows": shadows}, None, None)["cells"] for n in (12, 13)]
    payload = {"network": str(write_network(tmp_path)), "geometry": values, "cells": shown, "bare": [bare[0.4], bare[0.25]]}
    both = worker.estimate_state(payload, None, None)
    assert both["angles"] == [0.4, 0.25] and len(both["estimates"]) == len(family.parameters("si"))
    assert all(one["low"] <= one["value"] <= one["high"] for one in both["estimates"])
    one = worker.estimate_state(dict(payload, bare=[bare[0.4], None]), None, None)
    assert one["angles"] == [0.4] and not np.allclose(unpack(one["mean"]), unpack(both["mean"]))
    nothing = worker.estimate_state(dict(payload, bare=[None, None]), None, None)
    assert nothing["mean"] is None and nothing["estimates"] == []


def test_the_rows_next_to_the_horizon_do_not_reach_the_network(example, tmp_path) -> None:
    """It is trained without them; counts there change nothing."""
    values, out = prepared(example)
    cells = cells_from_dict(out["angles"][2]["cells"])
    payload = {"network": str(write_network(tmp_path)), "geometry": values, "bare": [out["angles"][2]["cells"]]}
    before = worker.estimate_state(payload | {"cells": [cells_to_dict(cells)]}, None, None)
    cells.counts[:8] += 1000.0
    after = worker.estimate_state(payload | {"cells": [cells_to_dict(cells)]}, None, None)
    assert np.allclose(unpack(before["mean"]), unpack(after["mean"]))


# -- records -----------------------------------------------------------------------------------------------------------------------


def test_delayed_recovery_writes_the_same_complete_record_as_a_writable_folder(tmp_path) -> None:
    from src.gimap.features.prediction.application.analysis import Analysis
    from src.gimap.features.prediction.application.record_keeper import RecordKeeper
    from tests.test_spray_run import NETWORK, Workers, drive as finish_steps, overview

    target = tmp_path / "records"
    blocked = tmp_path / "unavailable"
    blocked.write_bytes(b"keep")
    direct, retry = (RecordKeeper(LocalRecords(), parent) for parent in (target, blocked))
    run = Analysis(overview(6, pulses=(10.0, 13.5), before=2), RunSettings(), NETWORK, Workers(), direct)
    finish_steps(run)
    run.stop()
    entries = [json.loads(line) for line in (direct.folder / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    retry.start(entries[0])
    for entry in entries[1:-1]:
        retry.write(entry)
    retry.finish(run.run)
    assert retry.problem
    retry.move_to(blocked)
    assert retry.problem and blocked.read_bytes() == b"keep"
    retry.move_to(target)
    assert not retry.problem and direct.folder != retry.folder
    for name in ("run.jsonl", "states.csv"):
        assert (direct.folder / name).read_bytes() == (retry.folder / name).read_bytes()


def test_table_publish_failure_preserves_existing_table(tmp_path, monkeypatch) -> None:
    path = tmp_path / "values.csv"
    path.write_bytes(b"prior values")

    def denied(self, destination):
        assert self.parent == tmp_path and destination == path
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "replace", denied)
    with pytest.raises(PermissionError, match="locked"):
        LocalRecords().write_table(path, [], ["value"], [["new"]])
    assert path.read_bytes() == b"prior values" and list(tmp_path.iterdir()) == [path]


def test_a_record_folder_is_never_reused_and_a_table_is_readable(tmp_path) -> None:
    records = LocalRecords()
    first, second = (records.open(tmp_path / "gimap_analysis", {"type": "run"}) for _ in range(2))
    first.write({"type": "state", "name": "café"})
    with pytest.raises(ValueError):
        first.write({"value": math.nan})  # a record is plain JSON
    for one in (first, second):
        one.close()
    assert first.folder != second.folder and first.folder.parent == tmp_path / "gimap_analysis"
    lines = (first.folder / "run.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["type"] for line in lines] == ["run", "state"] and "café" in lines[1]
    records.write_table(tmp_path / "t.csv", ["a note"], ["frame", "x"], [['a,"b".edf', "1"]])
    assert (tmp_path / "t.csv").read_text(encoding="utf-8-sig") == '# a note\nframe,x\n"a,""b"".edf",1\n'


# -- the whole way -------------------------------------------------------------------------------------------------------------------


def drive(analysis, seconds: float = 120.0) -> list[str]:
    """Run the analysis' steps in this thread; the names of the steps."""
    done, end = [], time.monotonic() + seconds
    while time.monotonic() < end:
        steps = [step for step in (analysis.next_step(lane) for lane in LANES) if step is not None]
        if not steps:
            return done
        for step in steps:
            done.append(step.what)
            try:
                value = step.work(lambda *_args: None)
            except WorkerFailed as error:
                step.failed(str(error))
            else:
                step.done(value)
    raise AssertionError("the analysis takes too long")


def test_a_run_is_analysed_with_a_network_and_recorded(example, tmp_path) -> None:
    run = copied(example, tmp_path / "run", [1, 2, 3, 4, 5, 6, 7, 8, 12, 13])
    runner = Here()
    spray = service(ProcessWorkers(runner, runner, runner), networks=tmp_path / "networks")
    spray.install_network(str(write_network(tmp_path / "download")))
    analysis = spray.analyse(spray.overview(str(run)), RunSettings(fit=False))
    steps = drive(analysis)
    assert not analysis.problem and analysis.take_messages() == [] and analysis.finished
    assert steps.count("frame") == steps.count("estimate") == 2 and steps.count("rank") == 1
    last = analysis.run.results[-1]
    assert last.angles == (0.25, 0.4) and last.pulse == 1 and last.excess is not None
    assert len(last.network.estimates) == len(family.parameters("si"))
    gains = analysis.run.advice[-1].gains
    assert sorted(gain.alpha_deg for gain in gains) == [0.1, 0.25, 0.4, 0.6]
    assert analysis.run.advice[-1].based_on == "network" and all(gain.bits > 0 for gain in gains)
    analysis.stop()
    folder = run / "gimap_analysis"
    record, = folder.iterdir()
    assert sorted(path.name for path in record.iterdir()) == ["run.jsonl", "states.csv"]
    lines = [json.loads(line) for line in (record / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [line["type"] for line in lines] == ["run", "state", "state", "advice", "end"]
    assert lines[0]["network"]["name"] == "spray_si" and lines[0]["spray_log"] == "spray_log.csv"
    spray.export_table(analysis.run, str(tmp_path / "values.csv"))
    assert (tmp_path / "values.csv").read_bytes() == (record / "states.csv").read_bytes()
    frames_now = spray.overview(str(run)).frames
    assert len(frames_now) == 10  # the record's folder holds no frames


def test_a_failed_or_stopped_job_raises_what_happened() -> None:
    class Runner(Here):
        def __init__(self, status, error):
            super().__init__()
            self.result = (status, error)

        def run(self, request, on_progress=None):
            status, error = self.result
            return JobResult(request.job_id, status, error=error)

    def ask(status, error):
        runner = Runner(status, error)
        return ProcessWorkers(runner, runner, runner).read("f.edf", _Geometry(), "", ())

    with pytest.raises(WorkerStopped):
        ask("cancelled", JobError("cancelled", "Job was cancelled."))
    with pytest.raises(WorkerStopped):
        ask("failed", JobError("handler_error", "Cancelled", "Cancelled"))
    with pytest.raises(WorkerFailed, match="exceeded"):
        ask("timed_out", JobError("timeout", "Job exceeded timeout"))


class _Geometry:
    values = {}


def test_the_processes_read_rank_and_fit_side_by_side(example, tmp_path) -> None:
    """Real worker processes: frames are read in one while a fit runs in another, and Stop ends the fit."""
    import threading

    from src.gimap.integrations.jobs import KeptProcessJobRunner

    run = copied(example, tmp_path / "run", [*range(1, 10), 12])
    runners = tuple(KeptProcessJobRunner() for _ in range(3))
    workers = ProcessWorkers(*runners)
    spray = service(workers)
    analysis = spray.analyse(spray.overview(str(run)), RunSettings(record=False))
    try:
        step = analysis.next_step("frames")
        step.done(step.work(lambda *_args: None))
        step = analysis.next_step("frames")
        step.done(step.work(lambda *_args: None))
        assert len(analysis.run.results) == 1 and analysis.run.want_fit(0)
        fitting, said, outcome = analysis.next_step("fits"), [], []

        def fit():
            try:
                outcome.append(fitting.work(lambda _done, _total, text: said.append(text)))
            except WorkerFailed as error:
                outcome.append(error)

        thread = threading.Thread(target=fit, daemon=True)
        thread.start()
        deadline = time.monotonic() + 60
        while not said and time.monotonic() < deadline:
            time.sleep(0.02)
        assert said  # the fit says what it is doing
        step = analysis.next_step("frames")
        step.done(step.work(lambda *_args: None))  # the next frame does not wait for it
        assert len(analysis.run.results) == 2 and not outcome
        workers.stop()
        thread.join(20)
        assert isinstance(outcome[0], WorkerStopped)
    finally:
        workers.shutdown()
    assert not any(runner.alive for runner in runners)


def test_relocation_keeps_a_complete_copy_and_marks_only_the_interrupted_record(tmp_path):
    from src.gimap.features.prediction.application.analysis import Analysis
    from src.gimap.features.prediction.application.record_keeper import RecordKeeper
    from tests.test_spray_run import NETWORK, Workers, drive as finish_steps, overview

    old, new, archive = (tmp_path / name for name in ("old", "new", "archive"))
    keeper = RecordKeeper(LocalRecords(), old)
    run = Analysis(overview(6, pulses=(10.0, 13.5), before=2), RunSettings(), NETWORK, Workers(), keeper)
    finish_steps(run)
    first = keeper.folder
    prefix = (first / "run.jsonl").read_bytes()
    keeper.move_to(first.parent)
    assert keeper.folder == first
    keeper.move_to(new)
    second = keeper.folder
    assert (second / "run.jsonl").read_bytes() == prefix
    assert not (first / "states.csv").exists()
    assert json.loads((first / "run.jsonl").read_bytes()[len(prefix):]) == {"type": "relocated"}
    run.stop()
    keeper.move_to(archive)
    for name in ("run.jsonl", "states.csv"):
        assert (second / name).read_bytes() == (keeper.folder / name).read_bytes()


def test_failed_relocation_keeps_the_working_destination(tmp_path):
    from src.gimap.features.prediction.application.record_keeper import RecordKeeper
    from tests.test_spray_run import Records

    records = Records()
    keeper = RecordKeeper(records, tmp_path / "working")
    keeper.start({"type": "run"})
    keeper.write({"type": "state", "number": 1})
    old = keeper.folder
    records.broken.add(tmp_path / "blocked")
    assert keeper.move_to(tmp_path / "blocked")
    assert keeper.folder == old and not keeper.problem
    keeper.write({"type": "state", "number": 2})
    assert [row["type"] for row in records.lines[old]] == ["run", "state", "state"]
    keeper.move_to(tmp_path / "saved")
    assert records.lines[keeper.folder] == records.lines[old][:3]


def test_relocation_keeps_the_completed_pair_after_a_failed_copy(tmp_path, monkeypatch):
    from src.gimap.features.prediction.application.analysis import Analysis
    from src.gimap.features.prediction.application.record_keeper import RecordKeeper
    from tests.test_spray_run import NETWORK, Workers, drive as finish_steps, overview

    writer = LocalRecords()
    keeper = RecordKeeper(writer, tmp_path / "direct")
    analysis = Analysis(overview(6, pulses=(10.,), before=2), RunSettings(), NETWORK, Workers(), keeper)
    finish_steps(analysis)
    analysis.stop()
    first = keeper.folder
    with monkeypatch.context() as patch:
        def full(*_args):
            raise OSError("no space")
        patch.setattr(writer, "write_table", full)
        assert "no space" in keeper.move_to(tmp_path / "full")
        assert keeper.folder == first and not keeper.problem
    keeper.move_to(tmp_path / "another")
    for name in ("run.jsonl", "states.csv"):
        assert (first / name).read_bytes() == (keeper.folder / name).read_bytes()

@pytest.mark.parametrize("given", [None, 0, float("nan"), -2.])
def test_bad_exposure_is_flagged_even_if_the_fallback_matches_the_neighbor(given):
    from types import SimpleNamespace
    from src.gimap.features.prediction.application.record import image_entry
    from src.gimap.features.prediction.infrastructure.payloads import facts_to_dict
    from src.gimap.features.prediction.domain.run import FrameFacts
    source = SimpleNamespace(metadata={"exposure_time_s": given})
    frame = frames.facts(source, "second.edf", .4, digest=False)
    valid = FrameFacts("first.edf", .4, "header", 1., 9.)
    assert FrameFacts(**facts_to_dict(frame)) == frame
    summary = image_entry((valid, frame))
    assert summary["exposure_s"] is None and summary["used_exposure_s"] == 2.
    assert summary["assumed_frames"] == 1
    assert [f["exposure_source"] for f in summary["frames"]] == ["metadata", "assumed_1s"]
    assert summary["end_span_s"] is None


def test_copy_with_only_whole_seconds_cannot_move_sample_frames_into_the_bare_reference():
    from types import SimpleNamespace
    from src.gimap.shared.events import stamp_seconds
    from src.gimap.features.prediction.domain.run import Pulses

    base = "2024-06-08T10:12:"
    paths = ("start", "bare", "sample", "end")
    clocks = dict(zip(paths, ["02.88", "03.12", "03.67", "04.27"]))
    def read(path):
        value = clocks[path]
        return SimpleNamespace(metadata={"timestamp": base + value[:2], "file_time": base + value})

    folder = LocalRunFolder(None, read)
    pulse = Pulses((stamp_seconds(base + "03.50"),))
    assert folder._before(paths, pulse) == (2, False)
    # A frame known only to the second of the pulse is not taken for the substrate; the frames before it are.
    clocks["sample"] = "03"
    assert folder._before(paths, pulse) == (2, True)
    clocks["sample"] = "03.67"
    assert folder._before(paths, pulse) == (2, False)
    def copied(path):
        return SimpleNamespace(metadata={"timestamp": base + clocks[path][:2], "file_time": base + "56.42"})
    folder = LocalRunFolder(None, copied)
    assert folder._before(paths, pulse) == (1, True)
    assert folder._before(paths, Pulses((stamp_seconds(base + "03"),))) == (1, True)
    assert folder._before(("start", "end"), pulse) == (1, False)
    assert folder._before(("bare", "sample", "end"), pulse) == (0, True)


def test_frames_sharing_the_whole_second_of_the_first_pulse_follow_the_numbers_of_their_names(tmp_path):
    from types import SimpleNamespace
    from src.gimap.shared.events import stamp_seconds
    from src.gimap.features.prediction.domain.run import Pulses

    base = "2024-06-08T10:12:"
    seconds = {2: "01", 3: "02", 4: "03", 5: "03", 10: "03", 11: "04"}  # img_10 was taken after img_5
    for number in seconds:
        (tmp_path / f"img_{number}.edf").write_bytes(b"")
    paths = frames.list_frames(tmp_path)
    assert [Path(path).stem for path in paths] == ["img_2", "img_3", "img_4", "img_5", "img_10", "img_11"]
    read = lambda path: SimpleNamespace(metadata={"timestamp": base + seconds[int(Path(path).stem[4:])]})
    folder = LocalRunFolder(None, read)
    assert folder._before(paths, Pulses((stamp_seconds(base + "03.40"),))) == (2, True)
    assert folder._before(paths, Pulses((stamp_seconds(base + "04.40"),))) == (5, True)
    assert folder._before(paths, Pulses((stamp_seconds(base + "05.40"),))) == (6, False)


def test_log_arriving_ahead_of_the_frames_rechecks_only_ready_exposures(example, tmp_path):
    run = copied(example, tmp_path / "run", range(1, 7))
    folder = LocalRunFolder(None)
    initial = replace(folder.overview(str(run), time.time()), live=True)
    assert initial.before_first_pulse == 6
    copied(example, run, range(7, 11))
    ready = frames.list_frames(str(run))
    # More files can be on disk than the watcher has verified.
    pending = folder.pulses(initial, ready[:7])
    assert pending.pulse_timing(7) == "waiting"
    assert pending.before_first_pulse == 7
    assert folder.pulses(pending, ready[:7]) is pending
    final = folder.pulses(pending, ready)
    assert final.before_first_pulse == 8 and final.pulse_timing(10) == ""
    assert folder.pulses(final, ready) is final


@pytest.mark.parametrize("stamp,written,expected", [
    ("01", "01.780", "file_time"), ("01", "04", "timestamp"),
    ("01", "", "timestamp"), ("", "02", "file_time"), ("", "", None),
])
def test_end_time_source_survives_process_and_record(stamp, written, expected):
    from types import SimpleNamespace
    from src.gimap.features.prediction.application.record import frame_entry
    from tests.test_spray_run import cells
    base = "2024-01-03T11:23:"
    meta = {"timestamp": base + stamp if stamp else "", "file_time": base + written if written else ""}
    frame = frames.facts(SimpleNamespace(metadata=meta), "image.edf", .4, digest=False)
    item = replace(cells("image.edf"), frames=(frame,))
    entry = frame_entry(cells_from_dict(cells_to_dict(item), np.float32).frames[0])
    assert entry["end_time_source"] == expected
    assert entry["end_time"] == frames.frame_time(meta)


def test_reference_worker_keeps_all_exposures_in_a_same_angle_group(monkeypatch):
    from src.gimap.features.prediction.domain.run import BareFrames
    from tests.test_spray_run import cells

    def read(path, geometry, mask):
        return cells(path).frames[0], np.ones((5, 5)), np.ones((5, 5), dtype=bool), {}

    monkeypatch.setattr(worker._READER, "read", read)
    monkeypatch.setattr(worker._READER, "cells", lambda facts, *args: cells(Path(facts.path).name))
    monkeypatch.setattr(worker, "shadow", lambda total, valid: ~valid)
    paths = [f"example{i:02d}.edf" for i in range(21)]
    result = worker.prepare_run({"frames": paths, "geometry": {}, "mask": ""}, lambda *_: None, lambda: False)
    assert not result["failed"] and len(result["angles"]) == 1
    bare = BareFrames()
    assert bare.add(cells_from_dict(result["angles"][0]["cells"]))
    assert bare.count(.4) == 21
    assert [Path(f.path).name for f in bare.frames_at(.4)] == paths
