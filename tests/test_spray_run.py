"""The analysis of a spray run without files or processes: which frames make a state, what is done next, what is
written down. Made-up frames on the cells; nothing is fitted."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.prediction.application import live_run, pictures, record, summary
from src.gimap.features.prediction.application.analysis import LANES, Analysis
from src.gimap.features.prediction.application.frame_watch import INCOMPLETE_REST_S, FolderEntry, FrameWatch
from src.gimap.features.prediction.application.live_run import LiveRun, spread
from src.gimap.features.prediction.application.messages import MESSAGES, NEEDS_BARE, NO_BARE_YET
from src.gimap.features.prediction.application.models import (Advice, Geometry, NetworkEstimate, NetworkInfo, Overview,
                                                              Reference, RunSettings)
from src.gimap.features.prediction.application.ports import WorkerFailed
from src.gimap.features.prediction.application.record_keeper import RecordKeeper, default_folder
from src.gimap.features.prediction.domain.run import (BareFrames, Cells, FrameFacts, Pulses, StateBuilder, StateRules,
                                                      add, excess)
from src.gimap.features.prediction.domain.spray import family
from src.gimap.features.prediction.domain.spray.fit import Fit, estimates
from src.gimap.features.prediction.domain.spray.grid import default_grid
from src.gimap.features.prediction.domain.spray.information import Gain
from src.gimap.shared.version import SOFTWARE

GRID = default_grid()
SIZE = len(family.parameters("si"))
GEOMETRY = Geometry("made_up.poni", {"incidence_deg": 0.0}, 10.0)


def cells(name: str, alpha: float = 0.4, time: float | None = 0.0, *, seconds: float = 1.0, level: float = 10.0) -> Cells:
    shape = GRID.shape
    facts = FrameFacts(f"C:/run/{name}", alpha, "side file", seconds, time, sha256="0" * 64)
    return Cells(alpha, np.full(shape, level), np.ones(shape), np.full(shape, seconds), (facts,))


def a_fit(number: int = 0, *, error: float = 0.03, z: float = 0.0, alternatives=(), angles=(0.4,)) -> Fit:
    values = np.full(SIZE, z)
    return Fit("si", 10.0, angles, estimates("si", values, np.full(SIZE, 0.2)), np.append(values, [0.0] * len(angles)),
               0.04 * np.eye(SIZE), (0.0,) * len(angles), 1.0, error, "the last fit", 1.0, False,
               tuple(np.full(GRID.shape, 8.0) for _ in angles), tuple(alternatives))


def an_estimate(z: float = 0.3) -> NetworkEstimate:
    mean, sigma = np.full(SIZE, z), np.full(SIZE, 0.5)
    return NetworkEstimate(estimates("si", mean, sigma), mean, sigma)


def overview(count: int, *, live: bool = False, pulses=(), before: int | None = None) -> Overview:
    frames = tuple(f"C:/run/f{number:04d}.edf" for number in range(count))
    return Overview("C:/run", frames, live, Pulses(tuple(pulses)), "spray_log.csv" if pulses else "", before, "Made Up",
                    (10, 10), GEOMETRY)


def references(*angles: float) -> list[Reference]:
    return [Reference(cells("bare.edf", angle, -10.0), {"shape": [1, 1], "bits": ""}, {"shadow": 0}) for angle in angles]


# -- states --------------------------------------------------------------------------------------------------------


def test_a_state_adds_short_frames_of_one_angle_and_keeps_recent_frames_at_others() -> None:
    builder = StateBuilder(StateRules(sum_seconds=0.3, context_seconds=5.0), Pulses((100.0, 110.0)))
    builder.take(cells("old", 0.1, 99.5))  # before the pulse: another sample
    builder.take(cells("a", 0.25, 101.0))
    for number in range(4):
        state = builder.take(cells(f"s{number}", 0.4, 103.0 + 0.1 * number, seconds=0.1))
    assert [frame.path[-2:] for frame in state.cells[0].frames] == ["s1", "s2", "s3"]  # 0.3 s of them
    assert state.cells[0].seconds == pytest.approx(0.3) and state.cells[0].counts[0, 0] == 30.0
    assert state.angles == (0.4, 0.25) and state.pulse == 1 and state.since_pulse == pytest.approx(3.3)
    late = builder.take(cells("late", 0.4, 109.0))
    assert late.angles == (0.4,)  # the frame at 0.25° is 8 s old
    after = builder.take(cells("after", 0.4, 110.5))
    assert after.pulse == 2 and len(after.cells[0].frames) == 1


def test_frames_without_a_time_stay_single_states() -> None:
    builder = StateBuilder(StateRules(), Pulses())
    builder.take(cells("a", 0.25, None))
    state = builder.take(cells("b", 0.4, None))
    assert state.angles == (0.4,) and state.since_pulse is None and state.pulse == 0


def test_a_sum_keeps_only_cells_every_frame_sees_and_bare_frames_have_a_limit() -> None:
    first, second = cells("a"), cells("b")
    second.pixels[0, 0] = 0.0
    total = add([first, second])
    assert total.pixels[0, 0] == 0.0 and total.exposure[1, 1] == 2.0 and len(total.frames) == 2
    bare = BareFrames()
    assert all(bare.add(cells(f"{n}")) for n in range(20)) and not bare.add(cells("one too many"))
    assert bare.count(0.41) == 20 and bare.at(0.41) is not None and bare.at(0.5) is None and bare.angles() == (0.4,)


def test_the_excess_is_the_share_above_the_bare_substrate() -> None:
    assert excess(cells("a", level=15.0), cells("bare", level=10.0), GRID.rows, GRID.columns) == pytest.approx(0.5)
    assert excess(cells("a"), None, GRID.rows, GRID.columns) is None


# -- new frames in the folder ----------------------------------------------------------------------------------------


def test_a_frame_is_taken_once_it_is_whole() -> None:
    watch = FrameWatch(["old.edf"])
    whole = FolderEntry("new.edf", (10, 1), True)
    tif = FolderEntry("new.tif", (10, 1))
    partial = FolderEntry("part.edf", (5, 1), False)
    assert watch.take([FolderEntry("old.edf", (10, 1), True), whole, tif, partial], now=0.0) == ["new.edf"]
    assert watch.unsettled == 2
    assert watch.take([tif, FolderEntry("part.edf", (8, 2), False)], now=1.0) == ["new.tif"]  # unchanged at two looks
    assert watch.take([FolderEntry("part.edf", (8, 2), False)], now=2.0) == []
    late = watch.take([FolderEntry("part.edf", (8, 2), False)], now=1.0 + INCOMPLETE_REST_S)  # damaged: taken all the same
    assert late == ["part.edf"] and watch.unsettled == 0
    assert watch.take([FolderEntry("gone.tif", (1, 1))], now=9.0) == [] and watch.take([], now=10.0) == []
    assert watch.unsettled == 0 and {"old.edf", "new.edf", "new.tif", "part.edf"} == set(watch.known)


# -- what to do next -----------------------------------------------------------------------------------------------------


def test_spread_keeps_the_first_and_the_last() -> None:
    assert spread(list(range(5)), 10) == [0, 1, 2, 3, 4]
    chosen = spread(list(range(100)), 7)
    assert chosen[0] == 0 and chosen[-1] == 99 and len(chosen) == 7


def test_the_frames_before_the_first_pulse_show_the_substrate() -> None:
    run = LiveRun(overview(10, pulses=(50.0,), before=3), RunSettings())
    frames, bare = run.reference_frames()
    assert [Path(f).stem for f in frames] == ["f0000", "f0001", "f0002"] and bare
    assert run.set_references(references(0.25, 0.4), True) == ""
    assert run.reference_frames() is None
    assert Path(run.next_frame()).stem == "f0003" and run.next_frame() is None  # one at a time
    assert [c.alpha_deg for c in run.candidates()] == [0.25, 0.4]


def test_a_given_number_of_bare_frames_comes_before_the_spray_log() -> None:
    run = LiveRun(overview(10, pulses=(50.0,), before=0), RunSettings(bare_frames=2))
    frames, bare = run.reference_frames()
    assert len(frames) == 2 and bare


def test_without_bare_frames_silicon_is_modelled_and_a_cellulose_film_cannot_be_analysed() -> None:
    silicon = LiveRun(overview(30), RunSettings())
    frames, bare = silicon.reference_frames()
    assert len(frames) == live_run.SHADOW_FRAMES and not bare
    assert silicon.set_references(references(0.4), False) == "" and silicon.bare.angles() == ()
    assert Path(silicon.next_frame()).stem == "f0000"  # they are analysed too
    film = LiveRun(overview(30), RunSettings(substrate="cnf"))
    assert film.set_references(references(0.4), False) == NEEDS_BARE
    logged = LiveRun(overview(30, pulses=(1.0,), before=0), RunSettings(substrate="cnf"))
    assert logged.set_references(references(0.4), False) == NO_BARE_YET


def test_a_live_run_waits_for_what_shows_the_substrate() -> None:
    film = LiveRun(overview(30, live=True), RunSettings(substrate="cnf"))
    assert film.waits_for_pulse and film.reference_frames() is None
    film.set_pulses(Pulses((5.0,)), 30)  # the pulse is logged, its first frame is not there yet
    assert not film.waits_for_pulse and film.reference_frames() is None
    film.add_files(["C:/run/f0030.edf"])
    assert len(film.reference_frames()[0]) == 30
    few = LiveRun(overview(3, live=True), RunSettings())
    assert few.reference_frames() is None  # the shadows on the detector need a few frames
    few.add_files([f"C:/run/n{n}.edf" for n in range(7)])
    assert len(few.reference_frames()[0]) == live_run.SHADOW_FRAMES
    given = LiveRun(overview(3, live=True), RunSettings(bare_frames=5))
    assert given.reference_frames() is None


def test_a_live_run_stays_with_its_newest_frame_after_its_history() -> None:
    run = LiveRun(overview(200, live=True, pulses=(0.0,), before=10), RunSettings())
    run.set_references(references(0.4), True)
    assert run.progress.waiting == live_run.LIVE_HISTORY and run.progress.skipped == 190 - live_run.LIVE_HISTORY
    for number in range(live_run.LIVE_HISTORY):
        run.next_frame()
        run.add_files([f"C:/run/new{number}.edf"])  # they come faster than they are read
        run.add_result(run.frame_read(cells(f"h{number}", time=float(number))), None)
    assert Path(run.next_frame()).stem == f"new{live_run.LIVE_HISTORY - 1}"
    run.frame_failed()
    assert run.idle and run.progress.failed == 1 and run.progress.frames == 200 + live_run.LIVE_HISTORY


def analysed(run: LiveRun, frames: list[Cells], network: NetworkEstimate | None = None) -> None:
    for one in frames:
        run.next_frame()
        run.add_result(run.frame_read(one), network)


def test_a_finished_run_fits_the_last_state_before_every_pulse_from_the_last_fit() -> None:
    run = LiveRun(overview(7, pulses=(10.0, 20.0), before=1), RunSettings())
    run.set_references(references(0.4), True)
    analysed(run, [cells(f"{t}", time=t) for t in (11.0, 15.0, 21.0, 25.0, 26.0)])
    assert run.next_fit().number == 1  # the run may have more frames of the last interval
    run.add_fit(1, a_fit(z=0.7))
    analysed(run, [cells("27", time=27.0)])
    task = run.next_fit()
    assert task.number == 5 and [label for label, _z in task.starts] == [live_run.FROM_LAST_FIT]
    assert np.allclose(task.starts[0][1], 0.7)
    assert run.next_fit() is None
    assert run.want_fit(3) and run.waits_for_fit(3) and run.next_fit().number == 3 and not run.want_fit(99)


def test_without_fits_only_the_states_asked_for_are_fitted() -> None:
    run = LiveRun(overview(3, pulses=(10.0,), before=1), RunSettings(fit=False))
    run.set_references(references(0.4), True)
    analysed(run, [cells(f"{t}", time=t) for t in (11.0, 12.0)], an_estimate(0.4))
    assert run.next_fit() is None
    run.want_fit(0)
    task = run.next_fit()
    assert [label for label, _z in task.starts] == [live_run.FROM_NETWORK] and np.allclose(task.starts[0][1], 0.4)


def test_a_live_run_fits_its_newest_state_when_nothing_else_waits() -> None:
    run = LiveRun(overview(11, live=True, pulses=(10.0,), before=10), RunSettings())
    run.set_references(references(0.4), True)
    analysed(run, [cells("a", time=11.0)])
    assert run.next_fit().number == 0
    run.add_files(["b", "c"])
    analysed(run, [cells("b", time=11.5)])
    assert run.next_fit() is None  # only half a second later
    analysed(run, [cells("c", time=14.0)])
    assert run.next_fit().number == 2


def test_the_angles_are_ranked_for_the_newest_state_and_not_for_every_frame() -> None:
    run = LiveRun(overview(11, live=True, pulses=(10.0,), before=10), RunSettings())
    run.set_references(references(0.25, 0.4), True)
    run.add_files([f"{n}" for n in range(9)])
    analysed(run, [cells("a", time=11.0)], an_estimate())
    first = run.next_ranking()
    assert first.number == 0 and first.fit is None and first.seconds == 1.0 and len(first.candidates) == 2
    analysed(run, [cells("b", time=12.0)], an_estimate())
    assert run.next_ranking() is None  # nothing new in a second
    run.add_fit(1, a_fit())
    assert run.next_ranking() is None  # a fit of it alone neither: state 1 is as old as before
    analysed(run, [cells("c", time=12.5, alpha=0.25)], an_estimate())
    assert run.next_ranking().number == 2  # another angle joined
    run.add_fit(2, a_fit())
    assert run.next_ranking().fit is not None  # ranked again from its fit
    run.set_pulses(Pulses((10.0, 13.0)), 10)
    analysed(run, [cells("d", time=13.5)], an_estimate())
    assert run.next_ranking().number == 3  # a pulse came
    one_angle = LiveRun(overview(3, pulses=(10.0,), before=1), RunSettings())
    one_angle.set_references(references(0.4), True)
    analysed(one_angle, [cells("x", time=11.0), cells("y", time=12.0)], an_estimate())
    assert one_angle.next_ranking() is None


def test_a_finished_run_ranks_every_fitted_state_and_without_fits_the_last_one() -> None:
    run = LiveRun(overview(4, pulses=(10.0,), before=1), RunSettings())
    run.set_references(references(0.25, 0.4), True)
    analysed(run, [cells(f"{t}", time=t) for t in (11.0, 12.0)], an_estimate())
    assert run.next_ranking() is None  # frames are still to be read
    analysed(run, [cells("13", time=13.0)], an_estimate())
    assert run.next_ranking().number == 2
    run.add_fit(0, a_fit())
    run.add_fit(2, a_fit())
    assert [run.next_ranking().number, run.next_ranking().number] == [0, 2] and run.next_ranking() is None


def test_a_decision_belongs_to_the_last_advice_and_is_seen_when_it_was_measured() -> None:
    run = LiveRun(overview(11, live=True, pulses=(10.0,), before=10), RunSettings())
    run.set_references(references(0.25, 0.4), True)
    run.add_files(["b"])
    analysed(run, [cells("a", time=11.0)])
    assert run.decide(0.25, 12.0) is None  # nothing was advised
    run.add_advice(Advice(0, (Gain(0.1, 5.0, 4.0, 6.0, ("R_small",)), Gain(0.25, 1.0, 1.0, 1.0, ())), 1.0, "network", 2.0))
    decision = run.decide(0.25, 12.0)
    assert (decision.chosen, decision.recommended, decision.number) == (0.25, 0.1, 0) and not run.measured_since(decision)
    analysed(run, [cells("b", 0.25, 13.0)])
    assert run.measured_since(decision)


def test_old_states_and_pictures_leave_the_memory_but_not_those_that_wait_for_their_fit(monkeypatch) -> None:
    monkeypatch.setattr(live_run, "KEPT_STATES", 4)
    monkeypatch.setattr(live_run, "KEPT_PICTURES", 1)
    run = LiveRun(overview(13, pulses=(10.0, 12.5), before=1), RunSettings())
    run.set_references(references(0.4), True)
    analysed(run, [cells(f"{t}", time=float(t)) for t in range(11, 23)])
    assert run.state(1) is not None and run.state(0) is None and run.state(11) is not None  # 1: before the second pulse
    run.add_fit(1, a_fit())
    run.add_fit(11, a_fit())
    assert run.results[1].fit.pictures == () and run.results[11].fit.pictures


def test_the_settings_take_only_known_values_of_the_right_kind() -> None:
    settings = RunSettings().with_values({"substrate": "cnf", "bare_frames": 4, "sum_seconds": 2, "fit": False,
                                          "mask": 7, "context_seconds": -1.0, "record": 1, "unknown": True})
    assert settings == RunSettings(substrate="cnf", bare_frames=4, sum_seconds=2.0, fit=False)
    assert RunSettings().with_values({"substrate": "glass", "sum_seconds": True}) == RunSettings()


def test_an_unknown_dry_film_is_assumed_and_the_record_says_so() -> None:
    settings = RunSettings(substrate="cnf")
    assert settings.dry_film == (0.7, 200.0) and not settings.film_is_known
    half = replace(settings, film_nm=185.0)
    assert half.dry_film == (0.7, 185.0) and not half.film_is_known
    known = replace(half, film_percent=62.0)
    assert known.dry_film == (0.62, 185.0) and known.film_is_known
    run = LiveRun(overview(3, pulses=(10.0,), before=1), half)
    run.set_references(references(0.4), True)
    analysed(run, [cells(f"{t}", time=t) for t in (11.0, 12.0)])
    assert run.next_fit().dry_film == (0.7, 185.0)
    noted = record.header(run, None, None)["settings"]["dry_film"]
    assert noted == {"cellulose_share": 0.7, "thickness_nm": 185.0,
                     "given": {"cellulose_share": False, "thickness_nm": True}}
    assert record.header(LiveRun(overview(4), RunSettings()), None, None)["settings"]["dry_film"] is None


# -- the steps and the record ----------------------------------------------------------------------------------------------


class Workers:
    """Answers at once with made-up results; ``fail``: the steps that fail."""

    def __init__(self, fail=()):
        self.fail, self.asked, self.times = set(fail), [], iter(range(11, 100))

    def _ask(self, what):
        self.asked.append(what)
        if what in self.fail:
            raise WorkerFailed(f"no {what}")

    def warm_up(self, frames, geometry, mask, network):
        self._ask(f"warm {len(frames)}")

    def prepare(self, frames, geometry, mask, report):
        self._ask("prepare")
        return references(0.25, 0.4), []

    def read(self, path, geometry, mask, shown):
        self._ask("read")
        return cells(Path(path).name, 0.4, float(next(self.times)))

    def estimate(self, state, bare, network, geometry):
        self._ask("estimate")
        return an_estimate() if state.angles == (0.4,) else NetworkEstimate((), None, None)

    def fit(self, task, substrate, energy, report):
        self._ask("fit")
        report(1, 2, "Intervals")
        return a_fit()

    def rank(self, task, substrate, energy):
        self._ask("rank")
        return [Gain(0.25, 3.0, 2.5, 3.5, ("R_small",)), Gain(0.4, 1.0, 1.0, 1.0, ())], 0.5


class Records:
    """Keeps the lines; ``broken``: folders that cannot be written."""

    def __init__(self, broken=()):
        self.broken, self.lines, self.tables = {Path(one) for one in broken}, {}, {}

    def open(self, folder, header):
        if Path(folder) in self.broken:
            raise PermissionError("read-only")
        target, lines = Path(folder) / "record", []
        lines.append(header)
        self.lines[target] = lines
        records = self

        class Record:
            def __init__(self):
                self.folder = target

            def write(self, entry):
                if Path(folder) in records.broken:
                    raise OSError("disk full")
                json.dumps(entry, allow_nan=False)  # what is written is plain JSON
                lines.append(entry)

            def close(self):
                lines.append("closed")

        return Record()

    def write_table(self, path, header, columns, rows):
        self.tables[Path(path)] = (header, columns, rows)


def drive(analysis: Analysis, limit: int = 200) -> None:
    """Run the steps of every lane in turn until none is left."""
    for _ in range(limit):
        steps = [step for step in (analysis.next_step(lane) for lane in LANES) if step is not None]
        for step in steps:
            assert analysis.next_step(step.lane) is None  # a lane does one step at a time
            try:
                value = step.work(lambda done, total, text: None)
            except WorkerFailed as error:
                step.failed(str(error))
            else:
                step.done(value)
        if not steps:
            return
    raise AssertionError("the analysis does not end")


NETWORK = NetworkInfo("net", "C:/net.npz", "1" * 64, "si", 10.0, (0.1, 0.25, 0.4, 0.6))


@pytest.mark.parametrize(("lane", "count"), [("frames", 1), ("fits", 4)])
def test_stop_records_unprocessed_frames_and_cancelled_fit_even_after_late_callback(lane, count):
    records = Records()
    keeper = RecordKeeper(records, Path("C:/run/gimap_analysis"))
    analysis = Analysis(overview(6, pulses=(10.,), before=2), RunSettings(), None, Workers(), keeper)
    for _ in range(count + 1):
        step = analysis.next_step("frames")
        step.done(step.work(lambda *_: None))
    assert analysis.run.progress.analysed == count
    pending = analysis.next_step(lane)
    assert pending is not None
    analysis.stop()
    pending.done(None)
    assert not analysis.finished and not analysis.want_fit(0) and analysis.decide(.25) is None
    analysis.stop()
    end = records.lines[keeper.folder][-2]
    assert end["analysis_status"] == "stopped" and end["interrupted_lanes"] == [lane]
    assert (end["bare_frame_count"], end["analysed"], end["remaining"], end["fits"]) == (2, count, 4 - count, 0)
    saved = records.tables[keeper.folder / "states.csv"]
    assert saved == record.table(analysis.run)
    assert "analysis_status: stopped" in saved[0] and f"remaining: {4 - count}" in saved[0]


def test_a_run_is_analysed_step_by_step_and_written_down() -> None:
    records = Records()
    keeper = RecordKeeper(records, Path("C:/run/gimap_analysis"))
    analysis = Analysis(overview(6, pulses=(10.0, 13.5), before=2), RunSettings(), NETWORK, Workers(), keeper)
    drive(analysis)
    assert analysis.finished and not analysis.problem and analysis.take_messages() == []
    assert [result.pulse for result in analysis.run.results] == [1, 1, 1, 2]
    assert [result.fit is not None for result in analysis.run.results] == [False, False, True, True]
    analysis.stop()
    (folder, lines), = records.lines.items()
    assert keeper.folder == folder and lines[-1] == "closed"
    assert lines[-2]["analysis_status"] == "finished" and lines[-2]["remaining"] == 0
    kinds = [line["type"] for line in lines[:-1]]
    assert kinds[0] == "run" and kinds[-1] == "end" and kinds.count("state") == 4 and kinds.count("fit") == 2
    run = lines[0]
    assert run["schema"] == record.SCHEMA and run["software_version"] == SOFTWARE and run["network"]["sha256"] == NETWORK.sha256
    assert run["model"]["version"] == family.VERSION and len(run["model"]["parameters"]) == SIZE
    assert run["substrate"] == "measured" and [one["alpha_i_deg"] for one in run["substrate_frames"]] == [0.25, 0.4]
    state = next(line for line in lines if line["type"] == "state")
    assert state["number"] == 1 and state["frame"]["sha256"] and state["network_estimate"]["R_small"]["low68"] > 3.0
    fit = next(line for line in lines if line["type"] == "fit")
    assert fit["number"] == 3 and not fit["indication_only"] and fit["estimate"]["R_small"]["determined"]
    advice = next(line for line in lines if line["type"] == "advice")
    assert advice["angles"][0] == {"alpha_i_deg": 0.25, "gain_bits": 3.0, "low": 2.5, "high": 3.5, "narrows": ["R_small"]}
    (path, (header, columns, rows)), = records.tables.items()
    assert path == folder / "states.csv" and len(rows) == 4 and [row[7] for row in rows] == ["network"] * 2 + ["fit"] * 2
    assert "R_small (nm)" in columns and all(len(row) == len(columns) for row in rows) and "relative" in header[-1]
    assert header[0] == f"Software: {SOFTWARE}"
    assert any("model-based 68 %" in line and "too narrow" in line for line in header)


def test_a_failed_step_is_said_and_the_analysis_goes_on() -> None:
    analysis = Analysis(overview(4, pulses=(10.0,), before=2), RunSettings(), NETWORK,
                        Workers(fail={"estimate", "fit", "rank"}), None)
    drive(analysis)
    said = analysis.take_messages()
    assert analysis.finished and len(analysis.run.results) == 2 and analysis.take_messages() == []
    assert sum("network could not be asked: no estimate" in text for text in said) == 2
    assert any("fit of state 2 failed: no fit" in text for text in said)
    lost = Analysis(overview(4, pulses=(10.0,), before=2), RunSettings(), None, Workers(fail={"read"}), None)
    drive(lost)
    assert lost.run.progress.failed == 2 and "f0002.edf was left out: no read" in lost.take_messages()[0]
    stuck = Analysis(overview(4, pulses=(10.0,), before=2), RunSettings(), None, Workers(fail={"prepare"}), None)
    drive(stuck)
    assert stuck.problem == "no prepare" and not stuck.finished


def test_a_run_that_waits_for_its_first_pulse_gets_ready_meanwhile() -> None:
    workers = Workers()
    analysis = Analysis(overview(10, live=True), RunSettings(substrate="cnf"), NETWORK, workers, None)
    step = analysis.next_step("frames")
    assert step.what == "warm" and analysis.warming and analysis.next_step("frames") is None
    step.done(step.work(None))
    assert workers.asked == ["warm 8"] and not analysis.warming and not analysis.take_messages()
    assert analysis.next_step("frames") is None  # until another frame comes
    analysis.run.add_files(["C:/run/new.edf"])
    step = analysis.next_step("frames")
    step.failed("no frame")  # reported when the frame is needed
    assert not analysis.warming and not analysis.take_messages() and not analysis.problem
    analysis.run.add_files(["C:/run/after.edf"])
    analysis.run.set_pulses(Pulses((10.0,)), 10)
    assert analysis.next_step("frames").what == "prepare" and not analysis.warming


def test_a_stopped_analysis_takes_nothing_in_any_more() -> None:
    analysis = Analysis(overview(6, pulses=(10.0,), before=2), RunSettings(), None, Workers(), None)
    step = analysis.next_step("frames")
    analysis.stop()
    step.done((references(0.4), []))
    assert analysis.run.bare is None and analysis.stopped and analysis.next_step("frames") is None and not analysis.busy


def test_a_decision_is_written_down_with_what_was_recommended() -> None:
    records = Records()
    keeper = RecordKeeper(records, Path("C:/out"))
    analysis = Analysis(overview(4, pulses=(10.0,), before=2), RunSettings(), NETWORK, Workers(), keeper)
    assert analysis.decide(0.4) is None
    drive(analysis)
    assert analysis.decide(0.4).recommended == 0.25
    line = next(iter(records.lines.values()))[-1]
    assert (line["type"], line["chosen_deg"], line["recommended_deg"], line["number"]) == ("decision", 0.4, 0.25, 2)
    assert math.isfinite(line["time"])


def test_the_record_distinguishes_bare_frames_from_a_verified_pulse_time() -> None:
    records = Records()
    found = replace(overview(7, pulses=(1.0,), before=0), first_frame_end=8.5)
    analysis = Analysis(found, RunSettings(bare_frames=3, fit=False), None, Workers(),
                        RecordKeeper(records, Path("C:/out")))
    drive(analysis)
    lines = next(iter(records.lines.values()))
    assert lines[0]["settings"]["bare_frames"] == 3
    assert lines[0]["pulse_timing"] == {"status": "no_pre_pulse_frame", "frames_before_first_pulse": 0,
                                         "frames": 7, "first_frame_end": 8.5}
    analysis.take_pulses(overview(7, pulses=(10.,), before=3))
    assert analysis.run.overview.before_first_pulse == 3
    assert "pulse_timing" not in lines[-1] and lines[-1]["pulses"] == [10.]


def test_pulses_that_come_during_the_run_are_written_down() -> None:
    records = Records()
    analysis = Analysis(overview(5, live=True, pulses=(10.0,), before=2), RunSettings(fit=False), None, Workers(),
                        RecordKeeper(records, Path("C:/out")))
    analysis.take_pulses(overview(5, pulses=(10.0, 12.0), before=2))  # nothing is recorded yet
    assert not records.lines and analysis.run.pulses.times == (10.0, 12.0)
    drive(analysis)
    lines = next(iter(records.lines.values()))
    assert lines[0]["pulses"] == [10.0, 12.0]
    analysis.take_pulses(overview(5, pulses=(10.0, 12.0, 20.0), before=2))
    assert lines[-1] == {"type": "pulses", "spray_log": "spray_log.csv", "pulses": [10.0, 12.0, 20.0]}


def test_lines_wait_while_the_folder_cannot_be_written_and_go_into_another() -> None:
    records = Records(broken={"C:/read_only"})
    keeper = RecordKeeper(records, Path("C:/read_only"))
    analysis = Analysis(overview(4, pulses=(10.0,), before=2), RunSettings(), None, Workers(), keeper)
    drive(analysis)
    assert keeper.problem == "read-only" and keeper.folder is None and not records.lines
    keeper.move_to(Path("C:/elsewhere"))
    lines = records.lines[Path("C:/elsewhere/record")]
    assert not keeper.problem and [line["type"] for line in lines[:3]] == ["run", "state", "state"]
    records.broken.add(Path("C:/elsewhere"))  # the disk is full now
    keeper.write({"type": "state"})
    assert keeper.problem == "disk full"
    analysis.stop()
    assert lines[-1] == "closed"
    assert default_folder("C:/run") == Path("C:/run/gimap_analysis") and default_folder("C:/run", "D:/x") == Path("D:/x")


# -- what is shown -------------------------------------------------------------------------------------------------------------


def a_result(fit: Fit | None = None, network: NetworkEstimate | None = None):
    run = LiveRun(overview(3, pulses=(10.0,), before=1), RunSettings())
    run.set_references(references(0.4), True)
    analysed(run, [cells("a", time=11.0)], network)
    if fit is not None:
        run.add_fit(0, fit)
    return run, run.results[0]


def test_the_fit_is_shown_before_the_networks_estimate() -> None:
    _run, result = a_result(a_fit(z=0.1), an_estimate(0.9))
    assert result.value("R_small").z == pytest.approx(0.1) and result.value("nothing") is None
    _run, result = a_result(None, an_estimate(0.9))
    assert result.value("R_small").z == pytest.approx(0.9)
    place = summary.bar(result.value("R_small"))
    assert 0.0 < place.low < place.value < place.high < 1.0
    assert summary.limits("si", "R_small") == (3.0, 8.0)


def test_a_large_model_error_and_other_solutions_are_told() -> None:
    other = np.append(np.full(SIZE, 0.0), 0.0)
    other[1] = 2.0
    _run, result = a_result(a_fit(error=0.2, alternatives=(other,)))
    assert summary.is_indication(result)
    differ, = summary.other_solutions(result)
    assert list(differ) == ["R_small"] and 7.0 < differ["R_small"] < 8.0
    assert record.fit_entry(result)["indication_only"] and record.fit_entry(result)["other_solutions"] == 1
    _run, result = a_result(a_fit())
    assert not summary.is_indication(result) and summary.other_solutions(result) == []


def test_the_sphere_sizes_for_the_sem_comparison_are_shares_by_number() -> None:
    _run, result = a_result(a_fit())
    sizes = summary.radius_distribution(result)
    radius, share = sizes["radius_nm"], sizes["probability"]
    values = {one.name: one.value for one in result.shown}
    assert share.sum() == pytest.approx(1.0) and np.all(np.diff(radius) > 0) and (share >= 0).all()
    small = {tag: values[f"h_{tag}"] / (4 / 3 * math.pi * values[f"R_{tag}"] ** 3 * math.exp(4.5 * values[f"s_{tag}"] ** 2))
             for tag in ("small", "large")}
    between = math.sqrt(values["R_small"] * values["R_large"])
    overlap = 0.15  # the two populations overlap: both are wide in the middle of their ranges
    assert share[radius < between].sum() == pytest.approx(small["small"] / sum(small.values()), abs=overlap)
    assert sizes["metadata"]["state"] == 1 and sizes["metadata"]["values_from"] == "fit" and sizes["source"] == "a"
    share[:] = 0.0  # a copy
    assert summary.radius_distribution(result)["probability"].sum() == pytest.approx(1.0)
    assert summary.radius_distribution(a_result()[1]) is None


def test_the_pictures_show_the_cells_on_even_axes() -> None:
    run, result = a_result(a_fit())
    state = run.state(0)
    assert pictures.kinds(result, 0) == pictures.KINDS and pictures.kinds(a_result()[1], 0) == ("measured",)
    bare = run.bare_at(0.4)
    measured = pictures.picture("measured", state, result, 0, bare, 10.0)
    assert np.nanmax(measured.image) == pytest.approx(10.0) and measured.image.shape == pictures.PIXELS
    q_y, q_z, width, height = measured.rect
    assert q_y == pytest.approx(-2.5) and width == pytest.approx(5.0) and height == pytest.approx(1.6)
    assert q_z == pytest.approx(50.677 * math.sin(math.radians(0.4)), rel=1e-3)
    compare = pictures.picture("compare", state, result, 0, bare, 10.0).image
    middle = compare.shape[1] // 2
    assert np.nanmedian(compare[:, :middle]) == pytest.approx(10.0)  # measured: 20 counts in 2 s of both sides
    assert np.nanmedian(compare[:, middle:]) == pytest.approx(8.0)  # the model
    residual = pictures.picture("residual", state, result, 0, None, 10.0).image
    assert np.nanmedian(residual) == pytest.approx((20.0 - 16.0) / math.sqrt(16.0 + 0.8**2))
    noisier = pictures.picture("residual", state, result, 0, bare, 10.0).image
    assert 0.0 < np.nanmedian(noisier) < np.nanmedian(residual)


def test_a_cell_narrower_than_a_pixel_shows_its_neighbour_and_a_gap_stays_empty() -> None:
    values = np.full((1, 7), np.nan)
    values[0, [0, 5]] = [1.0, 2.0]
    closed = pictures._closed(values, np.array([0.0, 0.002, 0.004, 0.02, 0.03, 0.04, 0.0441]))
    assert closed[0, 1] == closed[0, 2] == 1.0 and closed[0, 6] == 2.0
    assert np.isnan(closed[0, 3]) and np.isnan(closed[0, 4])


def test_every_message_has_its_chinese_with_the_same_values() -> None:
    import string

    from src.gimap.app.presentation.i18n import ZH, apply_language
    from src.gimap.features.prediction.domain.spray.fit import RANDOM, TYPICAL
    from src.gimap.features.prediction.presentation.texts import NAMES, message_text

    def fields(text):
        return sorted(name for _, name, _, _ in string.Formatter().parse(text) if name)

    for text in (*MESSAGES, RANDOM, *(label for label, _values in TYPICAL), live_run.FROM_NETWORK, live_run.FROM_LAST_FIT,
                 *(part for name, _unit, tip in NAMES.values() for part in (name, tip))):
        assert text in ZH and fields(text) == fields(ZH[text]), text
    assert set(NAMES) - {"excess"} == {p.name for p in family.SPHERES}
    try:
        apply_language("zh")
        assert message_text("The fit of state 3 failed: No cell has data in every frame it needs") == (
            "状态 3 拟合失败：没有一个网格单元具备所需各帧的数据")
        assert message_text("something of the system") == "something of the system"
    finally:
        apply_language("en")
    assert message_text("Following: the last fit") == "Following: the last fit"


def test_late_reference_does_not_become_a_sample_before_its_time_is_checked():
    found = overview(6, live=True, pulses=(10.,), before=6)
    analysis = Analysis(found, RunSettings(substrate="cnf", fit=False), None, Workers(), None)
    run = analysis.run
    final = overview(9, live=True, pulses=(10.,), before=7)
    run.add_files(list(final.frames[6:7]))
    assert run.reference_frames() is None
    assert run.overview.pulse_timing(7) == "waiting"
    analysis.take_pulses(overview(7, live=True, pulses=(10.,), before=7))
    run.add_files(list(final.frames[7:]))
    assert run.reference_frames() is None
    analysis.take_pulses(final)
    assert run.reference_frames() == (list(final.frames[:7]), True)
    assert run.set_references(references(0.25), True) == ""
    assert run.next_frame() == final.frames[7]


def test_reference_search_does_not_skip_an_earlier_frame_still_being_written():
    watch = FrameWatch()
    last_reference = FolderEntry("f6.edf", (56, 1), False)
    first_sample = FolderEntry("f7.edf", (180, 2), True)
    assert watch.take([last_reference, first_sample], now=0, ordered=True) == []
    assert not watch.known
    assert watch.take([replace(last_reference, complete=True), first_sample], now=1, ordered=True) == [
        "f6.edf", "f7.edf"]


@pytest.mark.parametrize("substrate", ["si", "cnf"])
def test_frames_in_the_second_of_the_first_pulse_are_left_out_but_earlier_ones_stay_the_reference(substrate):
    # f0002 ends at a whole second that holds the first pulse: it is a sample frame, f0000 and f0001 are bare.
    records = Records()
    found = replace(overview(6, pulses=(10.5,), before=2), ambiguous_pulse=True)
    network = NETWORK if substrate == "si" else None
    workers = Workers()
    analysis = Analysis(found, RunSettings(substrate=substrate, fit=False), network, workers,
                        RecordKeeper(records, Path("C:/out")))
    drive(analysis)
    assert not analysis.problem and analysis.run.bare_frame_count == 2
    assert analysis.run.bare.angles() and len(analysis.run.results) == 4
    assert ("estimate" in workers.asked) == (substrate == "si")
    assert found.pulse_timing(6) == ""
    header = next(iter(records.lines.values()))[0]
    assert header["substrate"] == "measured"
    assert header["pulse_timing"]["status"] == "same_second_not_bare"
    assert header["pulse_timing"]["frames_before_first_pulse"] == 2


def test_without_a_certain_reference_frame_silicon_goes_on_without_the_network_and_cellulose_stops():
    from src.gimap.features.prediction.application.messages import AMBIGUOUS_PULSE

    found = replace(overview(6, pulses=(10.5,), before=0), ambiguous_pulse=True)
    workers = Workers()
    silicon = Analysis(found, RunSettings(fit=False), NETWORK, workers, None)
    drive(silicon)
    assert not silicon.problem and silicon.run.bare.angles() == () and len(silicon.run.results) == 6
    assert "estimate" not in workers.asked and found.pulse_timing(6) == "unresolved_second"
    film = Analysis(found, RunSettings(substrate="cnf", fit=False), None, Workers(), None)
    drive(film)
    assert film.problem == AMBIGUOUS_PULSE and not film.run.results
