"""The analysis of one run as steps in three lanes, each of which does one step at a time:

* ``frames``: get ready while the run waits, read the first frames, then every frame, and ask the network about it;
* ``fits``: fit the model to states;
* ``angles``: rank the incidence angles for the next frame.

``next_step(lane)`` says what to do now. A step's ``work`` computes and changes nothing, so it can run on any thread;
``done`` (or ``failed``) takes the outcome in, on the thread that asks for the steps. Whatever is taken in is
written to the record.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Callable

from src.gimap.shared.file_digest import sha256_of

from ..domain.run import Cells, State
from . import record
from .live_run import LiveRun
from .messages import AMBIGUOUS_PULSE, ESTIMATE_FAILED, FIT_FAILED, FRAME_FAILED, NETWORK_ANGLES, NO_FRAME, RANK_FAILED
from .models import Advice, Decision, FitTask, NetworkEstimate, NetworkInfo, Overview, RankTask, RunSettings
from .ports import Report, Workers
from .record_keeper import RecordKeeper

LANES = ("frames", "fits", "angles")
WARM_FRAMES = 8
"""At most this many frames are used at a time to get the process ready that reads them."""


@dataclass(frozen=True)
class Step:
    lane: str
    what: str
    """``warm``, ``prepare``, ``frame``, ``estimate``, ``fit`` or ``rank``."""
    work: Callable[[Report], Any]
    done: Callable[[Any], None]
    failed: Callable[[str], None]
    number: int | None = None
    """The result it belongs to (fits and rankings)."""


class Analysis:
    """One run being analysed, from its overview and settings."""

    def __init__(self, overview: Overview, settings: RunSettings, network: NetworkInfo | None, workers: Workers,
                 keeper: RecordKeeper | None):
        self.run = LiveRun(overview, settings)
        self.network, self.keeper = network, keeper
        self.problem = ""
        """Why the analysis cannot go on (empty: it can)."""
        self._messages: list[str] = []
        self._workers = workers
        self._busy: set[str] = set()
        self._state: State | None = None
        """The state of the frame read last, while the network has not been asked about it."""
        self._stopped = False
        self._warmed = 0
        self.warming = False
        """The ``frames`` lane only gets ready: the run still waits."""

    # -- the steps ---------------------------------------------------------------------------------------------

    def next_step(self, lane: str) -> Step | None:
        """What ``lane`` should do now (``None``: nothing, or it is at work)."""
        if lane in self._busy or self._stopped or self.problem:
            return None
        step = {"frames": self._frame_step, "fits": self._fit_step, "angles": self._rank_step}[lane]()
        if step is not None:
            self._busy.add(lane)
        return step

    def _step(self, lane: str, what: str, work, done, failed, number: int | None = None) -> Step:
        def finish(take, outcome) -> None:
            self._busy.discard(lane)
            if not self._stopped:
                take(outcome)

        return Step(lane, what, work, partial(finish, done), partial(finish, failed), number)

    @property
    def busy(self) -> frozenset[str]:
        return frozenset(self._busy)

    @property
    def finished(self) -> bool:
        """The run is over and everything about it is done (true only after ``next_step`` found nothing in any lane)."""
        if self._stopped:
            return self.run.analysis_status == "finished"
        return not self.problem and not self._busy and not self.run.live and self.run.idle and self._state is None

    def _frame_step(self) -> Step | None:
        geometry, mask, workers = self.run.overview.geometry, self.run.settings.mask, self._workers
        if self._state is not None:
            return self._estimate_step()
        settings = self.run.settings
        if (self.run.bare is None and settings.substrate == "cnf" and not settings.bare_frames
                and self.run.overview.ambiguous_pulse and not self.run.overview.before_first_pulse):
            self.problem = AMBIGUOUS_PULSE
            return None
        wanted = self.run.reference_frames()
        if wanted is not None:
            frames, show_bare = wanted
            return self._step("frames", "prepare", lambda report: workers.prepare(frames, geometry, mask, report),
                              partial(self._prepared, show_bare), self._stop_with)
        if self.run.bare is None:
            return self._warm_step()
        path = self.run.next_frame()
        if path is None:
            return None
        references = self.run.references
        return self._step("frames", "frame", lambda _report: workers.read(path, geometry, mask, references),
                          self._frame_read, partial(self._frame_failed, path))

    def _warm_step(self) -> Step | None:
        """The run waits for what shows its substrate: its frames so far build the maps of their pixels, and the
        network is loaded, so that the first frame after the pulse finds everything ready."""
        files, self._warmed = self.run.files[self._warmed :], len(self.run.files)
        if not files:
            return None
        geometry, mask, workers = self.run.overview.geometry, self.run.settings.mask, self._workers
        self.warming = True

        def over(_outcome) -> None:  # (what cannot be read is reported when it is needed)
            self.warming = False

        return self._step("frames", "warm", lambda _report: workers.warm_up(files[-WARM_FRAMES:], geometry, mask,
                                                                            self.network), over, over)

    def _prepared(self, show_bare: bool, outcome) -> None:
        references, failed = outcome
        if not references:
            self.problem = NO_FRAME.format(reason=failed[0] if failed else "?")
            return
        self.problem = self.run.set_references(references, show_bare)
        if not self.problem and self.keeper is not None:
            mask = self.run.settings.mask
            self.keeper.start(record.header(self.run, self.network, sha256_of(mask) if mask else None))

    def _stop_with(self, reason: str) -> None:
        self.problem = reason

    def _frame_read(self, cells: Cells) -> None:
        state = self.run.frame_read(cells)
        if self.network is not None and any(one is not None for one in self.run.bare_of(state)):
            self._state = state
        else:
            self._add(state, None)

    def _frame_failed(self, path: str, reason: str) -> None:
        self.run.frame_failed()
        self._say(FRAME_FAILED, file=path.replace("\\", "/").rsplit("/", 1)[-1], reason=reason)

    def _estimate_step(self) -> Step:
        state, bare, geometry = self._state, self.run.bare_of(self._state), self.run.overview.geometry
        self._state = None
        return self._step("frames", "estimate",
                          lambda _report: self._workers.estimate(state, bare, self.network, geometry),
                          partial(self._estimated, state), partial(self._estimate_failed, state))

    def _estimated(self, state: State, estimate: NetworkEstimate) -> None:
        if estimate.mean is None:
            self._say(NETWORK_ANGLES, angles=", ".join(f"{angle:g}°" for angle in self.network.angles))
        self._add(state, estimate if estimate.mean is not None else None)

    def _estimate_failed(self, state: State, reason: str) -> None:
        self._say(ESTIMATE_FAILED, reason=reason)
        self._add(state, None)

    def _add(self, state: State, estimate: NetworkEstimate | None) -> None:
        self._write(record.state_entry(self.run.add_result(state, estimate)))

    def _fit_step(self) -> Step | None:
        task = self.run.next_fit()
        if task is None:
            return None
        settings, energy = self.run.settings, self.run.overview.geometry.energy_kev
        return self._step("fits", "fit", lambda report: self._workers.fit(task, settings.substrate, energy, report),
                          partial(self._fitted, task), partial(self._fit_failed, task), task.number)

    def _fitted(self, task: FitTask, fit) -> None:
        self._write(record.fit_entry(self.run.add_fit(task.number, fit)))

    def _fit_failed(self, task: FitTask, reason: str) -> None:
        self._say(FIT_FAILED, number=task.number + 1, reason=reason)
        self._write({"type": "fit_failed", "number": task.number + 1, "reason": reason})

    def _rank_step(self) -> Step | None:
        task = self.run.next_ranking()
        if task is None:
            return None
        settings, energy = self.run.settings, self.run.overview.geometry.energy_kev
        return self._step("angles", "rank", lambda _report: self._workers.rank(task, settings.substrate, energy),
                          partial(self._ranked, task), lambda reason: self._say(RANK_FAILED, reason=reason),
                          task.number)

    def _ranked(self, task: RankTask, outcome) -> None:
        gains, took = outcome
        advice = Advice(task.number, tuple(gains), task.seconds, "fit" if task.fit is not None else "network", took)
        self.run.add_advice(advice)
        self._write(record.advice_entry(advice))

    # -- what happens meanwhile --------------------------------------------------------------------------------

    def take_pulses(self, newer: Overview) -> None:
        """The spray log appeared, or grew."""
        self.run.overview = replace(self.run.overview, frames=newer.frames, pulses=newer.pulses,
                                    pulse_file=newer.pulse_file,
                                    before_first_pulse=newer.before_first_pulse, ambiguous_pulse=newer.ambiguous_pulse)
        self.run.set_pulses(newer.pulses, newer.before_first_pulse)
        if self.run.bare is not None:  # else the first line of the record will hold them
            self._write(record.pulses_entry(self.run))

    # -- what the operator does --------------------------------------------------------------------------------

    def decide(self, alpha_deg: float) -> Decision | None:
        """Note the angle the operator chose after the last advice. GIMaP moves nothing."""
        if self._stopped:
            return None
        decision = self.run.decide(alpha_deg, time.time())
        if decision is not None:
            self._write(record.decision_entry(decision))
        return decision

    def want_fit(self, number: int) -> bool:
        """Fit a state before any other (``False``: its frames are not in memory any more)."""
        return not self._stopped and self.run.want_fit(number)

    def stop(self) -> None:
        """End the analysis: running steps are not taken in any more, and the record is finished."""
        if self._stopped:
            return
        self.run.analysis_status = "failed" if self.problem else ("finished" if self.finished else "stopped")
        self.run.interrupted_lanes = tuple(sorted(self._busy))
        self._stopped = True
        if self.keeper is not None:
            self.keeper.finish(self.run)

    @property
    def stopped(self) -> bool:
        return self._stopped

    # -- messages and record -----------------------------------------------------------------------------------

    def take_messages(self) -> list[str]:
        """What went wrong since the last call (the templates of ``messages.py``, filled in)."""
        messages, self._messages = self._messages, []
        return messages

    def _say(self, template: str, **values) -> None:
        self._messages.append(template.format(**values))

    def _write(self, entry: dict) -> None:
        if self.keeper is not None:
            self.keeper.write(entry)


__all__ = ["Analysis", "LANES", "Step"]
