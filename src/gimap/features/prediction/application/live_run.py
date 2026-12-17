"""What to do next while a spray run is analysed (no threads, no files, no Qt: the page runs the work).

1. **The substrate.** As many of the first frames as the user says show it or, by itself, those that ended before
   the first pulse of the spray log. They are read first (``references``); they also show the shadows on the
   detector. Without any, on silicon, the first frames show the shadows and the substrate is modelled; a cellulose
   film waits for the first pulse.
2. **Frames.** Then every frame in the order it was taken (``next_frame``). A live run stays with its newest frame:
   the frames that came meanwhile are passed over (counted; they stay on disk). The frames that were there at the
   start, and a finished run, are taken evenly spread, so that their analysis ends.
3. **Fits** (``next_fit``), in a process of their own: the states the user asks for, the last state before every
   pulse and, in a live run, the newest state whenever nothing else waits. A fit starts from the network's estimate
   and from the last fit before it.
4. **The next angle** (``next_ranking``): in a live run for the newest state with an estimate or a fit; in a finished
   run for every fitted state (without fits, for the last state).
"""

from __future__ import annotations

import math
import time as clock
from collections import OrderedDict, deque
from dataclasses import replace

import numpy as np

from ..domain.run import BareFrames, Cells, Pulses, State, StateBuilder, excess, same_angle
from ..domain.spray import family
from ..domain.spray.fit import Fit
from ..domain.spray.grid import default_grid
from .messages import AMBIGUOUS_PULSE, NEEDS_BARE, NO_BARE_YET
from .models import (Advice, Decision, FitTask, NetworkEstimate, Overview, Progress, RankTask, Reference, Result,
                     RunSettings)

REFERENCE_FRAMES = 80
"""At most this many frames are read for the substrate, evenly spread over those that show it."""
SHADOW_FRAMES = 10
"""Without frames of the substrate: how many of the first frames show the shadows on the detector."""
FROM_NETWORK, FROM_LAST_FIT = "the network's estimate", "the last fit"
HISTORY, LIVE_HISTORY = 300, 12
"""Frames analysed of a finished run, and of those that were there when a live run's analysis began (a new frame
waits for these)."""
KEPT_STATES, KEPT_PICTURES = 320, 120
"""States (frames on the cells, about 0.3 MB each) and fits with their pictures that stay in memory."""
NEW_FIT_S, NEW_RANK_S = 2.0, 5.0
"""A live run's newest state is fitted, and its angles are ranked, when it is at least this much later than the last
one; the angles also after a pulse, or when the state holds other angles."""


def spread(items: list | tuple, count: int) -> list:
    """``count`` of the items, evenly spread, with the first and the last (all of them when there are fewer)."""
    if len(items) <= count:
        return list(items)
    return [items[i] for i in sorted({round(k * (len(items) - 1) / (count - 1)) for k in range(count)})]


class LiveRun:
    """The analysis of one run, from its overview to the advice on the next angle."""

    def __init__(self, overview: Overview, settings: RunSettings):
        self.overview, self.settings = overview, settings
        self.pulses: Pulses = overview.pulses
        self.builder = StateBuilder(settings.rules(), self.pulses)
        self.files: list[str] = list(overview.frames)
        self.before = overview.before_first_pulse or 0
        """How many of the first frames ended before the first pulse."""
        self.live = overview.live
        # Acquisition mode and analysis completion are independent.
        self.analysis_status = "in_progress"
        self.interrupted_lanes: tuple[str, ...] = ()
        self.bare_frame_count = 0
        self.bare: BareFrames | None = None
        """The substrate at every angle (``None``: not read yet; empty: there are no frames of it)."""
        self.references: tuple[Reference, ...] = ()
        self.results: list[Result] = []
        self.advice: list[Advice] = []
        self.decisions: list[Decision] = []
        self._states: OrderedDict[int, State] = OrderedDict()
        self._queue: deque[str] = deque()
        self._reading: str | None = None
        self._history = 0
        """Queued frames that were there at the start: none of them is passed over."""
        self._fit_wanted: list[int] = []
        self._fit_tried: set[int] = set()
        self._ranked: dict[int, str] = {}
        """What the angles were ranked from (``fit`` or ``network``), by result."""
        self._analysed = self._skipped = self._failed = 0

    # -- frames ------------------------------------------------------------------------------------------------

    def add_files(self, paths: list[str]) -> None:
        """Frames that were completely written since the last call, in their order."""
        self.files.extend(paths)
        if self.bare is not None:
            self._queue.extend(paths)

    def set_pulses(self, pulses: Pulses, before_first_pulse: int | None) -> None:
        """The spray log appeared, or grew."""
        self.pulses = self.builder.pulses = pulses
        if self.bare is None:
            self.before = before_first_pulse or 0

    @property
    def waits_for_pulse(self) -> bool:
        """A cellulose film whose bare frames nothing tells yet: the first pulse will."""
        return (self.bare is None and self.live and self.settings.substrate == "cnf" and not self.pulses.times
                and not self.settings.bare_frames)

    def reference_frames(self) -> tuple[list[str], bool] | None:
        """(the frames to read first, whether they show the bare substrate), or ``None`` while they are not all
        there yet."""
        if self.bare is not None or not self.files:
            return None
        wanted = self._bare_count()
        if self.live and (self.waits_for_pulse or len(self.files) < (wanted or SHADOW_FRAMES)
                          or (not self.settings.bare_frames and self.pulses.times
                              and (wanted >= len(self.files) or self.overview.waiting_for_sample))):
            return None  # (the last case: the pulse is logged, its first frame is not there yet)
        return spread(self.files[: wanted or SHADOW_FRAMES], REFERENCE_FRAMES), wanted > 0

    def _bare_count(self) -> int:
        """How many of the first frames show the bare substrate."""
        return self.settings.bare_frames or (self.before if self.pulses.times else 0)

    def set_references(self, references: list[Reference], show_bare: bool) -> str:
        """Take the first frames in and queue the others; returns why the run cannot go on (empty: it can)."""
        if not show_bare and self.settings.substrate == "cnf":
            if self.overview.ambiguous_pulse:
                return AMBIGUOUS_PULSE
            return NO_BARE_YET if self.pulses.times else NEEDS_BARE
        self.references = tuple(references)
        self.bare = BareFrames()
        count = 0
        if show_bare:
            for reference in references:
                self.bare.add(reference.cells)
            count = self._bare_count()
        self.bare_frame_count = min(count, len(self.files))
        rest = self.files[count:]
        chosen = spread(rest, LIVE_HISTORY if self.live else HISTORY)
        self._skipped += len(rest) - len(chosen)
        self._queue.extend(chosen)
        self._history = len(chosen)
        return ""

    def next_frame(self) -> str | None:
        """The frame to read now. A live run passes over frames to stay with the newest one, once the frames that
        were there at its start are done."""
        if self._reading is not None or not self._queue:
            return None
        if self.live and self._history <= 0:
            while len(self._queue) > 1:
                self._queue.popleft()
                self._skipped += 1
        self._reading = self._queue.popleft()
        self._history -= 1
        return self._reading

    def frame_read(self, cells: Cells) -> State:
        """The state of the frame just read (``add_result`` ends with it)."""
        return self.builder.take(cells)

    def frame_failed(self) -> None:
        self._reading = None
        self._failed += 1

    def bare_at(self, alpha_deg: float) -> Cells | None:
        return self.bare.at(alpha_deg) if self.bare is not None else None

    def bare_of(self, state: State) -> tuple[Cells | None, ...]:
        return tuple(self.bare_at(angle) for angle in state.angles)

    def add_result(self, state: State, network: NetworkEstimate | None) -> Result:
        grid = default_grid()
        own = state.cells[0]
        latency = clock.time() - state.time if self.live and state.time is not None and network is not None else None
        result = Result(
            number=len(self.results), facts=state.newest,
            files=tuple(frame.path for cells in state.cells for frame in cells.frames), angles=state.angles,
            pulse=state.pulse, since_pulse=state.since_pulse,
            excess=excess(own, self.bare_at(own.alpha_deg), grid.rows, grid.columns), network=network,
            image_frames=tuple(cells.frames for cells in state.cells),
            latency=latency if latency is not None and 0.0 <= latency < 3600.0 else None)
        self.results.append(result)
        self._reading = None
        self._keep(result.number, state)
        self._analysed += 1
        return result

    def _keep(self, number: int, state: State) -> None:
        self._states[number] = state
        while len(self._states) > KEPT_STATES:
            ends = {n for n in self._states if self._ends_interval(n) and n not in self._fit_tried}
            oldest = next((n for n in self._states if n not in ends), next(iter(self._states)))
            del self._states[oldest]

    def state(self, number: int) -> State | None:
        """The frames of a result on the cells, while they are kept."""
        return self._states.get(number)

    @property
    def progress(self) -> Progress:
        waiting = len(self._queue) + (self._reading is not None)
        return Progress(len(self.files), self._analysed, waiting, self._skipped, self._failed)

    @property
    def idle(self) -> bool:
        """Every frame that is to be analysed has been."""
        return self.bare is not None and not self._queue and self._reading is None

    # -- fits --------------------------------------------------------------------------------------------------

    def _ends_interval(self, number: int) -> bool:
        """The last state before a pulse (or, when no more frames come, of the run)."""
        if number + 1 < len(self.results):
            return self.results[number + 1].pulse > self.results[number].pulse
        return not self.live and self.idle

    def _last_fit(self, before: int) -> Result | None:
        fitted = [result for result in self.results if result.fit is not None]
        earlier = [result for result in fitted if result.number < before]
        return earlier[-1] if earlier else (fitted[0] if fitted else None)

    def want_fit(self, number: int) -> bool:
        """Fit a state before any other (``False``: its frames are not in memory any more)."""
        if number not in self._states:
            return False
        if number not in self._fit_wanted:
            self._fit_wanted.append(number)
        return True

    def waits_for_fit(self, number: int) -> bool:
        return number in self._fit_wanted

    def fits_left(self) -> int | None:
        """How many states a finished run still fits (asked for, and the last state before each pulse);
        ``None`` while the run is live (more frames may come)."""
        if self.live:
            return None
        ends = {n for n in self._states if n not in self._fit_tried and self._ends_interval(n)}
        return len(ends | {n for n in self._fit_wanted if n in self._states}) if self.settings.fit else len(
            [n for n in self._fit_wanted if n in self._states])

    def next_fit(self) -> FitTask | None:
        """The state to fit now (``None``: none waits)."""
        if self.bare is None:
            return None
        while self._fit_wanted:
            number = self._fit_wanted.pop(0)
            if number in self._states:
                return self._fit_task(number)
        if not self.settings.fit:
            return None
        ends = [n for n in self._states if n not in self._fit_tried and self._ends_interval(n)]
        if ends:  # a live run wants the latest, a finished one its course from the start (each fit helps the next)
            return self._fit_task(ends[-1] if self.live else ends[0])
        if not self.live or not self.results:
            return None
        newest = self.results[-1]
        if newest.number in self._fit_tried or newest.number not in self._states:
            return None
        last = max(self._fit_tried, default=None)
        if last is not None:
            before, now = self.results[last].facts.time, newest.facts.time
            if before is not None and now is not None and now - before < NEW_FIT_S:
                return None
        return self._fit_task(newest.number)

    def _fit_task(self, number: int) -> FitTask:
        self._fit_tried.add(number)
        state, result, starts = self._states[number], self.results[number], []
        if result.network is not None and result.network.mean is not None:
            starts.append((FROM_NETWORK, result.network.mean))
        last = self._last_fit(number)
        if last is not None:
            names = {one.name: one.z for one in last.fit.estimates}
            default = {p.name: 0.0 for p in family.parameters(self.settings.substrate)}
            starts.append((FROM_LAST_FIT, np.array([names.get(name, z) for name, z in default.items()])))
        return FitTask(number, state, self.bare_of(state), tuple(starts), self.settings.dry_film)

    def add_fit(self, number: int, fit: Fit) -> Result:
        self.results[number] = replace(self.results[number], fit=fit)
        fitted = [n for n, result in enumerate(self.results) if result.fit is not None and result.fit.pictures]
        for old in fitted[:-KEPT_PICTURES]:
            self.results[old] = replace(self.results[old], fit=replace(self.results[old].fit, pictures=()))
        return self.results[number]

    # -- the next angle ----------------------------------------------------------------------------------------

    def candidates(self) -> tuple[Cells, ...]:
        """The first frames at every angle the next frame could be taken at."""
        if self.bare is not None and self.bare.angles():
            return tuple(self.bare.at(angle) for angle in self.bare.angles())
        return tuple(reference.cells for reference in self.references)

    def next_ranking(self) -> RankTask | None:
        """The state to rank the angles for (``None``: none, or there is only one angle to choose from)."""
        if len(self.candidates()) < 2 or not (self.live or self.idle):
            return None
        known = {number: basis for number in self._states if (basis := self._basis(number))}
        if self.live:
            chosen = [number for number in list(known)[-1:] if self._rank_again(number, known[number])]
        else:
            fitted = [number for number, basis in known.items() if basis == "fit"]
            chosen = [number for number in fitted or list(known)[-1:] if self._ranked.get(number) != known[number]]
        if not chosen:
            return None
        number = chosen[0]
        self._ranked[number] = known[number]
        state, result = self._states[number], self.results[number]
        return RankTask(number, state, self.bare_of(state), self.candidates(), float(state.newest.seconds),
                        result.fit, result.network, self.settings.dry_film)

    def _basis(self, number: int) -> str:
        """What is known of a state: its ``fit``, the ``network``'s estimate or nothing (empty)."""
        result = self.results[number]
        if result.fit is not None:
            return "fit"
        return "network" if result.network is not None and result.network.mean is not None else ""

    def _rank_again(self, number: int, basis: str) -> bool:
        """Whether a live run's newest known state says something new about the next angle."""
        last = max(self._ranked, default=None)
        if last is None or (number == last and self._ranked[last] != basis):
            return True
        if number <= last:
            return False
        before, now = self.results[last], self.results[number]
        if now.pulse != before.pulse or set(now.angles) != set(before.angles):
            return True
        return now.facts.time is None or before.facts.time is None or now.facts.time - before.facts.time >= NEW_RANK_S

    def add_advice(self, advice: Advice) -> None:
        self.advice.append(advice)

    def decide(self, alpha_deg: float, when: float) -> Decision | None:
        """The operator's choice after the last advice."""
        if not self.advice or not self.advice[-1].gains:
            return None
        last = self.advice[-1]
        decision = Decision(last.number, float(alpha_deg), last.gains[0].alpha_deg, when)
        self.decisions.append(decision)
        return decision

    def measured_since(self, decision: Decision) -> bool:
        """Whether a frame at the chosen angle has come since the decision."""
        return any(same_angle(result.facts.alpha_deg, decision.chosen)
                   and (result.facts.time or -math.inf) > decision.time for result in self.results[decision.number :])


__all__ = ["FROM_LAST_FIT", "FROM_NETWORK", "HISTORY", "LIVE_HISTORY", "LiveRun", "spread"]
