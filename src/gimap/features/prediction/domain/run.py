"""A spray run: its frames, the pulses, the frames of the bare substrate, and which frames make one state.

* **Bare substrate.** Every frame finished before the first pulse shows the substrate alone; without a spray log the
  user says how many of the first frames do.
* **State.** What the sample is at one moment, from the newest frame (with the frames of the same angle just before
  it, up to a chosen time) and the newest frames at other angles since the last pulse, unless they are too old: the
  film dries, so frames of different moments describe different samples.
"""

from __future__ import annotations

import bisect
from collections import deque
from dataclasses import dataclass, field

import numpy as np

ANGLE_STEP_DEG = 0.02
"""Frames whose incidence angles differ by less belong to the same angle."""
BARE_FRAMES_KEPT = 20
"""Maximum number of groups per angle. A group can already sum many exposures."""
SIGNAL_QY, SIGNAL_KZ = (0.1, 1.0), (0.05, 0.3)
"""The cells (nm⁻¹) whose counts say how much more than the bare substrate a frame scatters."""


@dataclass(frozen=True)
class FrameFacts:
    """What a frame says of itself."""

    path: str
    alpha_deg: float
    alpha_source: str
    seconds: float
    """Exposure."""
    time: float | None
    """End of the exposure, seconds since the epoch."""
    sha256: str = ""
    monitors: dict = field(default_factory=dict)
    exposure_assumed: bool = False
    """No positive duration in metadata. The calculation uses one second."""
    end_time_source: str = ""


@dataclass(frozen=True, eq=False)
class Cells:
    """One frame, or several at one angle, on the cells of the grid."""

    alpha_deg: float
    counts: np.ndarray
    pixels: np.ndarray
    """Valid pixels per cell (of one frame: every frame of a sum sees the same)."""
    exposure: np.ndarray
    """Valid pixels × seconds per cell, added up over the frames."""
    frames: tuple[FrameFacts, ...]

    @property
    def seconds(self) -> float:
        return sum(frame.seconds for frame in self.frames)

    @property
    def time(self) -> float | None:
        return self.frames[-1].time


def add(parts: list[Cells]) -> Cells:
    """Frames of one angle added up, in their order."""
    if len(parts) == 1:
        return parts[0]
    pixels = np.min([part.pixels for part in parts], axis=0)
    return Cells(parts[-1].alpha_deg, sum(part.counts for part in parts), pixels,
                 sum(part.exposure for part in parts), tuple(frame for part in parts for frame in part.frames))


def same_angle(a: float, b: float) -> bool:
    return abs(a - b) < ANGLE_STEP_DEG


class BareFrames:
    """The bare substrate at every angle, from the frames that show it."""

    def __init__(self) -> None:
        self._parts: list[list[Cells]] = []

    def add(self, cells: Cells) -> bool:
        """Take a frame in; ``False`` when its angle has enough of them."""
        for parts in self._parts:
            if same_angle(parts[0].alpha_deg, cells.alpha_deg):
                if len(parts) >= BARE_FRAMES_KEPT:
                    return False
                parts.append(cells)
                return True
        self._parts.append([cells])
        return True

    def at(self, alpha_deg: float) -> Cells | None:
        """The bare substrate at the angle of a frame (``None``: not measured)."""
        for parts in self._parts:
            if same_angle(parts[0].alpha_deg, alpha_deg):
                return add(parts)
        return None

    def angles(self) -> tuple[float, ...]:
        return tuple(sorted(parts[0].alpha_deg for parts in self._parts))

    def count(self, alpha_deg: float) -> int:
        """Individual exposures, including those summed before they reached this collection."""
        return len(self.frames_at(alpha_deg))

    def frames_at(self, alpha_deg: float) -> tuple[FrameFacts, ...]:
        """Retained exposures, without recalculating the summed image."""
        for parts in self._parts:
            if same_angle(parts[0].alpha_deg, alpha_deg):
                return tuple(frame for part in parts for frame in part.frames)
        return ()


@dataclass(frozen=True)
class Pulses:
    """The spray pulses of a run, seconds since the epoch, in order (empty: not known)."""

    times: tuple[float, ...] = ()
    labels: tuple[str, ...] = ()

    def number(self, time: float | None) -> int:
        """How many pulses had happened at ``time`` (0 when either is not known)."""
        return 0 if time is None else bisect.bisect_right(self.times, time)

    def since(self, time: float | None) -> float | None:
        """Seconds since the last pulse (``None``: before the first one, or not known)."""
        number = self.number(time)
        return time - self.times[number - 1] if number else None


@dataclass(frozen=True)
class StateRules:
    sum_seconds: float = 1.0
    """Frames of the newest frame's angle are added up as long as together they cover at most this time."""
    context_seconds: float = 5.0
    """Frames at other angles belong to the same state when they are at most this much older."""


@dataclass(frozen=True, eq=False)
class State:
    """The frames that describe the sample at the moment of the newest one; ``cells``: one per angle, its first."""

    cells: tuple[Cells, ...]
    pulse: int
    since_pulse: float | None

    @property
    def newest(self) -> FrameFacts:
        return self.cells[0].frames[-1]

    @property
    def time(self) -> float | None:
        return self.newest.time

    @property
    def angles(self) -> tuple[float, ...]:
        return tuple(cells.alpha_deg for cells in self.cells)


class StateBuilder:
    """Makes the state of every frame from the frames before it."""

    KEPT = 64

    def __init__(self, rules: StateRules, pulses: Pulses):
        self.rules, self.pulses = rules, pulses
        self._recent: deque[Cells] = deque(maxlen=self.KEPT)

    def take(self, cells: Cells) -> State:
        """The state of a new frame (frames come in the order they were taken)."""
        time, pulse = cells.time, self.pulses.number(cells.time)
        own, others = [cells], {}
        for earlier in reversed(self._recent):
            if time is None or earlier.time is None:
                break  # without times nothing says whether two frames show the same sample
            if self.pulses.number(earlier.time) != pulse:
                break
            age = time - earlier.time
            if same_angle(earlier.alpha_deg, cells.alpha_deg):
                covered = sum(part.seconds for part in own) + earlier.seconds
                if age < self.rules.sum_seconds and covered < self.rules.sum_seconds + 1e-6 and len(own) < self.KEPT:
                    own.append(earlier)
            elif age <= self.rules.context_seconds:
                key = next((a for a in others if same_angle(a, earlier.alpha_deg)), None)
                if key is None:
                    others[earlier.alpha_deg] = earlier
        self._recent.append(cells)
        return State((add(own[::-1]), *others.values()), pulse, self.pulses.since(time))


def excess(cells: Cells, bare: Cells | None, rows: np.ndarray, columns: np.ndarray) -> float | None:
    """How much more than the bare substrate a frame scatters between the Yoneda band and the form factor's fall
    (1.0: twice as much), straight from the counts; ``None`` without a bare frame at its angle."""
    if bare is None:
        return None
    q = np.abs(columns)[None, :]
    use = ((q >= SIGNAL_QY[0]) & (q <= SIGNAL_QY[1]) & (rows[:, None] >= SIGNAL_KZ[0]) & (rows[:, None] <= SIGNAL_KZ[1])
           & (cells.exposure > 0) & (bare.exposure > 0))
    if not use.any():
        return None
    below = float((bare.counts[use] / bare.exposure[use] * cells.exposure[use]).sum())
    return float(cells.counts[use].sum()) / below - 1.0 if below > 0 else None


__all__ = [
    "ANGLE_STEP_DEG", "BARE_FRAMES_KEPT", "BareFrames", "Cells", "FrameFacts", "Pulses", "State", "StateBuilder",
    "StateRules", "add", "excess", "same_angle",
]
