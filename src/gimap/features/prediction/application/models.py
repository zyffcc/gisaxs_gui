"""What the analysis of a spray run takes and gives (plain values and arrays; no Qt, no files)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..domain.run import Cells, FrameFacts, Pulses, State, StateRules
from ..domain.spray.family import SUBSTRATES
from ..domain.spray.fields import DRY_FILM
from ..domain.spray.fit import Estimate, Fit
from ..domain.spray.information import Gain

MISFIT_LIMIT = 0.10
"""A model error above this (relative, beyond the counting noise): the values are indications only."""


@dataclass(frozen=True)
class RunSettings:
    """What the user can choose; everything else is found."""

    substrate: str = "si"
    bare_frames: int = 0
    """How many of the first frames show the bare substrate (0: those before the first pulse of the spray log)."""
    film_nm: float = 0.0
    """Thickness of the cellulose film before the first pulse (0: not known, that of ``DRY_FILM`` is assumed)."""
    film_percent: float = 0.0
    """The share of its volume that is cellulose, in % (0: not known)."""
    sum_seconds: float = 1.0
    context_seconds: float = 5.0
    mask: str = ""
    """A mask image (read as Analyze's Load Masks reads it), or none."""
    fit: bool = True
    record: bool = True
    record_folder: str = ""
    """Where the records go; empty: ``gimap_analysis`` in the run's folder."""

    @property
    def dry_film(self) -> tuple[float, float]:
        """(cellulose share, thickness in nm) of the cellulose film before the first pulse."""
        share, thickness = DRY_FILM
        return min(self.film_percent, 100.0) / 100.0 or share, self.film_nm or thickness

    @property
    def film_is_known(self) -> bool:
        return self.film_nm > 0.0 and self.film_percent > 0.0

    def rules(self) -> StateRules:
        return StateRules(self.sum_seconds, self.context_seconds)

    def with_values(self, values: dict[str, Any]) -> "RunSettings":
        """These settings with the known ones of ``values`` that have the right kind: a file of another version, or
        one edited by hand, changes nothing else."""
        known: dict[str, Any] = {}
        for name, current in self.__dict__.items():
            value = values.get(name)
            if isinstance(current, bool) or isinstance(value, bool):
                if isinstance(current, bool) and isinstance(value, bool):
                    known[name] = value
            elif isinstance(current, (int, float)) and isinstance(value, (int, float)):
                if 0 <= value < 1e6:
                    known[name] = type(current)(value)
            elif isinstance(current, str) and isinstance(value, str):
                known[name] = value
        if known.get("substrate", self.substrate) not in SUBSTRATES:
            del known["substrate"]
        return replace(self, **known)


@dataclass(frozen=True)
class Geometry:
    """The geometry of the frames and where it comes from."""

    profile: str
    values: dict[str, float]
    """A ``DetectorGeometry``; its incidence angle is used for frames that state none."""
    energy_kev: float


@dataclass(frozen=True)
class NetworkInfo:
    name: str
    path: str
    sha256: str
    substrate: str
    energy_kev: float
    angles: tuple[float, ...]


@dataclass(frozen=True)
class Overview:
    """What is known of a folder before it is analysed. The problems are sentences in English (``trf`` templates are
    looked up by the page)."""

    folder: str
    frames: tuple[str, ...]
    live: bool = True
    """Frames are (or may still be) arriving; otherwise the run is finished."""
    pulses: Pulses = Pulses()
    pulse_file: str = ""
    before_first_pulse: int | None = None
    """How many of ``frames`` ended before the first pulse (``None``: not known)."""
    detector: str = ""
    shape: tuple[int, int] | None = None
    geometry: Geometry | None = None
    problem: str = ""
    """Why the run cannot be analysed (empty: it can, or there is no frame yet)."""

    first_frame_end: float | None = None
    ambiguous_pulse: bool = False
    """Frames after ``before_first_pulse`` end, to the whole second only, in the second of the first pulse: they may
    or may not have been sprayed, so they are not taken for the bare substrate."""

    @property
    def waiting_for_sample(self) -> bool:
        """All frames checked so far ended no later than the first pulse."""
        return self.live and bool(self.pulses.times) and self.before_first_pulse == len(self.frames)

    def pulse_timing(self, count: int) -> str:
        """Check the first pulse against the available frames, independent of manual bare-frame selection."""
        if not self.pulses.times or not count:
            return ""
        if self.ambiguous_pulse and not self.before_first_pulse:
            return "unresolved_second"  # (with frames certainly before the pulse, those are the reference)
        if self.before_first_pulse is None:
            return "unknown"
        if self.before_first_pulse == 0:
            return "no_pre_pulse_frame"
        if self.before_first_pulse >= count or self.waiting_for_sample:
            return "waiting" if self.live else "no_post_pulse_frame"
        return ""

    @property
    def ready(self) -> bool:
        return bool(self.frames) and self.geometry is not None and not self.problem


@dataclass(frozen=True, eq=False)
class Reference:
    """What the first frames say of one angle: them on the cells, and the shadows on the detector (packed; only the
    workers read them)."""

    cells: Cells
    shadow: dict
    left_out: dict[str, int]


@dataclass(frozen=True)
class NetworkEstimate:
    estimates: tuple[Estimate, ...]
    mean: np.ndarray | None
    sigma: np.ndarray | None


@dataclass(frozen=True, eq=False)
class Result:
    """What is known of the sample at the moment of one frame."""

    number: int
    facts: FrameFacts
    """The newest frame's."""
    files: tuple[str, ...]
    """Every frame of the state, the newest frame's own angle first."""
    angles: tuple[float, ...]
    pulse: int
    since_pulse: float | None
    excess: float | None
    network: NetworkEstimate | None = None
    latency: float | None = None
    """Seconds from the end of the exposure to the network's estimate (live runs)."""
    fit: Fit | None = None
    image_frames: tuple[tuple[FrameFacts, ...], ...] = ()
    """Frames by angle in image order. Keep the facts even when the image arrays are released."""

    @property
    def shown(self) -> tuple[Estimate, ...]:
        """The values to show: the fit's when there is one (the network proposes, the model decides)."""
        if self.fit is not None:
            return self.fit.estimates
        return self.network.estimates if self.network is not None else ()

    def value(self, name: str) -> Estimate | None:
        return next((one for one in self.shown if one.name == name), None)


@dataclass(frozen=True)
class Advice:
    """The incidence angles ranked by what a frame there would add to what is known after one result."""

    number: int
    gains: tuple[Gain, ...]
    seconds: float
    """Exposure assumed for the next frame."""
    based_on: str
    """``fit`` or ``network``."""
    took: float


@dataclass(frozen=True)
class Decision:
    """What the operator chose after an advice."""

    number: int
    chosen: float
    recommended: float
    time: float


@dataclass(frozen=True, eq=False)
class FitTask:
    number: int
    state: State
    bare: tuple[Cells | None, ...]
    starts: tuple[tuple[str, np.ndarray], ...]
    dry_film: tuple[float, float]


@dataclass(frozen=True, eq=False)
class RankTask:
    number: int
    state: State
    bare: tuple[Cells | None, ...]
    candidates: tuple[Cells, ...]
    """The first frames at every angle that could be next."""
    seconds: float
    fit: Fit | None
    network: NetworkEstimate | None
    dry_film: tuple[float, float]


@dataclass(frozen=True)
class Progress:
    """How far the analysis of a run is."""

    frames: int = 0
    analysed: int = 0
    waiting: int = 0
    skipped: int = 0
    """Frames passed over to stay with the newest ones, or to keep a finished run short."""
    failed: int = 0


__all__ = [
    "Advice", "Decision", "FitTask", "Geometry", "MISFIT_LIMIT", "NetworkEstimate", "NetworkInfo", "Overview",
    "Progress", "RankTask", "Reference", "Result", "RunSettings",
]
