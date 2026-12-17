"""What the analysis of a spray run needs from outside."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

from ..domain.run import Cells, State
from ..domain.spray.fit import Fit
from ..domain.spray.information import Gain
from .frame_watch import FolderEntry
from .models import FitTask, Geometry, NetworkEstimate, NetworkInfo, Overview, RankTask, Reference

Report = Callable[[float, float, str], None]


class RunFolder(Protocol):
    def overview(self, folder: str, now: float) -> Overview:
        """What is known of a run from its folder (reads a few of its frames)."""
        ...

    def look(self, folder: str, skip: frozenset) -> tuple[FolderEntry, ...]:
        """The frames of the folder but those in ``skip``."""
        ...

    def pulses(self, overview: Overview, ready: tuple[str, ...] | None = None) -> Overview:
        """The overview with the spray log as it is now (it appears, and grows, while a run goes on)."""
        ...


class Networks(Protocol):
    def find(self, substrate: str) -> tuple[NetworkInfo | None, str]: ...

    def install(self, path: str | Path) -> NetworkInfo: ...


class Workers(Protocol):
    """The computing, in processes of its own. A failure raises ``WorkerFailed`` with a sentence for the user."""

    def prepare(self, frames: list[str], geometry: Geometry, mask: str,
                report: Report) -> tuple[list[Reference], list[str]]:
        """(every angle's first frames and shadows, the problems of frames that could not be read)."""
        ...

    def warm_up(self, frames: list[str], geometry: Geometry, mask: str, network: NetworkInfo | None) -> None:
        """Get the process ready that reads frames: it keeps these frames' pixel maps, and the network."""
        ...

    def read(self, path: str, geometry: Geometry, mask: str, references: tuple[Reference, ...]) -> Cells: ...

    def estimate(self, state: State, bare: tuple[Cells | None, ...], network: NetworkInfo,
                 geometry: Geometry) -> NetworkEstimate: ...

    def fit(self, task: FitTask, substrate: str, energy_kev: float, report: Report) -> Fit: ...

    def rank(self, task: RankTask, substrate: str, energy_kev: float) -> tuple[list[Gain], float]: ...

    def stop(self) -> None:
        """End the fit and the ranking that run."""
        ...

    def shutdown(self) -> None: ...


class RunRecord(Protocol):
    """The record of one run: a line per result, fit, advice and decision, written as they come."""

    @property
    def folder(self) -> Path: ...

    def write(self, entry: dict) -> None: ...

    def close(self) -> None: ...


class Records(Protocol):
    def open(self, folder: Path, header: dict) -> RunRecord:
        """A new record folder in ``folder`` with its first line (``OSError``: it cannot be written)."""
        ...

    def write_table(self, path: Path, header: list[str], columns: list[str], rows: list[list[str]]) -> None:
        """A CSV table (``OSError``: it cannot be written)."""
        ...


class WorkerFailed(RuntimeError):
    """A computation failed; the message is a sentence for the user."""


class WorkerStopped(WorkerFailed):
    """A computation was told to stop."""


__all__ = ["Networks", "Records", "Report", "RunFolder", "RunRecord", "WorkerFailed", "WorkerStopped", "Workers"]
