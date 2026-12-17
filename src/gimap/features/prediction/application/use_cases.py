"""What the 2D Prediction page asks for: a run's overview, its analysis, the network, the example run, a table."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from ..domain.spray.network import ENERGY_TOLERANCE
from .analysis import Analysis
from .frame_watch import FolderEntry
from .live_run import LiveRun
from .messages import NETWORK_ENERGY, NO_FOLDER
from .models import Geometry, NetworkInfo, Overview, RunSettings
from .ports import Networks, Records, Report, RunFolder, Workers
from .record import table
from .record_keeper import RecordKeeper, default_folder


class SprayService:
    """``example``: writes the example run (with progress) and returns its folder."""

    def __init__(self, folders: RunFolder, networks: Networks, workers: Workers, records: Records,
                 example: Callable[[Report], str]):
        self._folders, self._networks, self._workers, self._records = folders, networks, workers, records
        self._example = example

    def overview(self, folder: str) -> Overview:
        try:
            return self._folders.overview(folder, time.time())
        except OSError as error:
            return Overview(folder, (), problem=NO_FOLDER.format(reason=error))

    def look(self, folder: str, known: frozenset[str]) -> tuple[FolderEntry, ...]:
        """The frames of the folder that are not among ``known``."""
        return self._folders.look(folder, known)

    def pulses(self, overview: Overview, ready: tuple[str, ...] | None = None) -> Overview:
        """The overview with the spray log as it is now."""
        return self._folders.pulses(overview, ready)

    def network(self, substrate: str, geometry: Geometry | None) -> tuple[NetworkInfo | None, str]:
        """(the network to use, "") or (None, why none is used; empty: there is none)."""
        info, problem = self._networks.find(substrate)
        if info is None or geometry is None:
            return info, problem
        if abs(geometry.energy_kev / info.energy_kev - 1.0) > ENERGY_TOLERANCE:
            return None, NETWORK_ENERGY.format(name=info.name, network=f"{info.energy_kev:.4g}",
                                               frames=f"{geometry.energy_kev:.4g}")
        return info, ""

    def install_network(self, path: str) -> NetworkInfo:
        return self._networks.install(path)

    def analyse(self, overview: Overview, settings: RunSettings) -> Analysis:
        """A new analysis of a run that is ready (``Overview.ready``); the page runs its steps."""
        network, _problem = self.network(settings.substrate, overview.geometry)
        keeper = None
        if settings.record:
            keeper = RecordKeeper(self._records, default_folder(overview.folder, settings.record_folder))
        return Analysis(overview, settings, network, self._workers, keeper)

    def example_run(self, report: Report) -> str:
        """Write the example run and return its folder."""
        return self._example(report)

    def export_table(self, run: LiveRun, path: str) -> None:
        """The results as a CSV table (``OSError``: it cannot be written)."""
        self._records.write_table(Path(path), *table(run))

    def stop(self) -> None:
        """End the fit and the ranking that run."""
        self._workers.stop()

    def shutdown(self) -> None:
        self._workers.shutdown()


__all__ = ["SprayService"]
