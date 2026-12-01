"""Compose 2D Prediction: run folders, networks, worker processes and records."""

from __future__ import annotations

from pathlib import Path

from src.gimap.app import AppContext
from src.gimap.integrations.state.local_data import local_data_dir

from .application.use_cases import SprayService
from .infrastructure.example_run import write_example
from .infrastructure.networks import NetworkLibrary
from .infrastructure.processes import ProcessWorkers
from .infrastructure.run_files import LocalRecords, LocalRunFolder

NETWORKS, EXAMPLES = "networks", "example_runs"


def create_spray_service(context: AppContext) -> SprayService:
    """The three lanes of an analysis get a kept process each where the context has them (``AppContext.run_jobs``)."""
    runners = context.run_jobs or ((context.jobs,) * 3 if context.jobs is not None else ())
    if len(runners) != 3:
        raise ValueError("2D Prediction requires AppContext.run_jobs or AppContext.jobs")
    networks = NetworkLibrary(Path(context.data_dir) / NETWORKS if context.data_dir is not None else None)
    return SprayService(LocalRunFolder(context.instrument_profiles), networks, ProcessWorkers(*runners), LocalRecords(),
                        lambda report: write_example(local_data_dir() / EXAMPLES, report))


__all__ = ["EXAMPLES", "NETWORKS", "create_spray_service"]
