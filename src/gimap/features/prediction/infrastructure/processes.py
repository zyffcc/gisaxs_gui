"""The computing of a spray run in three kept processes, so that neither a new frame nor the next angle waits for a
fit: one reads frames and asks the network, one fits, one ranks the angles."""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

from src.gimap.app.jobs import JobRequest, JobRunner

from ..application.messages import FAILED, STOPPED
from ..application.models import FitTask, Geometry, NetworkEstimate, NetworkInfo, RankTask, Reference
from ..application.ports import Report, WorkerFailed, WorkerStopped
from ..domain.run import Cells, State
from ..domain.spray.fit import Estimate, Fit
from ..domain.spray.information import Gain
from .payloads import cells_from_dict, cells_to_dict, fit_from_dict, gain_from_dict, pack, unpack

_MODULE = "src.gimap.features.prediction.infrastructure.worker"
PREPARE_S, FRAME_S, FIT_S, RANK_S = 900.0, 60.0, 1800.0, 300.0
"""Time limits; a process that runs longer is ended and started again."""


class ProcessWorkers:
    def __init__(self, frames: JobRunner, fits: JobRunner, angles: JobRunner):
        self._frames, self._fits, self._angles = frames, fits, angles
        self._lock = threading.Lock()
        self._running: dict[str, JobRunner] = {}
        """Fits and rankings that run, by their job."""

    @staticmethod
    def _value(result) -> dict[str, Any]:
        if result.succeeded:
            return result.value
        if result.status == "cancelled" or (result.error is not None and result.error.exception_type == "Cancelled"):
            raise WorkerStopped(STOPPED)
        raise WorkerFailed(result.error.message if result.error is not None else FAILED)

    def _run(self, runner: JobRunner, name: str, payload: dict, limit: float,
             report: Report = lambda done, total, text: None) -> dict[str, Any]:
        def observe(progress) -> None:
            report(progress.completed, progress.total, progress.message)

        request = JobRequest(f"{_MODULE}:{name}", payload, limit)
        if runner is self._frames:
            return self._value(runner.run(request, observe))
        with self._lock:
            self._running[request.job_id] = runner
        try:
            return self._value(runner.run(request, observe))
        finally:
            with self._lock:
                self._running.pop(request.job_id, None)

    def prepare(self, frames, geometry: Geometry, mask: str, report: Report):
        value = self._run(self._frames, "prepare_run", {"frames": list(frames), "geometry": geometry.values, "mask": mask},
                          PREPARE_S, report)
        references = [Reference(cells_from_dict(one["cells"], np.float32), one["mask"], one["left_out"])
                      for one in value["angles"]]
        return references, [f"{one['file']}: {one['reason']}" for one in value["failed"]]

    def warm_up(self, frames, geometry: Geometry, mask: str, network: NetworkInfo | None) -> None:
        self._run(self._frames, "warm_up", {"frames": list(frames), "geometry": geometry.values, "mask": mask,
                                            "network": network.path if network is not None else ""}, PREPARE_S)

    def read(self, path: str, geometry: Geometry, mask: str, references: tuple[Reference, ...]) -> Cells:
        shadows = [{"alpha_deg": one.cells.alpha_deg, "mask": one.shadow} for one in references]
        value = self._run(self._frames, "read_frame", {"path": path, "geometry": geometry.values, "mask": mask,
                                                       "shadows": shadows}, FRAME_S)
        return cells_from_dict(value["cells"], np.float32)

    def estimate(self, state: State, bare, network: NetworkInfo, geometry: Geometry) -> NetworkEstimate:
        value = self._run(self._frames, "estimate_state", {**_frames(state, bare), "network": network.path,
                                                           "geometry": geometry.values}, FRAME_S)
        mean, sigma = ((None, None) if value["mean"] is None else (unpack(value["mean"]), unpack(value["sigma"])))
        return NetworkEstimate(tuple(Estimate(**one) for one in value["estimates"]), mean, sigma)

    def fit(self, task: FitTask, substrate: str, energy_kev: float, report: Report) -> Fit:
        payload = {**_frames(task.state, task.bare), "substrate": substrate, "energy_kev": energy_kev,
                   "starts": [[label, pack(z, "<f8")] for label, z in task.starts], "search": not task.starts,
                   "dry_film": list(task.dry_film)}
        return fit_from_dict(self._run(self._fits, "fit_state", payload, FIT_S, report)["fit"])

    def rank(self, task: RankTask, substrate: str, energy_kev: float) -> tuple[list[Gain], float]:
        payload: dict[str, Any] = {
            **_frames(task.state, task.bare), "candidates": [cells_to_dict(cells) for cells in task.candidates],
            "substrate": substrate, "energy_kev": energy_kev, "seconds": task.seconds, "dry_film": list(task.dry_film),
            "x": None, "covariance": None, "alternatives": [], "model_error": 0.0, "mean": None, "sigma": None}
        if task.fit is not None:
            payload.update(x=pack(task.fit.x, "<f8"), covariance=pack(task.fit.covariance, "<f8"),
                           alternatives=[pack(one, "<f8") for one in task.fit.alternatives],
                           model_error=task.fit.model_error)
        else:
            payload.update(mean=pack(task.network.mean, "<f8"), sigma=pack(task.network.sigma, "<f8"))
        value = self._run(self._angles, "rank_state", payload, RANK_S)
        return [gain_from_dict(one) for one in value["gains"]], float(value["seconds"])

    def stop(self) -> None:
        with self._lock:
            running = dict(self._running)
        for job, runner in running.items():
            runner.cancel(job)

    def shutdown(self) -> None:
        """End the processes (a later computation starts them again)."""
        for runner in (self._frames, self._fits, self._angles):
            runner.shutdown()


def _frames(state: State, bare: tuple[Cells | None, ...]) -> dict[str, Any]:
    return {"cells": [cells_to_dict(cells) for cells in state.cells],
            "bare": [None if one is None else cells_to_dict(one) for one in bare]}


__all__ = ["ProcessWorkers"]
