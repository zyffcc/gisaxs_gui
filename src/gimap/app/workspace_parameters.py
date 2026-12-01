"""Fitting's parameters and stored model in a file (File ▸ Fitting Parameters)."""

from __future__ import annotations

import logging

from .project_parameters import LoadProjectParameters, SaveProjectParameters

logger = logging.getLogger(__name__)


class WorkspaceParameterCoordinator:
    """Read and write Fitting's parameters through its public API, without knowing its internals. Parts of older
    files for pages that are gone are left alone."""

    def __init__(self, *, repository, fitting):
        self.fitting = fitting
        self._load = LoadProjectParameters(repository) if repository is not None else None
        self._save = SaveProjectParameters(repository) if repository is not None else None

    def snapshot(self) -> dict:
        return {
            "fitting": self.fitting.get_parameters(),
            "fitting_model_parameters": {
                "fitting": self.fitting.model_params_manager.get_parameter(
                    "fitting", None, {}
                )
            }
            if hasattr(self.fitting, "model_params_manager")
            else {},
        }

    def load(self, file_path) -> bool:
        try:
            if self._load is None:
                raise RuntimeError("Project parameter storage is unavailable")
            parameters = self._load.execute(file_path)
            if "fitting" in parameters:
                self.fitting.set_parameters(parameters["fitting"])
            self._restore_fitting_model_parameters(parameters)
            return True
        except Exception as exc:
            logger.exception("The parameters of %s could not be loaded: %s", file_path, exc)
            return False

    def save(self, file_path) -> bool:
        try:
            if self._save is None:
                raise RuntimeError("Project parameter storage is unavailable")
            self._save.execute(file_path, self.snapshot())
            return True
        except Exception as exc:
            logger.exception("The parameters could not be saved to %s: %s", file_path, exc)
            return False

    def validate(self) -> list[tuple[str, bool, str]]:
        if not hasattr(self.fitting, "validate_parameters"):
            return []
        return [("Fitting parameters", *self.fitting.validate_parameters())]

    def reset(self) -> None:
        self.fitting.reset_to_defaults()

    def _restore_fitting_model_parameters(self, parameters: dict) -> None:
        model_parameters = parameters.get("fitting_model_parameters") or {}
        fitting_model = (
            model_parameters.get("fitting")
            if isinstance(model_parameters, dict)
            else None
        )
        if not isinstance(fitting_model, dict) or not hasattr(
            self.fitting, "model_params_manager"
        ):
            return
        self.fitting.model_params_manager.replace_section("fitting", fitting_model)
        self.fitting.model_params_manager.save_parameters()
        self.fitting.reload_particle_parameters()


__all__ = ["WorkspaceParameterCoordinator"]
