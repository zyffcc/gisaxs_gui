"""Application composition, navigation and feature lifecycle coordination."""

import logging
from pathlib import Path

from PyQt5.QtCore import QObject, QTimer

from .fitting_session import FittingSessionCoordinator
from .presentation.parameter_validation import show_parameter_validation
from .workspace_parameters import WorkspaceParameterCoordinator

logger = logging.getLogger(__name__)

class ApplicationRuntime(QObject):
    """Connect the application shell to Fitting's presentation runtime."""

    def __init__(self, ui, parent=None):
        super().__init__(parent)
        self.ui = ui
        self.parent = parent
        self.current_parameters = {}
        self.app_context = getattr(parent, "app_context", None) or getattr(
            ui, "app_context", None
        )
        if self.app_context is None:
            raise ValueError("ApplicationRuntime requires AppContext")
        components = getattr(ui, "components", None)
        if components is None:
            raise ValueError("ApplicationRuntime requires composed feature pages")

        self.settings = self.app_context.settings
        self._compose_features(components)
        self.fitting_session = FittingSessionCoordinator(
            self.settings, self.fitting
        )
        self.workspace_parameters = WorkspaceParameterCoordinator(
            repository=self.app_context.project_parameters,
            fitting=self.fitting,
        )
        self._setup_connections()
        QTimer.singleShot(200, self._delayed_feature_initialization)

    def _compose_features(self, components) -> None:
        """Construct feature presentation runtimes with injected dependencies."""
        from src.gimap.features.fitting.bootstrap import create_fitting_view_model
        from src.gimap.features.fitting.presentation.view_binding import (
            FittingViewBinding,
        )
        self.fitting = FittingViewBinding(
            self.ui,
            self,
            fitting_view_model=getattr(
                components,
                "fitting_view_model",
                None,
            )
            or create_fitting_view_model(self.app_context),
        )

    def _delayed_feature_initialization(self) -> None:
        """Initialize feature presentation only after the shell is visible."""
        try:
            logger.info("Starting the feature runtimes")
            self.fitting.initialize()
            QTimer.singleShot(1000, self.fitting_session.load_last_session)
            logger.info("Feature runtimes started")
        except Exception as exc:
            logger.exception("The feature runtimes could not start: %s", exc)

    def _setup_connections(self) -> None:
        self.fitting.parameters_changed.connect(
            lambda params: self._on_parameters_changed("Fitting parameters", params)
        )

    def navigate(self, key: str) -> None:
        """Show a workspace and initialise its feature on first use."""
        self.ui.components.show_page(key)
        if key == "fitting" and not self.fitting._initialized:
            self.fitting.initialize()

    def _on_parameters_changed(self, module_name, parameters) -> None:
        """Keep the latest parameters of a module."""
        self.current_parameters[module_name] = parameters

    def get_all_parameters(self) -> dict:
        return self.workspace_parameters.snapshot()

    def load_parameters_from_file(self, file_path) -> bool:
        return self.workspace_parameters.load(file_path)

    def save_parameters_to_file(self, file_path) -> bool:
        return self.workspace_parameters.save(file_path)

    def validate_all_parameters(self) -> list[tuple[str, bool, str]]:
        return self.workspace_parameters.validate()

    def show_validation_results(self) -> None:
        show_parameter_validation(self.parent, self.validate_all_parameters())

    def reset_all_parameters(self) -> None:
        self.workspace_parameters.reset()

    def save_current_session(self) -> None:
        self.fitting_session.save()

    def save_session_on_close(self) -> None:
        self.save_current_session()
        logger.info("Session saved on close")

    def handle_window_close(self) -> None:
        self.save_session_on_close()

    @property
    def fitting_controller(self):
        """Deprecated runtime attribute retained for third-party integrations."""
        return self.fitting


__all__ = ["ApplicationRuntime"]
