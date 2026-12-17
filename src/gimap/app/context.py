"""GIMaP 顶层依赖与状态的显式容器。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .jobs import JobRunner
from .ports import (
    InstrumentProfileRepository,
    ProjectParametersRepository,
    SessionRepository,
    SettingsRepository,
    UserPreferencesRepository,
)
from .state import ProjectState


@dataclass
class AppContext:
    """由 composition root 创建一次，并通过构造函数向下传递。"""

    settings: SettingsRepository
    session: SessionRepository
    preferences: UserPreferencesRepository
    jobs: JobRunner | None = None
    run_jobs: tuple[JobRunner, ...] = ()
    """Three runners whose workers are kept between jobs: 2D Prediction reads frames in one, fits in the second and
    ranks the incidence angles in the third. Empty: ``jobs``."""
    project_parameters: ProjectParametersRepository | None = None
    instrument_profiles: InstrumentProfileRepository | None = None
    data_dir: Path | None = None
    """User data folder of this context (None for in-memory test contexts)."""
    read_only: bool = False
    """A second GIMaP started while one runs: settings, session and profiles are read, never written."""
    project_state: ProjectState = field(default_factory=ProjectState)
    settings_unreadable: bool = False
    startup_notes: list[tuple[str, dict]] = field(default_factory=list)
    """What the start found in the user data folder: ``(English sentence, its values)``; the window shows each."""

    def restore_session(self) -> bool:
        state = self.session.load()
        if state is None:
            return False
        self.project_state.restore(state)
        return True

    def save_session(self) -> None:
        self.session.save(self.project_state.snapshot())
