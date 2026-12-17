"""Composition root of the application context (settings, session, profiles, jobs)."""

from __future__ import annotations

from pathlib import Path

from .context import AppContext
from .ports import SessionRepository
from ..integrations.jobs import KeptProcessJobRunner, LocalProcessJobRunner
from ..integrations.state import (
    InMemoryInstrumentProfileRepository,
    InMemorySessionRepository,
    JsonInstrumentProfileRepository,
    JsonProjectParametersRepository,
    JsonSessionRepository,
    StorePreferencesRepository,
    StoreSettingsRepository,
    UserStore,
    explicit_home,
    migrate_once,
    user_data_dir,
)
from ..integrations.state.user_store import (
    PROFILES_FILE,
    SESSION_FILE,
    SETTINGS_FILE,
    NewerFileError,
    folder_writable,
    set_aside,
)
from .state import ProjectState

FOLDER_READ_ONLY = ("GIMaP cannot write to its user data folder ({folder}). Changes to settings, instrument profiles "
                    "and the session are not saved.")
SETTINGS_NEWER = ("settings.json was saved by a newer GIMaP. This version starts with its default settings, leaves "
                  "that file as it is and does not save settings changed now.")
PROFILES_NEWER = ("The instrument profiles were saved by a newer GIMaP. This version neither reads nor changes them; "
                  "profiles made now are not saved.")
PROFILES_SET_ASIDE = ("The instrument profiles could not be read and were kept as {kept} in the user data folder. "
                      "GIMaP started without saved profiles: check the geometry before analysis.")
PROFILES_UNREADABLE = ("The instrument profiles could not be opened ({reason}). GIMaP started without them and leaves "
                       "the file as it is; profiles made now are not saved. Check the geometry before analysis.")
PROFILES_DAMAGED = ("The instrument profiles could not be read. GIMaP started without them and leaves the file as "
                    "it is; profiles made now are not saved. Check the geometry before analysis.")
SESSION_SET_ASIDE = "The last session could not be read and was kept as {kept}. GIMaP started with a new session."
SESSION_UNREADABLE = "The last session could not be opened ({reason}). GIMaP started with a new session."
"""What a start-up found in the user data folder (``AppContext.startup_notes``); the window shows them."""


def create_app_context(
    *,
    session: SessionRepository | None = None,
    restore_session: bool = True,
    data_dir: str | Path | None = None,
    read_only: bool = False,
) -> AppContext:
    """One store in the user data folder backs settings and preferences.

    Settings files from before the store existed are imported once, into the default user folder only
    (``integrations.state.user_store.migrate_once``); this function caches nothing. ``read_only``: a second
    GIMaP started while one runs reads the folder and keeps its own changes in memory.
    """
    folder = Path(data_dir) if data_dir is not None else user_data_dir()
    notes: list[tuple[str, dict]] = []
    if not folder_writable(folder):  # a locked-down or full disk: run on, keeping changes in memory
        read_only = True
        notes.append((FOLDER_READ_ONLY, {"folder": str(folder)}))
    if not read_only:
        migrate_once(folder, explicit=data_dir is not None or explicit_home())
    store = UserStore(folder / SETTINGS_FILE, newer_ok=True)
    if store.newer_version is not None:
        notes.append((SETTINGS_NEWER, {}))
    store.read_only = read_only or store.newer_version is not None
    profiles, note = _profiles(folder / PROFILES_FILE, read_only)
    if note is not None:
        notes.append(note)
    if read_only:
        session = session or InMemorySessionRepository(JsonSessionRepository(folder / SESSION_FILE).load_quietly())
    context = AppContext(
        settings=StoreSettingsRepository(store),
        settings_unreadable=store.settings_unreadable,
        preferences=StorePreferencesRepository(store),
        session=session or JsonSessionRepository(folder / SESSION_FILE),
        jobs=LocalProcessJobRunner(),
        run_jobs=tuple(KeptProcessJobRunner() for _ in range(3)),
        project_parameters=JsonProjectParametersRepository(),
        instrument_profiles=profiles,
        data_dir=folder,
        read_only=read_only,
        startup_notes=notes,
    )
    if restore_session:
        try:
            context.restore_session()
        except OSError as exc:  # no permission, a lock: the file is not damaged and stays as it is
            context.project_state = ProjectState()
            notes.append((SESSION_UNREADABLE, {"reason": _reason(exc)}))
        except (ValueError, KeyError, TypeError, AttributeError):  # a damaged session: kept aside, a new one
            context.project_state = ProjectState()
            kept = None if read_only else set_aside(folder / SESSION_FILE)
            notes.append((SESSION_SET_ASIDE, {"kept": kept.name if kept is not None else SESSION_FILE}))
    return context


def _reason(exc: OSError) -> str:
    return exc.strerror or type(exc).__name__


def _profiles(path: Path, read_only: bool):
    """The instrument profiles of the folder and a start-up note: a damaged file is set aside (the start goes on
    without saved profiles); one GIMaP may not open, or one of a newer GIMaP, is neither read nor replaced."""
    repository = JsonInstrumentProfileRepository(path)
    try:
        loaded = repository.load_all()
    except NewerFileError:
        return InMemoryInstrumentProfileRepository(), (PROFILES_NEWER, {})
    except OSError as exc:  # no permission, a lock (a virus scanner, OneDrive): the file is not damaged
        return InMemoryInstrumentProfileRepository(), (PROFILES_UNREADABLE, {"reason": _reason(exc)})
    except (ValueError, KeyError, TypeError):
        kept = None if read_only else set_aside(path)
        if kept is None:
            return InMemoryInstrumentProfileRepository(), (PROFILES_DAMAGED, {})
        return repository, (PROFILES_SET_ASIDE, {"kept": kept.name})
    return (InMemoryInstrumentProfileRepository(loaded) if read_only else repository), None


def create_standalone_legacy_context() -> AppContext:
    """Context for a dialog opened without the main window: no session or profile writes."""
    context = create_app_context(
        session=InMemorySessionRepository(),
        restore_session=False,
    )
    context.instrument_profiles = InMemoryInstrumentProfileRepository()
    return context
