"""The single per-user store: settings, preferences and where user files live.

Everything a user changes is kept in one versioned JSON document in the user
data folder (``%APPDATA%/GIMaP`` on Windows, ``~/.config/gimap`` elsewhere,
or ``$GIMAP_HOME``), next to the instrument profiles and the last session.
The program folder therefore stays read-only and unchanged by use, and
unpacking a new release keeps the user's settings.

Files written before this store existed (``config/user_parameters.json``,
``config/user_settings.json``, ``config/instrument_profiles.json``) are imported once, into the default
user folder only (``migrate_once``), and never modified. Only settings come over, never a session: the
last Fitting session, the recent and last folders and the old ``.gimap_cache/session.json`` stay behind,
so a new folder never opens on another sample's data. A folder given by ``GIMAP_HOME`` (tests, figure
scripts, a second set-up) imports nothing.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

from .default_settings import default_preferences, default_settings

SCHEMA_VERSION = 1
PROJECT_ROOT = Path(__file__).resolve().parents[4]

SETTINGS_FILE = "settings.json"
PROFILES_FILE = "instrument_profiles.json"
SESSION_FILE = "session.json"
MODEL_PARAMETERS_FILE = "model_parameters.json"
SETTINGS_NOT_READ = "GIMaP could not read settings.json at startup, so it was left as it is."
SETTINGS_CHANGED = "settings.json changed on disk while GIMaP was running. Restart GIMaP to use it."
"""Why a save wrote nothing (``UserStore.save_problem``); the shell translates them."""
MIGRATION_MARKER = ".legacy_imported"


REPLACE_TRIES = 5


def replace_file(source: Path | str, target: Path | str) -> None:
    """``os.replace``, tried again for half a second on Windows: a virus scanner, the search indexer or OneDrive
    holds a file it has just seen for a moment, and replacing it fails with ``PermissionError`` meanwhile."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if os.name != "nt" or attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(0.1)


class NewerFileError(ValueError):
    """A file of the user folder written by a newer GIMaP: read nothing from it and never overwrite it."""


def set_aside(path: Path) -> Optional[Path]:
    """Rename a file GIMaP cannot read to ``<name>.damaged-<time>`` beside it, so GIMaP can start without it and the
    user can still repair it; the new path, or ``None`` when the file could not be renamed."""
    path = Path(path)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for number in range(100):
        target = path.with_name(f"{path.name}.damaged-{stamp}" + (f"-{number}" if number else ""))
        if target.exists():
            continue
        try:
            replace_file(path, target)
        except OSError:
            return None
        return target
    return None


def folder_writable(folder: Path) -> bool:
    """Whether GIMaP can create files in ``folder`` (made when missing): a real file is written and removed,
    since permission bits do not tell for network shares and Windows access lists."""
    try:
        Path(folder).mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=str(folder)):
            pass
    except OSError:
        return False
    return True
"""Written into the default user folder after its one look at the files of the program folder."""
SESSION_SETTINGS = {
    "fitting": ("last_session",),
    "analyze": ("last_folder", "recent"),
    "gisaxs_predict": ("input_file", "input_folder"),
    "classification": ("import_cache",),
}
"""Keys of the old ``user_parameters.json`` that are a session (what was open), not settings: never imported."""

OBSOLETE_PREFERENCES = frozenset(
    {
        "enable_adaptive_scaling",
        "window_width",
        "window_height",
        "font_adjustment",
        "visual_font_scale",
        "responsive_layout_mode",
        "responsive_resize_on_start",
        "responsive_font_enabled",
        "auto_detect_monitor_dpi",
        "adaptive_layout_enabled",
        "manual_screen_resolution",
        "layout_target_mode",
        "layout_target_custom",
        "auto_fit_layout_target",
    }
)
"""Window-scaling preferences of the removed custom scaling code."""


def explicit_home() -> bool:
    """Whether ``GIMAP_HOME`` names the user folder (a folder chosen on purpose: nothing is imported into it)."""
    return bool(os.environ.get("GIMAP_HOME", "").strip())


def user_data_dir() -> Path:
    override = os.environ.get("GIMAP_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "GIMaP"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "gimap"


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursive merge; values from ``overlay`` win, nested mappings are merged."""
    merged = deepcopy(dict(base))
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write via a temporary file and rename, so a crash never leaves half a file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        replace_file(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _read_json_object(path: Path) -> Optional[dict]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _get_nested(values: Mapping[str, Any], key: str, default: Any) -> Any:
    current: Any = values
    for segment in key.split("."):
        if not isinstance(current, Mapping) or segment not in current:
            return default
        current = current[segment]
    return deepcopy(current)


def _set_nested(values: dict[str, Any], key: str, value: Any) -> None:
    segments = key.split(".")
    current = values
    for segment in segments[:-1]:
        child = current.get(segment)
        if not isinstance(child, dict):
            child = {}
            current[segment] = child
        current = child
    current[segments[-1]] = deepcopy(value)


class UserStore:
    """``{"schema_version", "settings": {section: {...}}, "preferences": {...}}``."""

    def __init__(self, path: str | Path, *, newer_ok: bool = False):
        self.path = Path(path)
        self.settings: dict[str, dict[str, Any]] = {}
        self.preferences: dict[str, Any] = {}
        self.migrated_from: Optional[dict] = None
        self.newer_ok = newer_ok
        self.newer_version: Optional[int] = None
        """The schema of a file written by a newer GIMaP (``newer_ok``): the defaults are used and it is kept."""
        self.reload()

    def reload(self) -> None:
        self._damaged = None
        self._read_failed = False
        payload = {}
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            pass
        except OSError:
            self._read_failed = True
        else:
            try:
                payload = json.loads(raw.decode("utf-8"))
                version = payload.get("schema_version", 0) if isinstance(payload, dict) else None
                if isinstance(version, str) and version.isdecimal():
                    version = int(version)
                if type(version) is not int or version < 0:
                    raise ValueError("Invalid settings format")
                if version <= SCHEMA_VERSION and any(not isinstance(payload.get(k, {}), dict)
                                                     for k in ("settings", "preferences")):
                    raise ValueError("Invalid settings section")
            except (ValueError, RecursionError):
                self._damaged = raw
                payload = {}
        if int(payload.get("schema_version", 0)) > SCHEMA_VERSION:
            if not self.newer_ok:
                raise NewerFileError(
                    f"{self.path} was written by a newer GIMaP (schema {payload['schema_version']})."
                )
            self.newer_version = int(payload["schema_version"])
            self.read_only = True  # its settings are not ours to replace
            payload = {}
        payload = payload or {}
        stored_settings = payload.get("settings") if isinstance(payload.get("settings"), dict) else {}
        stored_preferences = (
            payload.get("preferences") if isinstance(payload.get("preferences"), dict) else {}
        )
        self.settings = deep_merge(default_settings(), stored_settings)
        self.preferences = deep_merge(default_preferences(), stored_preferences)
        self.migrated_from = payload.get("migrated_from")

    read_only = False
    """A second GIMaP started while one runs keeps its changes in memory: the first one's file stays as it is."""

    save_problem: Optional[str] = None
    """Why the last save wrote nothing (English, a fixed sentence or the system's error), ``None`` after a good save."""
    on_save_problem = None
    """Called with ``save_problem`` when a save fails for a new reason: the shell says so in a notice, once."""

    @property
    def settings_unreadable(self) -> bool:
        return self._damaged is not None or self._read_failed

    def _preserve_damaged_settings(self) -> None:
        """Only on a real save. Never replace a file we could not read or that changed since startup."""
        if self._read_failed:
            raise OSError(SETTINGS_NOT_READ)
        if self._damaged is None:
            return
        try:
            current = self.path.read_bytes()
        except FileNotFoundError:  # taken away by the user: nothing left to keep
            self._damaged = None
            return
        if current != self._damaged:
            raise OSError(SETTINGS_CHANGED)
        prefix = self.path.name + ".damaged-" + datetime.now().strftime("%Y%m%d-%H%M%S-")
        with tempfile.NamedTemporaryFile(dir=self.path.parent, prefix=prefix, delete=False) as copy:
            copy.write(self._damaged)
            copy.flush()
            os.fsync(copy.fileno())
        self._damaged = None

    def save(self) -> bool:
        """``False`` when nothing was written; the reason is in ``save_problem``. Never raises ``OSError``:
        a setting that cannot be kept must not stop closing the window or the Settings dialog."""
        if self.read_only:
            return True
        try:
            self._preserve_damaged_settings()
            payload = {
                "schema_version": SCHEMA_VERSION,
                "saved_at": datetime.now(timezone.utc).isoformat(),
                "settings": self.settings,
                "preferences": self.preferences,
            }
            if self.migrated_from:
                payload["migrated_from"] = self.migrated_from
            atomic_write_json(self.path, payload)
        except OSError as exc:
            reason = str(exc) or type(exc).__name__
            if reason != self.save_problem and self.on_save_problem is not None:
                self.on_save_problem(reason)
            self.save_problem = reason
            return False
        self.save_problem = None
        return True

    def reset_settings(self) -> None:
        self.settings = default_settings()

    def reset_preferences(self) -> None:
        self.preferences = default_preferences()


class StoreSettingsRepository:
    """``SettingsRepository`` port over the ``settings`` part of a :class:`UserStore`."""

    def __init__(self, store: UserStore):
        self.store = store

    @property
    def read_only(self) -> bool:
        return self.store.read_only

    def get(self, section: str, key: str, default: Any = None) -> Any:
        return _get_nested(self.store.settings.get(section, {}), key, default)

    def set(self, section: str, key: str, value: Any) -> None:
        _set_nested(self.store.settings.setdefault(section, {}), key, value)

    def get_section(self, section: str) -> dict[str, Any]:
        return deepcopy(self.store.settings.get(section, {}))

    def update_section(self, section: str, values: dict[str, Any]) -> None:
        self.store.settings.setdefault(section, {}).update(deepcopy(dict(values)))

    def snapshot(self) -> dict[str, dict[str, Any]]:
        return deepcopy(self.store.settings)

    def reload(self) -> None:
        self.store.reload()

    def save(self) -> None:
        self.store.save()

    def reset(self) -> None:
        self.store.reset_settings()


class StorePreferencesRepository:
    """``UserPreferencesRepository`` port over the ``preferences`` part of a store."""

    def __init__(self, store: UserStore):
        self.store = store

    def get(self, key: str, default: Any = None) -> Any:
        return deepcopy(self.store.preferences.get(key, default))

    def set(self, key: str, value: Any) -> None:
        self.store.preferences[key] = deepcopy(value)

    def save(self) -> None:
        self.store.save()

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(self.store.preferences)

    def reset(self) -> None:
        self.store.reset_preferences()


def migrate_legacy_files(
    data_dir: Path,
    *,
    project_root: Path = PROJECT_ROOT,
) -> list[str]:
    """Import the pre-store settings files; returns what was imported.

    Nothing is imported when the store already exists, and legacy files are
    only read (they stay where they are, untouched). The session keys of the old settings
    (``SESSION_SETTINGS``) and the old session file are left out. ``migrate_once`` decides whether to call it.
    """
    data_dir = Path(data_dir)
    imported: list[str] = []
    store_path = data_dir / SETTINGS_FILE
    if not store_path.exists():
        legacy_parameters = project_root / "config" / "user_parameters.json"
        legacy_preferences = project_root / "config" / "user_settings.json"
        settings = _read_json_object(legacy_parameters) or {}
        preferences = {
            key: value
            for key, value in (_read_json_object(legacy_preferences) or {}).items()
            if key not in OBSOLETE_PREFERENCES
        }
        if settings or preferences:
            sources = [str(path) for path in (legacy_parameters, legacy_preferences) if path.is_file()]
            payload = {
                "schema_version": SCHEMA_VERSION,
                "settings": {key: _without_session(key, value) for key, value in settings.items()
                             if isinstance(value, dict)},
                "preferences": preferences,
                "migrated_from": {
                    "files": sources,
                    "at": datetime.now(timezone.utc).isoformat(),
                },
            }
            atomic_write_json(store_path, payload)
            imported.extend(sources)
    for legacy, name in (
        (project_root / "config" / PROFILES_FILE, PROFILES_FILE),
        (project_root / "config" / MODEL_PARAMETERS_FILE, MODEL_PARAMETERS_FILE),
    ):
        target = data_dir / name
        if legacy.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            # The content only: the copy is the user's file from now on and is written to, also when
            # the program folder it comes from is read-only.
            shutil.copyfile(legacy, target)
            imported.append(str(legacy))
    return imported


def _without_session(section: str, values: dict) -> dict:
    return {key: value for key, value in values.items() if key not in SESSION_SETTINGS.get(section, ())}


def migrate_once(data_dir: Path, *, explicit: bool, project_root: Path = PROJECT_ROOT) -> list[str]:
    """The one import of the old settings: into the default user folder, the first time it is opened
    (``MIGRATION_MARKER``), never into a folder chosen on purpose (``explicit``: ``GIMAP_HOME`` or a folder
    passed in)."""
    data_dir = Path(data_dir)
    marker = data_dir / MIGRATION_MARKER
    if explicit or marker.exists():
        return []
    imported = migrate_legacy_files(data_dir, project_root=project_root)
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(datetime.now(timezone.utc).isoformat() + "\n", encoding="utf-8")
    except OSError:
        pass
    return imported


__all__ = [
    "MIGRATION_MARKER",
    "MODEL_PARAMETERS_FILE",
    "OBSOLETE_PREFERENCES",
    "SESSION_SETTINGS",
    "PROFILES_FILE",
    "SCHEMA_VERSION",
    "SESSION_FILE",
    "SETTINGS_FILE",
    "StorePreferencesRepository",
    "StoreSettingsRepository",
    "UserStore",
    "atomic_write_json",
    "deep_merge",
    "explicit_home",
    "migrate_legacy_files",
    "migrate_once",
    "user_data_dir",
]
