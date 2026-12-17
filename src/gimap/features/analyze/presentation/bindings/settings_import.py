"""Import and save the complete Analyze setup. Identify a dropped setup by its content."""

import json
from hashlib import sha256
from pathlib import Path
from typing import Optional

from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf

from ...application import SETTINGS_FORMAT, BatchChoices, settings_from_record, settings_record
from ...application.settings_file import SETTINGS_VERSION
from ..texts import message_text

SETTINGS_FILTER = "GIMaP Analyze settings (*.json)"


def _decode(record):
    if isinstance(record, dict) and record.get("format") == SETTINGS_FORMAT:
        if record.get("version", SETTINGS_VERSION) != SETTINGS_VERSION:
            raise ValueError("This Analyze settings version is not supported.")
        name = record.get("profile_name")
        if name is not None and not isinstance(name, str):
            raise ValueError("Invalid instrument profile name.")
    return settings_from_record(record)


class SettingsImportMixin:
    def _import_with_settings(self, paths, on_imported):
        """Return None for ordinary data. A cancelled frame picker must not apply new settings."""
        files = [Path(p) for p in paths if Path(p).suffix.lower() == ".json" and Path(p).is_file()]
        if not files:
            return None
        try:
            selected = []
            for path in files:
                payload = path.read_bytes()
                record = json.loads(payload)
                if isinstance(record, dict) and record.get("format") == SETTINGS_FORMAT:
                    selected.append((path, _decode(record), payload))
            if not selected:
                frames = [p for p in paths if Path(p) not in files]
                if frames:
                    return self.import_paths(frames, on_imported=on_imported)
                self._settings_error("This is not a GIMaP Analyze settings file.")
                return False
            if any(Path(p).suffix.lower() == ".poni" for p in paths):
                self._status(tr("Choose either an Analyze settings file or a .poni file, then check Geometry."), "warning")
                return False
            if len(selected) != 1 or len(files) != 1:
                self._status(tr("Load one Analyze settings file at a time."), "warning")
                return False
            if self.view_model.watch.active:
                self._status(tr("Stop the current task or folder watch before loading settings."), "warning")
                return False
            path, settings, payload = selected[0]
            frames = [p for p in paths if Path(p) != path]
            if not frames:
                return self._use_settings(path, settings, payload) is not None

            def apply_before_showing():
                try:
                    if self._use_settings(path, settings, payload, run=False) is None:
                        return False
                except (OSError, ValueError, TypeError, AttributeError) as exc:
                    self._settings_error(exc)
                    return False
                if on_imported is not None:
                    on_imported()

            return self.import_paths(frames, on_imported=apply_before_showing)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            self._settings_error(exc)
            return False

    # -- settings files ------------------------------------------------------------------

    def save_settings(self, path: str | Path | None = None, *, choices: Optional[BatchChoices] = None) -> Optional[Path]:
        if path is None:
            folder = self.view_model.default_export_dir() or Path(self._last_folder or ".")
            path, _ = QFileDialog.getSaveFileName(self, tr("Save Settings"), str(folder / "analyze_settings.json"), SETTINGS_FILTER)
            if not path:
                return None
        path = Path(path)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            record = settings_record(self.view_model.current_settings(choices))
            path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            self._status(tr("Could not save the settings: {error}").format(error=exc), "error")
            return None
        self.notify_written(tr("Saved {name}").format(name=path.name), path.parent)
        return path

    def load_settings(self, path: str | Path | None = None) -> bool:
        """Use a settings file (asks for one when ``path`` is ``None``); ``True`` when it was applied."""
        return self._read_settings(path) is not None

    def _read_settings(self, path: str | Path | None = None):
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr("Load Settings"), self._last_folder, SETTINGS_FILTER)
            if not path:
                return None
        path = Path(path)
        try:
            payload = path.read_bytes()
            return self._use_settings(path, _decode(json.loads(payload)), payload)
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            self._settings_error(exc)
            return None

    def _settings_error(self, exc):
        self._status(trf("Could not read the settings: {error}", error=message_text(exc)), "error")

    def _use_settings(self, path, settings, payload, *, run=True):
        if self._list_kept() or self.view_model.watch.active:
            self._status(tr("Stop the current task or folder watch before loading settings."), "warning")
            return None
        model = self.view_model
        notes = model.apply_settings(settings)
        if settings.profile is not None and model.state.profile_name:
            profile = model.current_settings().profile
            if profile is not None:
                model._settings_geometry = (profile, {"path": str(path.resolve()), "sha256": sha256(payload).hexdigest()})
        self.tasks.cancel("analyze")
        if model.state.analysis is not None:
            model.state.analysis = None
            self._shown_status = None
            self.fit_button.setEnabled(False)
            self._empty_views("reading…")
            self.set_step_state("geometry", "busy", tr("reading…"))
        self._sync_settings_widgets()
        if run:
            self.run_analysis()
        text = tr("Settings loaded from {name}").format(name=path.name)
        notes = [message_text(note) for note in notes]  # the view model's notes are English
        message = " ".join((text, *notes))
        self._status(message, "warning" if notes else "ok")
        show_toast(self, message, level="info", timeout_ms=6000)
        return settings, (BatchChoices.from_dict(settings.export) if settings.export is not None else None)

    def _load_settings_for_dialog(self):
        loaded = self._read_settings()
        if loaded is None:
            return None
        self.tasks.wait(120)  # the frame on screen with the new settings: its curves are the batch's
        self._app_process_events()
        no_geometry = self._batch_geometry(self.view_model.state.files)[1]
        return self.settings_summary(), self.batch_curve_options(), loaded[1], no_geometry

    def _app_process_events(self) -> None:
        from PyQt5.QtWidgets import QApplication

        QApplication.processEvents()
