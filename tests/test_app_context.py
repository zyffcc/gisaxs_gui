from dataclasses import dataclass
from pathlib import Path

from src.gimap.app import AppContext, ProjectState
from src.gimap.integrations.state import (
    InMemorySettingsRepository,
    InMemoryUserPreferencesRepository,
    JsonSessionRepository,
    JsonSettingsRepository,
    JsonProjectParametersRepository,
)
from src.gimap.app import LoadProjectParameters, SaveProjectParameters


@dataclass
class ExampleFeatureState:
    selected_file: str = ""
    counter: int = 0

    def snapshot(self) -> dict:
        return {
            "selected_file": self.selected_file,
            "counter": self.counter,
        }

    def restore(self, state: dict) -> None:
        self.selected_file = str(state.get("selected_file", ""))
        self.counter = int(state.get("counter", 0))


def test_json_settings_preserve_legacy_user_parameter_shape(tmp_path: Path) -> None:
    path = tmp_path / "user_parameters.json"
    repository = JsonSettingsRepository(
        path,
        initial={
            "beam": {"wavelength": 0.1},
            "fitting": {"detector": {"distance": 2000.0}},
        },
    )
    repository.set("fitting", "detector.distance", 1456.7)
    repository.set("beam", "energy_kev", 12.0)
    repository.save()

    restored = JsonSettingsRepository(path)

    assert restored.get("fitting", "detector.distance") == 1456.7
    assert restored.get("beam", "energy_kev") == 12.0
    assert set(restored.snapshot()) == {"beam", "fitting"}
    assert "settings" not in restored.snapshot()


def test_in_memory_settings_reset_restores_injected_defaults() -> None:
    repository = InMemorySettingsRepository({"beam": {"wavelength": 0.015}})
    repository.set("beam", "wavelength", 0.02)
    repository.set("fitting", "detector.distance", 1600.0)

    repository.reset()

    assert repository.snapshot() == {"beam": {"wavelength": 0.015}}


def test_in_memory_user_preferences_preserve_flat_legacy_keys() -> None:
    repository = InMemoryUserPreferencesRepository(
        {"fit.points_num": 50, "ai_fitting": {"profile": "Balanced"}}
    )

    repository.set("fit.points_num", 80)
    repository.save()

    assert repository.get("fit.points_num") == 80
    assert repository.get("ai_fitting") == {"profile": "Balanced"}
    assert repository.snapshot() == {
        "fit.points_num": 80,
        "ai_fitting": {"profile": "Balanced"},
    }


def test_app_context_persists_project_and_registered_feature_state(tmp_path: Path) -> None:
    session = JsonSessionRepository(tmp_path / "session.json")
    first = AppContext(
        settings=InMemorySettingsRepository(),
        session=session,
        preferences=InMemoryUserPreferencesRepository(),
        project_state=ProjectState(project_path="project.gimap", dirty=True),
    )
    feature = first.project_state.feature_state("example", ExampleFeatureState)
    feature.selected_file = "image.nxs"
    feature.counter = 3
    first.save_session()

    second = AppContext(
        settings=InMemorySettingsRepository(),
        session=session,
        preferences=InMemoryUserPreferencesRepository(),
    )
    assert second.restore_session()
    restored = second.project_state.feature_state("example", ExampleFeatureState)

    assert second.project_state.project_path == "project.gimap"
    assert second.project_state.dirty
    assert restored.selected_file == "image.nxs"
    assert restored.counter == 3


def test_project_parameter_commands_preserve_legacy_json_shape(tmp_path: Path) -> None:
    repository = JsonProjectParametersRepository()
    save = SaveProjectParameters(repository)
    load = LoadProjectParameters(repository)
    path = tmp_path / "project-parameters.json"
    values = {
        "trainset": {"samples": 10},
        "fitting": {"points_num": 50},
        "fitting_model_parameters": {"fitting": {"BG": 0.1}},
    }

    assert save.execute(path, values) == path
    assert load.execute(path) == values
    assert path.read_text(encoding="utf-8").startswith("{\n    \"trainset\"")


def test_user_store_keeps_every_section_and_merges_defaults(tmp_path: Path) -> None:
    import json

    from src.gimap.integrations.state import StoreSettingsRepository, UserStore

    path = tmp_path / "settings.json"
    settings = StoreSettingsRepository(UserStore(path))
    # Built-in defaults are present before anything was saved.
    assert settings.get("beam", "wavelength") == 0.1
    settings.set("preprocessing", "focus_region.qr_max", 2.0)
    settings.update_section("analyze", {"mode": "giwaxs"})  # not a built-in section
    settings.save()

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    restored = StoreSettingsRepository(UserStore(path))
    assert restored.get("preprocessing", "focus_region.qr_max") == 2.0
    # Nested defaults survive a partial section on disk (deep merge).
    assert restored.get("preprocessing", "focus_region.qr_min") == 0.01
    assert restored.get_section("analyze") == {"mode": "giwaxs"}

    restored.reset()
    assert restored.get("preprocessing", "focus_region.qr_max") == 3.0
    assert restored.get_section("analyze") == {}


def test_preferences_share_the_store_and_drop_scaling_keys(tmp_path: Path) -> None:
    import json

    from src.gimap.integrations.state import migrate_legacy_files
    from src.gimap.integrations.state import StorePreferencesRepository, StoreSettingsRepository
    from src.gimap.integrations.state import UserStore

    project = tmp_path / "project"
    (project / "config").mkdir(parents=True)
    legacy_parameters = project / "config" / "user_parameters.json"
    legacy_preferences = project / "config" / "user_settings.json"
    legacy_parameters.write_text(
        json.dumps({"fitting": {"detector": {"distance": 1456.7}}, "classification": {"k": 3}}),
        encoding="utf-8",
    )
    legacy_preferences.write_text(
        json.dumps({"fit.points_num": 80, "visual_font_scale": 120, "window_width": 1400}),
        encoding="utf-8",
    )
    before = (legacy_parameters.read_bytes(), legacy_preferences.read_bytes())
    data_dir = tmp_path / "home"

    imported = migrate_legacy_files(data_dir, project_root=project)

    assert sorted(Path(item).name for item in imported) == ["user_parameters.json", "user_settings.json"]
    assert (legacy_parameters.read_bytes(), legacy_preferences.read_bytes()) == before
    store = UserStore(data_dir / "settings.json")
    settings = StoreSettingsRepository(store)
    preferences = StorePreferencesRepository(store)
    assert settings.get("fitting", "detector.distance") == 1456.7
    assert settings.get_section("classification") == {"k": 3}
    assert preferences.get("fit.points_num") == 80
    assert preferences.get("visual_font_scale") is None
    assert store.migrated_from["files"]
    # A second start imports nothing and keeps the user's later changes.
    settings.set("fitting", "detector.distance", 2000.0)
    settings.save()
    assert migrate_legacy_files(data_dir, project_root=project) == []
    assert StoreSettingsRepository(UserStore(data_dir / "settings.json")).get(
        "fitting", "detector.distance"
    ) == 2000.0


def test_create_app_context_uses_one_user_folder(tmp_path: Path) -> None:
    from src.gimap.app.bootstrap import create_app_context

    context = create_app_context(data_dir=tmp_path, restore_session=False)
    context.settings.set("beam", "energy_kev", 12.0)
    context.preferences.set("fit.points_num", 64)
    context.settings.save()
    context.save_session()
    context.jobs.shutdown()

    assert context.data_dir == tmp_path
    assert (tmp_path / "settings.json").is_file()
    assert (tmp_path / "session.json").is_file()
    again = create_app_context(data_dir=tmp_path, restore_session=False)
    assert again.settings.get("beam", "energy_kev") == 12.0
    assert again.preferences.get("fit.points_num") == 64
    again.jobs.shutdown()


def test_damaged_settings_preserved_once_on_first_save(tmp_path):
    from src.gimap.integrations.state.user_store import UserStore

    for n, data in enumerate((b'{"settings":', b'[]', b'{"schema_version":true}',
                              b'{"schema_version":"bad"}', b'{"settings":[]}', b'\xff')):
        path = tmp_path / f"prefs-{n}.json"
        path.write_bytes(data)
        store = UserStore(path)
        assert store.settings_unreadable
        store.read_only = True
        store.save()
        assert path.read_bytes() == data and not list(tmp_path.glob(path.name + ".damaged-*"))
        store.read_only = False
        store.save()
        store.save()
        backup, = tmp_path.glob(path.name + ".damaged-*")
        assert backup.read_bytes() == data
        assert not UserStore(path).settings_unreadable


def test_settings_backup_failure_or_newer_version_preserves_original(tmp_path, monkeypatch):
    import pytest
    from src.gimap.integrations.state.user_store import UserStore

    path = tmp_path / "settings.json"
    path.write_bytes(b'{"schema_version": 99}')
    with pytest.raises(ValueError, match="newer GIMaP"):
        UserStore(path)
    path.write_bytes(b'{')
    store = UserStore(path)
    said = []
    store.on_save_problem = said.append
    def denied(**_kwargs):
        raise PermissionError("backup unavailable")
    monkeypatch.setattr("tempfile.NamedTemporaryFile", denied)
    assert store.save() is False  # closing the window or the Settings dialog must not raise
    assert path.read_bytes() == b'{' and said == ["backup unavailable"]
    path.write_bytes(b'{}')
    assert store.save() is False and store.save() is False
    assert path.read_bytes() == b'{}'
    assert said == ["backup unavailable", "settings.json changed on disk while GIMaP was running. Restart GIMaP to use it."]


def test_settings_that_could_not_be_read_are_left_alone_and_said_once(tmp_path):
    from src.gimap.integrations.state.user_store import SETTINGS_NOT_READ, UserStore

    path = tmp_path / "settings.json"
    path.mkdir()  # reading it fails with an OSError other than "not there"
    store = UserStore(path)
    said = []
    store.on_save_problem = said.append
    assert store.settings_unreadable
    store.settings.setdefault("analyze", {})["x"] = 1
    assert store.save() is False and store.save() is False
    assert path.is_dir() and said == [SETTINGS_NOT_READ] and store.save_problem == SETTINGS_NOT_READ
    path.rmdir()
    store._read_failed = False
    assert store.save() is True and store.save_problem is None and path.is_file()


def test_the_window_says_once_why_settings_were_not_saved(tmp_path):
    from PyQt5.QtWidgets import QApplication, QWidget

    from src.gimap.app.presentation.components import visible_toasts
    from src.gimap.app.window import watch_settings_saves
    from src.gimap.integrations.state.user_store import SETTINGS_NOT_READ, StoreSettingsRepository, UserStore

    path = tmp_path / "settings.json"
    path.mkdir()
    settings = StoreSettingsRepository(UserStore(path))
    window = QWidget()
    try:
        settings.save()  # while the window is being built
        watch_settings_saves(window, AppContext(settings=settings, preferences=InMemoryUserPreferencesRepository(),
                                                session=JsonSessionRepository(tmp_path / "session.json")))
        QApplication.processEvents()
        settings.save()
        settings.save()
        texts = [(toast.property("level"), toast.text()) for toast in visible_toasts(window)]
        assert texts == [("warning", f"Settings were not saved: {SETTINGS_NOT_READ}")]
    finally:
        window.deleteLater()
