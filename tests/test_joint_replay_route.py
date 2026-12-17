"""An existing joint record should not be mistaken for an individual curve or a prior single fit."""

import json

from PyQt5.QtWidgets import QMainWindow

from src.gimap.app.presentation import reproduction
from src.gimap.app.presentation.menu_bar import MainMenuBar, MenuCommands


def test_replay_is_available_in_file_without_switching_workspace(qt_application):
    calls = []
    window = QMainWindow()
    try:
        bar = MainMenuBar(window, MenuCommands(reproduce_from_record=lambda: calls.append("replay")))
        action = bar.actions["reproduce_from_record"]
        assert action in bar.file_menu.actions()
        action.trigger()
        assert calls == ["replay"]
    finally:
        window.close()


def test_record_path_skips_reselection_and_versions_are_visible_only_when_different(tmp_path, monkeypatch):
    window = QMainWindow()
    path = tmp_path / "test.json"
    notices = []
    output = str(tmp_path / "out")
    monkeypatch.setattr(reproduction, "ask_open_json", lambda *a, **kw: 1 / 0)
    monkeypatch.setattr(reproduction.QFileDialog, "getExistingDirectory", lambda *a: output)
    monkeypatch.setattr(reproduction, "show_toast", lambda _, msg, **kw: notices.append((msg, kw)))
    def replay(source, folder, **kwargs):
        assert source == path and folder == output
        return {"status": "different", "output_dir": output, "recorded_runtime": {"scipy": "1.15.3"},
                "runtime": {"scipy": "1.14.1"}}
    try:
        reproduction.choose_record(window, replay, path)
        msg, options = notices.pop()
        assert "SciPy 1.15.3 → 1.14.1" in msg and "comparison.json" in msg
        assert options["level"] == "warning"
        monkeypatch.setattr(reproduction.QFileDialog, "getExistingDirectory", lambda *a: "")
        reproduction.choose_record(window, replay, path)
        assert not notices and not (tmp_path / "out").exists()
    finally:
        window.close()


def test_replay_never_starts_from_a_drop_without_confirmation(monkeypatch, tmp_path):
    monkeypatch.setattr(reproduction, "ask_choice", lambda *args, **kwargs: 1)
    monkeypatch.setattr(reproduction, "choose_record", lambda *args: 1 / 0)
    reproduction.offer_record(None, None, tmp_path / "joint.json")


def test_runtime_provenance_does_not_change_the_numerical_verdict(tmp_path, monkeypatch):
    from src.gimap.app import reproduce
    runtime = {"scipy": "1.14.1", "system": "Darwin"}
    monkeypatch.setattr(reproduce, "numerical_environment", lambda: runtime)
    monkeypatch.setattr(reproduce, "_replay", lambda *a: {"status": "identical"})
    record = tmp_path / "record.json"
    old = {"scipy": "1.15.3", "system": "Darwin"}
    for i, recipe in enumerate(({}, {"runtime": old}, {"runtime": "unknown"})):
        record.write_text(json.dumps({"reproduction": recipe}), encoding="utf-8")
        out = tmp_path / str(i)
        result = reproduce.reproduce_record(record, out)
        assert result["status"] == "identical"
        saved = json.loads((out / "comparison.json").read_text(encoding="utf-8"))
        assert saved["runtime"] == runtime
        assert saved.get("recorded_runtime") == (old if i == 1 else None)
        assert ("SciPy" in reproduction._runtime_note(saved)) == (i == 1)
