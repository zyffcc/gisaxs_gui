"""Recovery restores the autosave as new work: Save asks for a file, the original project is left as it was, and
only Discard deletes the autosave (Esc restores it)."""

from pathlib import Path

import pytest
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from src.gimap.app import document_session, menus, project
from src.gimap.app.presentation import app_dialogs
from tests.test_project import _window


@pytest.fixture()
def session(tmp_path):
    window = _window()
    doc = document_session.DocumentSession(window, tmp_path)
    window.document = doc
    window.menus.attach_document(doc)
    original = tmp_path / "film.gimap"
    original.write_bytes(b"untouched")
    window.menus.project_path = str(original)
    path = project.save(window.components, doc.folder / "session.gimap", "fitting")
    recovery = dict(path=str(path), saved="sample", project=str(original))
    try:
        yield window, doc, recovery
    finally:
        doc.closed_cleanly()
        window._closed = True
        window.close()
        window.components.shutdown()


def test_escape_restores_and_only_discard_deletes(session, monkeypatch):
    window, doc, recovery = session
    QTimer.singleShot(100, lambda: QApplication.activeModalWidget().reject())
    assert app_dialogs.ask_restore_session(window, "test") is True  # Esc is not Discard
    for choice, expected in [(0, True), (1, False)]:
        monkeypatch.setattr(app_dialogs, "_choose", lambda *args, **kwargs: choice)
        assert app_dialogs.ask_restore_session(window, "test") is expected


def test_recovery_is_new_work_even_when_the_original_exists(session, tmp_path, monkeypatch):
    window, doc, recovery = session
    assert doc.restore(recovery)
    assert doc.dirty and not window.menus.project_path
    target = tmp_path / "film_recovered.gimap"
    asked = []

    def save_as(_parent, _title, suggested, _filter):
        asked.append(suggested)
        return str(target)

    monkeypatch.setattr(menus, "ask_save_json", save_as)
    assert window.menus.save_project()  # asks for a file: not written over the project it came from
    assert asked and target.exists()
    assert Path(recovery["project"]).read_bytes() == b"untouched"
    assert not list(tmp_path.glob("recovered-*"))  # no snapshot folders in the user data folder
