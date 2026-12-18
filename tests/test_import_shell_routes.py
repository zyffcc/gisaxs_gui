"""GUI shell entries request background imports before any frame is decoded; projects keep their route."""
from __future__ import annotations

import pytest
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox

from src.gimap.app import main_window as main_window_module
from tests.test_project import _window


@pytest.fixture
def window(monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *_args, **_kwargs: QMessageBox.Discard))
    shown = _window()
    yield shown
    shown.components.analyze_page.tasks.wait(30)
    QApplication.processEvents()
    shown.close()


def _import_only(window, monkeypatch, *, accepted=True):
    page = window.components.analyze_page
    called = []

    def request(paths, **_kwargs):
        called.append(list(paths))
        if accepted:
            page.frameImportStarted.emit()
        return accepted

    monkeypatch.setattr(page, "import_paths", request)
    monkeypatch.setattr(page, "add_paths", lambda *_args, **_kwargs: pytest.fail("Shell must not scan synchronously."))
    monkeypatch.setattr(page, "show_paths", lambda *_args, **_kwargs: pytest.fail("Shell must not decode synchronously."))
    return called


def test_recent_source_starts_an_import_and_navigates_before_frames_exist(window, monkeypatch, tmp_path):
    called = _import_only(window, monkeypatch)
    window.components.show_page("home")
    path = str(tmp_path / "large.nxs")
    assert window.menus.open_recent(path) is True
    assert called == [[path]]
    assert window.components.current_page_key() == "analyze"
    assert window.components.analyze_page.view_model.state.files == []


def test_home_open_and_folder_show_background_progress_without_waiting_for_list_growth(window, monkeypatch, tmp_path):
    called = _import_only(window, monkeypatch)
    components = window.components
    path = str(tmp_path / "large.nxs")
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *_args, **_kwargs: ([path], "")))
    components.show_page("home")
    components.home_page.openRequested.emit()
    assert called == [[path]] and components.current_page_key() == "analyze"
    assert components.analyze_page.view_model.state.files == []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *_args, **_kwargs: str(tmp_path)))
    components.show_page("home")
    components.home_page.folderRequested.emit()
    assert called[-1] == [str(tmp_path)] and components.current_page_key() == "analyze"


def test_start_gisaxs_link_previews_cuts_without_opening_a_detector_or_clearing_work(window, monkeypatch, tmp_path):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QDialog
    from src.gimap.features.fitting.presentation.curve_import import CurveImportDialog

    c = window.components
    c.show_page("home")
    app = c.fitting_workspace
    links = c.home_page.cards["gisaxs"].link_buttons  # SAXS… (transmission) and Import 1D cuts…
    assert [link.text() for link in links] == ["SAXS…", "Import 1D cuts…"]
    link = links[1]
    paths = []
    for i in (1, 2):
        f = tmp_path / f"sample_{i}.dat"
        f.write_text("# q (1/nm) I\n" + "".join(f"{n / 20} {n * i}\n" for n in range(1, 31)), encoding="utf-8")
        paths.append(str(f))
    asked, previews = [], []
    def select(parent, title, *args, **kwargs):
        asked.append(title)
        return ([] if len(asked) == 1 else paths), ""

    def preview(dialog):
        previews.append(c.current_page_key())
        if len(previews) == 1:
            return QDialog.Rejected
        for _ in range(250):
            if dialog._complete:
                break
            QTest.qWait(20)
        dialog.import_button.click()
        return dialog.result()

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(select))
    monkeypatch.setattr(CurveImportDialog, "exec_", preview)
    assert app.fit_page.open_curve_file(paths[0])
    before = app.fit_page.session.curve
    for _ in range(2):
        QTest.mouseClick(link, Qt.LeftButton)
        assert c.current_page_key() == "home"
        assert before is app.fit_page.session.curve
    assert asked == ["Import Curves", "Import Curves"] and previews == ["home"]
    assert c.open_dropped(paths)
    assert previews == ["home", "home"] and c.current_page_key() == "fitting"
    from tests.test_fit_series import _loaded
    _loaded(app.series_page)
    assert len(app.series_page.paths) == 2
    assert app.fit_page.session.curve is before and not c.analyze_page.view_model.state.files


def test_start_picker_and_shortcut_preview_curves_and_reject_mixed_data(window, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QDialog
    from src.gimap.features.fitting.presentation.curve_import import CurveImportDialog

    c = window.components
    c.show_page("home")
    frames = _import_only(window, monkeypatch)
    paths = [tmp_path / "cut.DAT", tmp_path / "cut.csv"]
    for path in paths:
        path.write_text("# q (1/nm) I\n0.1 3\n0.2 4\n", encoding="utf-8")
    selected = list(map(str, paths))
    prompts, previews, warnings = [], [], []

    def choose(_parent, caption, folder, patterns):
        prompts.append((caption, patterns))
        return list(selected), ""

    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(choose))
    monkeypatch.setattr(CurveImportDialog, "exec_", lambda _: previews.append(c.current_page_key()) or QDialog.Rejected)
    monkeypatch.setattr(main_window_module, "show_toast", lambda _, text, **kw: warnings.append(text))
    c.home_page.open_button.click()
    window.menus.menu_bar.actions["open_files"].trigger()
    assert len(prompts) == 2 and prompts[0] == prompts[1]
    assert all(ext in prompts[0][1] for ext in ("*.dat", "*.csv", "*.tif", "*.h5"))
    assert previews == ["home", "home"] and c.current_page_key() == "home"
    selected.append(str(tmp_path / "image.edf"))
    c.home_page.open_button.click()
    assert c.open_dropped(selected) is False
    assert len(warnings) == 2 and all("separately" in text for text in warnings)
    assert not frames and len(previews) == 2 and c.current_page_key() == "home"


def test_home_cancel_keeps_the_home_page(window, monkeypatch):
    called = _import_only(window, monkeypatch)
    components = window.components
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", staticmethod(lambda *_args, **_kwargs: ([], "")))
    components.show_page("home")
    components.home_page.openRequested.emit()
    assert called == [] and components.current_page_key() == "home"


def test_window_drop_accepts_a_source_request_before_decoding_and_filters_unsupported_paths(window, monkeypatch, tmp_path):
    called = _import_only(window, monkeypatch)
    components = window.components
    components.show_page("home")
    path, notes = tmp_path / "large.nxs", tmp_path / "notes.txt"
    assert components.open_dropped([path, notes]) is True
    assert called == [[str(path)]] and components.current_page_key() == "analyze"
    assert components.analyze_page.view_model.state.files == []
    called.clear()
    components.show_page("home")
    notices = []
    monkeypatch.setattr(main_window_module, "show_toast", lambda _parent, text, **_kwargs: notices.append(text))
    assert components.open_dropped([notes]) is False
    assert called == [] and components.current_page_key() == "home"
    assert len(notices) == 1 and ".gimap" in notices[0]


def test_project_recent_and_drop_bypass_detector_import(window, monkeypatch, tmp_path):
    called = _import_only(window, monkeypatch)
    opened = []
    monkeypatch.setattr(window.menus, "open_project", lambda path: opened.append(str(path)) or True)
    project = str(tmp_path / "sample.gimap")
    assert window.menus.open_recent(project) is True
    assert window.components.open_dropped([project, tmp_path / "detector.nxs"]) is True
    assert opened == [project, project] and called == []


def test_refused_import_is_not_reported_as_an_accepted_drop(window, monkeypatch, tmp_path):
    called = _import_only(window, monkeypatch, accepted=False)
    window.components.show_page("home")
    path = str(tmp_path / "large.nxs")
    assert window.components.open_dropped([path]) is False
    assert called == [[path]] and window.components.current_page_key() == "home"


def test_home_recent_without_menus_uses_the_same_background_route(window, monkeypatch, tmp_path):
    called = _import_only(window, monkeypatch)
    monkeypatch.setattr(window, "menus", None)
    window.components.show_page("home")
    path = str(tmp_path / "large.nxs")
    window.components._recent_requested(path)
    assert called == [[path]] and window.components.current_page_key() == "analyze"


def test_start_forwards_the_setup_dropped_with_a_detector_frame(window, monkeypatch, tmp_path):
    called = _import_only(window, monkeypatch)
    paths = [tmp_path / "frame.tif", tmp_path / "analysis_settings.json"]
    window.components.show_page("home")
    assert window.components.open_dropped(paths)
    assert called == [[str(p) for p in paths]]
    assert window.components.current_page_key() == "analyze"
    assert not window.components.open_dropped([*paths, tmp_path / "geometry.poni"])
    assert len(called) == 1


def test_home_photo_opens_in_sem_without_a_question_and_leaves_tiff_to_analyze(window, monkeypatch, tmp_path):
    """PNG, JPEG and BMP are no detector formats: SEM opens them at once and says so in a note that can be
    closed. The same image again keeps its scale; another image starts afresh."""
    from PIL import Image
    from src.gimap.app.presentation import question_box
    from src.gimap.app.presentation.components import visible_toasts

    called = _import_only(window, monkeypatch)
    monkeypatch.setattr(question_box, "ask_choice", lambda *_a, **_k: pytest.fail("No question for a photo."))
    window.components.show_page("home")
    path = tmp_path / "disks.PNG"
    Image.new("L", (24, 25)).save(path)
    home = window.components.home_page
    home.filesDropped.emit([str(path)])
    tool = window.menus.tools.get("sem")
    assert tool and tool._runner.wait(5)
    QApplication.processEvents()
    assert tool.view_model.state.image.image.shape == (25, 24)
    assert not tool.photo_note.isHidden() and "ordinary image" in tool.photo_note.title_label.text()
    assert any("disks.PNG opened in SEM" in toast.text() for toast in visible_toasts(window))
    tool.nm_per_pixel_spin.setValue(2)
    tool.set_prediction([1, 2], [.4, .6])
    home.filesDropped.emit([str(path)])  # the image already shown: nothing to clear
    assert tool._runner.wait(5)
    assert tool.nm_per_pixel_spin.value() == 2 and tool.view_model.state.prediction is not None
    bad = tmp_path / "broken.JPG"
    bad.write_bytes(b"not an image")
    home.filesDropped.emit([str(path), str(bad)])  # one at a time
    home.filesDropped.emit([str(bad)])
    assert tool._runner.wait(5)
    assert tool._status[0] == "failed"
    assert tool.view_model.state.source_path == str(path)
    assert tool.nm_per_pixel_spin.value() == 2 and tool.view_model.state.prediction is not None
    other = tmp_path / "other.png"
    Image.new("L", (24, 25), 9).save(other)
    home.filesDropped.emit([str(other)])
    assert tool._runner.wait(5)
    assert tool.nm_per_pixel_spin.value() == 0 and tool.view_model.state.prediction is None
    tool.photo_note.dismiss_button.click()
    assert tool.photo_note.isHidden()
    tool._open_source(path, "image")  # opened in SEM itself: no note
    assert tool._runner.wait(5)
    assert tool.photo_note.isHidden()
    tool.nm_per_pixel_spin.setValue(2)
    monkeypatch.setattr(window.menus, "sem_running", lambda: True)
    home.filesDropped.emit([str(other)])
    assert tool.nm_per_pixel_spin.value() == 2 and not called
    tiff = tmp_path / "frame.tif"
    home.filesDropped.emit([str(tiff)])
    assert called == [[str(tiff)]]
    tool.close()
