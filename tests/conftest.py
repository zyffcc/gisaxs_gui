"""Cross-suite cleanup for native GUI resources used by offscreen tests."""

from __future__ import annotations

import gc
import sys
import os
import tempfile
from pathlib import Path
import pytest


_TEST_HOME: Path | None = None


def pytest_unconfigure(config) -> None:
    """The run's user folder goes with the run (thousands of runs would otherwise stay in the temporary folder)."""
    del config
    if _TEST_HOME is not None and os.environ.get("GIMAP_HOME") == str(_TEST_HOME):
        import shutil

        shutil.rmtree(_TEST_HOME, ignore_errors=True)


def pytest_configure(config) -> None:
    """Never touch the real user data folder: every test run gets its own.

    Garbage is collected between tests only (``pytest_runtest_teardown``): an automatic collection in the middle
    of a paint deleted Qt objects of earlier tests and crashed the suite with an access violation (as main.py
    collects on a timer for the same reason)."""
    del config
    global _TEST_HOME
    home = _TEST_HOME = Path(tempfile.mkdtemp(prefix="gimap-test-home-"))
    _seed_empty_user_store(home)
    os.environ["GIMAP_HOME"] = str(home)
    gc.disable()


def _seed_empty_user_store(home: Path) -> None:
    """An empty settings store and profile list in the temporary user folder, so that the first opening does not
    import the git-ignored files a source checkout may hold from older versions (``config/user_settings.json``,
    ``config/user_parameters.json``, ``config/instrument_profiles.json``; ``integrations/state/user_store.py``):
    the tests then see on this computer what they see on a fresh clone. Tests of that import use folders of their
    own."""
    (home / "settings.json").write_text('{"schema_version": 1, "settings": {}, "preferences": {}}', encoding="utf-8")
    (home / "instrument_profiles.json").write_text('{"schema_version": 1, "profiles": []}', encoding="utf-8")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):
    """After the test's own fixtures are torn down (they may close or dispose their dialogs themselves)."""
    del item, nextitem
    yield
    _delete_closed_dialogs()
    _release_held_mouse_buttons()
    gc.collect()


def _release_held_mouse_buttons() -> None:
    """``QTest.mouseDClick`` leaves Qt 5 holding the button down: every mouse move of a later test would then be a
    drag that a deleted widget grabs, and a readout under the cursor would never update. Release it here."""
    from PyQt5.QtCore import QCoreApplication, QEvent, QPoint, Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QApplication, QWidget

    held = QApplication.mouseButtons()
    if not held:
        return
    target = QWidget()
    target.resize(8, 8)
    target.show()
    for button in (Qt.LeftButton, Qt.RightButton, Qt.MiddleButton):
        if held & button:
            QTest.mouseRelease(target, button, pos=QPoint(2, 2))
    target.close()
    target.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def _delete_closed_dialogs() -> None:
    """Dialogs and tool windows a test closed are deleted by Qt (``deleteLater``) before the collection: a closed
    Geometry Calibration window left to the collector crashed the suite when the collector destroyed it."""
    if "PyQt5.QtWidgets" not in sys.modules:
        return
    from PyQt5.QtCore import QCoreApplication, QEvent
    from PyQt5.QtWidgets import QApplication, QDialog

    app = QApplication.instance()
    if app is None:
        return
    closed = [widget for widget in app.topLevelWidgets()
              if isinstance(widget, QDialog) and widget.parent() is None and not widget.isVisible()]
    if not closed:
        return
    pyqtgraph = sys.modules.get("pyqtgraph")
    if pyqtgraph is not None:  # embedded pyqtgraph views before their window (see _release_qt_widgets)
        for widget in list(app.allWidgets()):
            if isinstance(widget, pyqtgraph.GraphicsView) and _inside(widget, closed):
                widget.deleteLater()
    for widget in closed:
        widget.deleteLater()
    del closed
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture(scope="session", autouse=True)
def qt_application():
    """One QApplication with the production theme for every UI test.

    On Windows the offscreen font database can be partial, and even with
    QT_QPA_FONTDIR set its default can be Helvetica. Use the desktop font
    for the same text widths as the application.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt5.QtGui import QFont, QFontDatabase
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from src.gimap.app.presentation.components.numeric_inputs import prepare_number_fields

    prepare_number_fields()  # as the launcher: a decimal point, typing replaces a placeholder word
    if sys.platform == "win32":
        fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        families = set(QFontDatabase().families())
        for family, name in (("Arial", "arial.ttf"), ("Segoe UI", "segoeui.ttf"), ("Microsoft YaHei", "msyh.ttc")):
            if family not in families and (fonts / name).is_file():
                QFontDatabase.addApplicationFont(str(fonts / name))
        app.setFont(QFont("Segoe UI", 9))
    from src.gimap.app.presentation.theme import apply_theme

    apply_theme("light", 9)
    yield app


def _release_qt_widgets() -> None:
    """Close and delete every window the tests left behind."""
    if "matplotlib.pyplot" in sys.modules:
        sys.modules["matplotlib.pyplot"].close("all")

    if "PyQt5.QtWidgets" not in sys.modules:
        return

    from PyQt5.QtCore import QCoreApplication, QEvent
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    # Windows kept alive only by reference cycles are released the normal way
    # first: deleting them with deleteLater() while their Python wrappers still
    # reference embedded pyqtgraph views aborts the interpreter.
    import gc

    gc.collect()
    pyqtgraph = sys.modules.get("pyqtgraph")
    if pyqtgraph is not None:
        # Delete embedded pyqtgraph views before their parents (see above).
        for widget in list(app.allWidgets()):
            if isinstance(widget, pyqtgraph.GraphicsView) and widget.parent() is not None:
                widget.deleteLater()
    from PyQt5.QtWidgets import QMenu

    for widget in list(app.topLevelWidgets()):
        # Menus and other windows with a parent are deleted with that parent;
        # deleting them separately touches objects Qt already freed.
        if widget.parent() is not None or isinstance(widget, QMenu):
            continue
        widget.close()
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def _closed_main_windows(app) -> list:
    """GIMaP main windows that went through their close (``MainWindow._closed``) and are hidden."""
    window_class = getattr(sys.modules.get("main"), "MainWindow", None)
    if window_class is None:
        return []
    return [widget for widget in app.topLevelWidgets()
            if isinstance(widget, window_class) and getattr(widget, "_closed", False) and not widget.isVisible()]


def _inside(widget, windows) -> bool:
    parent = widget.parent()
    while parent is not None:
        if any(parent is window for window in windows):
            return True
        parent = parent.parent()
    return False


def _delete_closed_main_windows() -> None:
    """Delete the main windows a test closed, in the order ``_release_qt_widgets`` uses (reference cycles
    first, then embedded pyqtgraph views before their window)."""
    if "PyQt5.QtWidgets" not in sys.modules or "main" not in sys.modules:
        return
    from PyQt5.QtCore import QCoreApplication, QEvent
    from PyQt5.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None or not _closed_main_windows(app):
        return
    import gc

    gc.collect()
    windows = _closed_main_windows(app)
    if not windows:
        return
    pyqtgraph = sys.modules.get("pyqtgraph")
    if pyqtgraph is not None:
        for widget in list(app.allWidgets()):
            if isinstance(widget, pyqtgraph.GraphicsView) and _inside(widget, windows):
                widget.deleteLater()
    for window in windows:
        window.deleteLater()
    del windows
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


@pytest.fixture(autouse=True)
def delete_closed_main_windows():
    """After each test, the main windows it closed are deleted; a window kept open (across a module) stays.

    A closed window is only hidden, and every later theme switch re-polishes it: by the end of a module
    of window tests one ``apply_theme`` took a minute and more.
    """
    yield
    if not os.environ.get("GIMAP_TEST_KEEP_WINDOWS"):
        _delete_closed_main_windows()


@pytest.fixture(scope="module", autouse=True)
def release_windows_after_module():
    """Each test module starts without the previous module's windows.

    Thousands of leftover widgets make every later restyle (theme switch)
    and layout pass slow, and a restyle over half-destroyed windows can crash.
    """
    yield
    if not os.environ.get("GIMAP_TEST_KEEP_WINDOWS"):
        _release_qt_widgets()


def pytest_sessionfinish(session, exitstatus) -> None:
    """Release Qt/Matplotlib objects before pytest's final forced GC pass."""
    del session, exitstatus
    _release_qt_widgets()
