"""At the end of a run, the Qt objects Python owns without a parent are handed to Qt, so PyQt's exit hook deletes
none of them while it walks its wrappers (a crash at exit about one run in ten before)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPT = r"""
import sys
from PyQt5 import sip
from PyQt5.QtCore import QObject, QTemporaryFile, QTimer
from PyQt5.QtWidgets import QApplication, QMenu, QWidget

from src.gimap.app.presentation.qt_exit import release_qt_objects

app = QApplication([])
loose, menu, timer, holder = QObject(), QMenu(), QTimer(), QWidget()
child = QObject(holder)
menu.addAction("Item")
temporary = QTemporaryFile()  # (its destructor removes the file: left to Python)
gone = QWidget()
gone.deleteLater()  # (deleted when the posted deletions are done)
before = [sip.ispyowned(item) for item in (loose, menu, timer, holder)]
handed = release_qt_objects()
print(before, handed >= 4, [sip.ispyowned(item) for item in (loose, menu, timer, holder)],
      sip.ispyowned(child), child.parent() is holder, sip.isdeleted(gone), sip.ispyowned(app),
      sip.ispyowned(temporary))
"""


def test_objects_python_owns_without_a_parent_are_handed_to_qt_and_the_run_ends_cleanly() -> None:
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(ROOT))
    completed = subprocess.run([sys.executable, "-c", SCRIPT], cwd=ROOT, env=env, capture_output=True, text=True,
                               timeout=120)
    assert completed.returncode == 0, completed.stderr[-2000:]
    line = completed.stdout.strip().splitlines()[-1]
    # Python's before; all handed over after; a child stays its parent's; a widget waiting for deletion is deleted;
    # the application and a temporary file stay Python's (deleted at exit as before).
    assert line == "[True, True, True, True] True [False, False, False, False] False True True True True", line
