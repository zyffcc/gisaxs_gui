"""The end of a run: the Qt objects Python still owns are handed to Qt before the interpreter exits.

PyQt5's own exit hook deletes every QObject that Python owns and that has no parent while it walks the table of its
wrappers. Deleting one that takes wrapped children with it changes that table during the walk, and the exit then
crashed about one run in ten (a "quit unexpectedly" report on macOS). Handed to Qt, those objects are left to the end
of the process instead. The application object stays Python's and is deleted last, as before; so do the few objects
whose destructor does something outside the process (settings written, a temporary file or a local socket removed)."""

from __future__ import annotations

import gc

from PyQt5 import sip
from PyQt5.QtCore import QCoreApplication, QEvent, QObject, QSettings, QSharedMemory, QTemporaryFile
from PyQt5.QtNetwork import QLocalServer

KEPT = (QCoreApplication, QSettings, QTemporaryFile, QLocalServer, QSharedMemory)
"""Left to Python (deleted at exit as before): the application, and objects whose destructor writes or removes
something outside the process. None of them holds wrapped children."""


def release_qt_objects() -> int:
    """Only just before the process exits, after the event loop: deletions still waiting are done, then every
    QObject that Python owns and that has no parent (other than ``KEPT``) is handed to Qt and never deleted. Returns
    how many were handed over."""
    if QCoreApplication.instance() is not None:
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()
    if QCoreApplication.instance() is not None:  # (deletions asked for while the cycles were collected)
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    handed = 0
    for found in gc.get_objects():
        try:
            if (isinstance(found, QObject) and not isinstance(found, KEPT) and not sip.isdeleted(found)
                    and sip.ispyowned(found) and found.parent() is None):
                sip.transferto(found, None)
                handed += 1
        except (AttributeError, ReferenceError, RuntimeError, TypeError):  # (a wrapper whose object is gone)
            continue
    return handed


__all__ = ["KEPT", "release_qt_objects"]
