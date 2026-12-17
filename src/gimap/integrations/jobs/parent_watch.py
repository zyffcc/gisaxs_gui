"""A worker process ends with the GIMaP that started it.

A normal close stops every worker (the window's ``closeEvent``). After a crash or a forced quit nothing does: a
worker of a fit, a series or a frame pool would compute on for minutes with nobody to read it. Each worker therefore
watches its parent — the sentinel ``multiprocessing`` gives every spawned child — and ends at once when it is gone.
"""

from __future__ import annotations

import multiprocessing
import os
import sys
import threading

_watching = False


def end_with_parent() -> None:
    """In a process started by ``multiprocessing``: end it when its parent ends (once per process; elsewhere
    nothing)."""
    global _watching
    parent = multiprocessing.parent_process()
    if parent is None or _watching:
        return
    _watching = True

    def watch() -> None:
        parent.join()  # returns when the parent's end of the pipe closes: the parent has ended
        if sys.platform == "win32":  # os._exit runs the DLLs' detach code, which can hang inside a BLAS call
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.TerminateProcess(kernel32.GetCurrentProcess(), 1)
        os._exit(1)

    threading.Thread(target=watch, name="gimap-parent-watch", daemon=True).start()
