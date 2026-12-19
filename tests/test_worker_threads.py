"""Worker threads stop as soon as their work ends, and a page's language hook goes with the page.

A worker's ``finished`` connected to ``QThread.quit`` with the default connection queues the quit to the window's
thread: a window that waits for the thread when it closes (or a test) then waits until the wait runs out, because the
queued quit cannot run while it waits. ``QThread.quit`` is thread-safe, so the worker's thread calls it directly. A
lambda connected to the application's language signal outlives the page it refers to; a method of the page does not."""

from __future__ import annotations

import re
from pathlib import Path

SOURCES = Path(__file__).resolve().parents[1] / "src" / "gimap"


def test_a_worker_quits_its_thread_from_the_worker_thread() -> None:
    queued = []
    for path in SOURCES.rglob("*.py"):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\.connect\([\w.]*thread\.quit\b", line) and "DirectConnection" not in line:
                queued.append(f"{path.relative_to(SOURCES)}:{number}")
    assert not queued, queued


def test_no_lambda_hangs_on_the_language_signal() -> None:
    hooks = [f"{path.relative_to(SOURCES)}:{number}" for path in SOURCES.rglob("*.py")
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if re.search(r"language_?[cC]hanged\(?\)?\.connect\(lambda", line)]
    assert not hooks, hooks
