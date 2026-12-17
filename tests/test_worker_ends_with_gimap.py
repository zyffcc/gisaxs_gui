"""A worker process ends with the GIMaP that started it: after a crash or a forced quit, no fit or frame worker
computes on with nobody to read it (``integrations/jobs/parent_watch``)."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _busy(payload, report, is_cancelled):
    """A job that would run for a minute, after saying which process it runs in."""
    Path(payload["pid_file"]).write_text(str(os.getpid()), encoding="utf-8")
    end = time.time() + 60
    while time.time() < end:
        sum(i * i for i in range(10000))
    return {}


def _alive(pid: int) -> bool:
    if sys.platform == "win32":  # os.kill(pid, 0) would end the process there
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_a_running_job_ends_when_gimap_ends_without_closing(tmp_path) -> None:
    pid_file = tmp_path / "worker.pid"
    crash = textwrap.dedent(f"""
        import os, sys, threading, time
        sys.path.insert(0, {str(ROOT)!r})
        from src.gimap.app.jobs import JobRequest
        from src.gimap.integrations.jobs import LocalProcessJobRunner
        request = JobRequest(handler="tests.test_worker_ends_with_gimap:_busy", payload={{"pid_file": {str(pid_file)!r}}})
        threading.Thread(target=LocalProcessJobRunner().run, args=(request,), daemon=True).start()
        for _ in range(600):
            if os.path.exists({str(pid_file)!r}):
                break
            time.sleep(0.05)
        os._exit(1)  # as a crash: no close, no cancel
    """)
    subprocess.run([sys.executable, "-c", crash], cwd=str(ROOT), timeout=60,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # a worker that lives on keeps no pipe
    worker = int(pid_file.read_text(encoding="utf-8"))
    deadline = time.monotonic() + 15
    while _alive(worker) and time.monotonic() < deadline:
        time.sleep(0.1)
    alive = _alive(worker)
    if alive:
        os.kill(worker, 9)
    assert not alive, "the worker computed on after GIMaP ended"
