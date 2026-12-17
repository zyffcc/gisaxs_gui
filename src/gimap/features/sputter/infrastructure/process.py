"""Run a child process, stream its lines, and stop it together with its children.

Used by Analyze and Static Frames (the client analysis package). A reader thread hands the output over line by line;
the caller's ``should_stop`` is asked every 0.2 s (not only when a line arrives: reading frames can be quiet for a
while). Stopping ends the whole process tree — on Windows ``taskkill /T /F``, elsewhere the process group — because
the package reads frames in worker processes that ``terminate()`` alone would leave running. ``default_workers`` says
how many of those workers the computer can take. ``TreeWatch`` samples the tree every few seconds: how many of its
processes work (compute or read from disk), so the page can tell a package at work from one that waits for ever.

A Python command runs under a small supervisor (``SUPERVISOR``) that ends the tree when GIMaP itself ends without
stopping it (a crash, a forced quit): it reads a pipe only GIMaP writes to, which closes when GIMaP is gone. Without it
a long run would go on computing on every core with nobody to read it, until its next line of output failed.
"""

from __future__ import annotations

import os
import queue
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

POLL_SECONDS = 0.2
SAMPLE_SECONDS = 5.0
"""How often the process tree of a run is sampled (``TreeWatch``)."""
BUSY_CPU_SHARE = 0.2
BUSY_READ_BYTES = 256 * 1024
"""A process works when it used a fifth of a core, or read this much from disk, since the sample before."""
TAIL_LINES = 40
WORKER_BYTES = 0.3e9
"""Memory of one worker of the analysis package (about 0.2 GB measured in an Analyze run, with a margin)."""
KEPT_FREE_BYTES = 1.5e9
"""Memory kept for the package's main process (about 1.1 GB measured) and the rest of the computer."""


SUPERVISOR = """
import os, signal, subprocess, sys, threading
WINDOWS = sys.platform == "win32"
# the output handles given explicitly (Windows passes none otherwise), and no console window there
child = subprocess.Popen(sys.argv[1:], stdin=subprocess.DEVNULL, stdout=1, stderr=2,
                         creationflags=0x08000000 if WINDOWS else 0)
def end_process(code):
    if WINDOWS:  # the whole 32-bit code, and no DLL detach code that could hang
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), code & 0xFFFFFFFF)
    os._exit(code & 0xFF)
def end_tree():
    try:
        if WINDOWS:
            taskkill = os.path.join(os.environ.get("SystemRoot", r"C:\\Windows"), "System32", "taskkill.exe")
            subprocess.run([taskkill, "/T", "/F", "/PID", str(child.pid)], capture_output=True, timeout=5,
                           creationflags=0x08000000)
        elif os.getpgrp() == os.getpid():  # its own process group (start_new_session): the child's workers too
            os.killpg(0, signal.SIGKILL)
    except Exception:
        pass
    child.kill()
def gimap_gone():
    try:
        while os.read(0, 4096):  # the raw pipe: b"" (or an error on Windows) when GIMaP's end closes
            pass
    except OSError:
        pass
    if child.poll() is None:  # GIMaP closes the pipe only after the run, unless it has ended itself
        end_tree()
        end_process(1)
threading.Thread(target=gimap_gone, daemon=True).start()
if not WINDOWS:
    signal.signal(signal.SIGTERM, lambda *_: (end_tree(), end_process(143)))
code = child.wait()
if code < 0 and not WINDOWS:  # ended by a signal: end the same way
    signal.signal(-code, signal.SIG_DFL)
    os.kill(os.getpid(), -code)
end_process(code)
"""
"""Runs ``argv[1:]`` and ends with its exit code (or signal); ends it and its children when its stdin closes."""


def supervised(command: Sequence[str]) -> list:
    """``command`` under ``SUPERVISOR``, run by the same interpreter."""
    return [command[0], "-c", SUPERVISOR, *command]


def default_workers() -> int:
    """Worker processes of the analysis package: one per core (at most 16, two cores left free; at least one) and no
    more than the free memory holds after the main process, (free − 1.5 GB) / 0.3 GB, so a busy computer analyses
    more slowly instead of running out of memory."""
    by_cores = max(1, min(16, (os.cpu_count() or 3) - 2))
    try:
        import psutil

        available = float(psutil.virtual_memory().available)
    except Exception:  # psutil missing or unreadable: cores only
        return by_cores
    return max(1, min(by_cores, int((available - KEPT_FREE_BYTES) // WORKER_BYTES)))


def console_python() -> str:
    """GIMaP's own interpreter, as the console ``python.exe`` (``pythonw.exe`` has no output to read)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe":
        console = exe.with_name("python.exe")
        return str(console if console.is_file() else exe)
    return str(exe)


def child_environment(**extra: str) -> dict:
    """The environment of a child Python: unbuffered UTF-8 output, without the user's site-packages and
    ``PYTHONPATH`` (only the packages of GIMaP's own environment count)."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONNOUSERSITE="1", **extra)
    env.pop("PYTHONPATH", None)
    return env


@dataclass
class Outcome:
    code: Optional[int]
    tail: list = field(default_factory=list)
    stopped: bool = False


def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def kill_tree(process: subprocess.Popen) -> None:
    """End ``process`` and every process it started."""
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, creationflags=_creation_flags(), check=False)
    else:
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except (OSError, AttributeError):
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


@dataclass(frozen=True)
class TreeSample:
    """How a process tree worked since the sample before."""

    processes: int
    busy: int
    """Processes that used at least ``BUSY_CPU_SHARE`` of a core, or read at least ``BUSY_READ_BYTES``."""


class TreeWatch:
    """Samples the CPU time and the bytes read of a process and all its descendants (psutil; no samples without
    it). A process counts as busy when it computed or read from disk since the sample before — a worker waiting
    for its next task, or a pool waiting for a worker that has ended, does neither."""

    def __init__(self, pid: int, *, skip_root: bool = False):
        self.pid = pid
        self.skip_root = skip_root
        """The root is the supervisor (``SUPERVISOR``), which only waits: not counted."""
        self._before: dict = {}
        self._at: Optional[float] = None
        try:
            import psutil
        except ImportError:
            self._psutil = None
        else:
            self._psutil = psutil

    def sample(self) -> Optional[TreeSample]:
        """None without psutil, before the first comparison or once the process is gone."""
        psutil = self._psutil
        if psutil is None:
            return None
        now = time.monotonic()
        try:
            root = psutil.Process(self.pid)
            members = ([] if self.skip_root else [root]) + root.children(recursive=True)
        except (psutil.Error, OSError):
            return None
        counters = {}
        for member in members:
            try:
                times = member.cpu_times()
                cpu = float(times.user + times.system)
            except (psutil.Error, OSError):
                continue
            try:
                read = float(member.io_counters().read_bytes)
            except (psutil.Error, OSError, AttributeError):  # not on every system
                read = 0.0
            counters[member.pid] = (cpu, read)
        before, at = self._before, self._at
        self._before, self._at = counters, now
        if at is None:
            return None
        interval = max(now - at, 1e-3)
        busy = 0
        for pid, (cpu, read) in counters.items():
            cpu_before, read_before = before.get(pid, (0.0, 0.0))
            if cpu - cpu_before >= BUSY_CPU_SHARE * interval or read - read_before >= BUSY_READ_BYTES:
                busy += 1
        return TreeSample(len(counters), busy)


def _read(stream, lines: "queue.Queue[Optional[str]]") -> None:
    try:
        for line in stream:
            lines.put(line.rstrip("\r\n"))
    except (OSError, ValueError):  # the pipe closed while reading
        pass
    finally:
        lines.put(None)


def run_streaming(command: Sequence[str], *, on_line: Callable[[str], None], should_stop: Callable[[], bool],
                  can_stop: Callable[[], bool] = lambda: True, env: Optional[dict] = None, cwd: Optional[str] = None,
                  poll_s: float = POLL_SECONDS, kill: Callable[[subprocess.Popen], None] = kill_tree,
                  on_sample: Optional[Callable[[TreeSample], None]] = None,
                  sample_s: float = SAMPLE_SECONDS) -> Outcome:
    """Run ``command`` to its end, or until ``should_stop()`` (while ``can_stop()``): the process tree is then
    killed and ``Outcome.stopped`` is set. Every non-empty line goes to ``on_line``; the last ones are kept.
    ``on_sample``: every ``sample_s`` the process tree's work since the sample before (``TreeWatch``)."""
    kwargs = {} if sys.platform == "win32" else {"start_new_session": True}
    process = subprocess.Popen(supervised(command), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               stdin=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                               creationflags=_creation_flags(), **kwargs)  # stdin: never written, closed at the end
    lines: "queue.Queue[Optional[str]]" = queue.Queue()
    reader = threading.Thread(target=_read, args=(process.stdout, lines), daemon=True)
    reader.start()
    outcome = Outcome(code=None)
    ended = False
    watch = TreeWatch(process.pid, skip_root=True) if on_sample is not None else None
    sampled = time.monotonic()
    try:
        while not ended:
            try:
                line = lines.get(timeout=poll_s)
            except queue.Empty:
                line = ""
            if line is None:
                ended = True
            elif line:
                outcome.tail = (outcome.tail + [line])[-TAIL_LINES:]
                on_line(line)
            if watch is not None and not ended and time.monotonic() - sampled >= sample_s:
                sampled = time.monotonic()
                sample = watch.sample()
                if sample is not None:
                    on_sample(sample)
            if not ended and should_stop() and can_stop():
                outcome.stopped = True
                kill(process)
                break
    except BaseException:  # a failing callback must not leave the process running
        kill(process)
        raise
    outcome.code = process.wait()
    reader.join(timeout=1)
    for stream in (process.stdout, process.stdin):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    return outcome


__all__ = ["BUSY_CPU_SHARE", "BUSY_READ_BYTES", "Outcome", "POLL_SECONDS", "SAMPLE_SECONDS", "TreeSample", "TreeWatch",
           "child_environment", "console_python", "default_workers", "kill_tree", "run_streaming", "supervised"]
