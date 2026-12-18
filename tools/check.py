"""Run the repository's development checks with the active Python interpreter.

Steps, in this order; each runs even when an earlier one failed, and a summary follows:

1. Main test suite  ``python -m pytest tests`` (gate)
2. Offscreen smoke  ``python tools/offscreen_smoke.py`` (gate): the real window starts and closes
3. Ruff             ``python -m ruff check .`` (gate): syntax errors, invalid control flow,
                    undefined names

The research tests of the earlier 1D fitting code went with that code (GIMaP 0.2); ``--research`` is still
accepted, and does nothing, so older command lines keep working.

``--processes N`` (or ``auto``: one per processor) runs the main suite's test files as 4·N pytest runs split by file
size, N at a time, each with its own temporary user data folder; their outputs follow one another as they finish and
the summary adds up their counts. Test paths given after ``--`` run in one process.

Qt runs offscreen (``QT_QPA_PLATFORM``), and the steps use a temporary user data folder
(``GIMAP_HOME``) unless one is set, so a check never writes into the real one. Arguments after
``--`` go to the main suite's pytest, e.g. ``python tools/check.py -- -x -k analyze``; when they
name test files or folders, only those run instead of ``tests`` (an option's value, as in
``-k tests`` or ``--deselect tests/test_x.py::t``, does not count).

After the summary it lists the modules of ``src`` over 800 lines (not a gate): candidates to split by responsibility
when they are next changed. The gate is 1500 lines (``tests/test_architecture_dependencies.py``).

Exit code: 0 when every gate step that ran passed, 1 when one failed or the run was interrupted
(2 for a wrong command line).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STEP_NAMES = ("tests", "smoke", "ruff")
_PYTEST_COUNTS = re.compile(
    r"\b\d+ (passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b.* in [\d.]+s"
)
_RESULT_LINES = ("Offscreen startup OK", "All checks passed", "Found ")
"""The smoke's and ruff's own one-line verdicts."""


@dataclass
class Step:
    key: str
    title: str
    command: list[str]
    gate: bool = True
    skip_reason: str = ""
    status: str = "not run"
    seconds: float = 0.0
    note: str = ""


def _note(lines) -> str:
    """The step's own one-line result: pytest's counts, the smoke's OK line or ruff's verdict, with
    pytest's usage error (a path that is not there …) when it gave one."""
    usage = next((line.strip() for line in lines if line.startswith("ERROR: ")), "")
    found = ""
    for line in reversed(lines):
        text = line.strip().strip("=").strip()
        if _PYTEST_COUNTS.search(text) or text.startswith(_RESULT_LINES):
            found = text
            break
        if text.startswith(("no tests ran", "Interrupted:", "!!!")):
            found = text.strip("! ")
            break
    found = found or next((line.strip() for line in reversed(lines) if line.strip()), "")
    if usage and usage != found:
        return f"{found}; {usage}" if found else usage
    return found


def _run(step: Step, env: dict[str, str]) -> None:
    """Run one step, showing its output as it comes and keeping the end of it for the summary."""
    print(f"\n=== {step.title}{'' if step.gate else ' (reported, not a gate)'}", flush=True)
    print(f"> {' '.join(step.command)}", flush=True)
    tail: deque[str] = deque(maxlen=40)
    started = time.monotonic()
    process = subprocess.Popen(
        step.command, cwd=PROJECT_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    try:
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line)
        process.wait()
    except KeyboardInterrupt:
        process.kill()
        process.wait()
        step.seconds = time.monotonic() - started
        step.status, step.note = "interrupted", "stopped with Ctrl+C"
        raise
    step.seconds = time.monotonic() - started
    step.status = "passed" if process.returncode == 0 else f"failed (exit {process.returncode})"
    step.note = _note(list(tail))


_COUNT = re.compile(r"(\d+) (passed|failed|errors?|skipped|deselected|xfailed|xpassed|warnings?)\b")
_COUNT_ORDER = ("passed", "failed", "errors", "skipped", "deselected", "xfailed", "xpassed", "warnings")


def _groups(paths: list[Path], count: int) -> list[list[str]]:
    """The test files in at most ``count`` groups of about equal size: the largest file first, each into the
    group that is smallest so far."""
    groups: list[list[str]] = [[] for _ in range(max(1, count))]
    sizes = [0] * len(groups)
    for path in sorted(paths, key=lambda item: (-item.stat().st_size, item.name)):
        smallest = sizes.index(min(sizes))
        groups[smallest].append(path.relative_to(PROJECT_ROOT).as_posix())
        sizes[smallest] += path.stat().st_size
    return [group for group in groups if group]


def _combined(notes: list[str], seconds: float, how: str) -> str:
    """pytest's counts of several processes added up, as one pytest would say them."""
    totals: dict[str, int] = {}
    for note in notes:
        for number, word in _COUNT.findall(note):
            word = {"error": "errors", "warning": "warnings"}.get(word, word)
            totals[word] = totals.get(word, 0) + int(number)
    counts = ", ".join(f"{totals[word]} {word[:-1] if totals[word] == 1 and word in ('errors', 'warnings') else word}"
                       for word in _COUNT_ORDER if totals.get(word))
    return f"{counts or 'no tests ran'} in {seconds:.2f}s ({how})"


HEARTBEAT_S = 300.0
"""How often a run in several processes says which parts are running."""
PART_LIMIT_S = float(os.environ.get("GIMAP_CHECK_PART_LIMIT_S") or 3600.0)
"""A part still running after this long has stalled: what it wrote so far is printed — with the stack of every thread
of a test running longer than ``faulthandler_timeout`` (``pyproject.toml``) — and it is stopped and counted as failed.
The slowest part takes about half an hour on a CI runner; ``GIMAP_CHECK_PART_LIMIT_S`` sets another limit."""
PARTS_PER_PROCESS = 4
"""With ``--processes N`` the test files run as ``N × PARTS_PER_PROCESS`` pytest runs, N at a time: a pytest process
keeps what the tests leave behind (Qt objects, caches), and four processes holding a quarter of the suite each
outgrew the 16 GB of a CI runner."""


def _run_processes(step: Step, env: dict[str, str], groups: list[list[str]], extra: list[str], at_once: int) -> None:
    """The main suite as one pytest run per group of files, ``at_once`` at a time, each with its own user data
    folder; each output is printed when its run ends."""
    total = len(groups)
    print(f"\n=== {step.title} in {total} parts, {at_once} at a time", flush=True)
    started = time.monotonic()
    waiting, running, notes, failed = list(range(total)), {}, [], []
    with tempfile.TemporaryDirectory(prefix="gimap-check-processes-", ignore_cleanup_errors=True) as homes:
        try:
            heartbeat = started + HEARTBEAT_S
            while waiting or running:
                while waiting and len(running) < at_once:
                    index = waiting.pop(0)
                    home = Path(homes) / f"part-{index + 1}"
                    home.mkdir()
                    log = tempfile.TemporaryFile("w+", encoding="utf-8", errors="replace")
                    command = [sys.executable, "-m", "pytest", *groups[index], *extra]
                    running[index] = (subprocess.Popen(
                        command, cwd=PROJECT_ROOT, env=dict(env, GIMAP_HOME=str(home)), stdout=log,
                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                    ), log, time.monotonic())
                    print(f"> part {index + 1} of {total}: {len(groups[index])} files", flush=True)
                for index, (process, log, began) in list(running.items()):
                    code = process.poll()
                    stalled = code is None and time.monotonic() - began > PART_LIMIT_S
                    if code is None and not stalled:
                        continue
                    if stalled:  # (the stacks faulthandler wrote are in its output)
                        process.kill()
                        process.wait()
                    del running[index]
                    log.seek(0)
                    lines = log.read().splitlines(keepends=True)
                    log.close()
                    finished = total - len(waiting) - len(running)
                    ended = (f"stalled: stopped after {_duration(time.monotonic() - began)}" if stalled
                             else f"exit {code} after {_duration(time.monotonic() - started)}")
                    print(f"\n--- part {index + 1} of {total}: {ended} ({finished} of {total} done)", flush=True)
                    sys.stdout.writelines(lines)
                    sys.stdout.flush()
                    notes.append(_note([line.rstrip("\n") for line in lines[-40:]]))
                    if stalled:
                        failed.append(f"part {index + 1} stalled, stopped after {_duration(time.monotonic() - began)}")
                    elif code != 0:
                        failed.append(f"part {index + 1} exit {code}")
                if running and time.monotonic() >= heartbeat:
                    names = ", ".join(str(index + 1) for index in sorted(running))
                    finished = total - len(waiting) - len(running)
                    print(f"... {_duration(time.monotonic() - started)}: part(s) {names} running, {finished} of "
                          f"{total} done", flush=True)
                    heartbeat += HEARTBEAT_S
                if running:
                    time.sleep(1.0)
        except BaseException as error:
            for process, _log, _began in running.values():
                process.kill()
            for process, log, _began in running.values():
                process.wait()
                log.close()
            if isinstance(error, KeyboardInterrupt):
                step.seconds = time.monotonic() - started
                step.status, step.note = "interrupted", "stopped with Ctrl+C"
            raise
    step.seconds = time.monotonic() - started
    step.status = "passed" if not failed else "failed (" + "; ".join(failed) + ")"
    step.note = _combined(notes, step.seconds, f"{total} parts, {at_once} at a time")


def _duration(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}m{seconds:02d}s" if minutes else f"{seconds}s"


LONG_MODULE = 800


def _long_modules() -> list[tuple[int, str]]:
    """Modules of src over ``LONG_MODULE`` lines, longest first (translation tables are data and left out)."""
    found = []
    for path in (PROJECT_ROOT / "src").rglob("*.py"):
        relative = path.relative_to(PROJECT_ROOT).as_posix()
        if "/i18n/" in relative:
            continue
        count = len(path.read_text(encoding="utf-8-sig").splitlines())
        if count > LONG_MODULE:
            found.append((count, relative))
    return sorted(found, reverse=True)


def _health() -> None:
    long = _long_modules()
    if long:
        print(f"\nModules over {LONG_MODULE} lines (split by responsibility when next changed; not a gate):")
        for count, relative in long:
            print(f"  {count:>5}  {relative}")


def _summary(steps: list[Step]) -> bool:
    """Print one line per step; True when no gate step failed."""
    print("\n=== Summary")
    statuses = [
        step.status + (", not a gate" if not step.gate and step.status.startswith("failed") else "")
        for step in steps
    ]
    title_width = max(len(step.title) for step in steps)
    status_width = max(len(status) for status in statuses)
    for step, status in zip(steps, statuses, strict=True):
        timing = _duration(step.seconds) if step.seconds else ""
        note = step.skip_reason or step.note
        print(f"  {step.title:<{title_width}}  {status:<{status_width}}  {timing:>7}  {note}")
    failed = [
        step.title for step in steps
        if step.gate and step.status not in ("passed", "skipped", "not run")
    ]
    if any(step.status == "interrupted" for step in steps):
        print("Result: INTERRUPTED")
    else:
        print("Result: " + (f"FAILED ({', '.join(failed)})" if failed else "OK"))
    return not failed


_VALUE_OPTIONS = frozenset({
    "-k", "-m", "-p", "-c", "-o", "-W", "-r", "-n", "--deselect", "--ignore", "--ignore-glob",
    "--rootdir", "--basetemp", "--confcutdir", "--maxfail", "--durations", "--durations-min",
    "--tb", "--junitxml", "--junit-xml", "--log-level", "--log-file", "--import-mode",
    "--capture", "--override-ini", "--config-file", "--pythonwarnings",
})
"""pytest options whose value is the next argument; that value is never a test path to run."""


def _names_tests(arguments: list[str]) -> bool:
    """Whether the pytest arguments name test files or folders (``tests/test_x.py::test_y``) to
    run instead of ``tests``. Option values (``-k tests``, ``--deselect tests/test_x.py::t``) do
    not count, so `tests` still runs."""
    previous = ""
    for argument in arguments:
        if (
            not argument.startswith("-") and previous not in _VALUE_OPTIONS
            and (PROJECT_ROOT / argument.split("::")[0]).exists()
        ):
            return True
        previous = argument
    return False


def _steps(arguments) -> list[Step]:
    python = sys.executable
    extra = list(arguments.pytest_args)
    suite = [] if _names_tests(extra) else ["tests"]
    steps = [
        Step("tests", "Main test suite", [python, "-m", "pytest", *suite, *extra]),  # see _processes
        Step("smoke", "Offscreen smoke", [python, "tools/offscreen_smoke.py"]),
        Step("ruff", "Ruff", [python, "-m", "ruff", "check", "."]),
    ]
    for step in steps:
        if step.key in arguments.skip:
            step.skip_reason = "skipped (--skip)"
        if step.skip_reason:
            step.status = "skipped"  # also when the run is interrupted before reaching it
    return steps


def _arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--skip", action="append", default=[], choices=STEP_NAMES, metavar="STEP",
        help=f"leave out a step ({', '.join(STEP_NAMES)}); repeat for more",
    )
    parser.add_argument(
        "--processes", default="1", metavar="N",
        help="run the main suite in N pytest processes at once, or 'auto' for one per processor",
    )
    parser.add_argument(
        "--research", choices=("auto", "run", "skip"), default="auto",
        help="accepted for older command lines; there are no research tests any more",
    )
    parser.add_argument(
        "pytest_args", nargs="*",
        help="after --: arguments for the main suite's pytest (test paths replace tests/)",
    )
    arguments = parser.parse_args(argv)
    if arguments.processes == "auto":
        arguments.processes = os.cpu_count() or 1
    elif arguments.processes.isdigit() and int(arguments.processes) >= 1:
        arguments.processes = int(arguments.processes)
    else:
        parser.error("--processes takes a whole number of at least 1, or 'auto'")
    return arguments


def _processes(arguments) -> list[list[str]]:
    """The groups of test files when the main suite runs in several processes, else none."""
    if arguments.processes <= 1 or _names_tests(list(arguments.pytest_args)):
        return []
    groups = _groups(sorted((PROJECT_ROOT / "tests").glob("test_*.py")), arguments.processes * PARTS_PER_PROCESS)
    return groups if len(groups) > 1 else []


def main(argv=None) -> int:
    arguments = _arguments(argv)
    if hasattr(sys.stdout, "reconfigure"):
        # Redirected to a file or a pipe (a log, an agent): UTF-8, so “Å⁻¹” survives the Windows code
        # page; a console code page without it still shows the rest of the line.
        redirected = not sys.stdout.isatty() and not os.environ.get("PYTHONIOENCODING")
        sys.stdout.reconfigure(**({"encoding": "utf-8"} if redirected else {}), errors="replace")
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["PYTHONIOENCODING"] = "utf-8"
    steps = _steps(arguments)
    home = tempfile.TemporaryDirectory(prefix="gimap-check-home-", ignore_cleanup_errors=True)
    with home as home_path:
        env.setdefault("GIMAP_HOME", home_path)
        try:
            groups = _processes(arguments)
            for step in steps:
                if step.skip_reason:
                    continue
                if step.key == "tests" and groups:
                    _run_processes(step, env, groups, list(arguments.pytest_args), arguments.processes)
                else:
                    _run(step, env)
        except KeyboardInterrupt:
            _summary(steps)
            return 1
    passed = _summary(steps)
    _health()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
