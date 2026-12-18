"""``tools/check.py --processes``: the main suite as several pytest runs at once, as the desktop CI runs it."""

from __future__ import annotations

from pathlib import Path

from tools import check


def test_test_files_are_split_into_groups_of_about_equal_size_each_file_once() -> None:
    files = sorted((check.PROJECT_ROOT / "tests").glob("test_*.py"))
    groups = check._groups(files, 4)
    assert len(groups) == 4
    named = [name for group in groups for name in group]
    assert sorted(named) == sorted(path.relative_to(check.PROJECT_ROOT).as_posix() for path in files)
    sizes = [sum((check.PROJECT_ROOT / name).stat().st_size for name in group) for group in groups]
    assert max(sizes) < 1.1 * min(sizes)


def test_the_counts_of_the_processes_are_added_up_as_pytest_says_them() -> None:
    notes = ["5 passed, 1 skipped, 2 warnings in 3.20s", "1 failed, 3 passed, 1 error in 1.00s"]
    assert check._combined(notes, 4.0, "2 parts") == "8 passed, 1 failed, 1 error, 1 skipped, 2 warnings in 4.00s (2 parts)"
    assert check._PYTEST_COUNTS.search(check._combined(notes, 4.0, "2 parts"))


def test_parts_wait_for_a_free_process_and_a_failure_in_one_fails_the_step(tmp_path: Path, capsys) -> None:
    passing, failing = tmp_path / "test_passing.py", tmp_path / "test_failing.py"
    passing.write_text("def test_one():\n    pass\n\ndef test_two():\n    pass\n", encoding="utf-8")
    failing.write_text("def test_three():\n    assert 1 == 2\n", encoding="utf-8")
    step = check.Step("tests", "Main test suite", [])
    check._run_processes(step, {**check.os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                         [[str(passing)], [str(failing)]], ["-p", "no:cacheprovider", "-q"], 1)
    shown = capsys.readouterr().out
    assert "test_three" in shown and "--- part 1 of 2" in shown and "(2 of 2 done)" in shown
    assert shown.index("--- part 1 of 2") < shown.index("> part 2 of 2")  # one at a time: the second waited
    assert step.status.startswith("failed (part 2 exit 1")
    assert step.note.startswith("2 passed, 1 failed in ") and step.note.endswith("(2 parts, 1 at a time)")


def test_a_part_that_stalls_is_stopped_with_what_it_wrote(tmp_path: Path, capsys, monkeypatch) -> None:
    stalls = tmp_path / "test_stalls.py"
    stalls.write_text("import time\n\ndef test_waits():\n    print('waiting here', flush=True)\n    time.sleep(60)\n",
                      encoding="utf-8")
    monkeypatch.setattr(check, "PART_LIMIT_S", 3.0)
    step = check.Step("tests", "Main test suite", [])
    started = check.time.monotonic()
    check._run_processes(step, {**check.os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, [[str(stalls)]],
                         ["-p", "no:cacheprovider", "-q", "-s"], 1)
    shown = capsys.readouterr().out
    assert check.time.monotonic() - started < 30  # not the minute the test waits
    assert "--- part 1 of 1: stalled: stopped after" in shown and "waiting here" in shown
    assert step.status.startswith("failed (part 1 stalled, stopped after")


def test_test_paths_after_the_dashes_run_in_one_process() -> None:
    assert check._processes(check._arguments(["--processes", "3", "--", "tests/test_check_processes.py"])) == []
    assert len(check._processes(check._arguments(["--processes", "3"]))) == 3 * check.PARTS_PER_PROCESS
