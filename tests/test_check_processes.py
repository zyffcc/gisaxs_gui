"""``tools/check.py --processes``: the main suite in several pytest processes, as the desktop CI runs it."""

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
    assert check._combined(notes, 4.0, 2) == "8 passed, 1 failed, 1 error, 1 skipped, 2 warnings in 4.00s (2 processes)"
    assert check._PYTEST_COUNTS.search(check._combined(notes, 4.0, 2))


def test_a_failure_in_one_process_fails_the_step_and_every_output_is_shown(tmp_path: Path, capsys) -> None:
    passing, failing = tmp_path / "test_passing.py", tmp_path / "test_failing.py"
    passing.write_text("def test_one():\n    pass\n\ndef test_two():\n    pass\n", encoding="utf-8")
    failing.write_text("def test_three():\n    assert 1 == 2\n", encoding="utf-8")
    step = check.Step("tests", "Main test suite", [])
    check._run_processes(step, {**check.os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                         [[str(passing)], [str(failing)]], ["-p", "no:cacheprovider", "-q"])
    shown = capsys.readouterr().out
    assert "test_three" in shown and "process 1 of 2" in shown and "process 2 of 2" in shown
    assert step.status.startswith("failed (process 2 exit 1")
    assert step.note.startswith("2 passed, 1 failed in ")


def test_test_paths_after_the_dashes_run_in_one_process() -> None:
    assert check._processes(check._arguments(["--processes", "3", "--", "tests/test_check_processes.py"])) == []
    assert len(check._processes(check._arguments(["--processes", "3"]))) == 3
