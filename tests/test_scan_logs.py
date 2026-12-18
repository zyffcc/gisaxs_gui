"""Scan files of the beamline — a DESY FIO file, a scan of a SPEC file — read as the logged quantity of a run."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.series_quantity import ROWS_NOT_FRAMES, row_quantity
from src.gimap.shared.quantity_log import ABSOLUTE, BY_ORDER, ELAPSED, FRAME, SeveralScans, read_quantity_log
from src.gimap.shared.scan_files import read_fio

FIO = """!
! Comments
!
%c
ascan om 0.08 0.24 4 1.0
user beamtime Acquisition started at Mon Mar 15 10:00:00 2027
!
! Parameter
!
%p
ENERGY = 11800.0
sample = film A
!
! Data
!
%d
 Col 1 om DOUBLE
 Col 2 ion1 DOUBLE
 Col 3 petra_beamcurrent DOUBLE
{timestamp_column}    0.08 1000.0 99.8{t0}
    0.12 1010.0 99.7{t1}
    0.16 990.0 99.6{t2}
    0.20 1005.0 99.5{t3}
    0.24 995.0 99.4{t4}
"""

SPEC = """#F film.spec
#E 1800000000
#D Mon Mar 15 10:00:00 2027

#S 1  ascan  th 0 1 2 1
#L th  Epoch  Seconds  mon  det
0 10 1 500 20
0.5 11 1 510 21
1 12 1 505 22

#S 2  timescan 1 4
#L Epoch  Seconds  T_sample  mon
@A 1 2 3 \\
4 5 6
100 1 25.0 600
101 1 26.5 610
102 1 28.0 605
103 1 29.5 600
"""


def _fio(tmp_path, *, timed: bool):
    stamps = [1_800_000_000.0 + 2.0 * row for row in range(5)]
    text = FIO.format(timestamp_column=" Col 4 timestamp DOUBLE\n" if timed else "",
                      **{f"t{row}": f" {stamps[row]:.1f}" if timed else "" for row in range(5)})
    path = tmp_path / "scan_00012.fio"
    path.write_text(text, encoding="utf-8")
    return path


def _series(frames: int, listed: int):
    return SimpleNamespace(rows=frames, numbers=tuple(range(1, frames + 1)), built_with={"listed": listed}, times=None)


def test_a_fio_file_gives_its_columns_parameters_and_clock(tmp_path) -> None:
    table = read_fio(_fio(tmp_path, timed=True))
    assert table.command == "ascan om 0.08 0.24 4 1.0"
    assert table.parameters == {"ENERGY": 11800.0, "sample": "film A"}
    log = read_quantity_log(_fio(tmp_path, timed=True))
    assert (log.clock, log.clock_column, log.by_order) == (ABSOLUTE, "timestamp", False)
    assert log.names() == ("om", "ion1", "petra_beamcurrent")
    assert np.allclose(log.times, 1_800_000_000.0 + 2.0 * np.arange(5))


def test_a_fio_file_without_a_clock_is_matched_by_row_order_only_when_the_counts_agree(tmp_path) -> None:
    log = read_quantity_log(_fio(tmp_path, timed=False))
    assert (log.clock, log.clock_column, log.by_order) == (FRAME, BY_ORDER, True)
    found = row_quantity(_series(5, 5), log, "om")
    assert np.allclose(found.values, [0.08, 0.12, 0.16, 0.2, 0.24]) and not found.why_none
    assert found.record()["matched_by"].startswith("row n of the log is frame n")
    found = row_quantity(_series(5, 6), log, "om")
    assert np.isnan(found.values).all()
    assert found.why_none == ROWS_NOT_FRAMES.format(rows=5, frames=6)


def test_a_spec_file_of_several_scans_names_them_and_reads_the_one_chosen(tmp_path) -> None:
    path = tmp_path / "film.spec"
    path.write_text(SPEC, encoding="utf-8")
    with pytest.raises(SeveralScans) as several:
        read_quantity_log(path)
    assert [(table.number, table.command, table.points) for table in several.value.scans] == [
        (1, "ascan  th 0 1 2 1", 3), (2, "timescan 1 4", 4)]
    log = read_quantity_log(path, 1)
    assert (log.name, log.clock, log.clock_column, log.scan) == ("film.spec #S 2", ABSOLUTE, "Epoch", 1)
    assert np.allclose(log.times, 1_800_000_000 + np.arange(100, 104))  # (#E + Epoch)
    assert np.allclose(log.quantities["T_sample"], [25.0, 26.5, 28.0, 29.5])  # (the MCA lines left out)


def test_a_spec_file_is_known_by_its_lines_whatever_its_name(tmp_path) -> None:
    path = tmp_path / "beamtime.dat"
    path.write_text(SPEC.split("\n#S 2")[0], encoding="utf-8")
    log = read_quantity_log(path)
    assert log.scan == 0 and log.names() == ("th", "Seconds", "mon", "det")


def test_the_page_asks_which_scan_of_a_spec_file_the_run_is(tmp_path, monkeypatch) -> None:
    from PyQt5.QtWidgets import QInputDialog

    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from tests.test_analyze_workspace import _app, _context

    _app()

    path = tmp_path / "film.spec"
    path.write_text(SPEC, encoding="utf-8")
    asked = []

    def choose(_parent, _title, _label, items, current, _editable):
        asked.append((list(items), current))
        return items[1], True

    monkeypatch.setattr(QInputDialog, "getItem", choose)
    page = AnalyzePage(create_analyze_view_model(_context()))
    try:
        assert page.load_series_log(path)
        assert asked[0][0] == ["#S 1 · ascan  th 0 1 2 1 · 3 points", "#S 2 · timescan 1 4 · 4 points"]
        assert page._series_log.scan == 1 and page._series_log_scan == 1
        items = [page.series_axis_combo.itemText(index) for index in range(page.series_axis_combo.count())]
        assert {"Seconds", "T_sample", "mon"} <= set(items)
        assert page.series_log_label.text().startswith("film.spec #S 2:")
    finally:
        page.dispose()


def test_a_fio_timestamp_from_the_start_of_the_scan_is_its_elapsed_clock(tmp_path) -> None:
    path = tmp_path / "scan_00013.fio"
    path.write_text(FIO.format(timestamp_column=" Col 4 timestamp DOUBLE\n",
                               **{f"t{row}": f" {1.2 * row:.1f}" for row in range(5)}), encoding="utf-8")
    log = read_quantity_log(path)
    assert (log.clock, log.clock_column, log.by_order) == (ELAPSED, "timestamp", False)
    assert np.allclose(log.times, 1.2 * np.arange(5))


def test_a_spec_epoch_already_absolute_is_not_shifted_again(tmp_path) -> None:
    path = tmp_path / "absolute.spec"
    path.write_text("#E 1800000000\n#S 1 timescan\n#L Epoch  T\n1800000100 25\n1800000101 26\n", encoding="utf-8")
    assert np.allclose(read_quantity_log(path).times, [1_800_000_100, 1_800_000_101])


def test_a_scan_number_used_twice_is_told_apart_by_its_place(tmp_path) -> None:
    path = tmp_path / "restarted.spec"
    path.write_text("#S 1 ascan\n#L a  b\n1 2\n\n#S 1 timescan\n#L a  c\n3 4\n5 6\n", encoding="utf-8")
    with pytest.raises(SeveralScans) as several:
        read_quantity_log(path)
    assert [table.name for table in several.value.scans] == ["restarted.spec #S 1 (1st)", "restarted.spec #S 1 (2nd)"]
    assert read_quantity_log(path, 1).names() == ("a", "c")
