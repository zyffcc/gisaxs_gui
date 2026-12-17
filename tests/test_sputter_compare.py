"""Sputter ▸ Compare… (Compare Scans): several Analyze results side by side against the nominal deposit.

Offline, with invented results (``tests/sputter_client_fixtures.py``): two scans of one metal on two invented polymers,
sputtered at different rates, each with a process analysis and a report table of model-free readings.
"""

from __future__ import annotations

import csv
import io
import json
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QFileDialog

from src.gimap.app.presentation.task_runner import TaskRunner
from src.gimap.features.sputter.domain.client import client_result
from src.gimap.features.sputter.domain.compare import (ComparedScan, compare_csv, curves, default_name, growth_rows,
                                                       report_readings, series)
from tests.sputter_client_fixtures import FakeClientRunner, entry, window, write_result
from tests.sputter_fixtures import FakeInspector


@pytest.fixture(autouse=True)
def _no_package_of_this_computer(monkeypatch):
    monkeypatch.delenv("GIMAP_SPUTTER_CLIENT", raising=False)
    monkeypatch.setenv("GIMAP_SPUTTER_NO_INSTALL", "1")


REPORT_HEAD = ["t", "t_rel", "h_nom", "stage", "stage_source", "fit_dev5", "fit_grade"] + \
    [f"{key}{suffix}" for key in ("d_film_nm", "h_grain_nm", "yoneda_rel", "L_lateral_nm")
     for suffix in ("", "_low", "_high", "_source")]


def _report(rows) -> str:
    """report.csv text: rows of (t, h_nom, d_film, d_source, yoneda_rel)."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(REPORT_HEAD)
    for t, h_nom, film, source, yoneda in rows:
        line = [t, t - 0.5, h_nom, "islands", "reading", 3.0, "good"]
        line += [film, "", "", source] + ["", "", "", ""] + [yoneda, "", "", "reading"] + ["", "", "", ""]
        writer.writerow(line)
    return out.getvalue()


def _scan(folder: Path, *, rate: float, polymer: str, radius: float, film_from: float, stamp: float) -> Path:
    """An invented result: three windows at 2, 4 and 8 s with the joint fit's solution, a process analysis and a
    report table; ``stamp`` is the modification time of its main.json (newest first in the list)."""
    windows = [window(t, [entry("candidate 1", 4.0, radius * t, rank=1, weight=1.0),
                          entry("joint", 3.0, radius * t, kind="joint", base_nm=0.1 * t)],
                      pick="joint", smooth="joint", h_nom=rate * t) for t in (2.0, 4.0, 8.0)]
    out = write_result(folder, windows=windows, scan="gui_zz_invented_" + polymer, metal="Cu", family="zz_family",
                       substrate=polymer, wanted=[{"key": "R_nm"}, {"key": "D_nm"}, {"key": "coverage"},
                                                  {"key": "base_nm", "label": "continuous layer", "unit": "nm"}])
    main = out / "main" / "main.json"
    record = json.loads(main.read_text(encoding="utf-8"))
    record["process"] = {"source": "joint fit of the whole scan",
                         "descriptors": {"h_cov50": 0.5 * film_from, "h_base": film_from, "p_D": 0.4},
                         "stages": [{"stage": "islands", "t_start": 2, "t_end": 4, "h_start": 2 * rate, "h_end": 4 * rate},
                                    {"stage": "film", "t_start": 8, "t_end": 8, "h_start": film_from,
                                     "h_end": film_from}]}
    main.write_text(json.dumps(record), encoding="utf-8")
    (out / "report.csv").write_text(_report([(2.0, 2 * rate, "", "", 0.2), (4.0, 4 * rate, 4 * rate + 0.4, "reading", 0.3),
                                             (8.0, 8 * rate, 8 * rate + 0.9, "estimate", 0.7)]), encoding="utf-8")
    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    analysis["files"]["report_csv"] = str(out / "report.csv")
    (out / "analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    os.utime(main, (stamp, stamp))
    return out


def _results(tmp_path) -> tuple:
    root = tmp_path / "results"
    first = _scan(root / "zz_scan_a-0a1b2c3d" / "iampred-11111111", rate=0.1, polymer="PEO", radius=0.5, film_from=0.7,
                  stamp=time.time() - 100)
    second = _scan(root / "zz_scan_b-4e5f6a7b" / "iampred-22222222", rate=0.2, polymer="Polymer", radius=0.3,
                   film_from=1.4, stamp=time.time() - 10)
    return root, first, second


def _compared(folder: Path, name: str = "") -> ComparedScan:
    result = client_result(folder, json.loads((folder / "main" / "main.json").read_text(encoding="utf-8")),
                           json.loads((folder / "analysis.json").read_text(encoding="utf-8")))
    return ComparedScan(name or default_name(result), result,
                        report_readings((folder / "report.csv").read_text(encoding="utf-8")))


# -- the values (domain) -----------------------------------------------------------------------------------------------


def test_curves_are_against_the_nominal_deposit_and_readings_keep_only_values_read_from_the_data(tmp_path):
    _root, first, second = _results(tmp_path)
    a, b = _compared(first), _compared(second)
    assert a.name == "zz_invented_PEO · PEO" and b.name == "zz_invented_Polymer · Polymer"
    assert series(a, "R_nm") == ([0.2, 0.4, 0.8], [1.0, 2.0, 4.0])      # the joint fit's solution, at rate x time
    assert series(b, "R_nm") == ([0.4, 0.8, 1.6], [0.6, 1.2, 2.4])
    assert series(a, "R_nm", "time") == ([1.5, 3.5, 7.5], [1.0, 2.0, 4.0])  # since the onset
    # the film thickness: the window without a reading is left out, the estimate too
    assert series(a, "d_film_nm") == ([0.4], [0.8])
    assert series(a, "yoneda_rel")[1] == [0.2, 0.3, 0.7]
    assert series(a, "base_nm") == ([0.2, 0.4, 0.8], [0.2, 0.4, 0.8])  # listed among the wanted quantities
    assert [key for key, *_rest in curves([a, b])] == ["R_nm", "D_nm", "coverage", "base_nm", "d_film_nm", "yoneda_rel"]


def test_copy_reads_its_own_film_thickness_even_when_the_original_is_still_available(tmp_path):
    import shutil
    from src.gimap.features.sputter.application.client import ClientService
    from src.gimap.features.sputter.application.compare import CompareService
    from src.gimap.features.sputter.infrastructure import ClientFolderReader
    from src.gimap.features.sputter.infrastructure.compare_files import CompareFolderFiles

    _, first, _ = _results(tmp_path)
    copy = shutil.copytree(first, tmp_path / "copy")
    client = ClientService(FakeClientRunner(), ClientFolderReader())
    compare = CompareService(client, CompareFolderFiles())
    (copy / "report.csv").write_text(_report([(4.0, 0.4, 1.7, "reading", 0.4)]), encoding="utf-8")
    assert series(compare.load(first), "d_film_nm") == ([0.4], [0.8])
    assert series(compare.load(copy), "d_film_nm") == ([0.4], [1.7])
    (copy / "report.csv").unlink()
    assert not compare.load(copy).readings


def test_the_growth_table_puts_the_descriptors_and_the_stage_onsets_of_each_scan_side_by_side(tmp_path):
    _root, first, second = _results(tmp_path)
    rows = growth_rows([_compared(first), _compared(second)])
    named = {name.format(**fields): values for name, fields, _unit, values in rows}
    assert named["Metal amount at which the film forms"] == (0.7, 1.4)
    assert named["Metal amount at coverage 0.5"] == (0.35, 0.7)
    assert named["Continuous film starts at (metal amount, nm)"] == (0.7, 1.4)
    assert named["Separate islands starts at (metal amount, nm)"] == (0.2, 0.4)


def test_the_exported_table_says_where_every_value_comes_from(tmp_path):
    _root, first, second = _results(tmp_path)
    text = compare_csv([_compared(first, "PEO"), _compared(second, "BCP")])
    head = [line for line in text.splitlines() if line.startswith("#")]
    assert any("PEO: folder" in line and "substrate PEO" in line for line in head)
    assert any("GIMaP computes none" in line for line in head)
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    film = [row for row in rows if row["quantity"] == "Film thickness (fringes)"]
    assert [(row["scan"], row["source"], row["Nominal deposit (nm)"], row["value"]) for row in film] == \
        [("PEO", "reading", "0.4", "0.8"), ("BCP", "reading", "0.8", "1.2")]


# -- the dialog (presentation) -----------------------------------------------------------------------------------------


def _page(tmp_path, root: Path):
    from src.gimap.features.sputter.bootstrap import create_client_service, create_sputter_service
    from src.gimap.features.sputter.infrastructure import ClientFolderReader
    from src.gimap.features.sputter.presentation.page import SputterPage

    service = create_sputter_service(
        inspector=FakeInspector(), results_root=lambda: root,
        client=create_client_service(runner=FakeClientRunner(), reader=ClientFolderReader(lambda: tmp_path / "user")))
    page = SputterPage(service, task_runner=TaskRunner())
    page.resize(1256, 869)
    return page


def _close(page) -> None:
    page.dispose()
    page.tasks.wait(10)
    page.close()
    page.deleteLater()


def test_compare_lists_the_analysed_results_and_ticks_the_shown_one_and_the_newest_other(tmp_path):
    root, first, second = _results(tmp_path)
    page = _page(tmp_path, root)
    page.show()
    assert page.compare_button.isEnabled() and page.compare_button.text() == "Compare…"
    assert page.open_client_result(first)
    dialog = page.open_compare()
    QApplication.processEvents()
    names = [dialog.scan_list.item(row).text() for row in range(dialog.scan_list.count())]
    assert names == ["zz_invented_PEO · PEO", "zz_invented_Polymer · Polymer"]  # the shown one first
    assert [scan.name for scan in dialog.ticked()] == names
    assert set(dialog.plots.drawn) == {"R_nm", "D_nm", "coverage", "base_nm", "d_film_nm", "yoneda_rel"}
    assert dialog.plots.drawn["R_nm"]["zz_invented_Polymer · Polymer"] == ([0.4, 0.8, 1.6], [0.6, 1.2, 2.4])
    table = dialog.growth_table
    assert [table.horizontalHeaderItem(column).text() for column in range(table.columnCount())] == \
        ["Quantity", "Unit", "zz_invented_PEO · PEO", "zz_invented_Polymer · Polymer"]
    film = next(row for row in range(table.rowCount())
                if table.item(row, 0).text() == "Metal amount at which the film forms")
    assert (table.item(film, 2).text(), table.item(film, 3).text()) == ("0.7", "1.4")
    # first how each result was analysed: a comparison across network families or modes is seen as one
    assert [(table.item(row, 0).text(), table.item(row, 2).text(), table.item(row, 3).text()) for row in range(4)] == \
        [("Metal", "Cu", "Cu"), ("Substrate", "PEO", "Polymer"), ("Model family", "zz_family", "zz_family"),
         ("Mode", "quick", "quick")]
    # the time axis
    dialog.axis_switch.setCurrentIndex(1)
    dialog.axis_switch.activated.emit(1)
    assert dialog.plots.drawn["R_nm"]["zz_invented_PEO · PEO"][0] == [1.5, 3.5, 7.5]
    # Compare… again brings the same dialog to the front
    assert page.open_compare() is dialog
    _close(page)
    assert not dialog.isVisible()


def test_a_renamed_unticked_result_leaves_the_plots_and_export_writes_tables_and_figures(tmp_path):
    root, first, second = _results(tmp_path)
    page = _page(tmp_path, root)
    page.show()
    page.open_client_result(second)
    dialog = page.open_compare()
    QApplication.processEvents()
    item = dialog.scan_list.item(0)
    item.setText("Cu on the block copolymer")
    assert "Cu on the block copolymer" in dialog.plots.drawn["R_nm"]
    dialog.scan_list.item(1).setCheckState(Qt.Unchecked)
    assert list(dialog.plots.drawn["R_nm"]) == ["Cu on the block copolymer"]
    written = dialog.export(tmp_path / "exported")
    assert [path.name for path in written] == ["compare_curves.csv", "compare_growth.csv", "compare.png", "compare.pdf"]
    assert all(path.stat().st_size > 0 for path in written)
    growth = (tmp_path / "exported" / "compare_growth.csv").read_text(encoding="utf-8")
    assert "quantity,unit,Cu on the block copolymer" in growth and "Model family,,zz_family" in growth
    _close(page)


def test_repeated_labels_keep_their_sources_and_mark_extra_times_on_every_output(tmp_path):
    import shutil
    from tests.sputter_client_fixtures import write_at_time
    root, first, _ = _results(tmp_path)
    a = Path(shutil.copytree(first, tmp_path / "Alpha"))
    b = Path(shutil.copytree(first, tmp_path / "Beta"))
    write_at_time(a, 3.0, 8)
    write_at_time(b, 5.0, 8)
    page = _page(tmp_path, tmp_path / "unlisted")
    try:
        page.show()
        assert page.open_client_result(a)
        dialog = page.open_compare()
        assert dialog.add_folder(b)
        names = [s.name for s in dialog.ticked()]
        assert len(names) == 2 and names[0].startswith("Alpha") and names[1].startswith("Beta")
        assert "Extra times excluded" in dialog.warning_label.text()
        assert "3.0" in dialog.warning_label.text() and "5.0" in dialog.warning_label.text()
        assert "overlap" not in dialog.warning_label.text()
        assert "Extra times excluded" in dialog.plots.figure.texts[0].get_text()
        assert dialog.add_folder(a, name="same")
        dialog.scan_list.item(1).setText("Same")
        names = [s.name for s in dialog.ticked()]
        assert len(set(n.casefold() for n in names)) == 2
        assert names == [dialog.scan_list.item(i).text() for i in range(2)]
        assert names == [dialog.growth_table.horizontalHeaderItem(i + 2).text() for i in range(2)]
        assert names == list(dialog.plots.drawn["R_nm"])
        assert names == [t.get_text() for t in dialog.plots.figure.legends[0].get_texts()]
        dialog.scan_list.item(0).setCheckState(Qt.Unchecked)
        assert [s.name for s in dialog.ticked()] == names[1:]
        dialog.scan_list.item(0).setCheckState(Qt.Checked)
        for table in dialog.service.tables(dialog.ticked(), "time"):
            assert all(f"{label}: folder" in table for label in names)
            assert all(f"{label}: excluded 1 on-demand" in table for label in names)
            assert "s: 3.0)" in table and "s: 5.0)" in table
        assert all(len(xs) == 3 for xs, ys in dialog.plots.drawn["R_nm"].values())
        dest = tmp_path / "output"
        assert dialog.export(dest)
        assert "s: 5.0)" in (dest / "compare_growth.csv").read_text(encoding="utf-8")
    finally:
        _close(page)


def test_csv_disambiguates_identical_parent_folders_and_reserved_labels(tmp_path):
    from dataclasses import replace
    from src.gimap.features.sputter.domain.compare import growth_csv
    _, first, _ = _results(tmp_path)
    scan = _compared(first, "one")
    alias = first.parent.name + " · one"
    scans = [scan, scan, replace(scan, name=alias)]
    rows = (line for line in growth_csv(scans).splitlines() if not line.startswith("#"))
    names = next(csv.reader(rows))[2:]
    assert names == [alias + " (2)", alias + " (3)", alias]
    curves = (line for line in compare_csv(scans).splitlines() if not line.startswith("#"))
    assert {row["scan"] for row in csv.DictReader(curves)} == set(names)


def test_add_result_takes_a_folder_outside_the_results_root_and_says_when_it_holds_none(tmp_path, monkeypatch):
    root, first, _second = _results(tmp_path)
    elsewhere = _scan(tmp_path / "elsewhere" / "zz_scan_c-99999999" / "iampred-33333333", rate=0.3, polymer="PS",
                      radius=0.2, film_from=2.0, stamp=time.time())
    page = _page(tmp_path, root)
    page.show()
    page.open_client_result(first)
    dialog = page.open_compare()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args, **kwargs: str(elsewhere))
    dialog.add_button.click()
    assert dialog.scan_list.count() == 3 and "zz_invented_PS · PS" in [scan.name for scan in dialog.ticked()]
    empty = tmp_path / "empty"
    empty.mkdir()
    assert not dialog.add_folder(empty)
    assert dialog.scan_list.item(dialog.scan_list.count() - 1).checkState() == Qt.Unchecked
    _close(page)


def test_compare_in_chinese(tmp_path):
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language

    root, first, _second = _results(tmp_path)
    page = _page(tmp_path, root)
    page.show()
    page.open_client_result(first)
    dialog = page.open_compare()
    try:
        apply_language("zh", roots=(page, dialog))
        QApplication.processEvents()
        assert dialog.windowTitle() == "比较扫描" and dialog.tabs.tabText(1) == "生长"
        assert page.compare_button.text() == "比较…"
        assert dialog.growth_table.horizontalHeaderItem(0).text() == "量"
        rows = [dialog.growth_table.item(row, 0).text() for row in range(dialog.growth_table.rowCount())]
        assert "成膜时的金属量" in rows and "连续膜开始于（金属量，nm）" in rows and rows[:4] == ["金属", "基底", "模型族", "模式"]
        titles = [ax.get_title() for ax in dialog.plots.figure.axes if ax.get_visible()]
        assert "半径 R (nm)" in titles and "膜厚（条纹） (nm)" in titles
    finally:
        apply_language(DEFAULT_LANGUAGE, roots=(page, dialog))
    _close(page)


def test_old_result_cannot_shift_the_deposition_clock_or_duplicate_readings(tmp_path):
    from PyQt5.QtCore import QMimeData, QPoint, QPointF, QUrl
    from PyQt5.QtGui import QDragEnterEvent, QDropEvent
    root, first, second = _results(tmp_path)
    main = second / "main/main.json"
    doc = json.loads(main.read_text(encoding="utf-8"))
    for window in doc["windows"]:
        window.pop("t_rel")
    main.write_text(json.dumps(doc), encoding="utf-8")
    (second / "report.csv").write_text(_report([(2., .4, 1., "reading", .2), (2., .4, 2., "reading", .4)]), encoding="utf-8")
    page = _page(tmp_path, tmp_path / "empty")
    page.show()
    try:
        dialog = page.open_compare()
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(d)) for d in (first, second)])
        QApplication.sendEvent(dialog, QDragEnterEvent(QPoint(50, 90), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
        QApplication.sendEvent(dialog, QDropEvent(QPointF(50, 90), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
        assert dialog.scan_list.count() == 2
        dialog.add_folder(second)
        assert dialog.scan_list.count() == 2
        dialog.scan_list.item(1).setText("Second")
        a, b = dialog.ticked()
        assert "Second" in dialog.warning_label.text() and "readings omitted" in dialog.warning_label.text()
        assert not b.readings and not series(b, "R_nm", "time")[0]
        assert series(b, "R_nm")[0] == [.4, .8, 1.6]
        assert "Second" in dialog.plots.drawn["R_nm"]
        dialog.axis_switch.setCurrentIndex(1)
        dialog.axis_switch.activated.emit(1)
        assert "deposition" in dialog.warning_label.text()
        assert list(dialog.plots.drawn["R_nm"]) == [a.name]
        assert [x.get_text() for x in dialog.plots.figure.legends[0].texts] == [a.name]
        curves_text, growth = dialog.service.tables([a,b], "time")
        assert "Second" in growth and "readings omitted" in growth
        assert "time curves omitted" in curves_text
        assert "Second," not in [line.split(",")[0] + "," for line in curves_text.splitlines() if not line.startswith("#")]
        dialog.scan_list.item(0).setCheckState(Qt.Unchecked)
        assert not dialog.plots.drawn and dialog.empty_label.isVisible()
        assert not dialog.export_button.isEnabled()
        dialog.axis_switch.setCurrentIndex(0)
        dialog.axis_switch.activated.emit(0)
        assert "Second" in dialog.plots.drawn["R_nm"] and dialog.export_button.isEnabled()
        assert not dialog.plots.drawn.get("d_film_nm")
    finally:
        _close(page)


def test_partial_or_inconsistent_clock_cannot_mix_time_origins(tmp_path):
    from dataclasses import replace
    _, folder, _ = _results(tmp_path)
    scan = _compared(folder)
    a, b, c = scan.result.windows
    for bad in [None, b.since_onset_s + 2.]:
        result = replace(scan.result, windows=(a, replace(b, since_onset_s=bad), c))
        changed = replace(scan, result=result)
        assert not series(changed, "R_nm", "time")[0]
        assert not series(changed, "d_film_nm", "time")[0]
        assert series(changed, "R_nm") == series(scan, "R_nm")
    assert series(scan, "d_film_nm", "time") == ([3.5], [.8])


def test_exporting_writes_into_the_chosen_folder_and_a_failure_is_said(tmp_path, monkeypatch):
    root, first, second = _results(tmp_path)
    page = _page(tmp_path, root)
    page.show()
    try:
        dialog = page.open_compare()
        dest = tmp_path / "both"
        files = dialog.export(dest)
        assert len(files) == 4 and {p.parent for p in files} == {dest}
        assert "Nominal deposit (nm)" in files[0].read_text(encoding="utf-8")
        dialog.axis_switch.setCurrentIndex(1)
        dialog.axis_switch.activated.emit(1)
        again = dialog.export(dest)
        assert [p.name for p in again] == [p.name for p in files] and {p.parent for p in again} == {dest}
        assert "Time since the onset" in again[0].read_text(encoding="utf-8")
        assert not [p for p in dest.iterdir() if p.is_dir()]
        said = []
        monkeypatch.setattr("src.gimap.features.sputter.presentation.compare_dialog.show_toast",
                            lambda _parent, words, **kw: said.append((words, kw.get("level"))))

        def fail(path):
            raise OSError("no space")
        monkeypatch.setattr(dialog.plots, "save", fail)
        assert dialog.export(dest) == []
        assert said and said[-1][1] == "error" and "no space" in said[-1][0]
    finally:
        _close(page)

