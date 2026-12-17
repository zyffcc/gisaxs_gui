"""The Sputter page after the earlier method went: Details ▸ Windows, Report and Log about the result shown, the unit of
the deposition rate (with the question about an unusual rate and the nominal thickness at the last frame), the joint
fit of the whole scan as a solution, and the memory of an older page read without harm.

Offline, with a fake of the package's process and invented results (``tests/sputter_client_fixtures.py``).
"""

from __future__ import annotations

import json
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src.gimap.app.presentation.question_box import QuestionBox
from src.gimap.integrations.state import InMemoryUserPreferencesRepository
from tests.sputter_client_fixtures import FakeClientRunner, entry, window, write_result
from tests.sputter_fixtures import scan_folder
from tests.test_sputter_main_screen import _close, _fill, _page, _settle


@pytest.fixture(autouse=True)
def _no_package_of_this_computer(monkeypatch):
    monkeypatch.delenv("GIMAP_SPUTTER_CLIENT", raising=False)


def _cells(table) -> list:
    return [[table.item(row, column).text() for column in range(table.columnCount())] for row in range(table.rowCount())]


def _headers(table) -> list:
    return [table.horizontalHeaderItem(column).text() for column in range(table.columnCount())]


# -- Details ▸ Windows, Report and Log ------------------------------------------------------------------------------


def test_details_shows_the_windows_the_report_and_the_logs_of_the_result_shown(tmp_path):
    page = _page(tmp_path)
    page.show()
    page.show_details(True)
    assert [page.tabs.tabText(index) for index in range(page.tabs.count())] == ["Windows", "Growth Process", "Report",
                                                                                "Logs", "Steps"]
    for tab in (page.tab_windows, page.tab_process, page.tab_report, page.tab_log, page.tab_steps):  # no result: one line says what to do
        assert tab.currentIndex() == 0 and tab.widget(0).text() == "Analyze a scan or open a result"
    out = write_result(tmp_path / "out")
    (out / "REPORT.md").write_text("# An invented report\n\nThe *invented* summary.\n", encoding="utf-8")
    (out / "analyze_predict.log").write_text("an invented line of the network\n", encoding="utf-8")
    (out / "analyze_intake.log").write_text("an invented line of the import\n", encoding="utf-8")
    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    analysis.update(families_tried={"zz_family": 4.4, "zz_other_family": 6.25},
                    mask={"file": "zz_mask.npy", "automatic": False})
    (out / "analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    page.open_client_result(out)
    page.show_details(True)
    for tab in (page.tab_windows, page.tab_report, page.tab_log):
        assert tab.currentIndex() == 1
    # Windows: one row per window, the solution the main screen shows (its tiles only), with copy
    table = page.windows_table
    assert _headers(table) == ["Time in the scan (s)", "Since deposition onset (s)", "Nominal thickness (nm)", "Radius R (nm)", "Height H (nm)",
                               "Distance D (nm)", "Gap (nm)", "Size distribution width", "Coverage", "Fit deviation",
                               "Solution"]
    rows = _cells(table)
    assert rows[0] == ["2", "1.5", "0.4", "1.5", "2.25", "6", "3", "0.21", "0.3", "4.4", "Candidate 2"]
    assert rows[2][0] == "6" and rows[2][-1] == "no solution: no frames in this time window" and rows[2][1] == "" and rows[2][3] == ""
    assert rows[3][4] == ""  # a solution without a height
    page.entry_control.button(3).click()  # the refined solution on the main screen: the row follows
    assert _cells(table)[0][-1] == "Refined" and _cells(table)[0][-2] == "2.1"
    # Report: the facts of analysis.json above the report
    facts = page.report_facts.text()
    assert "Network used: zz_family" in facts and "Mode: quick" in facts and "Run time: 4 s" in facts
    assert "Networks tried (fit deviation): zz_family (4.4), zz_other_family (6.25)" in facts
    assert "Pixel mask: zz_mask.npy." in facts
    assert page.report_view.toPlainText().startswith("An invented report") and "invented" in page.report_view.toPlainText()
    # Log: every analyze_*.log, the steps' order first
    names = [page.log_choice.itemText(index) for index in range(page.log_choice.count())]
    assert names == ["analyze_intake.log", "analyze_predict.log"]
    assert page.log_view.toPlainText() == "an invented line of the import\n"
    page.log_choice.setCurrentIndex(1)
    assert page.log_view.toPlainText() == "an invented line of the network\n"
    page.show_client_result(None)
    assert page.tab_windows.currentIndex() == 0 and page.windows_table.rowCount() == 0
    _close(page)


def test_report_and_readings_follow_the_copy_not_the_original_location(tmp_path):
    import shutil
    from src.gimap.features.sputter.infrastructure import ClientFolderReader

    original = write_result(tmp_path / "source")
    meta = json.loads((original / "analysis.json").read_text(encoding="utf-8"))
    meta["files"]["report_csv"] = str(original / "report.csv")
    (original / "analysis.json").write_text(json.dumps(meta), encoding="utf-8")
    (original / "report.csv").write_text("t,fit_grade\n2,good\n", encoding="utf-8")
    copy = shutil.copytree(original, tmp_path / "copy")
    (copy / "REPORT.md").write_text("# A separate copy", encoding="utf-8")
    (copy / "report.csv").write_text("t,fit_grade\n2,poor\n4,fair\n8,poor\n", encoding="utf-8")
    reader = ClientFolderReader()
    result = reader.read(copy)
    assert result.file("report_md") == copy / "REPORT.md"
    assert result.file("report_csv") == copy / "report.csv"
    assert reader.texts(result).report == "# A separate copy"
    (copy / "report.csv").unlink()
    (copy / "REPORT.md").unlink()
    assert result.file("report_md") is None and result.file("report_csv") is None
    assert not reader.texts(result).report


def test_no_fit_count_is_inferred_from_partial_duplicate_or_unrecognised_report_rows(tmp_path):
    from src.gimap.features.sputter.application.client import ResultTexts
    from src.gimap.features.sputter.infrastructure import ClientFolderReader

    result = ClientFolderReader().read(write_result(tmp_path / "out"))
    for rows in ("", "2,poor", "2,poor\n4,fair\n8,unknown", "2,poor\n2,poor\n4,good\n8,fair",
                 "2,poor\n4,good\n6,poor", "t,poor"):
        assert ResultTexts(report_table="t,fit_grade\n" + rows).original_fit_counts(result) is None


def test_report_marks_manual_choices_and_original_fit_assessment(tmp_path):
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language

    out = write_result(tmp_path / "out")
    meta = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    meta["files"]["report_csv"] = str(out / "report.csv")
    (out / "analysis.json").write_text(json.dumps(meta), encoding="utf-8")
    (out / "report.csv").write_text("t,fit_grade\n2,poor\n4,fair\n8,poor\n", encoding="utf-8")
    (out / "analyze_predict.log").write_text(
        "WARNING: forward-model code changed since training: candidates are rendered with the current code",
        encoding="utf-8")
    page = _page(tmp_path)
    try:
        page.show()
        page.open_client_result(out)
        assert "2 of 3" in page.report_context.text()
        assert "since training" in page.report_context.text()
        original = page.report_view.toPlainText()
        page.select_entry("refined")
        assert "Manual changes: 1" in page.report_context.text()
        assert "Original Report" in page.report_button.text()
        assert page.report_view.toPlainText() == original and _cells(page.windows_table)[0][-1] == "Refined"
        apply_language("zh", roots=(page,))
        page.refresh_language()
        assert "已改选 1" in page.report_context.text() and "3 个" in page.report_context.text()
        assert "原始报告" in page.report_button.text()
        page._back_to_default()
        assert "已改选" not in page.report_context.text()
        assert page.report_button.text() == "打开报告"
        page.show_client_result(None)
        assert page.report_context.isHidden() and not page.report_context.text()
    finally:
        apply_language(DEFAULT_LANGUAGE, roots=(page,))
        page.refresh_language()
        _close(page)


def test_a_result_without_report_and_logs_says_so(tmp_path):
    page = _page(tmp_path)
    page.open_client_result(write_result(tmp_path / "out", report=False))
    assert page.report_view.toPlainText() == "This result has no report (REPORT.md)."
    assert page.log_view.toPlainText() == "This result has no log files." and not page.log_choice.isVisibleTo(page)
    _close(page)


def test_the_windows_table_can_be_copied(tmp_path):
    from src.gimap.app.presentation.components.table_copy import copy_rows

    page = _page(tmp_path)
    page.open_client_result(write_result(tmp_path / "out"))
    page.windows_table.selectRow(0)
    lines = copy_rows(page.windows_table).splitlines()
    assert lines[0].split("\t")[:4] == ["Time in the scan (s)", "Since deposition onset (s)", "Nominal thickness (nm)", "Radius R (nm)"]
    assert lines[1].split("\t")[:4] == ["2", "1.5", "0.4", "1.5"] and len(lines) == 2
    _close(page)


def test_the_tabs_speak_chinese(tmp_path):
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language

    page = _page(tmp_path)
    page.show()
    page.open_client_result(write_result(tmp_path / "out"))
    try:
        apply_language("zh", roots=(page,))
        page.refresh_language()
        assert [page.tabs.tabText(index) for index in range(4)] == ["时间窗", "生长过程", "报告", "日志"]
        assert _headers(page.windows_table)[-2:] == ["拟合偏差", "解"]
        assert _cells(page.windows_table)[0][-1] == "候选 2"
        assert "所用网络：zz_family" in page.report_facts.text() and "运行时间：4 s" in page.report_facts.text()
    finally:
        apply_language(DEFAULT_LANGUAGE, roots=(page,))
        page.refresh_language()
    assert _headers(page.windows_table)[-1] == "Solution"
    _close(page)


# -- the joint fit of the whole scan --------------------------------------------------------------------------------


def test_the_joint_fit_of_the_whole_scan_is_shown_first_and_named(tmp_path):
    windows = [window(t, [entry("candidate 1", 3.0, 1.0 + t, rank=1, weight=0.8),
                          entry("candidate 2", 5.0, 1.5 + t, rank=2, weight=0.2),
                          entry("refined", 2.5, 1.1 + t, kind="refined"),
                          entry("joint", 2.8, 1.2 + t, kind="joint")],
                   pick="refined", smooth="joint")
               for t in (2.0, 4.0)]
    page = _page(tmp_path)
    page.show()
    assert page.open_client_result(write_result(tmp_path / "out", windows=windows))
    first = page.client_result.windows[0]
    joint = first.entry("joint")
    assert (joint.kind, joint.weight, joint.rank) == ("joint", None, None)
    assert page.client_entry_label() == "joint" and page.entry_control.currentData() == "joint"
    names = [page.entry_control.itemText(index) for index in range(page.entry_control.count())]
    assert names == ["Candidate 1 · 3", "Candidate 2 · 5", "Refined · 2.5", "Joint fit (whole scan) · 2.8"]
    assert page.entry_control.button(3).toolTip() == "Joint fit (whole scan): fit deviation 2.8"  # no network weight
    assert page.patterns.titles[1] == "Model image: Joint fit (whole scan)"
    assert page.tile_values["R_nm"].text() == "3.2" and _cells(page.windows_table)[0][-1] == "Joint fit (whole scan)"
    page.entry_control.button(2).click()
    assert page.default_button.isVisible()  # the joint fit is the default: going back to it
    page.default_button.click()
    assert page.client_entry_label() == "joint"
    from src.gimap.app.presentation.i18n import translate

    assert translate("Joint fit (whole scan)", "zh") == "联合精修解"
    _close(page)


def test_a_preliminary_result_replaces_the_live_view_until_the_final_one(tmp_path):
    from src.gimap.features.sputter.application import LiveEvent

    page = _page(tmp_path)
    page.show()
    out = write_result(tmp_path / "out")
    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    (out / "analysis.json").write_text(json.dumps(dict(analysis, status="preliminary")), encoding="utf-8")
    page._client_event(LiveEvent(kind="preliminary", step="predict", fields={"folder": str(out)}))
    assert page.client_result is not None and page.result_stack.currentIndex() == 1
    assert page.result_note.text() == ("network result: the joint fit of the whole scan is running and replaces it when "
                                       "it is done")
    assert not page.result_note.isHidden() and page.result_note.property("gimapRole") == "info"
    page._client_event(LiveEvent(kind="preliminary", step="predict", fields={"folder": str(tmp_path / "zz_none")}))
    assert page.client_result is not None  # a folder without a result leaves what is shown
    _close(page)


def test_a_result_whose_joint_fit_did_not_finish_says_so(tmp_path):
    page = _page(tmp_path)
    page.show()
    out = write_result(tmp_path / "out")
    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    (out / "analysis.json").write_text(json.dumps(dict(analysis, joint_fit={"done": False, "workers": 2, "iterations": 6})),
                                       encoding="utf-8")
    assert page.open_client_result(out)
    assert page.client_result.joint_failed
    assert "the joint fit of the whole scan did not finish" in page.result_note.text()
    assert page.result_note.property("gimapRole") == "warning" and not page.result_note.isHidden()
    assert "did not finish" not in page.result_name.text()  # the name stays one short line
    good = write_result(tmp_path / "good")
    assert page.open_client_result(good)
    assert not page.client_result.joint_failed and page.result_note.isHidden()
    _close(page)


def test_a_result_reminds_of_a_deposition_that_seems_to_have_stopped(tmp_path):
    """analysis.json stop_hint (no duration given, the lateral scale stops growing and the later windows fit worse): the
    line under the window selector says when, in the warning role, and its tooltip why; hint false or a broken record
    says nothing."""
    page = _page(tmp_path)
    page.show()
    out = write_result(tmp_path / "out")
    analysis = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    hint = {"hint": True, "checked": True, "slope": 0.02, "t_stop_s": 12.5, "h_stop_nm": 3.1, "dev_before": 4.0,
            "dev_after": 21.5}
    (out / "analysis.json").write_text(json.dumps(dict(analysis, stop_hint=hint)), encoding="utf-8")
    assert page.open_client_result(out)
    shown = page.client_result.stop_hint
    assert (shown.time_s, shown.nominal_nm, shown.deviation_before, shown.deviation_after) == (12.5, 3.1, 4.0, 21.5)
    assert page.result_note.text() == ("the deposition may have stopped about 12 s after its start (3.1 nm): if it did, "
                                       "enter Deposition duration and analyse again")
    assert page.result_note.property("gimapRole") == "warning" and not page.result_note.isHidden()
    assert "median fit deviation 21.5, before 4.0" in page.result_note.toolTip()
    assert "may have stopped" not in page.result_name.text()
    for record in ({**hint, "hint": False}, {**hint, "t_stop_s": None}, {**hint, "t_stop_s": -1.0}, "hint"):
        other = write_result(tmp_path / f"other_{len(str(record))}")
        (other / "analysis.json").write_text(json.dumps(dict(analysis, stop_hint=record)), encoding="utf-8")
        assert page.open_client_result(other)
        assert page.client_result.stop_hint is None and page.result_note.isHidden()
    _close(page)


# -- the deposition rate and its unit -----------------------------------------------------------------------------------


def test_the_rate_is_taken_in_angstrom_per_second_unless_nm_per_second_is_chosen(tmp_path):
    runner = FakeClientRunner()
    preferences = InMemoryUserPreferencesRepository()
    page = _page(tmp_path, client=runner, preferences=preferences)
    assert page.rate_unit.currentData() == "A/s" and page.rate_unit.currentText() == "Å/s"  # what a QCM shows
    scan = scan_folder(tmp_path, "zz_invented_a")
    _fill(page, scan, rate="2.2", unit="A/s")
    page.analyze()
    _settle(lambda: not page.analyzing())
    assert runner.requests[0].rate_nm_s == 0.22  # carried as nm/s, without a rounding tail
    other = scan_folder(tmp_path, "zz_invented_b")
    _fill(page, other, rate="0.3", unit="nm/s")
    page.analyze()
    _settle(lambda: not page.analyzing())
    assert runner.requests[1].rate_nm_s == 0.3
    # each folder gets its own unit back with its rate; a new page starts with the unit used last
    page.set_scan_folder(scan)
    _settle(lambda: page.header_ready())
    assert (page.sample_rate.text(), page.rate_unit.currentData()) == ("2.2", "A/s")
    _close(page)
    fresh = _page(tmp_path, preferences=preferences)
    assert fresh.rate_unit.currentData() == "nm/s"
    _close(fresh)


def test_a_rate_an_older_page_remembered_is_in_nm_per_second(tmp_path):
    scan = scan_folder(tmp_path)
    from src.gimap.features.sputter.application import folder_key

    preferences = InMemoryUserPreferencesRepository(
        {"sputter_page": {"client_folders": {folder_key(scan): {"substrate": "PS", "rate": 0.25, "qcm": False}}}})
    page = _page(tmp_path, preferences=preferences)
    page.set_scan_folder(scan)
    _settle(lambda: page.header_ready())
    assert (page.sample_rate.text(), page.rate_unit.currentData()) == ("0.25", "nm/s")
    # a project of an older page, too
    state = page.project_state()
    state["client"].pop("unit")
    state["client"]["fields"]["sample_rate"] = "0.4"
    other = _page(tmp_path / "other")
    other.apply_project_state(state)
    assert (other.sample_rate.text(), other.rate_unit.currentData()) == ("0.4", "nm/s")
    _close(page)
    _close(other)


@pytest.mark.parametrize("rate, unit, qcm, asked", [("2.2", "nm/s", False, True), ("2.2", "A/s", False, False),
                                                     ("0.04", "A/s", False, True), ("1.5", "nm/s", True, False),
                                                     ("1.8", "nm/s", True, True)])
def test_an_unusual_rate_at_the_sample_asks_whether_its_unit_is_right(tmp_path, monkeypatch, rate, unit, qcm, asked):
    """Above 1 nm/s or below 0.005 nm/s at the sample (a QCM reading times 0.6): Analyze Anyway or Cancel."""
    said, answer = [], {"button": "Cancel"}

    def exec_(box):
        said.append((box.windowTitle(), box.text()))
        wanted = next(button for button in box.buttons() if answer["button"] in button.text())
        wanted.click()
        return 0

    monkeypatch.setattr(QuestionBox, "exec_", exec_)  # a QuestionBox: a QMessageBox dies offscreen
    runner = FakeClientRunner()
    page = _page(tmp_path, client=runner)
    _fill(page, scan_folder(tmp_path), rate=rate, unit=unit)
    page.qcm_check.setChecked(qcm)
    page.analyze()
    _settle(lambda: not page.analyzing())
    if not asked:
        assert said == [] and len(runner.requests) == 1
        _close(page)
        return
    title = "Check the Deposition Rate"
    assert len(said) == 1 and said[0][0] == title and runner.requests == []  # cancelled
    if (rate, unit, qcm) == ("2.2", "nm/s", False):
        assert said[0][1] == ("This rate is unusual for sputtering (2.2 nm/s = 22 Å/s at the sample). Is the unit "
                              "right?")
    answer["button"] = "Analyze Anyway"
    page.analyze()
    _settle(lambda: not page.analyzing())
    assert len(said) == 2 and len(runner.requests) == 1
    _close(page)


def test_the_scan_line_says_the_nominal_thickness_at_the_last_frame(tmp_path):
    """3 invented frames every 0.04 s: 0.12 s of deposition from the first frame."""
    page = _page(tmp_path)
    _fill(page, scan_folder(tmp_path), rate="5", unit="A/s")
    assert page.scan_summary.text().endswith(" · ≈ 0.06 nm deposited at the last frame (0.5 nm/s at the sample)")
    page.qcm_check.setChecked(True)
    assert "≈ 0.036 nm deposited at the last frame (0.3 nm/s at the sample)" in page.scan_summary.text()
    page.onset.setText("0.04")
    page.duration.setText("0.05")
    assert "≈ 0.015 nm deposited" in page.scan_summary.text()
    page.sample_rate.setText("")
    assert "deposited" not in page.scan_summary.text() and "3 frames" in page.scan_summary.text()
    _close(page)


# -- what an older page left ----------------------------------------------------------------------------------------------


OLDER_MEMORY = {"sputter_page": {
    "last_result": "C:/invented/zz_old_result", "python": "C:/invented/python.exe", "advanced_open": True,
    "results_root": "", "last": {"energy_kind": "energy", "energy": 9.5, "sdd": 1234.0, "alpha": 0.3, "metal": "Au",
                                 "polymer": "PS", "window": 0.5, "mask": ""},
    "folders": {"c:\\invented\\zz_scan": {"rate": 0.2, "t0": 1.0, "t_end": 8.0, "polymer": "PS", "sdd": 1234.0}}}}
"""The memory of the page with the earlier method (Predict): its result folder, its polymer, time window and rate."""


def test_the_memory_of_an_older_page_opens_and_its_predict_values_are_dropped(tmp_path):
    preferences = InMemoryUserPreferencesRepository(json.loads(json.dumps(OLDER_MEMORY)))
    runner = FakeClientRunner()
    page = _page(tmp_path, client=runner, preferences=preferences)
    page.show()
    assert page.client_result is None and page.sample_metal.currentData() == "Au" and page.sdd.text() == "1234"
    assert page.options_section.is_expanded()
    _fill(page, scan_folder(tmp_path))
    page.analyze()
    _settle(lambda: not page.analyzing())
    stored = preferences.get("sputter_page")
    assert "last_result" not in stored and "python" not in stored and len(runner.requests) == 1
    _close(page)


def test_an_older_project_opens_without_its_earlier_result(tmp_path):
    page = _page(tmp_path)
    older = {"fields": {"energy_value": "9", "sdd": "1000", "alpha": "0.3", "beam_col": "", "beam_row": "",
                        "roll": "", "rate": "0.2", "t0": "", "t_end": ""},
             "energy_kind": "energy", "metal": "Cu", "polymer": "PS", "window": 0.5, "scan_folder": "",
             "result_folder": str(tmp_path / "zz_no_such_result"), "variant": "physical", "log_scale": True}
    assert page.apply_project_state(older) == []
    assert page.sdd.text() == "1000" and page.sample_metal.currentData() == "Cu" and page.client_result is None
    _close(page)


def test_poor_window_is_identified_beside_values_without_grading_a_new_choice(tmp_path):
    out = write_result(tmp_path / "out")
    meta = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    meta["files"]["report_csv"] = str(out / "report.csv")
    (out / "analysis.json").write_text(json.dumps(meta), encoding="utf-8")
    (out / "report.csv").write_text("t,fit_grade\n4,good\n2,poor\n8,poor\n", encoding="utf-8")
    page = _page(tmp_path)
    try:
        page.show()
        page.open_client_result(out)
        label = page.window_report_note
        assert label.isVisibleTo(page.client_view) and "poor fit" in label.text()
        assert "not reassessed" not in label.text()
        page.select_entry("refined")
        assert "poor fit" in label.text() and "not reassessed" in label.text()
        page.window_slider.setValue(1)
        assert not label.text() and label.isHidden()
        page.window_slider.setValue(2)
        assert not label.text() and label.isHidden()
        page.window_slider.setValue(3)
        assert "poor fit" in label.text() and "not reassessed" not in label.text()
        page.show_client_result(None)
        assert not label.text() and label.isHidden()
    finally:
        _close(page)


@pytest.mark.parametrize("times", [(2, 4, 2), (2, 4, 8.00001)])
def test_unmatched_report_is_said_once_in_the_report_tab(tmp_path, times):
    out = write_result(tmp_path / "out")
    meta = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    meta["files"]["report_csv"] = str(out / "report.csv")
    (out / "analysis.json").write_text(json.dumps(meta), encoding="utf-8")
    (out / "report.csv").write_text("t,stage,stage_source,fit_grade\n"
                                    + "".join(f"{t},{name},amount,poor\n" for t, name in
                                              zip(times, ["nucleation", "islands", "film"])), encoding="utf-8")
    page = _page(tmp_path)
    try:
        page.show()
        assert page.open_client_result(out)
        for i in (0, 3):
            page.window_slider.setValue(i)
            assert "cannot match" not in page.window_report_note.text()
            assert "cannot match" in page.report_context.text()
        page.open_client_result(write_result(tmp_path / "other"))
        assert not page.window_report_note.text() and not page.report_context.text()
    finally:
        _close(page)


def test_only_the_package_warning_says_the_forward_model_changed():
    from src.gimap.features.sputter.application.client import ResultTexts

    note = ("forward-model code changed since training; the current code reproduces every reference fit "
            "(check max rel dev5 difference 1.0e-09): treated as equivalent")
    assert not ResultTexts(logs=(("analyze_predict.log", "x\n" + note + "\n"),)).model_changed()
    warning = "WARNING: forward-model code changed since training: candidates are rendered with the current code"
    assert ResultTexts(logs=(("analyze_predict.log", "x\n" + warning + "\n"),)).model_changed()
