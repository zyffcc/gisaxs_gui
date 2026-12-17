"""On-demand time is in the scan clock. It must not be mistaken for an existing measurement."""

from tests.sputter_client_fixtures import FakeClientRunner, write_result
from tests.test_sputter_at_time import _close, _page


def test_selecting_a_window_updates_the_time_and_visiting_an_existing_time_does_not_run_the_model(tmp_path):
    runner = FakeClientRunner()
    page = _page(tmp_path, runner)
    try:
        page.show()
        assert page.open_client_result(write_result(tmp_path / "out"))
        page.window_slider.setValue(3)
        assert page.at_time_value.value() == 8.
        page.at_time_value.setValue(4.)
        assert "Show" in page.at_time_button.text() and "recalcul" in page.at_time_note.full_text()
        page.at_time_button.click()
        assert page.client_window().time_s == 4.
        assert not getattr(runner, "time_requests", [])
        page.at_time_value.setValue(5.)
        assert "Analyze" in page.at_time_button.text()
        page.refresh_language()
        assert page.at_time_row.isVisibleTo(page)
        assert page.at_time_value.value() == 5.
        assert "4 s" in page.at_time_note.full_text()
        page.at_time_button.click()
        page.tasks.wait(10)
        page.tasks.wait(10)
        assert page.client_window().time_s == 5.
        page.select_window(0)
        assert "fit deviation" not in page.at_time_note.full_text()
        page.at_time_value.setValue(5.)
        page.at_time_button.click()
        assert len(runner.time_requests) == 2 and page.client_window().time_s == 5.
        assert page.open_client_result(write_result(tmp_path / "new"))
        assert page.at_time_value.value() == 2.
        assert "fit deviation" not in page.at_time_note.full_text()
    finally:
        _close(page)


def test_stop_after_interpolation_cannot_accept_a_late_refined_result(tmp_path, monkeypatch):
    page = _page(tmp_path)
    pending = []
    try:
        page.show()
        assert page.open_client_result(write_result(tmp_path / "scan"))
        monkeypatch.setattr(page.tasks, "submit", lambda key, fn, **cb: pending.append((fn, cb)))
        page.at_time_value.setValue(3.)
        page.at_time_button.click()
        assert page.running() and not page.analyze_button.isEnabled()
        assert page.at_time_stop_button.isVisibleTo(page)
        status = page.analyze_status
        assert status.progress_bar.maximum() == 0 and status.cancel_button.isEnabled()
        assert "Interpolating" in status.message_label.text() and not page.export_button.isEnabled()
        fn, cb = pending.pop()
        cb["on_done"](fn())
        assert page.client_window().chosen_label() == "interpolated"
        fn, cb = pending.pop()
        page.refresh_language()
        assert "Refining" in status.message_label.text() and "3 s" in status.message_label.text()
        assert status.progress_bar.maximum() == 0 and not page.export_button.isEnabled()
        page.analyse_time()
        assert len(pending) == 0
        late = fn()
        status.cancel_button.click()
        assert "Stopping" in status.message_label.text() and not page.at_time_stop_button.isEnabled()
        cb["on_done"](late)
        assert status.progress_bar.maximum() > 0 and not status.cancel_button.isEnabled()
        assert status.state_label.property("gimapJobState") == "cancelled"
        assert not page.running() and page.analyze_button.isEnabled()
        assert page.client_window().chosen_label() == "interpolated"
        assert "stopped" in page.at_time_note.full_text().lower()
        assert "refined to" not in page.at_time_note.full_text()
    finally:
        _close(page)


def test_returning_to_the_same_folder_is_still_a_new_result(tmp_path, monkeypatch):
    page = _page(tmp_path)
    pending = []
    try:
        folder = write_result(tmp_path / "one")
        page.show()
        assert page.open_client_result(folder)
        monkeypatch.setattr(page.tasks, "submit", lambda key, fn, **cb: pending.append((fn, cb)))
        page.at_time_value.setValue(3.)
        page.at_time_button.click()
        fn, cb = pending.pop()
        late = fn()
        assert page.open_client_result(write_result(tmp_path / "two"))
        assert page.open_client_result(folder)
        page.select_window(len(page.client_result.windows) - 1)
        cb["on_done"](late)
        assert not pending and not page.running()
        assert page.client_window().time_s == 8. and page.at_time_value.value() == 8.
        assert "refining" not in page.at_time_note.full_text()
    finally:
        _close(page)

def test_a_successful_process_without_requested_solution_is_not_a_completed_refinement(tmp_path, monkeypatch):
    page = _page(tmp_path)
    pending = []
    try:
        page.show()
        assert page.open_client_result(write_result(tmp_path / "scan"))
        monkeypatch.setattr(page.tasks, "submit", lambda key, fn, **cb: pending.append((fn, cb)))
        page.at_time_value.setValue(3.)
        page.at_time_button.click()
        fn, cb = pending.pop()
        cb["on_done"](fn())
        _, cb = pending.pop()
        cb["on_done"](page.client_result)
        assert not page.running() and "No matching" in page.at_time_note.full_text()
        assert page.client_window().chosen_label() == "interpolated"
        status = page.analyze_status
        assert status.state_label.property("gimapJobState") == "failed"
        assert "Refine" in page.at_time_button.text()
        page.at_time_button.click()
        fn, cb = pending.pop()
        cb["on_done"](fn())
        assert not pending and page.client_window().chosen_label() == "refined"
        assert "Repeat fits can differ" in page.window_report_note.text()
        assert status.state_label.property("gimapJobState") == "succeeded"
        assert status.progress_bar.value() == status.progress_bar.maximum() > 0
        assert page.export_button.isEnabled()
    finally:
        _close(page)


def test_all_time_messages_have_a_chinese_translation():
    from src.gimap.app.presentation.i18n.zh import ZH
    from src.gimap.features.sputter.presentation.at_time_panel import AT_TIME_TEXTS
    from src.gimap.features.sputter.presentation.views.sputter_main_view import AT_TIME_CAPTION, AT_TIME_TIP

    for template in (*AT_TIME_TEXTS, AT_TIME_CAPTION, AT_TIME_TIP):
        assert template in ZH


def test_extra_times_go_into_on_demand_csv_and_a_stopped_refinement_is_marked_incomplete(tmp_path):
    import csv
    import hashlib
    from tests.sputter_client_fixtures import write_at_time
    from src.gimap.features.sputter.infrastructure import ClientFolderReader
    from src.gimap.features.sputter.infrastructure.window_export import INCOMPLETE, write_on_demand

    folder = write_result(tmp_path / "input")
    write_at_time(folder, 3.0, 8)
    write_at_time(folder, 5.0, 0)  # the refinement was stopped: only the interpolation is saved
    result = ClientFolderReader().read(folder)
    dest = tmp_path / "export"
    dest.mkdir()
    (dest / "solution.csv").write_text("written by the package", encoding="utf-8")
    (dest / "on_demand.csv").write_text("an earlier export", encoding="utf-8")
    target = write_on_demand(dest, result, [{"t": 2., "label": "refined"}, {"t": 3., "label": "interpolated"},
                                            {"t": 5., "label": "interpolated"}])
    assert target == dest / "on_demand.csv"
    assert (dest / "solution.csv").read_text(encoding="utf-8") == "written by the package"
    with target.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(float(r["t_s"]), r["solution"], r["shown"]) for r in rows] == [
        (3., "interpolated", "yes"), (3., "refined", ""), (5., "interpolated", "yes")]
    assert [r["window_status"] for r in rows] == ["refined", "refined", INCOMPLETE]
    assert float(rows[1]["R_nm"]) == 2.6
    assert {r["main_sha256"] for r in rows} == {hashlib.sha256((folder / "main/main.json").read_bytes()).hexdigest()}
    assert {r["at_time_sha256"] for r in rows} == {
        hashlib.sha256((folder / "main/at_time.json").read_bytes()).hexdigest()}
    plain = ClientFolderReader().read(write_result(tmp_path / "plain"))
    assert write_on_demand(dest, plain, []) is None
    assert not target.exists() and (dest / "solution.csv").exists()


def test_export_of_a_stopped_extra_time_says_it_is_incomplete(tmp_path, monkeypatch):
    from tests.sputter_client_fixtures import write_at_time

    folder = write_result(tmp_path / "scan")
    write_at_time(folder, 3.0, 0)
    page = _page(tmp_path)
    said = []
    monkeypatch.setattr("src.gimap.features.sputter.presentation.export_flow.show_toast",
                        lambda _parent, words, **kw: said.append((words, kw.get("level"))))
    try:
        page.show()
        assert page.open_client_result(folder)
        page._exported([tmp_path / "out" / "solution.csv", tmp_path / "out" / "on_demand.csv"], 1)
        assert "incomplete" in said[-1][0] and said[-1][1] == "warning"
        page._exported([tmp_path / "out" / "solution.csv"], 0)
        assert "incomplete" not in said[-1][0] and said[-1][1] == "success"
    finally:
        _close(page)


def test_fractional_time_is_viewed_without_computing_a_new_window(tmp_path):
    from tests.sputter_client_fixtures import default_windows, write_at_time
    runner = FakeClientRunner()
    page = _page(tmp_path, runner)
    try:
        regular = default_windows()
        regular[1]["t"] = 4.125
        result = write_result(tmp_path / "scan", windows=regular)
        write_at_time(result, 5., 8)
        page.show()
        assert page.open_client_result(result)
        page.select_window(1)
        assert page.at_time_value.value() == 4.125
        page.at_time_button.click()
        assert not getattr(runner, "time_requests", [])
        page.at_time_value.setValue(5.)
        page.at_time_button.click()
        assert "smooth scan" not in page.entry_hint.full_text()
        assert "grade" in page.entry_hint.full_text()
        page.select_entry("interpolated")
        assert "joint fit" not in page.entry_control.button(0).text()
        assert "on demand" in page.windows_table.item(page.client_window_index,
                                                     page.windows_table.columnCount() - 1).text()
    finally:
        _close(page)


def test_extra_time_reports_only_the_recorded_nearer_source(tmp_path):
    import json
    from tests.sputter_client_fixtures import write_at_time
    page = _page(tmp_path)
    try:
        folder = write_result(tmp_path / "source")
        write_at_time(folder, 3.0, 8)
        fn = folder / "main/at_time.json"
        record = json.loads(fn.read_text(encoding="utf-8"))
        record["windows"][0]["at_time"].update(before=2., after=4., source="best")
        fn.write_text(json.dumps(record), encoding="utf-8")
        page.show()
        assert page.open_client_result(folder)
        page.select_window(1)
        assert "nearest" in page.window_report_note.text().lower()
        assert "candidate" in page.window_report_note.text()
        assert "mean frame time" in page.window_report_note.text()
    finally:
        _close(page)


def test_a_click_then_typing_replaces_the_whole_scan_time_without_running(tmp_path):
    from PyQt5.QtCore import QPoint, Qt
    from PyQt5.QtTest import QTest
    from tests.sputter_client_fixtures import default_windows

    runner = FakeClientRunner()
    page = _page(tmp_path, runner)
    try:
        regular = default_windows()
        regular[-1]["t"] = 16.
        page.show()
        assert page.open_client_result(write_result(tmp_path / "scan", windows=regular))
        field = page.at_time_value
        editor = field.lineEdit()
        for double in (False, True):
            page.window_slider.setFocus()
            field.setValue(4.)
            QTest.qWait(20)
            point = QPoint(12, editor.height() // 2)
            QTest.mouseClick(editor, Qt.LeftButton, pos=point)
            if double:
                QTest.mouseDClick(editor, Qt.LeftButton, pos=point)
            QTest.keyClicks(editor, "11.6")
            QTest.keyClick(editor, Qt.Key_Return)
            assert field.value() == 11.6
            assert "2 s" in page.at_time_note.full_text()
            assert not page.running() and not getattr(runner, "time_requests", [])
    finally:
        _close(page)


def test_time_error_does_not_leave_the_progress_bar_running(tmp_path, monkeypatch):
    page = _page(tmp_path)
    pending = []
    try:
        page.show()
        assert page.open_client_result(write_result(tmp_path / "scan"))
        monkeypatch.setattr(page.tasks, "submit", lambda key, fn, **cb: pending.append(cb))
        page.at_time_value.setValue(3.)
        page.at_time_button.click()
        pending.pop()["on_error"]("No frames", "test")
        status = page.analyze_status
        assert status.state_label.property("gimapJobState") == "failed"
        assert status.progress_bar.maximum() > 0 and not status.cancel_button.isEnabled()
        assert page.at_time_button.isEnabled() and page.export_button.isEnabled()
    finally:
        _close(page)


def test_extra_time_relief_uses_saved_heights_before_rounding(tmp_path):
    import json
    from tests.sputter_client_fixtures import write_at_time

    from tests.sputter_client_fixtures import WANTED
    wanted = WANTED + [{"key": "base_nm", "label": "continuous layer", "unit": "nm"}]
    folder = write_result(tmp_path / "scan", wanted=wanted)
    write_at_time(folder, 3.0, 8)
    path = folder / "main" / "at_time.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data["windows"][0]["entries"]
    entries[1].update(H_nm=2.645, base_nm=2.2337)
    entries[0].update(H_nm=1.99, base_nm=2.0)
    path.write_text(json.dumps(data), encoding="utf-8")
    page = _page(tmp_path)
    try:
        page.show()
        assert page.open_client_result(folder)
        page.select_window(1)
        assert "0.411 nm" in page.window_report_note.text()
        page.select_entry("interpolated")
        assert "relief" not in page.window_report_note.text().lower()
        page.select_window(0)
        assert "0.411" not in page.window_report_note.text()
    finally:
        _close(page)


def test_saved_deviations_show_three_significant_digits_and_one_short_note(tmp_path):
    import json
    from tests.sputter_client_fixtures import write_at_time

    folder = write_result(tmp_path / "scan")
    write_at_time(folder, 3.0, 8)
    write_at_time(folder, 5.0, 8)
    path = folder / "main" / "at_time.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    for window in data["windows"]:
        for entry in window["entries"]:
            if entry["label"] == "refined":
                entry["fit_deviation"] = 24.717 if window["t"] == 3 else 24.718
    path.write_text(json.dumps(data), encoding="utf-8")
    page = _page(tmp_path)
    try:
        page.show()
        assert page.open_client_result(folder)
        for row in (1, 3):
            page.select_window(row)
            assert page.deviation_value.text() == "24.7"
            assert "24.7" in page.entry_control.itemText(1) and "24.71" not in page.entry_control.itemText(1)
            assert "24.7" in page.entry_control.button(1).toolTip()
            assert page.windows_table.item(row, page.windows_table.columnCount() - 2).text() == "24.7"
            note = page.window_report_note.text()
            assert note.count("Repeat fits can differ.") == 1 and "significance" not in note
    finally:
        _close(page)


def test_the_package_export_is_kept_as_written_and_extra_times_go_beside_it(tmp_path, monkeypatch):
    import csv
    import json
    from pathlib import Path
    from src.gimap.features.sputter.application import ClientRun
    from src.gimap.features.sputter.infrastructure.client import ClientPackageRunner
    from tests.sputter_client_fixtures import package_folder, write_at_time

    home = package_folder(tmp_path / "package")
    (home / "code/iam/iampred/export.py").write_text("", encoding="utf-8")
    runner = ClientPackageRunner(lambda: tmp_path / "store", chosen=home)
    folder = write_result(tmp_path / "scan")
    write_at_time(folder, 3.0, 0)
    written = {"solution.csv": "t_s,stage,solution\n2,film,refined\n", "README.md": "| `stage` | growth stage |\n",
               "evolution.png": "package figure"}
    asked = []

    def package_export(command, *_args, **_kw):
        out = Path(command[command.index("iampred.export") + 2])
        asked.append(json.loads((out / "shown.json").read_text(encoding="utf-8")))
        for name, words in written.items():
            (out / name).write_text(words, encoding="utf-8")
        return ClientRun(0, False, ())

    monkeypatch.setattr(runner, "launch", package_export)
    out = tmp_path / "paper" / "scan_export"
    files = runner.export(folder, out, [{"t": 2.0, "label": "refined"}, {"t": 3.0, "label": "interpolated"}])
    assert asked == [[{"t": 2.0, "label": "refined"}]]
    assert {p.parent for p in files} == {out} and not (tmp_path / "paper" / "scan_export_2").exists()
    assert {name: (out / name).read_text(encoding="utf-8") for name in written} == written
    with (out / "on_demand.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["t_s"], r["solution"], r["window_status"].split(":")[0]) for r in rows] == [
        ("3.0", "interpolated", "incomplete")]

