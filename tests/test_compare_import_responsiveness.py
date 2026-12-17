"""Curve discovery and reading release the UI thread; Cancel discards unfinished imports."""

import threading

import numpy as np
import pytest
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication

from tests.test_compare import _close, _idle, _map, _run, _shown_page, _wait, _write_curves


@pytest.mark.parametrize("folder", [False, True])
def test_file_and_folder_import_run_off_thread_and_cancel_without_partial_series(tmp_path, monkeypatch, folder):
    page = _shown_page()
    release, entered = threading.Event(), threading.Event()
    main_thread = threading.get_ident()
    threads, clicks = [], []
    files = _write_curves(tmp_path / "synthetic", _run(30, seed=1))
    reader = page.service.reader

    class Slow:
        def read(self, path):
            threads.append(threading.get_ident())
            entered.set()
            if threading.get_ident() != main_thread:
                assert release.wait(10)
            return reader.read(path)

    try:
        monkeypatch.setattr(page.service, "reader", Slow())
        if folder:
            page.add_folder(files[0].parent)
        else:
            page.add_files(files)
        assert page._reading
        QTimer.singleShot(0, lambda: clicks.append("responsive"))
        _wait(page, lambda: entered.is_set() and bool(clicks))
        assert set(threads) == {threads[0]} and main_thread not in threads
        page.import_job.cancel_button.click()
        assert not page._reading and not page.series
        release.set()
        assert page.tasks.wait(10)
        assert not page.series and len(threads) == 1
        assert page.status_label.text() == "Import cancelled. Unfinished series were not added."
    finally:
        release.set()
        _close(page)


def test_folder_discovery_does_not_block_input_and_dispose_rejects_late_results(tmp_path, monkeypatch):
    page = _shown_page()
    release, entered = threading.Event(), threading.Event()
    main_thread = threading.get_ident()
    threads = []
    _write_curves(tmp_path / "synthetic", _run(4, seed=1))
    discover = page.service.folder_kinds

    def slow(folder):
        threads.append(threading.get_ident())
        entered.set()
        if threading.get_ident() != main_thread:
            assert release.wait(10)
        return discover(folder)

    try:
        monkeypatch.setattr(page.service, "folder_kinds", slow)
        page.add_folder(tmp_path / "synthetic")
        assert page._reading
        _wait(page, entered.is_set)
        assert main_thread not in threads
        page.dispose()
        release.set()
        assert page.tasks.wait(10)
        QApplication.processEvents()
        assert page.series == [] and not page._timer.isActive()
    finally:
        release.set()
        page.tasks.wait(10)
        page.close()


@pytest.mark.parametrize("arrays", [False, True])
def test_project_restore_reads_off_thread_and_new_project_rejects_late_data(tmp_path, monkeypatch, arrays):
    import numpy as np
    from src.gimap.features.compare.presentation import reading

    page = _shown_page()
    release, entered = threading.Event(), threading.Event()
    threads = []
    main_thread = threading.get_ident()
    files = _write_curves(tmp_path / "synthetic", _run(4, seed=1))
    if arrays:
        source = _map(1)
        np.savez_compressed(tmp_path / "sample.compare.npz", x_0=source.x, image_0=source.image)
        entry = {"name": "saved map", "arrays": 0, "labels": list(source.labels)}
    else:
        entry = {"name": "saved files", "files": [str(path) for path in files]}
    restore = reading._restore_entry

    def slow(*args):
        threads.append(threading.get_ident())
        entered.set()
        assert release.wait(10)
        return restore(*args)

    try:
        monkeypatch.setattr(reading, "_restore_entry", slow)
        page.apply_project_state({"series": [entry], "arrays_file": "sample.compare.npz"}, tmp_path / "sample.gimap")
        _wait(page, entered.is_set)
        assert threads and main_thread not in threads
        with pytest.raises(ValueError, match="imports to finish"):
            page.project_state(tmp_path / "sample.gimap")
        page.apply_project_state({}, tmp_path / "empty.gimap")
        release.set()
        assert page.tasks.wait(10)
        assert page.series == [] and not page._reading
        assert page.project_state()["series"] == []
    finally:
        release.set()
        _close(page)


def test_failed_import_keeps_error_visible_and_does_not_recompare_existing_result(tmp_path, monkeypatch):
    from src.gimap.app.presentation.components import visible_toasts

    page = _shown_page()
    try:
        page.add_map(_map(1), "existing")
        _wait(page, lambda: _idle(page) and page.comparison_current())
        calls = []
        compare = page.service.compare
        monkeypatch.setattr(page.service, "compare", lambda *args: (calls.append(True), compare(*args))[1])
        page.add_files([tmp_path / "missing_a.dat", tmp_path / "missing_b.dat"])
        assert page.tasks.wait(10)
        _wait(page, lambda: _idle(page))
        assert not calls and len(page.series) == 1
        assert page.comparison_current() and page.save_button.isEnabled()
        assert page.save_button.text() == "Export Results"
        assert "Save Project As" in page.save_button.toolTip()
        assert page.status_label.text().startswith("Fewer than two curves could be read")
        assert any(toast.text().startswith("Fewer than two curves could be read") for toast in visible_toasts(page))
    finally:
        _close(page)


@pytest.mark.parametrize("damage", ["moved", "corrupt", "all_moved"])
def test_unavailable_curve_keeps_its_place_and_the_project_reference(tmp_path, damage):
    import json
    from src.gimap.app.presentation.i18n import apply_language

    a = _write_curves(tmp_path / "left", _run(6, seed=1))
    b = _write_curves(tmp_path / "right", _run(6, seed=2))
    state = {"series": [{"name": name, "files": [str(p) for p in paths]}
                        for name, paths in (("left", a), ("right", b))]}
    affected = a if damage == "all_moved" else [a[2]]
    originals = {path: path.read_bytes() for path in affected}
    for path in affected:
        if damage == "corrupt":
            path.write_bytes(b"bad")
        else:
            path.unlink()
    page = _shown_page()
    try:
        project = tmp_path / "saved.gimap"
        page.apply_project_state(state, project)
        _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current())
        assert page.restore_note.isVisible() and str(a[2]) in page.restore_note.toolTip()
        if damage == "all_moved":
            assert "Not loaded: left" in page.restore_note.text()
            assert page.comparison.names == ["right"] and page.distance_table.isHidden()
        else:  # the other frames keep their numbers; the missing one is left out as an empty frame
            assert "left: 1 files missing (run_3_fit_input.dat)" in page.restore_note.text()
            assert page.comparison.names == ["left", "right"]
            left = page.series[0]
            assert left.rows == 6 and left.missing_rows == (2,) and np.isnan(left.image[2]).all()
            assert left.labels[2] == a[2].name and 3 not in page.comparison.results[0].end_frame_numbers
            record = page.service.record(page.series, page.comparison)
            assert record["series"][0]["inputs"][2]["missing"] is True
            assert {"frame": 3, "file": a[2].name, "why": "file missing or unreadable"} in record["series"][0]["odd_frames"]
        apply_language("zh")
        page.refresh_language()
        assert ("未加载：left" if damage == "all_moved" else "缺少 1 个文件") in page.restore_note.text()
        apply_language("en")
        saved = json.loads(json.dumps(page.project_state(project)))
        assert {k: saved["series"][0][k] for k in ("name", "files")} == state["series"][0]
        assert {k: saved["series"][1][k] for k in ("name", "files")} == state["series"][1]
        assert len(saved["series"][1]["file_sha256"]) == len(b)
        page.clear_all()
        assert page.project_state()["series"] == [] and page.restore_note.isHidden()
        for path, content in originals.items():
            path.write_bytes(content)
        page.apply_project_state(saved, project)
        _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current())
        assert page.restore_note.isHidden()  # an older project without checksums: no note
        assert page.comparison.names == ["left", "right"]
        assert [item.rows for item in page.series] == [6, 6] and not page.series[0].missing_rows
        upgraded = page.project_state(project)["series"]
        assert [{k: entry[k] for k in ("name", "files")} for entry in upgraded] == state["series"]
        assert all(len(entry["file_sha256"]) == 6 and all(entry["file_sha256"]) for entry in upgraded)
    finally:
        apply_language("en")
        _close(page)


def test_batch_table_retains_rounding_tolerance_across_project_reload(tmp_path):
    import numpy as np
    from src.gimap.shared.series_stages import comparable, odd_frames
    from src.gimap.features.compare.domain import compare

    y, x = np.indices((5, 320))
    q = np.arange(320) * 0.001
    band = 14 + 170 * np.exp(-0.5 * ((y - 2) / 5) ** 2) * (
        1 + 2 * np.exp(-0.5 * ((np.abs(x - 159.75) - 52) / 10) ** 2))
    factors = [0.04804194899867947, 5693.625420091151, 37.20227529545409, 32.9307895929725,
               0.00034633806574779053, 0.0048454666787534975]
    image = np.outer(factors, np.rint(band).mean(axis=0))
    path = tmp_path / "example.csv"
    header = "# GIMaP Analyze batch export (GIMaP Analyze 1): Horizontal cut I(qy)\nqy (1/A),a,b,c,d,e,f"
    np.savetxt(path, np.c_[q, image.T], fmt="%.8g", delimiter=",", header=header, comments="")
    page = _shown_page()
    try:
        table = page.service.series_from_table(path).renamed("table")
        assert table.batch_table and odd_frames(comparable(table.x, table.image))
        assert not compare([table]).results[0].odd
        page.add_series(table)
        project = tmp_path / "saved.gimap"
        page.apply_project_state(page.project_state(project), project)
        _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current())
        assert page.series[0].batch_table and not page.comparison.results[0].odd
        np.testing.assert_array_equal(page.series[0].image, table.image)
        image[2, 70:73] *= 1.00001
        np.savetxt(path, np.c_[q, image.T], fmt="%.8g", delimiter=",", header=header, comments="")
        assert [o.row for o in compare([page.service.series_from_table(path)]).results[0].odd] == [2]
        np.savetxt(path, np.c_[q, image.T], delimiter=",", header=header.splitlines()[1], comments="")
        assert not page.service.series_from_table(path).batch_table
    finally:
        _close(page)


def test_a_curve_changed_since_saving_is_compared_as_it_is_now_and_said_once(tmp_path):
    import hashlib
    from src.gimap.app.presentation.components import visible_toasts

    a = _write_curves(tmp_path / "left", _run(6, seed=1))
    b = _write_curves(tmp_path / "right", _run(6, seed=2))
    page = _shown_page()

    def done():
        _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current())

    try:
        for files in (a, b):
            page.add_series(page.service.series_from_files(files))
        done()
        saved = page.project_state()
        target = a[2]
        before = target.read_bytes()
        target.write_bytes(before.replace(b"#", b"# changed\n#", 1))
        assert saved["series"][0]["file_sha256"][2] == hashlib.sha256(before).hexdigest()
        page.apply_project_state(saved)
        done()
        assert page.comparison.names == ["left", "right"] and page.series[0].changed_rows == (2,)
        assert any(target.name in toast.text() and "changed on disk" in toast.text() for toast in visible_toasts(page))
        assert target.name not in page.restore_note.text()
        record = page.service.record(page.series, page.comparison)
        assert record["series"][0]["inputs"][2]["changed_since_project_saved"] is True
        again = page.project_state()
        assert again["series"][0]["file_sha256"][2] == hashlib.sha256(target.read_bytes()).hexdigest()
        for toast in visible_toasts(page):
            toast.close()
        page.apply_project_state(again)
        done()
        assert not page.series[0].changed_rows
        assert not any(target.name in toast.text() for toast in visible_toasts(page))
    finally:
        _close(page)
