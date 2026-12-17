"""An explicit common scale over the imported detector frames. No calibration required."""
from pathlib import Path
from types import SimpleNamespace
import threading

import h5py
import numpy as np
import pytest

from tests.test_analyze_workspace import _context, _done, _page


def _stack(path):
    stack = np.full((4, 48, 80), 5., dtype=np.float32)
    stack[0, 3:8, 2:6] = -3.125
    stack[2, 11:15, 11:15] = 900.375
    with h5py.File(path, "w") as f:
        entry = f.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        group = entry.create_group("data")
        group.attrs["NX_class"] = "NXdata"
        group.attrs["signal"] = "data"
        group.create_dataset("data", data=stack)
    return stack


@pytest.fixture
def opened(tmp_path):
    path = tmp_path / "test.nxs"
    _stack(path)
    page = _page(_context())
    try:
        page.show()
        page.add_paths([str(path)])
        _done(page)
        yield page
    finally:
        page.dispose()
        page.close()


def test_detector_range_uses_only_valid_finite_pixels_and_preserves_the_first_tie():
    from src.gimap.features.analyze.application.detector_range import scan_range
    from src.gimap.features.analyze.application.models import AnalysisRequest

    refs = [AnalysisRequest(Path("sample"), i) for i in range(3)]
    def read(request):
        return SimpleNamespace(data=np.array([np.nan, np.inf, -1000., -1.5, request.frame_index]),
                               valid=np.array([1, 1, 0, 1, 1], dtype=bool))
    low, high = scan_range(refs, read, lambda: False, lambda *_: None)
    assert (low.value, low.number, high.value, high.number) == (-1.5, 1, 2., 3)


def test_dialog_previews_actual_extrema_then_opens_the_maximum_with_fixed_linear_limits(opened):
    page = opened
    page.detector_view.log_check.setChecked(True)
    page.range_action.trigger()
    _done(page)
    dialog = page.range_dialog
    assert dialog.apply_button.isEnabled() and "900.375" in dialog.details.text()
    assert "3" in dialog.details.text() and "-3.125" in dialog.details.text()
    assert page.detector_view.log_check.isChecked()
    dialog.maximum_button.click()
    _done(page)
    assert page.view_model.state.frame_index == 2
    assert not page.detector_view.log_check.isChecked()
    assert page.detector_view.levels.state.fixed == (-3.125, 900.375)
    assert "detector_image" in page._fixed_pictures()
    page.show_frame(0, 3)
    _done(page)
    assert page.detector_view.levels.state.fixed == (-3.125, 900.375)


@pytest.mark.parametrize("event", ["cancel", "edited", "failure", "empty", "append"])
def test_failed_or_superseded_scan_cannot_change_existing_limits(opened, monkeypatch, event):
    page = opened
    model = page.view_model
    page.detector_view.levels.fix(1, 3)
    seen = []
    waiting, go = threading.Event(), threading.Event()
    real = model.detector_for_scale

    def read(req):
        seen.append(req.frame_index)
        if req.frame_index == 0:
            waiting.set()
            assert go.wait(5)
        if req.frame_index == 1 and event == "failure":
            raise ValueError("unreadable")
        result = real(req)
        if req.frame_index == 1 and event == "empty":
            return SimpleNamespace(data=result.data, valid=np.zeros_like(result.valid))
        return result

    monkeypatch.setattr(model, "detector_for_scale", read)
    page.range_action.trigger()
    dialog = page.range_dialog
    assert waiting.wait(4)
    if event == "cancel":
        dialog.reject()
    elif event == "edited":
        page.detector_view.levels.fix(2, 5)
    elif event == "append":
        second = model.current_path.with_name("more.nxs")
        _stack(second)
        page.add_paths([str(second)])
    go.set()
    _done(page)
    if event == "cancel":
        assert seen == [0]
    else:
        assert not dialog.apply_button.isEnabled()
        if event in {"failure", "empty"}:
            assert "2" in dialog.details.text() and len(seen) == 2
        dialog.reject()
    assert page.detector_view.levels.state.fixed == ((2, 5) if event == "edited" else (1, 3))


def test_detector_export_keeps_square_pixels_and_names_the_actual_frame(opened, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QFileDialog
    from src.gimap.features.analyze.infrastructure.adapters import figures

    page = opened
    page.show_frame(0, 2)
    _done(page)
    path = tmp_path / "frame.png"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_: (str(path), ""))
    saved = []
    def record(figure, path, **kwargs):
        axes = figure.axes[0]
        saved.append((axes.get_aspect(), tuple(axes.images[0].get_extent()), axes.get_title()))
        return path
    monkeypatch.setattr(figures, "save_figure", record)
    page.save_image()
    pixels = (1, (0, 80, 48, 0))
    assert saved[0][:2] == pixels
    assert "frame 3 of 4" in saved[0][2]
    writer = figures.MatplotlibFigureWriter()
    image = np.ones((48, 80))
    writer.write_frame(image, None, path)
    assert saved[-1][:2] == pixels
    writer.write_image(image, path, extent=(-1, 1, 0, 1))
    assert saved[-1][:2] == ("auto", (-1, 1, 0, 1))


def test_scan_uses_the_imported_subset_and_actual_sums(opened):
    from src.gimap.features.analyze.presentation.frame_selection import FrameSelection

    page = opened
    model = page.view_model
    model.set_import_selection(model.current_path, FrameSelection.explicit((0, 1, 3)))
    page.range_action.trigger()
    _done(page)
    dialog = page.range_dialog
    assert len(dialog.requests) == 3 and dialog.extrema[1].value == 5
    dialog.reject()
    model.set_import_selection(model.current_path, None)
    model.set_sum_count(2)
    page.range_action.trigger()
    _done(page)
    dialog = page.range_dialog
    assert len(dialog.requests) == 2
    assert [extreme.value for extreme in dialog.extrema] == [1.875, 905.375]
    assert dialog.requests[1].frame_index == 2
    assert all(row.detector.summed and not row.detector.dtype for row in dialog.scan.rows)
    assert dialog.table.model().index(1, 1).data() == "Sum"
    assert dialog.scan.rows[1].detector.maximum == 905.375
    dialog.maximum_button.click()
    _done(page)
    assert page.view_model.state.frame_index == 2
    assert page.view_model.state.analysis.data.max() == 905.375


def test_new_source_keeps_the_scale_but_requires_review_for_batch(opened, monkeypatch):
    from src.gimap.features.analyze.presentation.bindings import detector_range
    page = opened
    warnings = []
    monkeypatch.setattr(detector_range, "show_toast", lambda _, text, **kw: warnings.append(text))
    page.range_action.trigger()
    _done(page)
    assert "_frame0002" in page.range_dialog.details.text()
    page.range_dialog.apply_button.click()
    assert "detector_image" in page._fixed_pictures()
    second = page.view_model.current_path.with_name("more.nxs")
    _stack(second)
    page.add_paths([str(second)])
    _done(page)
    assert page.detector_view.levels.state.fixed == (-3.125, 900.375)
    assert "detector_image" not in page._fixed_pictures()
    assert len(warnings) == 1 and "Scan again" in warnings[0]


def _timed_stack(path, times, units="ms"):
    stack = np.full((4, 48, 80), 5, dtype=np.int32)
    stack[:, 7:15, 20:30] = np.asarray([40, 1200, 550, 210])[:, None, None]
    with h5py.File(path, "w") as handle:
        group = handle.require_group("entry/instrument/detector")
        group.create_dataset("data", data=stack)
        duration = group.create_dataset("count_time", data=times)
        if units:
            duration.attrs["units"] = units
    return path


def test_pixel_rate_and_detector_maximum_have_separate_destinations_and_audit_table(tmp_path, monkeypatch):
    import csv
    from PyQt5.QtWidgets import QFileDialog
    from src.gimap.features.analyze.application import Normalisation

    image = _timed_stack(tmp_path / "sequence.nxs", [500, 4000, 500, 1000])
    page = _page(_context())
    try:
        page.show()
        page.add_paths([image])
        _done(page)
        assert page.pixel_maxima_button.isVisible()
        page.pixel_maxima_button.click()
        _done(page)
        dialog = page.range_dialog
        assert dialog.extrema[1].number == 2 and dialog.scan.fastest.number == 3
        assert "550 / 0.5 s" in dialog.details.text()
        assert "1100" in dialog.details.text() and "1200" in dialog.details.text()
        before = page.detector_view.levels.state
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
        old = tmp_path / "pixel_maxima.csv"
        old.write_text("keep", encoding="utf-8")
        dialog.table_button.click()
        _done(page)
        assert old.read_text(encoding="utf-8") == "keep"
        saved = tmp_path / "pixel_maxima_2.csv"
        lines = saved.read_text(encoding="utf-8").splitlines()
        assert any("bad_pixels" in line and "count_time" in line for line in lines if line.startswith("#"))
        rows = list(csv.DictReader(line for line in lines if not line.startswith("#")))
        assert "Scanned images: 4" in lines[0] and '"exposure_unit":"ms"' in lines[2]
        assert all(len(r["pixels_sha256"]) == 64 for r in rows)
        assert [int(r["frame"]) for r in rows] == [1, 2, 3, 4]
        assert [float(r["maximum_per_s"]) for r in rows] == [80, 300, 1100, 210]
        assert rows[2]["source"] == str(image) and rows[2]["header_exposure_s"] == "0.5"
        dialog.rate_button.click()
        _done(page)
        assert page.view_model.state.frame_index == 2
        assert page.detector_view.levels.state == before

        page.view_model.set_normalisation(Normalisation(exposure="header"))
        page.range_action.trigger()
        _done(page)
        dialog = page.range_dialog
        assert dialog.extrema[1].value == 1100
        assert dialog.scan.fastest is None and dialog.rate_button.isHidden()
        assert "Normalization is on" in dialog.details.text()
        dialog.reject()
        page.view_model.set_normalisation(Normalisation())
        page.view_model.set_sum_count(2)
        page.range_action.trigger()
        _done(page)
        dialog = page.range_dialog
        assert '"additional_exposure_headers":[["/entry/instrument/detector/count_time","ms"]]' in dialog.scan.settings[0]
        assert [r.exposure for r in dialog.scan.rows] == [4.5, 1.5]
        assert dialog.extrema[1].number == 1 and dialog.scan.fastest.number == 2
        assert dialog.scan.fastest.value == pytest.approx((550 + 210) / 1.5)
        dialog.reject()
    finally:
        page.dispose()
        page.close()


@pytest.mark.parametrize("times, units", [
    ([.5, 4, .5, 1], None), ([.5, 4, 0, 1], "s"), ([.5, 4], "s"), ([.5, 4, np.nan, 1], "s"),
])
def test_one_missing_exposure_or_unit_disables_group_ranking_but_not_limits(tmp_path, times, units):
    page = _page(_context())
    try:
        page.show()
        page.add_paths([_timed_stack(tmp_path / "sequence.nxs", times, units)])
        _done(page)
        page.range_action.trigger()
        _done(page)
        dialog = page.range_dialog
        assert dialog.scan.fastest is None and "No rate ranking" in dialog.details.text()
        assert dialog.rate_button.isHidden() and dialog.table_button.isEnabled()
        from src.gimap.features.analyze.application.export_record import (
            analysis_metadata, detector_title, intensity_lines,
        )
        analysis = page.view_model.state.analysis
        metadata = analysis_metadata(analysis)
        if len(times) == 2:
            assert metadata["exposure_count_mismatch"] == [2, 4]
            assert "2 times for 4 frames" in detector_title(analysis)
            assert "2 times for 4 frames" in page.source_warning_label.text()
            assert "2 times for 4 frames" in page.header_values_label.text()
            assert "2 times for 4 frames" in " ".join(intensity_lines(metadata))
            assert "2 exposure values for 4 frames" in dialog.details.text()
            assert all(row.reason == "exposure_count_mismatch" for row in dialog.scan.rows)
        if units is None:
            assert "no exposure unit" in dialog.details.text()
            assert "milliseconds" in page.header_values_label.text()
            assert "milliseconds" in page.source_warning_label.text()
            assert metadata["exposure_unit"] == "assumed_seconds_no_unit"
            assert "seconds assumed" in " ".join(intensity_lines(metadata))
        assert dialog.extrema[1].number == 2 and dialog.maximum_button.isEnabled()
        dialog.reject()
    finally:
        page.dispose()
        page.close()


def test_scan_separates_detector_counts_from_analysis_and_exports_the_snapshot(opened, monkeypatch):
    import csv
    from io import StringIO
    from src.gimap.app.presentation.components.table_copy import table_text

    counts = np.array([[-1., 9., 7., 2**28 + 3]], dtype=np.float64)
    signed = np.array([[np.nan, -1.125, -0.5, -0.25]], dtype=np.float32)

    def read(request):
        integer = request.frame_index < 2
        return SimpleNamespace(
            raw_data=counts if integer else signed, raw_valid=np.array([[False, True, True, True]]),
            data=np.array([[np.nan, 4.5, 3.5, 0.]]) if integer else signed,
            valid=np.array([[False, True, True, not integer]]),
            metadata={"stored_dtype": "<i4" if integer else "<f4"},
            bad_pixels=SimpleNamespace(hot_count=1) if integer else None,
            header_values={"exposure_time_s": 0.5})

    monkeypatch.setattr(opened.view_model, "detector_for_scale", read)
    opened.range_action.trigger()
    _done(opened)
    dlg = opened.range_dialog
    counts[:] = signed[:] = 0
    assert dlg.extrema[1].value == 4.5 and dlg.scan.fastest.value == 9
    assert "Turn off Log" in dlg.details.text()
    assert dlg.table.isVisible() and dlg.legend.geometry().top() > dlg.table.geometry().bottom()
    lines = table_text(dlg.table).splitlines()
    assert len(lines) == 5
    assert lines[1].split("\t") == ["1", "int32", "7", "268435459", "0", "1", "1", "3.5", "4.5", "2"]
    assert lines[3].split("\t") == ["3", "float32", "-1.125", "-0.25", "3", "1", "—", "-1.125", "-0.25", "3"]
    target = StringIO()
    assert dlg.scan.write(target, dlg.requests, lambda: False)
    rows = list(csv.DictReader(line for line in target.getvalue().splitlines() if not line.startswith("#")))
    assert float(rows[0]["detector_maximum"]) == 2**28 + 3 and float(rows[0]["maximum"]) == 4.5
    assert rows[0]["detector_is_sum"] == "0" and rows[0]["analysis_valid"] == "2"
    assert rows[0]["detector_invalid"] == "1" and rows[0]["hot_pixels"] == "1"
    assert rows[2]["detector_negatives"] == "3" and rows[2]["hot_pixels"] == ""


def test_cancelled_pixel_export_leaves_no_partial_file(tmp_path):
    from src.gimap.features.analyze.presentation.bindings.detector_range import _save_table
    def partial(stream, requests, cancelled):
        stream.write("partial")
        return False
    assert _save_table(tmp_path, SimpleNamespace(write=partial), [], lambda: False) is None
    assert not list(tmp_path.iterdir())


def test_new_source_replaces_finished_pixel_ranking_with_rescan(opened):
    page = opened
    page.range_action.trigger()
    _done(page)
    old = page.range_dialog
    assert old.extrema[1].value == 900.375
    second = page.view_model.current_path.with_name("more.nxs")
    _stack(second)
    page.add_paths([str(second)])
    _done(page)
    assert old.scan is old.extrema is None
    assert old.table.isHidden() and old.legend.isHidden() and not old.table.model().rowCount()
    assert "900.375" not in old.details.text() and "4" in old.details.text() and "8" in old.details.text()
    assert old.table_button.isHidden() and not old.maximum_button.isEnabled()
    assert old.rescan_button.isVisible() and old.rescan_button.isEnabled()
    old.rescan_button.click()
    _done(page)
    assert len(page.range_dialog.scan.rows) == 8
    page.range_dialog.reject()


@pytest.mark.parametrize("new_count", [4, 6])
def test_watch_invalidates_pixel_table_after_overwrite_or_growth(tmp_path, new_count):
    page = _page(_context())
    try:
        page.show()
        page.start_watch(tmp_path)
        page._watch_timer.stop()
        path = _timed_stack(tmp_path / "live.nxs", [500, 4000, 500, 1000])
        for _ in range(3):
            page.poll_watch()
            _done(page)
        page.range_action.trigger()
        _done(page)
        old = page.range_dialog
        assert old.scan.fastest.number == 3
        with h5py.File(path, "a") as h:
            group = h["entry/instrument/detector"]
            data = np.full((new_count, 48, 80), 5, dtype=np.int32)
            data[-1, 7:15, 20:30] = 2700
            del group["data"], group["count_time"]
            group.create_dataset("data", data=data)
            group.create_dataset("count_time", data=np.ones(new_count)).attrs["units"] = "s"
        for _ in range(3):
            page.poll_watch()
            _done(page)
        assert old.scan is None and old.rate_button.isHidden() and old.table_button.isHidden()
        assert "1100" not in old.details.text()
        old.rescan_button.click()
        _done(page)
        result = page.range_dialog.scan
        assert len(result.rows) == new_count and result.fastest.value == 2700
        assert result.fastest.number == new_count
        page.range_dialog.reject()
    finally:
        page.stop_watch()
        page.dispose()
        page.close()



def test_pixel_digest_covers_valid_positions_and_values_at_scan_time():
    import hashlib
    import io
    import struct
    from src.gimap.features.analyze.application.detector_range import scan_pixels
    from src.gimap.features.analyze.application.models import AnalysisRequest

    req = [AnalysisRequest(Path("sequence"), 0)]
    frame = SimpleNamespace(data=np.array([[-1., np.nan], [3., 9.]], dtype=">f4"),
                            valid=np.array([[True, True], [True, False]]))
    scan = scan_pixels(req, lambda _: frame, lambda: False, lambda n: None)
    frame.data[:] = 0
    table = io.StringIO()
    scan.write(table, req, lambda: False)
    expected = hashlib.sha256(struct.pack("<qqBff", 2, 2, 0b10100000, -1., 3.)).hexdigest()
    assert table.getvalue().strip().endswith(expected)
    assert '"pixel_dtype":"float32"' in table.getvalue()


def test_growth_during_export_keeps_original_snapshot_and_does_not_restore_stale_actions(opened, tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QFileDialog
    from src.gimap.features.analyze.presentation.bindings import detector_range
    page = opened
    page.range_action.trigger()
    _done(page)
    dialog = page.range_dialog
    waiting, go = threading.Event(), threading.Event()
    real = detector_range._save_table

    def write(*args):
        waiting.set()
        assert go.wait(5)
        return real(*args)

    monkeypatch.setattr(detector_range, "_save_table", write)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    dialog.table_button.click()
    assert waiting.wait(4)
    try:
        extra = tmp_path / "added.nxs"
        _stack(extra)
        page.add_paths([str(extra)])
        assert dialog.stale and not dialog.rescan_button.isEnabled()
    finally:
        go.set()
    _done(page)
    assert dialog.scan is None and dialog.rescan_button.isEnabled()
    assert dialog.table_button.isHidden() and not dialog.maximum_button.isEnabled()
    assert "4 images" in dialog.saved.text()
    data = (tmp_path / "pixel_maxima.csv").read_text(encoding="utf-8")
    assert "Scanned images: 4" in data and extra.name not in data
    dialog.reject()
