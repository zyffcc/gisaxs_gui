"""Single-stack sums in Analyze and the raw data behind a saved TIFF."""
import hashlib
import json

import h5py
import numpy as np
import pytest
from PyQt5.QtWidgets import QFileDialog

from src.gimap.features.analyze.application.detector_sum import save_detector_sum
from src.gimap.features.analyze.application.frame_preprocessing import FrameSum
from src.gimap.shared.detector_io import load_detector_image
from tests.test_analyze_workspace import _context, _done, _page
from tests.test_detector_range import _timed_stack


def test_sum_from_another_frame_saves_raw_with_total_exposure_and_can_be_reopened(tmp_path, monkeypatch):
    stack = _timed_stack(tmp_path / "sequence.nxs", [500, 4000, 500, 1000])
    with h5py.File(stack, "r+") as h:
        data = h["entry/instrument/detector/data"]
        data[1, 21, 17] = -1
        data[3, 21, 18] = 2**31 - 1
        raw = data[:]
    old = tmp_path / "sequence_from1_sum4.json"
    old.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path))
    page = _page(_context())
    try:
        page.show()
        page.add_paths([stack])
        _done(page)
        page.show_frame(0, 2)
        _done(page)
        assert page.sum_group_button.isVisible()
        page.sum_group_button.click()
        _done(page)
        frame = page.view_model.state.analysis
        assert "Summed maxima" in page.pixel_maxima_button.text()
        assert frame.frame_index == 0 and frame.frame_total == 4
        assert frame.header_values["exposure_time_s"] == 6
        assert str(2**31 + 14) in page.sum_summary.text()
        assert page.save_sum_button.isVisible()
        page.canvas_save_button.menu().aboutToShow.emit()
        assert page.save_sum_action.isEnabled() and page.save_sum_action.isVisible()
        page.save_sum_button.click()
        _done(page)
        path, = tmp_path.glob("*.tif")
        assert path.with_suffix(".json").name in page.sum_saved_label.text()
        assert page.sum_saved_label.isVisible()
        assert old.read_text(encoding="utf-8") == "keep"
        record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        assert [row["frame"] for row in record["inputs"]] == [1, 2, 3, 4]
        assert [row["exposure_s"] for row in record["inputs"]] == [0.5, 4, 0.5, 1]
        assert record["mean_per_s"] == (2**31 + 14) / 6
        assert record["source_files"][str(stack)]["sha256"] == hashlib.sha256(stack.read_bytes()).hexdigest()
        assert record["output"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        saved = load_detector_image(path)
        assert saved.metadata["saved_detector_sum"] == 4 and saved.metadata["exposure_time_s"] == 6
        assert saved.metadata["stored_dtype"] == "uint32"  # whole counts beyond int32: unsigned 32-bit
        expected = raw.sum(axis=0, dtype=np.int64).astype(float)  # NumPy 1 on Windows would add in int32
        expected[21, 17] = np.nan  # the gap: 0xFFFFFFFF, no data
        np.testing.assert_array_equal(saved.data, expected)
        assert saved.mask[21, 17]
        page.sum_group_button.click()
        _done(page)
        assert not page.save_sum_button.isVisible() and not page.sum_summary.text()
        assert page.sum_saved_label.isHidden() and "Pixel maxima" in page.pixel_maxima_button.text()
        page.add_paths([path])
        _done(page)
        page.show_frame(1)
        _done(page)
        assert "1 image from 4 frames" in page.sum_summary.text() and "6 s" in page.sum_summary.text()
        assert str(2**31 + 14) in page.sum_summary.text() and "Mean at maximum" in page.sum_summary.text()
        assert not page.save_sum_button.isVisible()
    finally:
        page.dispose()
        page.close()


@pytest.mark.parametrize("times,unit", [([100, 100], "ms"), ([1, 1, 1, 1], ""), ([1, 1, 0, 1], "s")])
def test_unconfirmed_timing_in_a_sum_cannot_create_a_rate(tmp_path, times, unit):
    stack = _timed_stack(tmp_path / "input.nxs", times, units=unit)
    page = _page(_context())
    try:
        page.show()
        page.add_paths([stack])
        _done(page)
        page.sum_group_button.click()
        _done(page)
        assert "2000" in page.sum_summary.text() and "Rate unavailable" in page.sum_summary.text()
        path = save_detector_sum(page.view_model.state.analysis, tmp_path)
        assert json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["mean_per_s"] is None
        assert "exposure_time_s" not in load_detector_image(path).metadata
    finally:
        page.dispose()
        page.close()


def test_large_sum_guards_the_integer_boundary_before_rounding():
    total = FrameSum()
    mask = np.array([[True, False]])
    total.add(np.array([[2**53, 2**53]], dtype=float), mask, counts=True)
    total.add(np.array([[0, 1]]), mask, counts=True)
    assert total.result()[0][0, 0] == 2**53
    with pytest.raises(ValueError, match="exact integer"):
        total.add(np.array([[1, 0]]), mask, counts=True)


def test_cancelling_a_sum_discards_the_inflight_read_and_restores_one_frame(tmp_path, monkeypatch):
    from threading import Event

    stack = _timed_stack(tmp_path / "input.nxs", [500, 4000, 500, 1000])
    page = _page(_context())
    hold, started = Event(), Event()
    try:
        page.show()
        page.add_paths([stack])
        _done(page)
        source = page.view_model._analyze_frame.frames
        load = source.load
        reads = []

        def paused(path, index):
            reads.append(index)
            if index == 1:
                started.set()
                hold.wait(8)
            return load(path, index)

        monkeypatch.setattr(source, "load", paused)
        page.sum_group_button.click()
        assert started.wait(5)
        assert page.sum_progress.isVisible()
        page.sum_progress.cancel_button.click()
        hold.set()
        _done(page)
        assert 2 not in reads
        assert page.view_model.sum_count == 1 and page.sum_progress.isHidden()
        assert page.view_model.state.analysis.frame_total == 1
        assert page.save_sum_button.isHidden() and page.sum_group_button.isVisible()
    finally:
        hold.set()
        page.dispose()
        page.close()


def test_a_different_image_cannot_inherit_the_timing_of_a_sum(tmp_path):
    import fabio
    from fabio.tifimage import TifImage

    stack = _timed_stack(tmp_path / "input.nxs", [500, 4000, 500, 1000])
    page = _page(_context())
    try:
        page.add_paths([stack])
        _done(page)
        page.sum_group_button.click()
        _done(page)
        path = save_detector_sum(page.view_model.state.analysis, tmp_path)
        with fabio.open(str(path)) as f:
            data = f.data.copy()
            description = json.loads(f.header["imageDescription"].split("=", 1)[1])
        data[10, 10] += 1
        modified = tmp_path / "different.tif"
        TifImage(data=data, header={"GIMaP_metadata": json.dumps(description)}).write(str(modified))
        metadata = load_detector_image(modified).metadata
        assert "exposure_time_s" not in metadata and "saved_detector_sum" not in metadata
    finally:
        page.dispose()
        page.close()


def test_one_click_sum_keeps_the_subset_and_never_joins_disjoint_imports(tmp_path, monkeypatch):
    from src.gimap.features.analyze.presentation.frame_selection import FrameSelection

    stack = _timed_stack(tmp_path / "input.nxs", [500, 4000, 500, 1000])
    page = _page(_context())
    try:
        page.show()
        page.add_paths([stack])
        _done(page)
        model = page.view_model
        model.set_import_selection(model.current_path, FrameSelection.explicit((0, 1, 3)))
        page.show_frame(0, 0)
        _done(page)
        assert page.sum_group_button.isHidden()
        model.set_import_selection(model.current_path, FrameSelection.explicit((1, 2)))
        page.show_frame(0, 2)
        _done(page)
        assert page.sum_group_button.isVisible()
        page.sum_group_button.click()
        _done(page)
        assert model.state.analysis.frame_index == 1
        assert model.state.analysis.summed_frames == ((stack, 2),)
        assert model.state.analysis.header_values["exposure_time_s"] == 4.5
        assert "1750" in page.sum_summary.text()

        def change_during_dialog(*args):
            model.set_import_selection(model.current_path, FrameSelection.explicit((1, 3)))
            return str(tmp_path)

        monkeypatch.setattr(QFileDialog, "getExistingDirectory", change_during_dialog)
        page.save_sum_button.click()
        _done(page)
        assert not list(tmp_path.glob("*.tif"))
    finally:
        page.dispose()
        page.close()


def test_sum_export_uses_pixels_before_user_limits_and_keeps_old_files_on_error(tmp_path, monkeypatch):
    from src.gimap.features.analyze.application import detector_sum

    stack = _timed_stack(tmp_path / "input.nxs", [500, 4000, 500, 1000])
    page = _page(_context())
    try:
        page.show()
        page.add_paths([stack])
        _done(page)
        page.maximum_spin.setValue(100)
        page.maximum_check.setChecked(True)
        page.sum_group_button.click()
        _done(page)
        frame = page.view_model.state.analysis
        assert not frame.valid[10, 23]
        path = save_detector_sum(frame, tmp_path)
        assert load_detector_image(path).data[10, 23] == 2000
        kept = {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
        write = detector_sum.write_frame

        def corrupt(path, data, *args, **kwargs):
            changed = data.copy()
            changed[0, 0] += 1
            return write(path, changed, *args, **kwargs)

        monkeypatch.setattr(detector_sum, "write_frame", corrupt)
        with pytest.raises(ValueError, match="verification failed"):
            save_detector_sum(frame, tmp_path)
        assert kept == {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    finally:
        page.dispose()
        page.close()


@pytest.mark.parametrize("times,total", [([1., 1., 1., 1.], 4.), ([1., 1., 0., 1.], None)])
def test_batch_tiff_reopens_with_the_same_sum_and_only_confirmed_total(tmp_path, times, total):
    from src.gimap.features.analyze.application.batch_export import _write_converted_frame

    stack = _timed_stack(tmp_path / "input.nxs", times, units="s")
    with h5py.File(stack, "r+") as data:
        data["entry/instrument/detector/data"][0, 7, 9] = 2**25 + 1
    page = _page(_context())
    try:
        page.show()
        page.add_paths([stack])
        _done(page)
        page.sum_group_button.click()
        _done(page)
        current = page.view_model.state.analysis
        row = {}
        image = _write_converted_frame(current, tmp_path / "batch.tif", "tiff", row)
        saved = load_detector_image(image.rename(tmp_path / "renamed.tif"))
        assert saved.metadata["saved_detector_sum"] == 4
        assert saved.metadata.get("exposure_time_s") == total
        assert row["frames_summed"] == 4 and row["total_exposure_s"] == total
        assert row["unconfirmed_exposures"] == int(total is None)
        assert saved.metadata.get("sum_first_unconfirmed") == (3 if total is None else None)
        if total is None:
            assert "input.nxs" in page.sum_summary.text()
            assert "frame 3" in page.sum_summary.text()
            page.add_paths([tmp_path / "renamed.tif"])
            _done(page)
            page.show_frame(1)
            _done(page)
            assert "input 3" in page.sum_summary.text()
        assert current.metadata["raw_sum_maximum"] > 2**25
        np.testing.assert_array_equal(saved.data, current.raw_data if current.raw_data is not None else current.data)
    finally:
        page.dispose()
        page.close()


def test_last_files_sum_names_the_real_preview_even_when_only_a_single_file_follows(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QInputDialog
    from tests.test_assistant_calibration import save_tiff

    paths = [save_tiff(tmp_path / f"part{i}.tif", np.full((32, 32), i, dtype=np.float32)) for i in range(1, 7)]
    page = _page(_context())
    try:
        page.show()
        page.add_paths(paths)
        _done(page)
        page._series_set_sum(4)
        page._options_timer.stop()
        page.show_frame(5)
        _done(page)
        assert page.view_model.state.analysis.frame_total == 1
        assert "1 of 4" in page.sum_summary.text()
        assert "1 of 4" in page.file_chip.full_text()
        assert not page.save_sum_button.isVisible()
        assert page.sum_last_button.isVisible()
        monkeypatch.setattr(QInputDialog, "getInt", lambda *_: (4, False))
        page.sum_last_button.click()
        assert page.view_model.current_path == paths[-1]
        monkeypatch.setattr(QInputDialog, "getInt", lambda *_: (4, True))
        page.sum_last_button.click()
        _done(page)
        frame = page.view_model.state.analysis
        assert frame.path == paths[-4]
        assert [p for p, _ in frame.summed_frames] == paths[-3:]
        assert "4 frames" in page.file_chip.full_text()
        assert "Total exposure unknown" in page.sum_summary.text()
        assert "Rate unavailable" in page.sum_summary.text()
        assert page.save_sum_button.isVisible()
        assert page.sum_group_button.isVisible()
        assert page.sum_group_button.text() == "Show individual frames"
        page.sum_group_button.click()
        _done(page)
        assert page.view_model.current_path == paths[-4]
        assert page.view_model.sum_count == 1
        assert not page.view_model.state.analysis.summed_frames
        assert page.sum_group_button.isHidden()
    finally:
        page.dispose()
        page.close()


def test_last_files_sum_never_crosses_folders_or_adopts_an_arrival_during_the_dialog(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QInputDialog
    from tests.test_assistant_calibration import save_tiff

    data = np.ones((32, 32), np.float32)
    paths = [save_tiff(tmp_path / group / f"{n}.tif", data) for group in ("first", "second") for n in range(3)]
    page = _page(_context())
    try:
        page.show()
        page.add_paths(paths)
        _done(page)
        def choose(*args):
            assert args[4:6] == (2, 3)
            page.add_paths([save_tiff(tmp_path / "second" / "new.tif", data)])
            return 3, True
        monkeypatch.setattr(QInputDialog, "getInt", choose)
        page.sum_last_button.click()
        _done(page)
        assert page.view_model.sum_count == 1
        assert not page.view_model.state.analysis.summed_frames
    finally:
        page.dispose()
        page.close()


def test_summing_a_saved_sum_marks_inputs_as_images_even_after_another_reopen(tmp_path):
    from tests.test_assistant_calibration import save_tiff

    stack = _timed_stack(tmp_path / "input.nxs", [500, 4000, 500, 1000])
    page = _page(_context())
    try:
        page.show()
        page.add_paths([stack])
        _done(page)
        page.sum_group_button.click()
        _done(page)
        group = page.view_model.state.analysis
        folder = tmp_path / "images"
        folder.mkdir()
        image = save_detector_sum(group, folder)
        other = save_tiff(folder / "first.tif", np.ones(group.shape, np.float32))
        page.sum_group_button.click()
        _done(page)
        page.add_paths([other, image])
        _done(page)
        page._series_set_sum(2)
        page._options_timer.stop()
        page.show_frame(1)
        _done(page)
        combined = page.view_model.state.analysis
        assert combined.path == other and combined.summed_frames == ((image, 0),)
        assert "2 images" in page.file_chip.full_text()
        assert "already summed" in page.sum_summary.text()
        assert "2 frames" not in page.sum_summary.text()
        output = save_detector_sum(combined, tmp_path)
        page.sum_group_button.click()
        _done(page)
        page.add_paths([output])
        _done(page)
        page.show_frame(3)
        _done(page)
        assert "2 images" in page.sum_summary.text()
        assert "already summed" in page.sum_summary.text()
        assert "Rate unavailable" in page.sum_summary.text()
    finally:
        page.dispose()
        page.close()


def test_a_short_sum_says_why_and_a_refused_sum_offers_single_frames(tmp_path):
    """A blind trial set Sum 2 over two files in two folders and read "Showing 1 of 2 frames" with no reason; with
    a combined frame and a frame it holds in one folder the sum was refused, the list said the frame was
    unreadable and nothing led back. The short sum names the file that stops it, a refused sum says the frame was
    not analysed (the line above says why) and offers single frames again."""
    from tests.test_assistant_calibration import save_tiff
    from tests.test_detector_positions import _frame, _write
    from src.gimap.features.analyze.application.detector_positions import (
        PositionChoice, check_position, combine_positions, find_position, read_position, reference_position)
    from tests.test_detector_positions import _analysis

    data = np.ones((32, 32), np.float32)
    first = save_tiff(tmp_path / "a" / "0.tif", data)
    other = save_tiff(tmp_path / "b" / "1.tif", data)
    page = _page(_context())
    try:
        page.show()
        page.add_paths([first, other])
        _done(page)
        page._series_set_sum(2)
        page._options_timer.stop()
        page.show_frame(0)
        _done(page)
        assert page.view_model.state.analysis.summed_frames == ()
        said = page.sum_summary.text()
        assert "Showing 1 of 2 frames: the next listed file is in another folder" in said
        assert "of one folder and one format" in said

        held = _write(tmp_path / "c" / "film_pos1.tif", _frame((0, 0)))
        moved = read_position(_write(tmp_path / "c" / "film_pos2.tif", _frame((20, 9), seed=3)), guard_px=3)
        reference = reference_position(_analysis(held, gap_guard_px=3))
        found = find_position(reference, moved)
        check = check_position(reference, moved, found.rows, found.cols, found=found)
        combined = combine_positions(reference, [PositionChoice(moved, found.rows, found.cols, "found", check, found)],
                                     tmp_path / "c")
        page.clear_files()
        _done(page)
        page.add_paths([held, combined])
        _done(page)
        page._series_set_sum(2)
        page._options_timer.stop()
        page.show_frame(0)
        _done(page)
        assert page.view_model.state.analysis is None and "holds" in page.step_rail.detail("data")
        assert "Current frame not analysed" in page.frames_imported_label.text()
        assert page.file_meta.text() == "not analysed"
        assert page.sum_group_button.isVisible() and page.sum_group_button.text() == "Show individual frames"
        page.sum_group_button.click()
        _done(page)
        assert page.view_model.sum_count == 1 and page.view_model.state.analysis.path == held
    finally:
        page.dispose()
        page.close()
