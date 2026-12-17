"""One file is an output choice. Its frames must match the successful jobs, including after a write error."""

import json
from pathlib import Path

import h5py
import numpy as np
from PyQt5.QtTest import QTest

from src.gimap.features.format_converter.infrastructure.adapters import LocalSourceRepository
from src.gimap.features.format_converter.infrastructure.adapters import local_files
from tests.test_format_converter_nexus import _convert
from tests.test_format_converter_presentation import FormatConverterDialog, _app, _context


def _inputs(folder):
    for index, dtype in enumerate((np.int32, np.float32)):
        data = np.arange(2 * 24 * 32).reshape(2, 24, 32).astype(dtype)
        if index:
            data = (data - 820) / 32
            data[:, 5, 6] = np.nan
        else:
            data[:, 0, :] = -1
            data[:, 6, 7] = [16777217, 268435459]
        path = folder / f"series_{index}.nxs"
        with h5py.File(path, "w") as f:
            f.create_dataset("/entry/instrument/detector/data", data=data)
        yield path


def test_one_file_offered_next_to_formats_for_nexus_even_before_advanced(tmp_path):
    _app()
    w = FormatConverterDialog(app_context=_context())
    try:
        w.show()
        w.add_paths([str(p) for p in _inputs(tmp_path)])
        w.next_button.click()
        w.next_button.click()
        QTest.qWait(120)
        assert w.container_check.isVisible() and not w.hdf5_format_button.isVisible()
        w.container_check.click()
        assert w._options().container and w._options().output_format == "HDF5"
        assert not w.tiff_format_button.isChecked() and not w.naming_combo.isEnabled()
        assert w.view_model.output_preview(w._options()).file_count == 1
        w.back_button.click()
        w.next_button.click()
        assert w.container_check.isChecked()
        w.tiff_format_button.click()
        assert not w._options().container and w.naming_combo.isEnabled()
        assert w.view_model.output_preview(w._options()).file_count == 4
    finally:
        w.close()


def _merge(tmp_path, **options):
    repo = LocalSourceRepository()
    inputs = [repo.inspect_source(p) for p in _inputs(tmp_path)]
    return _convert(inputs, tmp_path / "out", output_format="HDF5", container=True, **options)


def test_one_file_ignores_disabled_per_frame_name(tmp_path):
    report = _merge(tmp_path, naming_template="{bad}")
    assert len(report.succeeded) == 4


def test_counts_then_subtracted_frames_reopen_without_changing_values_or_masks(tmp_path):
    report = _merge(tmp_path)
    assert len(report.succeeded) == 4 and not report.failed
    repo = LocalSourceRepository()
    again = repo.inspect_source(tmp_path / "out/converted_images.h5")
    assert again.frame_count == 4
    for i, done in enumerate(report.succeeded):
        source = repo.inspect_source(Path(done["source"]))
        expected, mask, original = repo.read_frame(source, done["frame"] - 1)
        frame, actual, info = repo.read_frame(again, i)
        assert info["stored_dtype"] == original["stored_dtype"]
        np.testing.assert_array_equal(actual, mask)
        np.testing.assert_array_equal(frame[~mask], expected[~mask])


def test_merged_report_gives_each_frame_a_path_and_one_action_to_reopen(tmp_path):
    from src.gimap.features.format_converter.presentation.progress_dialog import ConversionProgressDialog
    _app()
    report = _merge(tmp_path, single_metadata_file=False)
    target = tmp_path / "out/converted_images.h5"
    records = json.loads((target.parent / "conversion_metadata.json").read_text(encoding="utf-8"))
    assert len(records) == len(report.succeeded) == 4
    with h5py.File(target) as f:
        for record, item in zip(records, report.succeeded):
            assert record["output_dataset"] == item["output_dataset"]
            assert json.loads(f[item["output_dataset"]].attrs["metadata_json"])["source"] == record["source"]
    opened = []
    dialog = ConversionProgressDialog(str(target.parent))
    dialog.open_converted = lambda path: opened.append(path) or True
    dialog.show()
    try:
        dialog.complete(report)
        assert dialog.inspect_button.isVisible() and "4 frames in converted_images.h5" in dialog.result.text()
        assert "verified" not in dialog.result.text()  # (a merged file is not read back)
        dialog.inspect_button.click()
        assert opened == [str(target.resolve())]
    finally:
        dialog.close()


def test_no_empty_hdf5_after_all_writes_fail_and_existing_file_is_untouched(tmp_path, monkeypatch):
    def interrupted(*args):
        raise OSError("interrupted")

    old = tmp_path / "out" / "converted_images.h5"
    old.parent.mkdir()
    old.write_bytes(b"earlier")
    monkeypatch.setattr(local_files, "_container_mask", interrupted)
    report = _merge(tmp_path)
    assert len(report.failed) == 4 and not report.succeeded
    assert list(old.parent.glob("*.h5")) == [old]
    assert old.read_bytes() == b"earlier"


def test_forced_cast_cannot_still_show_preserve_original_values(tmp_path):
    _app()
    w = FormatConverterDialog(app_context=_context())
    try:
        w.show()
        w.add_paths([str(p) for p in _inputs(tmp_path)])
        w.next_button.click()
        w.next_button.click()
        w.container_check.click()
        for index in (1, 2, 3):
            w.data_mode.setCurrentIndex(index)
            assert not w._options().preserve_values
            assert w.dtype_warning.text()
            w.preserve_values.click()
            assert w._options().data_mode == "original" and not w.dtype_warning.text()
    finally:
        w.close()


def test_first_click_replaces_default_destination_and_second_allows_correction(tmp_path):
    from PyQt5.QtCore import Qt
    _app()
    w = FormatConverterDialog(app_context=_context())
    try:
        w.show()
        w.add_paths([str(p) for p in _inputs(tmp_path)])
        w.next_button.click()
        w.next_button.click()
        QTest.qWait(120)
        edit = w.destination_edit
        assert edit.text()
        QTest.mouseClick(edit, Qt.LeftButton)
        assert edit.selectedText() == edit.text()
        QTest.mouseClick(edit, Qt.LeftButton)
        assert not edit.hasSelectedText()
        QTest.mouseDClick(edit, Qt.LeftButton)
        QTest.mouseRelease(edit, Qt.LeftButton)  # Qt 5's double click leaves the button down for the next test
        QTest.keyClicks(edit, "../out")
        assert w._options().destination == "../out"
    finally:
        w.close()
