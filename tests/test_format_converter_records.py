"""Reusing an output folder keeps earlier conversions and their provenance together."""

import json
from pathlib import Path

import pytest

from tests.test_format_converter_headers import _convert, _stack, LocalSourceRepository, local_files


def test_repeated_conversion_keeps_previous_records_and_pairs_new_ones(tmp_path):
    source = LocalSourceRepository().inspect_source(_stack(tmp_path / "stack.nxs"))
    out = tmp_path / "out"
    first = _convert([source], out, "TIFF")
    old = {p: p.read_bytes() for p in out.iterdir()}
    again = _convert([source], out, "TIFF")
    assert all(p.read_bytes() == data for p, data in old.items())
    assert Path(first.report_path).name == "conversion_report.json"
    assert Path(again.report_path).name == "conversion_report_001.json"
    record = json.loads(Path(again.report_path).read_text(encoding="utf-8"))
    metadata = json.loads((out / "conversion_metadata_001.json").read_text(encoding="utf-8"))
    assert [row["output"] for row in metadata] == [row["output"] for row in record["succeeded"]]
    assert all(Path(row["output"]).stem.endswith("_001") for row in metadata)
    # A previous conversion may have stopped after writing just the metadata.
    (out / "conversion_metadata_002.json").write_text("earlier", encoding="utf-8")
    third = _convert([source], out, "TIFF")
    assert Path(third.report_path).name == "conversion_report_003.json"
    assert (out / "conversion_metadata_002.json").read_text(encoding="utf-8") == "earlier"


def test_orphan_sidecar_is_protected_even_when_image_name_is_available(tmp_path):
    source = LocalSourceRepository().inspect_source(_stack(tmp_path / "stack.nxs"))
    out = tmp_path / "out"
    out.mkdir()
    prior = out / "stack_000001.json"
    prior.write_text("unrelated", encoding="utf-8")
    with pytest.raises(FileExistsError):
        _convert([source], out, "TIFF", single_metadata_file=False, add_suffix=False)
    report = _convert([source], out, "TIFF", single_metadata_file=False)
    assert prior.read_text(encoding="utf-8") == "unrelated"
    first = Path(report.succeeded[0]["output"])
    assert first.name == "stack_000001_001.tif"
    assert json.loads(first.with_suffix(".json").read_text(encoding="utf-8"))["output"] == str(first)


def test_failed_retry_keeps_first_run_and_discards_only_its_new_sidecar(tmp_path, monkeypatch):
    source = LocalSourceRepository().inspect_source(_stack(tmp_path / "stack.nxs", 2))
    out = tmp_path / "out"
    _convert([source], out, "TIFF", single_metadata_file=False)
    before = {p: p.read_bytes() for p in out.iterdir()}
    real_writer = local_files.write_frame

    def fail_first(path, *args, **kwargs):
        if Path(path).stem == "stack_000001_001":
            Path(path).write_bytes(b"partial")
            raise OSError("no space")
        return real_writer(path, *args, **kwargs)

    monkeypatch.setattr(local_files, "write_frame", fail_first)
    report = _convert([source], out, "TIFF", single_metadata_file=False)
    assert [row["frame"] for row in report.failed] == [1]
    assert [row["frame"] for row in report.succeeded] == [2]
    assert all(p.read_bytes() == data for p, data in before.items())
    assert not list(out.glob("stack_000001_001.*"))
    assert (out / "stack_000002_001.json").is_file()


def test_completion_names_the_report_and_opens_it(qt_application, tmp_path, monkeypatch):
    from src.gimap.features.format_converter.presentation import progress_dialog

    source = LocalSourceRepository().inspect_source(_stack(tmp_path / "stack.nxs", 1))
    out = tmp_path / "out"
    out.mkdir()
    (out / "conversion_report.json").write_text("prior", encoding="utf-8")
    report = _convert([source], out, "TIFF")
    dialog = progress_dialog.ConversionProgressDialog(str(out))
    try:
        dialog.complete(report)
        assert "conversion_report_001.json" in dialog.result.text()
        assert "64-bit" not in dialog.result.text()
        opened = []
        monkeypatch.setattr(progress_dialog.QDesktopServices, "openUrl",
                            lambda url: opened.append(url.toLocalFile()) or False)
        dialog.report_button.click()
        assert [Path(each) for each in opened] == [Path(report.report_path)]  # a URL's path: / on Windows too
    finally:
        dialog.close()


def test_values_beyond_float32_make_a_64_bit_tiff_that_the_completion_names(qt_application, tmp_path):
    """Non-integer floats go to a 32-bit TIFF as before; only values a 32-bit float cannot hold make a
    64-bit one, and the dialog and the record say so."""
    import fabio
    import h5py
    import numpy as np
    from src.gimap.features.format_converter.presentation.progress_dialog import ConversionProgressDialog

    data = np.full((2, 20, 30), 0.25)
    data[1, 3, 4] = 1e40
    path = tmp_path / "wide.nxs"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("/entry/data/data", data=data)
    source = LocalSourceRepository().inspect_source(path)
    out = tmp_path / "out"
    report = _convert([source], out, "TIFF")
    assert not report.failed
    assert [row["written_dtype"] for row in report.succeeded] == ["float32", "float64"]
    assert all(row["tiff_readback"] == "verified" for row in report.succeeded)
    with fabio.open(report.succeeded[1]["output"]) as saved:
        assert saved.data.dtype == np.float64 and saved.data[3, 4] == 1e40
    records = json.loads(next(out.glob("conversion_metadata*.json")).read_text(encoding="utf-8"))
    assert "tiff_sample" not in records[0]["pixel_values"] and "64-bit" in records[1]["pixel_values"]["tiff_sample"]
    dialog = ConversionProgressDialog(str(out))
    try:
        dialog.complete(report)
        assert "64-bit float TIFF for 1 of 2 frames" in dialog.result.text()
        assert "Pixel values unchanged: written as stored in the source." in dialog.result.text()
    finally:
        dialog.close()
    # a frame of floats in CBF, or rescaled to uint16, is said to be changed
    from src.gimap.features.format_converter.domain.rules import values_kept
    assert [values_kept(np.float64, "CBF", "original"), values_kept(np.int32, "CBF", "original"),
            values_kept(np.uint32, "TIFF", "scale_uint16"), values_kept(np.uint32, "TIFF", "float32"),
            values_kept(np.float32, "HDF5", "float32")] == ["truncated", "unchanged", "rescaled", "float32",
                                                             "unchanged"]
    report.succeeded[1]["values"] = "rescaled"
    dialog = ConversionProgressDialog(str(out))
    try:
        dialog.complete(report)
        assert "Pixel values rescaled onto 0–65534" in dialog.result.text() and "unchanged" not in dialog.result.text()
    finally:
        dialog.close()


@pytest.mark.parametrize("kind", ["int32", "uint32"])
def test_large_counts_reach_the_tiff_without_float32_rounding(tmp_path, kind):
    import fabio
    import h5py
    import numpy as np
    from src.gimap.shared.detector_io import load_detector_image

    data = np.full((2, 20, 30), 7, dtype=kind)
    data[1, 0, :8] = np.arange(2**24 - 2, 2**24 + 6)
    data[1, 1, :2] = [2**31 - 1, -1 if kind == "int32" else 2**32 - 2]
    path = tmp_path / "large.nxs"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("/entry/instrument/detector/data", data=data)
    raw = load_detector_image(path, frame_idx=1)
    np.testing.assert_array_equal(raw.data, data[1])
    assert load_detector_image(path).data.dtype == np.float32
    source = LocalSourceRepository().inspect_source(path)
    source.selected_frames = [1]
    result = _convert([source], tmp_path / "out", "TIFF")
    assert not result.failed and len(result.succeeded) == 1
    row = result.succeeded[0]
    assert row["frame"] == 2 and row["tiff_readback"] == "verified"
    with fabio.open(row["output"]) as saved:
        assert saved.data.dtype == data.dtype
        np.testing.assert_array_equal(saved.data, data[1])
    again = load_detector_image(row["output"])
    assert again.metadata["stored_dtype"] == kind
    np.testing.assert_array_equal(again.data, data[1])


def test_silent_corruption_fails_tiff_verification_and_preserves_prior_file(tmp_path, monkeypatch):
    from src.gimap.shared.detector_io import write_frame
    source = LocalSourceRepository().inspect_source(_stack(tmp_path / "input.nxs", 1))
    out = tmp_path / "out"
    out.mkdir()
    old = out / "input_000001.tif"
    old.write_bytes(b"keep")
    def corrupt(path, data, *args, **kwargs):
        wrong = data.copy()
        wrong[0, 0] += 1
        return write_frame(path, wrong, *args, **kwargs)
    monkeypatch.setattr(local_files, "write_frame", corrupt)
    report = _convert([source], out, "TIFF")
    assert not report.succeeded and "TIFF verification failed" in report.failed[0]["error"]
    assert list(out.glob("*.tif")) == [old] and old.read_bytes() == b"keep"


def test_double_values_are_preserved_or_explained_and_large_unsigned_sentinels_stay_missing(tmp_path):
    import h5py
    import numpy as np
    from src.gimap.shared.detector_io import load_detector_image

    path = tmp_path / "double.nxs"
    with h5py.File(path, "w") as handle:
        handle.create_dataset("/entry/data/data", data=np.full((20, 30), np.pi))
    source = LocalSourceRepository().inspect_source(path)
    out = tmp_path / "out"
    report = _convert([source], out, "TIFF")
    # A TIFF holds 32-bit float samples: written, and the record counts the pixels that were rounded.
    assert report.succeeded and report.succeeded[0]["written_dtype"] == "float32"
    record = json.loads(next(out.glob("conversion_metadata*.json")).read_text(encoding="utf-8"))[0]
    assert record["pixel_values"]["values_rounded_to_float32"] == 20 * 30
    exact = _convert([LocalSourceRepository().inspect_source(path)], out, "HDF5")
    assert np.all(load_detector_image(exact.succeeded[0]["output"]).data == np.pi)
    large = np.full((20, 30), 2**53, dtype=np.uint64)
    large[0, 0] = np.iinfo(np.uint64).max
    for i in [0, 1]:
        name = tmp_path / f"large{i}.nxs"
        large[1, 1] = 2**53 + i
        with h5py.File(name, "w") as handle:
            handle.create_dataset("/entry/data/data", data=large)
        if i:
            with pytest.raises(ValueError, match="integer precision"):
                load_detector_image(name)
        else:
            assert np.isnan(load_detector_image(name).data[0, 0])
