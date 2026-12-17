"""Pixel comparisons must be possible without inventing a calibration."""

import json

import numpy as np
import pytest
from PIL import Image
from PyQt5.QtWidgets import QDialog

from src.gimap.features.analyze.application import (
    AnalysisRequest, AnalyzeFrame, BatchChoices, ExportAnalysis, FrameJob, FrameTools, run_frame_job,
)
from src.gimap.features.analyze.bootstrap import create_analyze_view_model
from src.gimap.features.analyze.infrastructure.adapters import CsvCurveWriter, DetectorIoFrameSource
from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog
from src.gimap.features.analyze.presentation.page import AnalyzePage
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from tests.test_analyze_workspace import _app, _context
from tests.test_assistant_calibration import save_tiff
from tests.test_giwaxs_workspace import _settle


def test_detector_pictures_and_data_share_a_batch_without_geometry(tmp_path, monkeypatch):
    _app()
    folder = tmp_path / "sequence"
    data = np.linspace(-2, 80, 120 * 160, dtype=np.float32).reshape(120, 160)
    frames = [data * factor for factor in (1, 4, 0.5)]
    for index, frame in enumerate(frames):
        save_tiff(folder / f"part{index}.tif", frame)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([]))))
    target = tmp_path / "pictures"

    def accept(dialog):
        assert "Without geometry" in dialog.notes_label.text()
        dialog.destination_edit.setText(str(target))
        dialog.subfolder_check.setChecked(False)
        assert not dialog.export_button.isEnabled()
        assert not dialog.output_checks["q_map_image"].isEnabled()
        assert not dialog.output_checks["tables"].isChecked()
        dialog.output_checks["detector_image"].setChecked(True)
        assert dialog.image_scale_combo.currentData() == "screen"
        assert "brightest frame" in dialog.image_scale_label.text()
        auto = dialog.image_scale_combo.findData("auto")
        dialog.image_scale_combo.setCurrentIndex(auto)
        dialog.output_checks["frames"].setChecked(True)
        assert dialog.image_scale_combo.currentData() == "auto"
        assert "compare brightness" in dialog.image_scale_label.text()
        dialog.image_scale_combo.setCurrentIndex(dialog.image_scale_combo.findData("screen"))
        assert "brightest frame" in dialog.image_scale_label.text()
        dialog.output_checks["frames"].setChecked(True)
        assert dialog.choices().detector_only and dialog.export_button.isEnabled()
        return QDialog.Accepted

    try:
        page.show()
        page.add_paths([str(folder)])
        _settle(page, lambda: page.view_model.state.analysis is not None)
        assert page.view_model.state.analysis.geometry is None
        page.detector_view.log_check.setChecked(False)
        page.detector_view.levels.set_context("detector")
        page.detector_view.levels.fix(-8.0, 100.0)
        assert page._fixed_pictures() == ("detector_image",)
        page.detector_view.log_check.setChecked(True)
        assert page._fixed_pictures() == ()
        page.detector_view.log_check.setChecked(False)
        monkeypatch.setattr(BatchExportDialog, "exec_", accept)
        page.batch_export_dialog()
        _settle(page, lambda: not page.batch_running(), timeout_s=120)
        assert "Exported 3/3" in page.status_text(), page.status_text()
        record = json.loads((target / "sequence_batch.json").read_text(encoding="utf-8"))
        assert record["pictures"]["detector"] == [-8.0, 100.0]
        assert [row["written_dtype"] for row in record["converted_frames"]] == ["float32"] * 3
        assert [row["frame"] for row in record["converted_frames"]] == record["frames"]
        clipped = record["pictures"]["detector_pixels_outside_limits"]
        assert [row["above"] for row in clipped] == [int(np.count_nonzero(frame > 100)) for frame in frames]
        assert [row["below"] for row in clipped] == [0, 0, 0]
        assert record["settings_of_first_frame"]["geometry"] is None
        assert len(list((target / "images").glob("*_detector.png"))) == 3
        assert not list(target.rglob("*.csv"))
        raw = sorted((target / "frames").glob("*.tif"))
        assert len(raw) == 3
        for path, expected in zip(raw, frames):
            with Image.open(path) as image:
                np.testing.assert_array_equal(np.asarray(image), expected)
        assert page._fixed_pictures() == ("detector_image",)
        # Another series with the same folder name must not inherit those limits.
        other = tmp_path / "next" / "sequence"
        save_tiff(other / "part0.tif", data)
        save_tiff(other / "part1.tif", data)
        page.clear_files()
        assert page.detector_view.levels.state_for("detector").auto
        assert page.detector_view.levels.state_for("detector").fixed is None
        page.add_paths([str(other)])
        _settle(page, lambda: page.view_model.state.analysis is not None)

        def cancel(dialog):
            dialog.output_checks["detector_image"].setChecked(True)
            # the remembered choice stays “the limits on screen”: now those of this series' frame, not the old ones
            assert dialog.choices().image_scale == "screen"
            return QDialog.Rejected

        monkeypatch.setattr(BatchExportDialog, "exec_", cancel)
        page.batch_export_dialog()
        assert page._fixed_pictures() == ()
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


@pytest.mark.parametrize("extra", [
    {"tables": True}, {"q_map": True}, {"q_map_image": True}, {"fit_input": True}, {"cake": True},
    {"nxcansas": True}, {"per_frame": True}, {"fit": "peaks"}, {"fit": "model"},
])
def test_mixed_requests_never_lose_q_outputs_silently(tmp_path, extra):
    choices = BatchChoices(**{"tables": False, "frames": True, **extra})
    path = save_tiff(tmp_path / "blank.tif", np.ones((32, 32)))
    job = FrameJob(index=0, request=AnalysisRequest(path=path), choices=choices, destination=tmp_path / "out")
    tools = FrameTools(AnalyzeFrame(DetectorIoFrameSource(), None), ExportAnalysis(CsvCurveWriter()))
    with pytest.raises(ValueError, match="No instrument profile"):
        run_frame_job(tools, job)
    assert not list(job.destination.rglob("*.tif"))


@pytest.mark.parametrize("bounds", [None, (1, 1), (3, 1), (0, 1), (float("nan"), 1)])
def test_bad_fixed_log_limits_never_become_per_frame_colours(tmp_path, bounds):
    path = save_tiff(tmp_path / "frame.tif", np.ones((32, 32)))
    job = FrameJob(index=0, request=AnalysisRequest(path=path), destination=tmp_path / "out",
                   choices=BatchChoices(tables=False, detector_image=True, image_scale="screen"),
                   display={"detector": bounds, "log": True})
    tools = FrameTools(AnalyzeFrame(DetectorIoFrameSource(), None), ExportAnalysis(CsvCurveWriter()), object())
    with pytest.raises(ValueError, match="colour limits"):
        run_frame_job(tools, job)
    assert not list(job.destination.rglob("*.png"))


def test_settings_with_geometry_preserve_the_output_folder_and_new_export_choices(tmp_path):
    from src.gimap.features.analyze.domain import SeriesCorrection

    _app()
    new = BatchChoices(q_map=True)
    dialog = BatchExportDialog(
        frames=3, files=1, stem="run", settings_text="", choices=BatchChoices(frames=True),
        destination=tmp_path, subfolder=False, series=SeriesCorrection(align_distance=True),
        curve_options=[], no_geometry=True, load_settings=lambda: ("geometry", [], new, False),
    )
    try:
        assert not dialog.export_button.isEnabled()
        dialog.align_check.setChecked(False)
        assert dialog.export_button.isEnabled()
        dialog.load_settings_button.click()
        assert dialog.resume_options == (new, tmp_path, False)
    finally:
        dialog.close()


def test_converted_tiff_summary_uses_real_types_even_in_mixed_batches(tmp_path):
    from types import SimpleNamespace
    from src.gimap.features.analyze.presentation.batch_texts import written_text

    run = SimpleNamespace(files=[], destination=tmp_path / "out", converted_frames=[])
    tools = FrameTools(AnalyzeFrame(DetectorIoFrameSource(), None), ExportAnalysis(CsvCurveWriter()))
    for index, dtype in enumerate((np.int32, np.float32)):
        data = np.arange(1024, dtype=dtype).reshape(32, 32)
        data[4, 7] = -1 if index == 0 else -1.375
        path = tmp_path / f"part{index}.tif"
        Image.fromarray(data).save(path)
        outcome = run_frame_job(tools, FrameJob(index=index, request=AnalysisRequest(path=path),
                                destination=run.destination, choices=BatchChoices(frames=True, tables=False)))
        record = outcome.metadata["converted_frame"]
        with Image.open(outcome.written[0]) as image:
            assert record["written_dtype"] == np.asarray(image).dtype.name == data.dtype.name
            np.testing.assert_array_equal(np.asarray(image), data)
        run.files.extend(outcome.written)
        run.converted_frames.append(record)
        assert ("float32" in written_text(run)) == bool(index)
        assert "int32" in written_text(run)
