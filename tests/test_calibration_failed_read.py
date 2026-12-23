"""A file Geometry Calibration cannot read leaves the image (and the solution) of the last read on screen: the path
bar names that image again and the status says what is still shown, not only that the read failed."""

import sys
from pathlib import Path

import numpy as np
from PyQt5.QtWidgets import QMessageBox

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.gimap.shared.detector_io import DetectorImage  # noqa: E402

import test_release2_calibration_edges as edges  # noqa: E402


def test_a_failed_read_names_the_image_and_solution_still_shown(tmp_path, monkeypatch):
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args, **_kwargs: warned.append(args[2]))
    app = edges._app()
    dialog = edges.GeometryCalibrationDialog(app_context=edges._context())
    try:
        dialog.resize(1180, 760)
        dialog.show()
        data = np.ones((edges.ROWS, edges.COLUMNS), dtype=np.float32)
        frame = tmp_path / "agbh_0001.cbf"
        dialog._image_loaded(DetectorImage(data, np.zeros(data.shape, dtype=bool), frame))
        edges._settle(app, 0.2)
        dialog._image_failed(str(tmp_path / "geometry.json"), FileNotFoundError("geometry.json"))
        assert warned and dialog.path_edit.text() == str(frame)
        assert dialog.job_status.message_label.text() == "Could not read geometry.json: agbh_0001.cbf is still shown."
        edges._show(dialog, edges._result(frame, 100.0, 200.0))
        dialog._image_failed(str(tmp_path / "other.edf"), OSError("broken"))
        assert dialog.job_status.message_label.text() == (
            "Could not read other.edf: agbh_0001.cbf and its solution are still shown.")
        assert not dialog._running  # not left in the running state
    finally:
        edges._dispose(dialog)
