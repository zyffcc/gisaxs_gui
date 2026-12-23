"""The candidate table of Geometry Calibration in a narrow window: the standard's formula in place of its full name,
so that the columns which tell the solutions apart (matched rings, confidence) stay shown longer."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.gimap.features.calibration.domain import MatchedRing  # noqa: E402
from src.gimap.features.calibration.presentation.bindings.result_preview import _short_standard  # noqa: E402
from src.gimap.shared.detector_io import DetectorImage  # noqa: E402

import test_release2_calibration_edges as edges  # noqa: E402


def test_the_formula_a_standard_name_ends_with():
    assert _short_standard("Silver behenate (AgBH)") == "AgBH"
    assert _short_standard("山嵛酸银（AgBH）") == "AgBH"  # full-width parentheses of the Chinese names
    assert _short_standard("⚠ Silicon (Si)") == "⚠ Si"
    assert _short_standard("LaB6 + CeO2 mixture") == "LaB6 + CeO2 mixture"
    assert _short_standard("Manual") == "Manual"


def test_a_narrow_table_names_the_formula_and_a_wide_one_the_full_name(tmp_path):
    app = edges._app()
    dialog = edges.GeometryCalibrationDialog(app_context=edges._context())
    try:
        dialog.resize(1180, 760)
        dialog.show()
        data = np.ones((edges.ROWS, edges.COLUMNS), dtype=np.float32)
        dialog._image_loaded(DetectorImage(data, np.zeros(data.shape, dtype=bool), tmp_path / "frame.cbf"))
        edges._settle(app, 0.2)
        rings = [MatchedRing(i, 0.1076 * (i + 1), 150.0 * (i + 1), 150.0 * (i + 1), 0.1) for i in range(5)]
        best = edges.CalibrationCandidate("agbh", 180.0, 264.0, 1633.42, matched_ring_count=5, rms_residual_px=0.14,
                                          confidence="High", matched_rings=rings,
                                          detected_peak_radii_px=[150.0 * (i + 1) for i in range(5)])
        result = edges._result(tmp_path / "frame.cbf", 180.0, 264.0)
        result.candidates = [best, edges._candidate(10.0, 20.0, 816.1)]
        result.selected_candidate = best
        edges._show(dialog, result)
        table = dialog.candidate_table
        edges._until(app, lambda: table.isColumnHidden(2))
        assert table.item(0, 0).text() == "AgBH"
        assert "Silver behenate (AgBH)" in table.item(0, 0).toolTip()
        def state():
            return table.item(0, 0).text(), tuple(table.isColumnHidden(column) for column in range(6))

        for width in range(1180, 2401, 60):  # at every width the table settles: fitting again changes nothing
            dialog.resize(width, 900)
            edges._settle(app, 0.05)
            dialog._fit_candidate_columns()
            settled = state()
            dialog._fit_candidate_columns()
            assert state() == settled, width
        dialog.resize(2400, 900)
        edges._until(app, lambda: table.item(0, 0).text() != "AgBH", 5.0)
        assert not any(table.isColumnHidden(column) for column in range(6))  # all fit: the full name again
        assert table.item(0, 0).text() == "Silver behenate (AgBH)"
    finally:
        edges._dispose(dialog)
