"""An outlying header must travel with the frame, even in a sum or after re-opening a series."""
import json
from types import SimpleNamespace

import numpy as np

from src.gimap.features.analyze.application import (
    AnalysisRequest, AnalyzeFrame, BatchChoices, BatchRun, batch_record, readme_text,
)
from src.gimap.features.analyze.application.geometry_checks import geometry_checks, header_conflicts
from src.gimap.features.analyze.application.series_map import (
    build_series_map, frame_key, row_label, series_header, series_record,
)
from src.gimap.features.analyze.presentation.batch_texts import batch_end_text, end_toast_text, geometry_notice
from src.gimap.features.analyze.presentation.bindings.project import _row_from, _row_record
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from src.gimap.shared.geometry import InstrumentProfile
from tests.test_analyze_frames_and_center import FakeFrames, SHAPE, _geometry, _symmetric_frame


def test_sum_checks_all_members_even_after_reuse(tmp_path):
    class Source(FakeFrames):
        def load(self, path, frame_index=0):
            image = super().load(path, frame_index)
            image.metadata.update(header_wavelength_angstrom=[1, None, 1.2][frame_index],
                                  header_distance_m=[2, None, 2][frame_index])
            return image

    path = tmp_path / "scan.nxs"
    source = Source({path.name: [_symmetric_frame()] * 3})
    analyze = AnalyzeFrame(source, InMemoryInstrumentProfileRepository([InstrumentProfile("Test", _geometry(), "Test", SHAPE)]))
    request = AnalysisRequest(path, 0, mode="gisaxs", summed_frames=((path, 1), (path, 2)))
    result = analyze(request)
    for frame in (result, analyze(request, loaded=result)):
        assert geometry_checks(frame) == (("unverified", None, 2000, 2), ("conflict", 1.2, 1, 3))
        assert header_conflicts(frame)[1]["header"] == "1.2"
        assert frame.metadata["header_wavelength_angstrom"] == 1
        np.testing.assert_allclose(frame.data, 3 * _symmetric_frame())
    assert len(source.loads) == 3


def _frame(path, index, wave):
    return SimpleNamespace(path=path, frame_index=index, frame_count=12, summed_frames=(),
                           geometry=_geometry(), metadata=dict(distance_m=2, wavelength_angstrom=wave))


def test_sparse_map_and_project_keep_original_numbers_and_values(tmp_path):
    path = tmp_path / "scan.nxs"
    x = np.arange(10, dtype=float)
    rows = [(x, x + 1, "q", row_label(_frame(path, i, w)), (path, i)) for i, w in [(2, 1), (6, 1.3)]]
    saved = [_row_from(json.loads(json.dumps(_row_record(row, False)))) for row in rows]
    series = build_series_map(saved, "radial", numbers={frame_key(path, i): i + 1 for i in [2, 6]})
    assert "frame 7: wavelength header 1.3 A, used 1 A" in "\n".join(series_header(series))
    first, second = series_record(series)["rows"]
    assert first["header_checks"]["wavelength_A"]["status"] == "within_tolerance"
    assert second["header_checks"]["wavelength_A"]["status"] == "conflict"
    assert second["header_checks"]["distance_mm"]["status"] == "within_tolerance"
    np.testing.assert_array_equal(series.x, x)


def test_batch_completion_is_a_warning_even_if_all_columns_were_written(tmp_path):
    run = BatchRun(BatchChoices(tables=True), tmp_path, "scan")
    for number, wave in [(3, None), (7, 1.2)]:
        run.frames.append(str(number))
        run.header_checks.append((number, geometry_checks(_frame(tmp_path / "scan.nxs", number - 1, wave))))
    assert batch_end_text(run, seconds=2)[1] == "warning"
    assert "Wavelength" in end_toast_text(run) and "7" in end_toast_text(run)
    assert "frame 7: wavelength" in readme_text(run.choices, batch="scan", frame="f", frames=2, curves=[], run=run)
    first, second = batch_record(run, [])["header_checks"]
    assert first["wavelength_A"]["status"] == "unverified"
    assert second["number"] == 7 and second["wavelength_A"]["header"] == 1.2
    assert "…" in geometry_notice([(i, run.header_checks[1][1]) for i in range(1, 51)])


def test_distance_warning_uses_applied_geometry_and_clears_after_reduction(tmp_path):
    frame = _frame(tmp_path / "test.nxs", 0, 1)
    frame.metadata["distance_m"] = 1.5
    before = row_label(frame)
    distance, wave = before.header_checks
    assert distance == ("conflict", 1500, 2000, 1) and wave[0] == "within_tolerance"
    assert "Detector distance" in geometry_notice([(1, before.header_checks)])
    frame.geometry = SimpleNamespace(distance_m=1.5, wavelength_angstrom=1)
    assert not geometry_notice([(1, row_label(frame).header_checks)])
    assert before.header_checks[0] == distance
