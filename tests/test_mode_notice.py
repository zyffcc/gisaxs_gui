"""A mode chosen by hand that disagrees with the frames is pointed out with Use Auto once, not once for every file
of a folder of single-frame files; the status line says it on every frame."""

from __future__ import annotations

from pathlib import Path

from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from tests.test_analyze_workspace import _context, _done, _page
from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH, giwaxs_frame, save_tiff


def test_use_auto_is_offered_once_for_a_folder_of_single_frames(tmp_path: Path, monkeypatch) -> None:
    from src.gimap.features.analyze.presentation.bindings import frame_checks

    toasts = []
    monkeypatch.setattr(frame_checks, "show_toast", lambda parent, text, **options: toasts.append(text))
    paths = [save_tiff(tmp_path / f"film_{number:05d}.tif", giwaxs_frame(seed=number)) for number in range(3)]
    geometry = DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1], WAVELENGTH, 0.2)
    page = _page(_context(InMemoryInstrumentProfileRepository([InstrumentProfile("synthetic", geometry, None, SHAPE)])))
    try:
        page.choose_mode("gisaxs")
        page.add_paths([str(path) for path in paths])
        _done(page)
        for row in (0, 1, 2):
            page.file_list.setCurrentRow(row)
            _done(page)
            assert page.view_model.state.analysis.detected_kind == "giwaxs"  # (q up to 1.9 Å⁻¹)
            assert "This frame looks like GIWAXS but GISAXS is selected" in page.status_text()
        assert toasts == ["This frame looks like GIWAXS but GISAXS is selected"]
        page.clear_files()  # another data set: pointed out again
        page.add_paths([str(paths[0])])
        _done(page)
        assert len(toasts) == 2
    finally:
        page.dispose()
        page.close()
