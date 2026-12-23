"""Find Calibration Automatically leaves the tab the person chose in front: the status line says what it did."""

from __future__ import annotations

from types import SimpleNamespace

from src.gimap.features.analyze.presentation.bindings.results_state import ResultsStateMixin
from src.gimap.shared.geometry import DetectorGeometry


def test_the_status_line_says_whether_the_geometry_was_kept_or_replaced() -> None:
    old = DetectorGeometry(172e-6, 172e-6, 1.5833, 179.98, 263.86, 1.0)
    new = DetectorGeometry(172e-6, 172e-6, 1.6334, 179.74, 264.01, 1.0)
    page = SimpleNamespace(_geometry_before_find=old)
    state = SimpleNamespace(analysis=SimpleNamespace(geometry=old, resolution=SimpleNamespace(
        profile=SimpleNamespace(name="Pilatus 1M 981×1043 · beamline_geometry.poni"))))
    page.view_model = SimpleNamespace(state=state)
    found = ResultsStateMixin._geometry_found
    assert found(page) == ("Find Calibration Automatically kept the geometry in use: profile “Pilatus 1M 981×1043 · "
                           "beamline_geometry.poni”, 1583.3 mm.")
    state.analysis.geometry = new
    state.analysis.resolution.profile.name = "Pilatus 1M 981×1043"
    assert found(page) == ("Find Calibration Automatically set the geometry: profile “Pilatus 1M 981×1043”, 1633.4 mm "
                           "(was 1583.3 mm).")
    page._geometry_before_find = new.with_beam_center(180.5, 264.01)  # the centre moved, the distance not
    assert found(page) == "Find Calibration Automatically set the geometry: profile “Pilatus 1M 981×1043”, 1633.4 mm."
    page._geometry_before_find = None
    assert found(page).endswith("1633.4 mm.")
    state.analysis.geometry = None
    assert found(page) == ""
