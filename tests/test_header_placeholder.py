"""An unset detector server's header (1.0 Å, 1.0 m) is no geometry to compare with; real disagreements are said once."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.gimap.features.analyze.application.geometry_checks import conflict_lines, geometry_checks, geometry_header
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.header_check import header_geometry, header_placeholder


@pytest.mark.parametrize("distance, wavelength", [
    (1.0, 1.0), (1.0, None), (None, 1.0), (1.0, 0.0), (0.0, 1.0), (1.0, float("nan")), (float("nan"), 1.0),
])
def test_the_defaults_of_an_unset_camserver_are_no_header_values(distance, wavelength):
    assert header_placeholder(distance, wavelength)
    assert header_geometry(distance, wavelength) == (None, None)


@pytest.mark.parametrize("distance, wavelength", [(1.0, 1.54), (0.35, 1.0), (2.1, 0.9), (None, None)])
def test_one_value_of_one_next_to_a_real_value_is_compared_as_usual(distance, wavelength):
    assert not header_placeholder(distance, wavelength)
    assert header_geometry(distance, wavelength) == (distance, wavelength)


def _frame(metadata, *, distance_m=0.3, wavelength=1.54):
    geometry = DetectorGeometry(172e-6, 172e-6, distance_m, 100.0, 100.0, wavelength)
    return SimpleNamespace(geometry=geometry, metadata=metadata, added_geometry_headers=(), summed_frames=())


def test_a_pilatus_frame_with_placeholders_raises_no_geometry_conflict():
    frame = _frame({"distance_m": 1.0, "wavelength_angstrom": 1.0})
    assert geometry_header(frame.metadata) == (None, None)
    checks = geometry_checks(frame)
    assert [check[0] for check in checks] == ["unverified", "unverified"]
    assert conflict_lines([(1, checks)]) == []


def test_a_real_wavelength_disagreement_is_still_found():
    frame = _frame({"distance_m": 1.0, "wavelength_angstrom": 1.3})  # a real λ: the 1.0 m distance is compared too
    distance, wave = geometry_checks(frame)
    assert distance[0] == "conflict" and wave[0] == "conflict"


def test_a_batch_summarises_its_conflicting_frames_in_one_line():
    conflict = (("within_tolerance", 300.0, 300.0, 1), ("conflict", 1.3, 1.54, 1))
    fine = (("within_tolerance", 300.0, 300.0, 1), ("within_tolerance", 1.54, 1.54, 1))
    rows = [(1, conflict), (2, conflict), (3, conflict), (4, fine), (7, conflict)]
    lines = conflict_lines(rows)
    assert len(lines) == 1
    assert "4 frames (1–3, 7)" in lines[0] and "frame 1: wavelength header 1.3 A, used 1.54 A" in lines[0]
