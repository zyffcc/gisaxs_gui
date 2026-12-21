"""Auto's choice between grazing incidence and transmission for a small-angle frame without an incidence angle.

A sample in transmission scatters as strongly below the beam as above it; at grazing incidence the sample shadows
everything below its horizon (``analyze/domain/ring_frame.below_beam_ratio``, ``analyze/application/technique``).
All frames here are synthetic."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.gimap.features.analyze.application import AnalysisRequest, AnalyzeFrame
from src.gimap.features.analyze.application.technique import BY_NAME, BY_SYMMETRY, GRAZING_INSTEAD, TechniqueGuess
from src.gimap.features.analyze.domain.ring_frame import below_beam_ratio
from src.gimap.features.analyze.infrastructure.adapters import DetectorIoFrameSource
from src.gimap.shared.geometry import DetectorGeometry, best_profile
from src.gimap.shared.geometry.poni import format_poni

SHAPE = (400, 360)
PIXEL = 172e-6


def _geometry(cx: float, cy: float) -> DetectorGeometry:
    return DetectorGeometry(PIXEL, PIXEL, 2.0, cx, cy, 1.0)


def _polar(cx: float, cy: float):
    rows, columns = np.indices(SHAPE)
    dx, dy = columns + 0.5 - cx, rows + 0.5 - cy
    return np.hypot(dx, dy), dx, dy


def _transmission(cx: float, cy: float, seed: int = 1) -> np.ndarray:
    """Particles in solution: isotropic scattering, a beam stop and its holder hanging straight down, unmasked."""
    radius, dx, dy = _polar(cx, cy)
    expected = 2000.0 / (1.0 + (radius / 30.0) ** 3) + 3.0
    expected[radius < 15] = 0.2
    expected[(np.abs(dx) <= 4) & (dy > 0)] = 0.2
    return np.random.default_rng(seed).poisson(expected).astype(np.float32)


def _grazing(cx: float, cy: float, seed: int = 2) -> np.ndarray:
    """Scattering above the sample horizon (5 px above the direct beam), a flat detector background below it."""
    radius, dx, dy = _polar(cx, cy)
    expected = np.full(SHAPE, 5.0)
    above = dy < -5
    expected[above] += 2000.0 / (1.0 + (radius[above] / 25.0) ** 2)
    expected[above & (np.abs(dx) <= 2)] += 500.0  # the specular rod
    return np.random.default_rng(seed).poisson(expected).astype(np.float32)


def _detect(data: np.ndarray, cx: float, cy: float):
    valid = np.ones(data.shape, bool)
    return TechniqueGuess().detect(Path("sample_0001.tif"), (0, ()), data, valid, _geometry(cx, cy), None)


def test_a_sample_in_transmission_without_rings_is_taken_as_transmission():
    technique, note, evidence = _detect(_transmission(180.3, 200.7), 180.3, 200.7)
    assert (technique, note, evidence) == ("transmission", BY_SYMMETRY, True)


def test_a_grazing_frame_with_a_flat_background_below_the_beam_stays_gisaxs():
    data = _grazing(180.3, 300.6)
    low, middle, high = below_beam_ratio(data, np.ones(SHAPE, bool), 180.3, 300.6)
    assert middle < 0.25
    assert _detect(data, 180.3, 300.6) == ("gisaxs", None, True)  # the shadowed lower half is evidence


def test_an_upside_down_grazing_frame_is_not_taken_as_transmission():
    data = _grazing(180.3, 300.6)[::-1].copy()
    assert _detect(data, 180.3, SHAPE[0] - 300.6)[0] == "gisaxs"


def test_choosing_saxs_for_a_frame_that_shows_nothing_below_the_beam_is_no_mismatch(tmp_path):
    """The beam at the lower edge: nothing below it is measured, so nothing tells grazing incidence from transmission.
    Auto takes GISAXS by the angles; choosing SAXS is not pointed out as a mismatch."""
    cx, cy = 180.3, 399.0
    data = _transmission(cx, cy)
    assert below_beam_ratio(data, np.ones(SHAPE, bool), cx, cy) is None
    path = tmp_path / "edge_0001.tif"
    Image.fromarray(data.astype(np.int32)).save(path)
    (tmp_path / "edge.poni").write_text(format_poni(_geometry(cx, cy), shape=SHAPE), encoding="utf-8")

    analyze = AnalyzeFrame(DetectorIoFrameSource(), _Store())
    automatic = analyze(AnalysisRequest(path))
    assert automatic.kind == "gisaxs"
    chosen = analyze(AnalysisRequest(path, mode="transmission"))
    assert chosen.kind == "transmission" and chosen.detected_kind is None


class _Store:
    def load_all(self):
        return []

    def find(self, _name):
        return None

    def save(self, _profile):
        pass

    def match(self, *, detector_name, shape):
        return best_profile([], detector_name=detector_name, shape=shape)


def test_a_frame_taken_as_transmission_by_its_scattering_says_how_to_go_back(tmp_path):
    """The αi field is greyed out in transmission: after Auto's guess from the scattering, the status says to choose
    GISAXS or GIWAXS for a grazing-incidence frame. A file named after a calibrant does not need saying."""
    cx, cy = 180.3, 200.7
    analyze = AnalyzeFrame(DetectorIoFrameSource(), _Store())
    for name, notes in (("sample_0001.tif", [BY_SYMMETRY, GRAZING_INSTEAD]), ("agbh_0001.tif", [BY_NAME])):
        path = tmp_path / name
        Image.fromarray(_transmission(cx, cy).astype(np.int32)).save(path)
        (tmp_path / (path.stem + ".poni")).write_text(format_poni(_geometry(cx, cy), shape=SHAPE), encoding="utf-8")
        analysis = analyze(AnalysisRequest(path))
        assert analysis.kind == "transmission"
        assert [message for message in analysis.messages if message in (BY_NAME, BY_SYMMETRY, GRAZING_INSTEAD)] == notes
