"""Fit Peaks in a Window says whether q_z is the one inside the film (invented GIWAXS frame of a lamellar film).

The frame is drawn on the q of the film: λ = 1 Å, αi = 0.15°, αc = 0.12°, a lamellar d = 15.0 Å along the surface
normal. Analysed with αc the out-of-plane peak gives d = 15.0 Å; without, the q_z in vacuum, larger by about
k(sin αi − √(sin²αi − sin²αc)) = 2π (0.0026180 − 0.0015708) = 0.0066 Å⁻¹ (+1.6 %). The fit then gives the bound
for the largest common critical angle at 1 Å, 0.25° > αi: k sin αi + the exit part = 0.017 Å⁻¹, 4.1 %.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application import AnalysisRequest, AnalyzeFrame
from src.gimap.features.analyze.application.peak_window import WindowSetup, fit_peaks_in_window
from src.gimap.features.analyze.application.peak_window_batch import window_curve_of, window_row
from src.gimap.features.analyze.application.peak_window_table import table_comments
from src.gimap.features.analyze.domain.corrections import Corrections
from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps
from src.gimap.integrations.state.instrument_profiles import InMemoryInstrumentProfileRepository
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from src.gimap.shared.refraction_notes import near_sample_plane, refraction_matters, refraction_shift

SHAPE = (320, 240)
GEOMETRY = DetectorGeometry(100e-6, 100e-6, 0.3, 120.0, 300.0, 1.0, 0.15)
CRITICAL = 0.12
D = 15.0


class _Frames:
    def __init__(self, data):
        self.data = data

    def load(self, path, frame_index=0):
        return SimpleNamespace(data=self.data, mask=None, detector_name="Test", metadata={"stored_dtype": "<f4"})

    def frame_count(self, path):
        return 1


def _analyses(tmp_path):
    maps = giwaxs_maps(SHAPE, GEOMETRY.with_critical_angle(CRITICAL))
    q0 = 2 * math.pi / D
    spot = np.exp(-0.5 * ((maps.q - q0) / 0.004) ** 2) * np.exp(-0.5 * (maps.chi_deg / 12.0) ** 2)
    data = (20.0 + 5000.0 * spot).astype(np.float32)
    data[~maps.above_horizon] = 20.0
    path = tmp_path / "film.tif"
    path.write_bytes(b"x")
    use = AnalyzeFrame(_Frames(data), InMemoryInstrumentProfileRepository([InstrumentProfile("t", GEOMETRY, None, SHAPE)]))
    plain = use(AnalysisRequest(path=path, mode="giwaxs", profile_name="t", with_map=False,
                                corrections=Corrections(bad_pixels=False)))
    film = use(AnalysisRequest(path=path, mode="giwaxs", profile_name="t", with_map=False,
                               corrections=Corrections(bad_pixels=False, critical_angle_deg=CRITICAL)))
    return plain, film


def _fit(analysis, key="out_of_plane"):
    curve = window_curve_of(analysis, key)
    return curve, fit_peaks_in_window(curve, WindowSetup(window=(0.36, 0.48), seeds=(0.42,), curve=key))


def test_with_the_critical_angle_the_out_of_plane_peak_gives_the_lamellar_spacing(tmp_path):
    plain, film = _analyses(tmp_path)
    curve, result = _fit(film)
    assert curve.along_normal and curve.critical_angle_deg == CRITICAL
    assert result.ok and result.rows[0].d == pytest.approx(D, abs=0.05)
    assert result.refraction == {"corrected": True, "critical_angle_deg": CRITICAL}
    assert result.refraction_note == "q_z corrected for refraction in the film (αc = 0.12°)."
    assert result.record()["refraction"]["corrected"] is True
    assert "q_z corrected for refraction in the film (αc = 0.12°)." in table_comments(result)

    curve, vacuum = _fit(plain)
    k = 2 * math.pi
    sin_i, sin_c = math.sin(math.radians(0.15)), math.sin(math.radians(CRITICAL))
    incident = k * (sin_i - math.sqrt(sin_i**2 - sin_c**2))  # the αi part of the shift; the αf part is tiny
    assert vacuum.ok and vacuum.rows[0].q - result.rows[0].q == pytest.approx(incident, rel=0.1)
    assert vacuum.rows[0].d < D - 0.15  # 1.6 % too small
    record = vacuum.refraction
    assert record["corrected"] is False and record["critical_assumed_deg"] == pytest.approx(0.25)
    assert record["at_q_A_inv"] == pytest.approx(vacuum.rows[0].q)
    assert record["max_shift_A_inv"] == pytest.approx(refraction_shift(1.0, 0.15, 0.25, vacuum.rows[0].q))
    note = vacuum.refraction_note
    assert note.startswith("q is not corrected for refraction in the film: at αi = 0.15° a critical angle up to 0.25°")
    assert f"{record['percent']:.2g} % of q = {vacuum.rows[0].q:.4g} Å⁻¹" in note
    assert "by up to 0.017 Å⁻¹, 4.1 % of q" in note  # the bound at αc,max = 0.25°, not the film's 1.6 %
    assert note in table_comments(vacuum) and note in window_row("film", vacuum.setup, vacuum)["note"]


def test_the_in_plane_curve_says_nothing_of_refraction(tmp_path):
    plain, _film = _analyses(tmp_path)
    curve = window_curve_of(plain, "in_plane")
    assert curve is not None and not curve.along_normal
    result = fit_peaks_in_window(curve, WindowSetup(window=(0.3, 0.6), curve="in_plane"))
    assert result.refraction == {} and result.refraction_note == ""
    assert window_curve_of(plain, "radial").along_normal


def test_the_rule_is_that_of_run_automatic_analysis():
    assert refraction_matters(1.0, 0.15) and not refraction_matters(1.0, 0.15, 0.12)
    assert not refraction_matters(1.0, 0.0)  # no αi: the preview says so
    assert refraction_matters(1.0, 0.15, float("nan")) and refraction_matters(1.0, 0.15, 0)
    assert not refraction_matters(1.0, 0.6) and refraction_matters(1.6, 0.6)  # αc grows with λ
    assert near_sample_plane((70.0, 90.0)) and near_sample_plane((-90.0, -75.0))
    assert not near_sample_plane((0.0, 10.0)) and not near_sample_plane((-80.0, 80.0)) and not near_sample_plane(None)
