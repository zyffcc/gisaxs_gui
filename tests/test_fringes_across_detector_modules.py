"""Thickness fringes along a vertical cut that detector gaps split into stretches (invented counts): the stretch with
the most fringes is used, not the longest, and a range whose two ends agree is one value (Physics and Methods 8.8)."""

import math

import numpy as np

from src.gimap.features.analyze.domain.film_fringes import Fringes, LineFit, film_fringes

WAVELENGTH = 1.0332
HEIGHT_A = 400.0


def _vertical_cut(seed=7):
    """Exit angles of one pixel row each over five modules with gaps of 0.08°, the last one the longest; the
    fringes of a 40 nm layer fade as 1/q_z² and are lost in the noise far out."""
    k = 2 * math.pi / WAVELENGTH
    edges = [(0.0, 0.59), (0.67, 1.286), (1.365, 1.982), (2.061, 2.72)]
    alpha = np.concatenate([np.arange(low, high, 0.0033) for low, high in edges])
    qz = k * (np.sin(np.radians(alpha)) + math.sin(math.radians(0.2)))
    x = qz * HEIGHT_A / 2
    expected = 10 * (2.0e4 * 0.05 * (0.004 + (np.sin(x) / x) ** 2) + 1.0)  # ten pixels per point
    counts = np.random.default_rng(seed).poisson(expected).astype(float)
    return alpha, counts / 10, np.sqrt(np.maximum(counts, 1.0)) / 10


def test_the_stretch_with_the_most_fringes_is_used_not_the_longest():
    alpha, intensity, sigma = _vertical_cut()
    found = film_fringes(alpha, intensity, sigma, WAVELENGTH, critical_high_deg=0.055, yoneda_deg=0.055)
    assert found.ok and found.window_deg[1] < 2.0  # not the outer, longest module, where the fringes fade
    assert len(found.extrema) >= 8
    thickness, error = found.thickness
    assert abs(thickness - 40.0) < 3 * error + 0.5


def test_a_range_whose_ends_agree_is_one_value():
    from src.gimap.features.analyze.application.gisaxs_model_free import THICKNESS_ANY, THICKNESS_RANGE, _thickness_row
    from src.gimap.features.analyze.application.model_free import OK

    def fringes(lower):
        fits = (LineFit(0.0, 40.8, 2.1, 0.0, 0.0157, 0.05), LineFit(0.055, lower, 2.1, 0.0, 0.0157, 0.05))
        return Fringes(True, window_deg=(2.06, 2.69), critical_high_deg=0.055, fits=fits)

    same = _thickness_row(fringes(40.79), "")
    assert same.value == THICKNESS_ANY and same.mark == OK and "40.8" in same.values["d"]
    assert _thickness_row(fringes(35.0), "").value == THICKNESS_RANGE


def test_a_horizontal_band_below_the_film_critical_angle_is_said_in_exit_angles():
    from src.gimap.features.analyze.domain.gisaxs_cuts import row_band_q
    from src.gimap.shared.geometry import DetectorGeometry
    from src.gimap.shared.methods_text import HORIZONTAL_BELOW_CRITICAL

    plain = DetectorGeometry(172e-6, 172e-6, 3.0, 490.0, 880.0, WAVELENGTH, incidence_deg=0.2)
    rows = (800.0, 805.0)  # α_f ≈ 0.04–0.06°
    vacuum = row_band_q(plain, *rows)
    refracted = row_band_q(plain.with_critical_angle(0.103), *rows)
    assert refracted["qz_vacuum"] and refracted["critical_deg"] == 0.103
    assert refracted["qz_edges"] == vacuum["qz_edges"] and refracted["qz_edges"][0] < refracted["qz_edges"][1]
    assert all(math.isfinite(value) for value in refracted["alpha_f_edges_deg"])
    assert "qz_vacuum" not in row_band_q(plain.with_critical_angle(0.03), *rows)
    across = row_band_q(plain.with_critical_angle(0.05), *rows)  # a band across αc (the film's own band) keeps its q_z
    assert "qz_vacuum" not in across and across["qz_edges"][0] < across["qz_edges"][1]
    assert "below the film's critical angle of {critical}°" in HORIZONTAL_BELOW_CRITICAL
