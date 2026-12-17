"""An AgBh frame cropped and binned along one detector axis before calibration."""
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.calibration.domain.engine import CalibrationEngine
from src.gimap.features.calibration.domain.models import DetectorImage


def cropped_agbh():
    y, x = np.indices((960, 1080))
    radius_mm = np.hypot((x + 0.5 - 526.3) * .075, (y + 0.5 - 469.7) * .075)
    values = np.full_like(radius_mm, 14.)
    for order in range(1, 7):
        radius = 317.9 * np.tan(2 * np.arcsin(order * .9184 / (2 * 58.38)))
        values += 620 / np.sqrt(order) * np.exp(-.5 * ((radius_mm - radius) / .119) ** 2)
    raw = np.random.default_rng(42).poisson(values)[40:920, 100:980]
    return raw.reshape(440, 2, 880).sum(axis=1).astype("uint16")


@pytest.mark.parametrize("transpose", [False, True])
def test_binning_one_axis_preserves_the_physical_standard_orders(tmp_path: Path, transpose):
    data = cropped_agbh()
    pitch = (75e-6, 150e-6)
    center = (526.3 - 100, (469.7 - 40) / 2)
    if transpose:
        data, pitch, center = data.T.copy(), pitch[::-1], center[::-1]
    path = tmp_path / "rings.npy"
    np.save(path, data)
    image = DetectorImage(data, np.zeros(data.shape, dtype=bool), path,
                          pixel_size_x_m=pitch[0], pixel_size_y_m=pitch[1])
    result = CalibrationEngine().calibrate(image, energy_kev=12.398419843320026 / .9184, standard_key="agbh")
    best = result.selected_candidate
    assert result.to_dict()["metadata"]["radial_profile_unit"] == "mean_pixel_pitch"
    assert 0 < best.point_rms_px < .3
    assert best.distance_mm == pytest.approx(317.9, abs=.08)
    assert (best.center_x_px + .5, best.center_y_px + .5) == pytest.approx(center, abs=.08)
    assert [m.theoretical_index for m in best.matched_rings] == list(range(6))
    radii = 317.9 * np.tan(2 * np.arcsin(np.arange(1, 7) * .9184 / (2 * 58.38))) / .1125
    np.testing.assert_allclose([m.observed_radius_px for m in best.matched_rings], radii, atol=1)
    assert not best.warnings


def tilted_q(rot1, rot2):
    # Project offsets on the direct-beam axis, then take half the scattering angle.
    y, x = np.indices((880, 880), dtype=float)
    dx, dy = (x + .5 - 426.3) * .075, (y + .5 - 429.7) * .075
    a, b = np.radians([rot1, rot2])
    z = dy * np.sin(b) - dx * np.cos(b) * np.sin(a)
    angle = np.arctan2(np.sqrt(dx**2 + dy**2 - z**2), 317.9 + z)
    return 4 * np.pi * np.sin(angle / 2) / .9184


@pytest.mark.parametrize("a,b", [(18, -12), (22, 9), (12, -7), (26, 0), (-25, 22), (22, -24), (26, 16)])
def test_tilted_standard_does_not_confirm_a_reversed_tilt_or_keep_old_order_warnings(tmp_path, a, b):
    q = tilted_q(a, b)
    values = np.full_like(q, 14.)
    for k in range(1, 7):
        values += 620 / np.sqrt(k) * np.exp(-.5 * ((q - k * 2 * np.pi / 58.38) / .00255)**2)
    raw = np.random.default_rng(42).poisson(values)
    data = raw.reshape(440, 2, 880).sum(axis=1).astype("uint16")
    path = tmp_path / "tilt.npy"
    np.save(path, data)
    image = DetectorImage(data, np.zeros(data.shape, dtype=bool), path,
                          pixel_size_x_m=75e-6, pixel_size_y_m=150e-6)
    result = CalibrationEngine().calibrate(image, energy_kev=12.398419843320026 / .9184, standard_key="agbh")
    best = result.selected_candidate
    assert (best.rot1_deg, best.rot2_deg) == pytest.approx((a, b), abs=.05)
    assert best.distance_mm == pytest.approx(317.9, abs=.08)
    assert (best.center_x_px + .5, best.center_y_px + .5) == pytest.approx((426.3, 214.85), abs=.08)
    assert best.point_rms_px < .3
    assert [r.theoretical_index for r in best.matched_rings] == list(range(6))
    assert not any("inner radial peak" in note for note in best.warnings)


def test_ellipse_proposals_check_sense_order_and_limits():
    from src.gimap.features.calibration.domain.ellipse_seed import agbh_proposals
    from src.gimap.features.calibration.domain.preprocessing import AnalysisImage

    q = tilted_q(26, 0)
    peak = np.exp(-.5 * ((q - 2 * np.pi / 58.38) / .00255)**2)
    raw = np.random.default_rng(42).poisson(14 + 620 * peak).reshape(440, 2, 880).sum(axis=1)
    valid = np.ones_like(raw, dtype=bool)

    def proposals(mask, limits):
        return list(agbh_proposals(AnalysisImage(raw, mask, mask.mean()), .9184, 75e-6, 150e-6, 4., limits))

    assert not proposals(valid, (380, 950))
    seeds = proposals(valid, (300, 330))
    assert len(seeds) == 2 and all(s.rot3_deg == 4 for s in seeds)
    assert sorted(s.rot1_deg for s in seeds) == pytest.approx([-26., 26.], abs=.7)
    assert all(315. < s.distance_mm < 321. for s in seeds)
    assert len(proposals(valid, (85, 360))) == 6
    valid[:217] = False
    assert not proposals(valid, (85, 360))


@pytest.mark.parametrize("orders", [(1,), (1, 2, 3), (2, 3, 4, 5, 6), (1, 1.6, 2.3, 3.8, 5.4)])
def test_bright_ellipse_does_not_promote_insufficient_or_unrelated_rings(tmp_path, orders):
    q = tilted_q(26, 0)
    values = np.full_like(q, 14.)
    for k in orders:
        values += 620 / np.sqrt(k) * np.exp(-.5 * ((q - k * 2 * np.pi / 58.38) / .00255)**2)
    raw = np.random.default_rng(42).poisson(values)
    data = raw.reshape(440, 2, 880).sum(axis=1).astype("uint16")
    path = tmp_path / "partial.npy"
    np.save(path, data)
    image = DetectorImage(data, np.zeros(data.shape, dtype=bool), path,
                          pixel_size_x_m=75e-6, pixel_size_y_m=150e-6)
    result = CalibrationEngine().calibrate(image, energy_kev=12.398419843320026 / .9184, standard_key="agbh")
    assert not any(c.center_method == "bright ellipse" for c in result.candidates)


@pytest.mark.parametrize("strength, estimate", [(31, None), (31, 290), (0, None)])
def test_dim_transmission_or_blank_needs_independent_arc_support(tmp_path, strength, estimate):
    q = tilted_q(26, 0)
    values = np.full_like(q, 14.)
    for k in range(1, 7):
        values += strength / np.sqrt(k) * np.exp(-.5 * ((q - k * 2 * np.pi / 58.38) / .00255)**2)
    raw = np.random.default_rng(42).poisson(values)
    data = raw.reshape(440, 2, 880).sum(axis=1).astype("uint16")
    path = tmp_path / "short.npy"
    np.save(path, data)
    image = DetectorImage(data, np.zeros(data.shape, dtype=bool), path,
                          pixel_size_x_m=75e-6, pixel_size_y_m=150e-6)
    result = CalibrationEngine().calibrate(image, energy_kev=12.398419843320026 / .9184,
                                           standard_key="agbh", estimated_distance_mm=estimate)
    best = result.selected_candidate
    if not strength:
        assert best.confidence == "Unverified"
        assert best.insufficient_support
        assert type(result).from_dict(result.to_dict()).selected_candidate.insufficient_support
        return
    assert best.rot1_deg == pytest.approx(26, abs=.2)
    assert best.distance_mm == pytest.approx(317.9, abs=.15)
    assert not any("Yoneda band" in note for note in best.warnings)
    for candidate in result.candidates:
        if candidate.confidence == "High":
            assert candidate.rot1_deg == pytest.approx(26, abs=.2)
