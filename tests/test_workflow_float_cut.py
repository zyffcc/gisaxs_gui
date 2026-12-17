"""An analytic horizontal cut through a floating-point TIFF, including the Fitting file round trip."""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.gimap.features.analyze.application import AnalysisRequest, AnalyzeFrame, Corrections, ExportAnalysis
from src.gimap.features.analyze.domain import GisaxsCutSettings
from src.gimap.features.analyze.domain.mask_bitmap import bitmap_record
from src.gimap.features.analyze.infrastructure.adapters import CsvCurveWriter, DetectorIoFrameSource
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from tests.test_handover import _fit_input
from tests.test_project import _window


@pytest.mark.parametrize("bad_pixels", [False, True])
def test_float_cut_with_a_fractional_beam_centre_reaches_fitting(tmp_path, bad_pixels):
    # A two-column rod spans many rows. The narrow feature is not an isolated hot pixel.
    image = np.full((96, 128), -0.5, dtype=np.float32)
    image[18:24] = np.array([-2, -1, -0.5, 0, 0.25, 0.25], dtype=np.float32)[:, None]
    image[:, 94:96] += 12
    mask = np.zeros_like(image, dtype=bool)
    mask[:, 27] = True
    mask[18, 94] = True
    path = tmp_path / "synthetic.tif"
    Image.fromarray(image).save(path)
    geometry = DetectorGeometry(1e-4, 1.5e-4, 1.2, 60.25, 83.75, 1.1, 0.2)
    profile = InstrumentProfile("synthetic", geometry, None, image.shape)
    analyze = AnalyzeFrame(DetectorIoFrameSource(), InMemoryInstrumentProfileRepository([profile]))
    request = AnalysisRequest(path, mode="gisaxs", profile_name=profile.name,
                              gisaxs=GisaxsCutSettings(horizontal_row=21, horizontal_half_height_px=3),
                              corrections=Corrections(bad_pixels=bad_pixels))
    result = analyze(request, mask_bitmap=bitmap_record(mask, image.shape))
    curve = result.reduction.curve("horizontal")
    assert curve.region["rows"] == (18, 24)
    # Independent ray projection for an untilted detector. Average only the unmasked pixels.
    expected = []
    for j in range(128):
        rows = [i for i in range(18, 24) if not mask[i, j]]
        if not rows:
            continue
        x = (j + 0.5 - 60.25) * 1e-4
        rays = [math.hypot(1.2, x, (83.75 - i - 0.5) * 1.5e-4) for i in rows]
        qy = 2 * math.pi / 1.1 * np.mean([x / radius for radius in rays])
        expected.append((qy, np.mean(image[rows, j], dtype=float), len(rows)))
    q, intensity, pixels = np.array(expected).T
    np.testing.assert_array_equal(curve.pixels, pixels)
    np.testing.assert_allclose(curve.intensity, intensity, atol=1e-7)
    np.testing.assert_allclose(curve.x, q, rtol=2e-6)
    exported = ExportAnalysis(CsvCurveWriter()).fit_input(result, tmp_path)
    record = json.loads(exported.with_suffix(".json").read_text(encoding="utf-8"))
    assert not record["observation"]["counting_model_valid"]
    data = np.loadtxt(exported)
    np.testing.assert_allclose(data[:, 0], q, rtol=2e-6)
    np.testing.assert_allclose(data[:, 1], intensity, atol=1e-7)
    np.testing.assert_array_equal(data[:, 3], pixels)
    window = _window()
    try:
        page = window.components.fitting_workspace.fit_page
        assert page.open_curve(_fit_input(tmp_path / "previous_fit_input.dat"))
        page.reflected_beam.setChecked(True)
        page.measured_qz.setValue(0.42)
        window.components._send_curve_to_fitting(exported, "mean")
        assert not page.reflected_beam.isChecked() and page.measured_qz.value() == 0
        np.testing.assert_allclose(page.session.curve.q, 10 * q, rtol=2e-6)
        np.testing.assert_allclose(page.session.curve.intensity, intensity, atol=1e-7)
    finally:
        window.close()


def test_masked_float_frame_recovers_a_sphere_with_the_bundled_network(tmp_path, monkeypatch):
    """Independent number-Gaussian sphere intensity with known additive noise and a detector gap."""
    from src.gimap.features.fitting.application.single_fit import FitModel, evaluate, new_component
    from tests.test_fit_page import _wait

    monkeypatch.delenv("GIMAP_ML1D_NETWORK", raising=False)
    rows, cols = np.indices((112, 512))
    x, y = (cols + 0.5 - 251.25) * 0.000172, (95.75 - rows - 0.5) * 0.000172
    q = np.abs(20 * np.pi * x / np.sqrt(1.2**2 + x*x + y*y))  # nm⁻¹, wavelength 1 Å
    z = np.linspace(-5, 5, 201)
    weights = np.exp(-z*z / 2)
    radii = 5 * (1 + 0.10 * z)
    signal = np.zeros_like(q)
    for radius, weight in zip(radii, weights):
        u = q * radius
        signal += weight * (radius**3 * 3 * (np.sin(u) - u * np.cos(u)) / u**3)**2
    signal *= 12000 / np.sum(weights * radii**6)
    image = (signal + np.random.default_rng(42).normal(0, 12, q.shape)).astype(np.float32)
    mask = (cols >= 310) & (cols < 317)
    image[mask] = 1_000_000
    path = tmp_path / "spheres.tif"
    Image.fromarray(image).save(path)
    geometry = DetectorGeometry(0.000172, 0.000172, 1.2, 251.25, 95.75, 1.0, 0.2)
    profile = InstrumentProfile("test", geometry, None, image.shape)
    analyze = AnalyzeFrame(DetectorIoFrameSource(), InMemoryInstrumentProfileRepository([profile]))
    request = AnalysisRequest(path, mode="gisaxs", profile_name=profile.name,
                              gisaxs=GisaxsCutSettings(horizontal_row=32, horizontal_half_height_px=10),
                              corrections=Corrections(bad_pixels=False))
    result = analyze(request, mask_bitmap=bitmap_record(mask, image.shape))
    exported = ExportAnalysis(CsvCurveWriter()).fit_input(result, tmp_path)
    window = _window()
    try:
        page = window.components.fitting_workspace.fit_page
        assert page.open_curve(_fit_input(tmp_path / "previous_fit_input.dat"))
        page.reflected_beam.setChecked(True)
        page.measured_qz.setValue(0.42)
        window.components._send_curve_to_fitting(exported, "positive")
        page.set_model(FitModel((new_component("sphere", radius=3.0, structure=False),)))
        page.set_range((0.05, 2.2))
        data = page.session.data(predict=True)
        assert len(data.q) == 232 and (data.intensity < 0).any()
        page.run_fit("predict")
        _wait(page)
        assert page.session.solutions, page.status_label.text()
        best = page.session.solutions[0]
        assert best.diagnostics["measured_qz"] is None
        assert best.model.components[0].value("R") == pytest.approx(5.0, rel=0.05)
        # Standard deviation of a mean over 20 independent rows, known from the generator.
        residual = (data.intensity - evaluate(best.model, data.q)) / (12 / np.sqrt(20))
        assert np.sqrt(np.mean(residual**2)) < 1.3
    finally:
        window.close()


def test_tilted_three_frame_cut_and_fitting_file_share_the_same_pixels(tmp_path):
    """Tilt about the row axis. Project detector columns onto the beam and horizontal lab axes."""
    row, col = np.indices((96, 128))
    images, paths = [], []
    for frame in range(3):
        data = ((row - 25) * (frame + 1) / 8 + (col % 7) - 1).astype(np.float32)
        data[:, 90:93] += (frame + 1) * 4
        path = tmp_path / f"model_{frame}.tif"
        Image.fromarray(data).save(path)
        images.append(data)
        paths.append(path)
    mask = (col == 27) | ((col == 91) & (row < 21))
    tilt = math.radians(7)
    geometry = DetectorGeometry(1e-4, 1.5e-4, 1.2, 60.25, 83.75, 1.1, 0.2, rot1_rad=tilt)
    profile = InstrumentProfile("simulated", geometry, None, row.shape)
    analyze = AnalyzeFrame(DetectorIoFrameSource(), InMemoryInstrumentProfileRepository([profile]))
    request = AnalysisRequest(paths[0], mode="gisaxs", profile_name=profile.name,
                              gisaxs=GisaxsCutSettings(horizontal_row=25, horizontal_half_height_px=7),
                              corrections=Corrections(bad_pixels=False),
                              summed_frames=tuple((path, 0) for path in paths[1:]))
    result = analyze(request, mask_bitmap=bitmap_record(mask, row.shape))
    curve = result.reduction.curve("horizontal")
    assert curve.region["rows"] == (18, 32)
    total = np.sum(images, axis=0, dtype=float)
    expected = []
    for j in range(128):
        rr = np.flatnonzero((row[:, j] >= 18) & (row[:, j] < 32) & ~mask[:, j])
        if not len(rr):
            continue
        x = (j + .5 - 60.25) * 1e-4
        right = x * math.cos(tilt)
        depth = 1.2 - x * math.sin(tilt)
        norm = np.sqrt(depth**2 + right**2 + ((83.75 - rr - .5) * 1.5e-4)**2)
        qy = 2 * math.pi / 1.1 * np.mean(right / norm)
        intensities = total[rr, j]
        expected.append([qy, intensities.mean(), intensities.std(ddof=1) / math.sqrt(len(rr)), len(rr)])
    expected = np.asarray(expected)
    np.testing.assert_allclose(np.column_stack((curve.x, curve.intensity, curve.sigma, curve.pixels)),
                               expected, rtol=2e-6, atol=1e-10)
    path = ExportAnalysis(CsvCurveWriter()).fit_input(result, tmp_path / "out")
    np.testing.assert_allclose(np.loadtxt(path), expected, rtol=2e-6, atol=1e-10)
    report = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert report["geometry"]["rot1_rad"] == tilt
    assert report["observation"]["wavelength_nm"] == pytest.approx(.11)
    assert report["markers"]["horizontal_source"] == "manual"
    assert [Path(f["file"]) for f in report["summed_frames"]] == paths[1:]
    window = _window()
    try:
        page = window.components.fitting_workspace.fit_page
        window.components._send_curve_to_fitting(path, "mean")
        np.testing.assert_allclose(page.session.curve.q, 10 * expected[:, 0], rtol=2e-6)
        np.testing.assert_allclose(page.session.curve.intensity, expected[:, 1], atol=1e-7)
    finally:
        window.close()
