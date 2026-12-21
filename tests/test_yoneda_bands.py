"""Two Yoneda bands, a film and its substrate (Physics and Methods 6.7, 8.1): a second band is found when it is clear
and the only other maximum, whichever is brighter, and not for thickness fringes, a detector gap or the public GALAXI
frame. The Cuts step names both bands and moves the horizontal cut to the other with one click; Auto Cuts goes back.
The numbers without a model, the record and the automatic report name the second band."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.domain import locate_yoneda, valid_pixels
from src.gimap.features.analyze.domain.gisaxs import exit_angle_deg_at_row
from src.gimap.shared.geometry import InstrumentProfile, grazing_q_map
from tests.test_analyze_domain import _gisaxs_geometry

SHAPE = (500, 480)


def _frame(geometry, bands, *, fringes=None, gap=None, seed=0) -> np.ndarray:
    """Counts of a film (or substrate) band at each (exit angle °, height), a diffuse rod at qy = 0, the specular spot
    and Poisson noise; ``fringes`` (period °, depth, a maximum °) above αf = 0.25°; ``gap`` rows of a module gap (−1)."""
    q = grazing_q_map(SHAPE, geometry)
    k = geometry.wavevector_inv_angstrom
    exit_deg = np.degrees(np.arcsin(np.clip(q.qz / k - math.sin(geometry.incidence_rad), -1, 1)))
    image = 20.0 + 40.0 * np.exp(-np.abs(q.qy) / 0.01) * (exit_deg > 0)
    for centre, height in bands:
        image += height * np.exp(-0.5 * ((exit_deg - centre) / 0.02) ** 2) * (exit_deg > 0)
    if fringes:
        period, depth, maximum = fringes
        image *= 1 + depth * np.cos(2 * math.pi * (exit_deg - maximum) / period) * (exit_deg > 0.25)
    image += 5000.0 * np.exp(-0.5 * np.hypot(q.qy / 0.0005, (exit_deg - geometry.incidence_deg) / 0.01) ** 2)
    counts = np.random.default_rng(seed).poisson(image).astype(np.int32)
    if gap is not None:
        counts[gap[0]:gap[1]] = -1
    return counts


@pytest.mark.parametrize("bands, other, roll", [
    ([(0.22, 60)], None, 0.0),
    ([(0.12, 30), (0.22, 60)], 0.12, 0.0),  # a polymer film on silicon: the film's band lower and weaker
    ([(0.30, 30), (0.16, 60)], 0.30, 0.0),  # a dense film on glass: the film's band higher
    ([(0.12, 30), (0.22, 60)], 0.12, 1.0),  # a rolled sample: the search follows constant exit angle
])
def test_a_second_band_is_found_whichever_is_brighter(bands, other, roll) -> None:
    geometry = _gisaxs_geometry().with_sample_roll(roll)
    for seed in range(3):
        image = _frame(geometry, bands, seed=seed)
        band = locate_yoneda(image, valid_pixels(image), geometry)
        assert band.alpha_f_deg == pytest.approx(max(bands, key=lambda item: item[1])[0], abs=0.01)
        if other is None:
            assert band.other_row is None and band.other_alpha_f_deg is None
        else:
            assert band.other_alpha_f_deg == pytest.approx(other, abs=0.01)
            assert abs(band.other_row - geometry.row_for_exit_angle(other)) <= 1.5


def test_a_brightest_row_at_the_end_of_the_rows_searched_is_marked() -> None:
    """Intensity that still rises at αf = 1.5° (a strong band above it) puts the brightest row at the end: no band."""
    geometry = _gisaxs_geometry()
    inside = _frame(geometry, [(0.22, 60)])
    assert not locate_yoneda(inside, valid_pixels(inside), geometry).at_end
    top = exit_angle_deg_at_row(geometry, 0.5)  # (this frame ends below αf = 1.5°: its top row ends the search)
    rising = _frame(geometry, [(top + 0.05, 4000)])
    band = locate_yoneda(rising, valid_pixels(rising), geometry)
    assert band.at_end and band.alpha_f_deg == pytest.approx(top, abs=0.02)


def test_fringes_or_a_detector_gap_give_no_second_band() -> None:
    geometry = _gisaxs_geometry()
    rows = sorted((int(geometry.row_for_exit_angle(0.32)), int(geometry.row_for_exit_angle(0.27))))
    # dense fringes; fringes whose maximum at 0.33° is the only one a critical angle can reach at 1.03 Å (0.48°)
    for options in ({"fringes": (0.06, 0.3, 0.0)}, {"fringes": (0.2, 0.3, 0.33)}, {"gap": rows}):
        image = _frame(geometry, [(0.22, 60)], **options)
        band = locate_yoneda(image, valid_pixels(image), geometry)
        assert band.alpha_f_deg == pytest.approx(0.22, abs=0.01) and band.other_row is None, options
    image = _frame(geometry, [(0.22, 60)])  # the cut placed for metrology looks for one band only
    assert locate_yoneda(image, valid_pixels(image), geometry, require_peak=True).other_row is None


def test_no_second_band_without_incidence_or_beside_a_brightest_row_no_critical_angle_reaches() -> None:
    geometry = _gisaxs_geometry()
    image = _frame(geometry, [(0.12, 30), (0.22, 60)])
    assert locate_yoneda(image, valid_pixels(image), geometry.with_incidence(0.0)).other_row is None
    image = _frame(geometry, [(0.20, 30), (0.55, 90)])  # a Bragg sheet, at 0.55° > 0.48°, brighter than the band
    band = locate_yoneda(image, valid_pixels(image), geometry)
    assert band.alpha_f_deg == pytest.approx(0.55, abs=0.01) and band.other_row is None


def test_the_public_galaxi_frame_has_one_band() -> None:
    from src.gimap.shared.detector_io import load_detector_image
    from src.gimap.shared.geometry import DetectorGeometry
    from tests.insitu_frames import GALAXI

    data = np.asarray(load_detector_image(str(GALAXI)).data, dtype=np.float64)
    geometry = DetectorGeometry(172e-6, 172e-6, 1.73, 597.1, 719.6, 1.34, 0.463)
    assert locate_yoneda(data, valid_pixels(data), geometry).other_row is None


@pytest.fixture
def page(tmp_path: Path):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from tests.test_analyze_workspace import _app, _context
    from tests.test_normalisation import _save_edf

    _app()
    geometry = _gisaxs_geometry()
    path = _save_edf(tmp_path / "film_00001.edf", _frame(geometry, [(0.12, 30), (0.22, 60)]), {"count_time": "1"})
    profile = InstrumentProfile("synthetic GISAXS", geometry, None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.resize(1400, 900)
    page.show()
    page.choose_mode("gisaxs")
    page.add_paths([str(path)])
    page.tasks.wait(60)
    _app().processEvents()
    yield page
    page.dispose()
    time.sleep(0.05)


def _cut_rows(page) -> tuple[float, float]:
    return tuple(page.view_model.state.analysis.reduction.markers["horizontal_band"])


def test_the_cuts_step_names_both_bands_and_cuts_at_the_other(page) -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.analyze.application.export_record import frame_cuts
    from src.gimap.features.analyze.application.gisaxs_model_free import EXIT_TWO, gisaxs_model_free_report
    from tests.test_analyze_workspace import _app

    analysis = page.view_model.state.analysis
    label = page.cuts_yoneda_label
    assert analysis.kind == "gisaxs" and not label.isHidden(), label.text()
    text = label.text()
    assert "Two Yoneda bands, at αf = 0.12" in text and "The horizontal cut is on the band at 0.21" in text
    assert "Cut at 0.12" in text and "film" in label.toolTip()
    row = gisaxs_model_free_report(analysis).rows[2]
    assert row.value == EXIT_TWO and row.values["other"].startswith("0.12")
    low, high = _cut_rows(page)
    other = analysis.reduction.markers["yoneda"].other_row
    assert not low <= other <= high

    href = text.split('href="')[1].split('"')[0]
    label.linkActivated.emit(href)
    page.tasks.wait(60)
    _app().processEvents()
    low, high = _cut_rows(page)
    assert low <= other <= high and page.view_model.state.analysis.reduction.markers["horizontal_source"] == "manual"
    text = page.cuts_yoneda_label.text()
    assert "The horizontal cut is on the band at 0.12" in text and "Cut at 0.21" in text
    metadata = {"measurement": "gisaxs", "markers": {"yoneda": {"other_alpha_f_deg": 0.12}}}
    assert frame_cuts(metadata)["yoneda_second_band_alpha_f_deg"] == 0.12

    apply_language("zh")
    try:
        _app().processEvents()
        page.refresh_language()
        assert "两条 Yoneda 带" in page.cuts_yoneda_label.text() and "切在 0.21" in page.cuts_yoneda_label.text()
    finally:
        apply_language("en")
        page.refresh_language()

    both = sorted((other, analysis.reduction.markers["yoneda"].row))  # a wide cut over both bands
    page.view_model.set_horizontal_band(both[0] - 3, both[1] + 3)
    page.run_analysis()
    page.tasks.wait(60)
    _app().processEvents()
    text = page.cuts_yoneda_label.text()
    assert "covers both bands" in text and "Cut at 0.12" in text and "Cut at 0.21" in text

    page.auto_cuts_button.click()  # back to the brighter band
    page.tasks.wait(60)
    _app().processEvents()
    low, high = _cut_rows(page)
    assert not low <= other <= high and "Cut at 0.12" in page.cuts_yoneda_label.text()


def test_the_automatic_report_says_it_cut_the_brighter_of_two_bands(tmp_path: Path) -> None:
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.features.assistant.application import PipelineOptions
    from tests.test_normalisation import _save_edf

    geometry = _gisaxs_geometry()
    path = _save_edf(tmp_path / "film_00001.edf", _frame(geometry, [(0.12, 30), (0.22, 60)]), {"count_time": "1"})
    setup = {"distance_mm": geometry.distance_m * 1e3, "beam_center_px": [geometry.beam_center_x_px,
             geometry.beam_center_y_px], "wavelength_angstrom": geometry.wavelength_angstrom,
             "energy_kev": 12.398419843 / geometry.wavelength_angstrom, "pixel_size_um": [172.0, 172.0],
             "source_image": "synthetic.json", "shape": list(SHAPE), "from_file": True}
    session = open_headless_session(path, saved_profiles=False)
    try:
        report = session.run_pipeline(PipelineOptions(technique="gisaxs", geometry=setup, incidence_deg=0.4, fit=False))
    finally:
        session.close()
    cut = next(item for item in report["decisions"] if item["what"] == "horizontal cut")
    assert cut["decision"].startswith("at the brighter of two Yoneda bands, αf = 0.21")
    assert "the other at αf = 0.12" in cut["decision"] and "film's band" in cut["why"]
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.presentation.guided_words import words

    apply_language("zh")
    try:
        decision, why = words(cut["decision"]), words(cut["why"])
    finally:
        apply_language("en")
    assert decision.startswith("在两条 Yoneda 带中较亮的一条上，αf = 0.21") and "第 " in decision and "行" in decision
    assert "薄膜" in why and "film" not in why


@pytest.mark.parametrize("height, below", [(8.0, 0), (14.0, 1), (20.0, 1)])
def test_particles_some_15_nm_tall_give_one_maximum_below_the_substrate_band(height, below) -> None:
    """The interference of the four DWBA paths of particles on a substrate puts one maximum below the substrate's band
    from a height of about 14 nm (upright cylinders of R = 6 nm on Si, αi = 0.4°, λ = 1 Å): the rule above counts it
    as a second band, so the report names that reading beside a film's (Physics and Methods 6.7)."""
    from scipy.signal import argrelmax

    from src.gimap.features.fitting.domain.substrates import optical_constants
    from src.gimap.features.fitting.domain.vertical_cut import VerticalCut, cylinder_averages

    wavelength, incidence = 0.1, 0.4
    delta, beta = optical_constants("Si", wavelength)
    critical = math.degrees(math.sqrt(2 * delta))
    exit_angle = np.linspace(0.01, 0.6, 600)
    qz = 2 * math.pi / wavelength * (math.sin(math.radians(incidence)) + np.sin(np.radians(exit_angle)))
    coefficients, wave = VerticalCut(0.3, wavelength, incidence, delta, beta).paths(qz)
    intensity = cylinder_averages(0.3, coefficients, wave, "number_gauss", 6.0, 0.1, height, 0.1, False)[0]
    maxima = exit_angle[argrelmax(intensity, order=5)[0]]
    assert int(np.sum(maxima < critical - 0.03)) == below
    assert all(0.04 <= angle <= 0.07 for angle in maxima[maxima < critical - 0.03])
