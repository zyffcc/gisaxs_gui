"""Powder rings in transmission: the automatic analysis fits the peaks of a transmission frame of sharp complete rings
(a powder, calibrant or ordered mesophase) and gives no particle numbers for it; the rings of a form factor (particles
of one size) are complete too but broad, and keep the SAXS numbers. Synthetic frames only."""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image
from PyQt5.QtWidgets import QWidget

from src.gimap.features.analyze.domain.ring_frame import rings_about_beam
from src.gimap.features.assistant.application import PipelineOptions
from src.gimap.features.assistant.application.pipeline_report import batch_markdown, pipeline_markdown, technique_run
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.poni import format_poni

SHAPE, CENTRE, DISTANCE_M, WAVELENGTH_A, PIXEL_M = (600, 560), (280.3, 300.7), 0.2, 1.0, 172e-6
CELL_A = 10.0
"""An invented cubic phase of a = 10 Å: its rings (100) … (211) lie between q = 0.63 and 1.54 Å⁻¹ on this detector."""
REFLECTIONS = (1, 2, 3, 4, 5, 6)
"""h² + k² + l² of the rings drawn: q = 2π √(h² + k² + l²) / a."""
LAMELLAR_A, SAXS_DISTANCE_M = 100.0, 2.0
"""An invented lamellar mesophase of d = 100 Å 2 m from the detector: orders 1–3 at q = 0.063, 0.126, 0.188 Å⁻¹."""


def _q(shape=SHAPE, centre=CENTRE, distance=DISTANCE_M):
    rows, columns = np.indices(shape)
    radius = np.hypot(columns + 0.5 - centre[0], rows + 0.5 - centre[1]) * PIXEL_M
    return 4 * math.pi * np.sin(np.arctan(radius / distance) / 2) / WAVELENGTH_A


def _powder(lamellar: bool = False) -> np.ndarray:
    """The cubic phase at 0.2 m (wide angles), or the lamellar mesophase at 2 m (small angles)."""
    q = _q(distance=SAXS_DISTANCE_M if lamellar else DISTANCE_M)
    expected = 20.0 + 5.0 / (1.0 + (q / (0.03 if lamellar else 0.3)) ** 2)
    for line, height in zip(_lines(lamellar), (900, 600, 400, 700, 300, 500)):
        expected += height * np.exp(-4 * math.log(2) * ((q - line) / (0.002 if lamellar else 0.012)) ** 2)
    return np.random.default_rng(3).poisson(expected).astype(np.int32)


def _lines(lamellar: bool) -> list[float]:
    if lamellar:
        return [2 * math.pi * order / LAMELLAR_A for order in (1, 2, 3)]
    return [2 * math.pi * math.sqrt(order) / CELL_A for order in REFLECTIONS]


def _spheres(radius_nm: float, spread: float, distance: float) -> np.ndarray:
    """Spheres of one size in transmission (Gaussian spread ``spread``): rings beside the form factor's minima."""
    q = _q((1000, 1000), (500.0, 500.0), distance) * 10.0  # nm⁻¹
    radii = np.random.default_rng(0).normal(radius_nm, spread * radius_nm, 60)
    intensity = np.zeros_like(q)
    for radius in radii:
        x = np.maximum(q * radius, 1e-9)
        intensity += (3 * (np.sin(x) - x * np.cos(x)) / x ** 3) ** 2 * (radius / radius_nm) ** 6
    return np.random.default_rng(1).poisson(1e6 * intensity / len(radii) + 5).astype(float)


def test_bragg_rings_count_as_powder_rings_and_the_rings_of_a_form_factor_do_not() -> None:
    powder = rings_about_beam(_powder(), np.ones(SHAPE, bool), *CENTRE)
    assert powder.complete_rings >= 5 and powder.powder_rings >= 5 and powder.to_dict()["powder_rings"] >= 5
    for radius, spread, distance in ((30.0, 0.03, 5.0), (80.0, 0.02, 8.0), (15.0, 0.01, 2.0)):
        spheres = rings_about_beam(_spheres(radius, spread, distance), np.ones((1000, 1000), bool), 500.0, 500.0)
        assert spheres.is_ring_frame, radius  # complete rings, as Analyze's Auto counts them: transmission
        assert spheres.powder_rings == 0, radius  # each about a third of the oscillation's period wide


def test_the_close_orders_of_hexagonally_packed_cylinders_are_powder_rings() -> None:
    """√3 and 2 lie 0.27 r₁ apart: rings of FWHM 0.06 r₁ (a mesophase of modest order) all count."""
    rows, columns = np.indices((1000, 1000))
    radius = np.hypot(columns + 0.5 - 500.0, rows + 0.5 - 500.0)
    expected = np.full(radius.shape, 20.0)
    for order, height in zip((1, 3, 4, 7, 9), (1000, 300, 200, 100, 80)):
        expected += height * np.exp(-4 * math.log(2) * ((radius - 80.0 * math.sqrt(order)) / (0.06 * 80.0)) ** 2)
    frame = np.random.default_rng(1).poisson(expected).astype(float)
    assert rings_about_beam(frame, np.ones(frame.shape, bool), 500.0, 500.0).powder_rings == 5


def _frame(tmp_path, lamellar: bool = False):
    path = tmp_path / "powder_0001.tif"
    Image.fromarray(_powder(lamellar)).save(path)
    poni = tmp_path / "setup.poni"
    distance = SAXS_DISTANCE_M if lamellar else DISTANCE_M
    geometry = DetectorGeometry(PIXEL_M, PIXEL_M, distance, CENTRE[0], CENTRE[1], WAVELENGTH_A)
    poni.write_text(format_poni(geometry, shape=SHAPE), encoding="utf-8")
    return path, poni


@pytest.mark.parametrize("lamellar, technique, rings", [
    (True, None, 3),  # small angles: Auto takes complete rings as transmission
    (False, "transmission", 5),  # wide angles: Auto says GIWAXS (a film shows complete rings too); SAXS chosen
])
def test_the_peaks_of_powder_rings_are_fitted_and_no_particle_numbers_given(tmp_path, monkeypatch, lamellar, technique,
                                                                            rings) -> None:
    from src.gimap.app.headless_assistant import open_headless_session

    monkeypatch.setenv("GIMAP_HOME", str(tmp_path / "home"))
    frame, poni = _frame(tmp_path, lamellar)
    session = open_headless_session(frame, saved_profiles=False, out_dir=tmp_path / "out")
    try:
        report = session.run_pipeline(PipelineOptions(calibration=str(poni), technique=technique))
    finally:
        session.close()
    decisions = {item["what"]: item["decision"] for item in report["decisions"]}
    assert report["ok"] and report["procedure"] == "transmission" and technique_run(report) == "powder"
    assert report["powder"]["rings"] >= rings and report["transmission"] is None  # no R_g or Porod exponent
    assert decisions["technique"].startswith("powder rings in transmission (")
    assert decisions["incidence angle"] == "not used in transmission" and "fit" not in decisions
    assert not any(item["item"] in ("technique", "incidence angle αi") for item in report["needs_attention"])
    found = sorted(peak["q"] for peak in report["peaks"])
    for q in _lines(lamellar):
        assert min(abs(value - q) for value in found) < 0.003 * (0.2 if lamellar else 1.0), (q, found)
    low, high = report["powder"]["fwhm_range"]
    width = 0.002 if lamellar else 0.012
    assert 0.75 * width < low <= high < 1.35 * width and report["powder"]["fitted"] >= rings
    assert decisions["peak widths"].startswith("FWHM = ")
    assert all(peak.get("orientation") is None for peak in report["peaks"]) and not report["rings"]
    assert all(peak.get("size_nm") is not None for peak in report["peaks"] if not peak.get("caveat"))
    text = pipeline_markdown(report)
    assert text.startswith("# Powder rings (transmission) — powder_0001.tif") and "## Result summary" in text
    assert "## Peaks (radial I(q))" in text and "Ring orientation" not in text and "Without a model" not in text
    assert "no orientation is measured" in text
    assert "| q (Å⁻¹) | d (Å) | FWHM (Å⁻¹) | SNR | size (nm) | notes |" in text  # no in-/out-of-plane column
    if lamellar:  # 1 : 2 : 3: the orders of one spacing, read as the numbers without a model read them (not a hint)
        assert not any("lamellar" in hint for hint in report["series_hints"])
        found = report["powder"]["structure"]["record"]
        assert found["structure"] == "lamellae" and found["d1_A"] == pytest.approx(LAMELLAR_A, rel=0.005)
        assert decisions["ordered structure"].endswith("from 3 orders at 1:2:3 (a lamellar stack)")
        assert "(a lamellar stack)" in text and "No phases given" not in text
    else:
        assert "ordered structure" not in decisions and decisions["spikes"].startswith("6 resolution-limited peaks")
        assert "No phases given: name the material" in text


def _report(name: str, **extra) -> dict:
    peaks = [{"q": 0.6283, "d_A": 10.0, "fwhm": 0.0121, "snr": 40.0, "flags": [], "caveat": "", "size_nm": 46.7,
              "size_is_lower_bound": True},
             {"q": 0.8886, "d_A": 7.071, "fwhm": 0.0118, "snr": 30.0, "flags": [], "caveat": "", "size_nm": 47.9,
              "size_is_lower_bound": True}]
    return {"ok": True, "procedure": "transmission", "frame": f"/data/{name}", "needs_attention": [], "rings": [],
            "decisions": [{"what": "technique", "decision": "powder rings in transmission (6 complete sharp rings "
                           "about the beam centre)", "why": "detected"}], "transmission": None, "peaks": peaks,
            "powder": {"rings": 6, "fwhm_range": [0.0118, 0.0121], "fitted": 2},
            "peak_search": {"status": "ok"}, "geometry": {"source": "setup.poni"}, **extra}


def test_the_batch_summary_of_powder_frames_lists_their_peaks_without_an_orientation_column() -> None:
    text = batch_markdown([_report("a_0001.tif"), _report("b_0001.tif")])
    assert text.startswith("# Powder rings (transmission) — batch")
    assert "| frame | status | frames | geometry | peaks q (Å⁻¹) | open questions |" in text and "ring f" not in text


def test_the_results_tab_shows_a_powder_run_as_peaks_with_their_widths(qt_application) -> None:
    from PyQt5.QtWidgets import QLabel

    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.presentation.guided_glance import GlanceCard
    from src.gimap.features.assistant.presentation.guided_outcome import technique_line
    from src.gimap.features.assistant.presentation.guided_results import GuidedResultsPanel

    report = _report("a_0001.tif")
    assert technique_line(report) == "Powder rings — 2 peaks (0 with a warning) · FWHM 0.0118–0.0121 Å⁻¹"
    panel = GuidedResultsPanel(lambda: None)
    try:
        panel.show_report(report)
        assert any(label.text().startswith("Powder rings — ") for label in panel.findChildren(QLabel))
        card = " ".join(label.text() for widget in panel.findChildren(GlanceCard) for label in widget.findChildren(QLabel))
        assert "Peak widths" in card and "FWHM 0.0118–0.0121 Å⁻¹ (2 rings)" in card and "αi" not in card
        headers = [panel.peak_table.horizontalHeaderItem(column).text() for column in range(panel.peak_table.columnCount())]
        assert headers[:3] == ["q", "d", "FWHM"] and "OOP/IP" not in headers and panel.peak_table.rowCount() == 2
        said = " ".join(label.text() for label in panel.findChildren(QLabel))
        assert "the instrument widens every peak" in said and "footprint" not in said
    finally:
        panel._dispose()
    apply_language("zh")
    try:
        line = technique_line(report)
    finally:
        apply_language("en")
    assert line == "粉末环 — 2 个峰（0 个有警告） · FWHM 为 0.0118–0.0121 Å⁻¹"


@pytest.mark.parametrize("found, rings", [
    ({"complete_rings": 5, "is_ring_frame": True, "powder_rings": 5}, 5),
    ({"complete_rings": 5, "is_ring_frame": True, "powder_rings": 2}, None),  # a form factor's rings: SAXS numbers
    ({"complete_rings": 2, "is_ring_frame": False, "powder_rings": 2}, None),
])
def test_only_powder_rings_send_a_frame_to_the_peak_table(found, rings) -> None:
    from src.gimap.features.assistant.application.ring_frames import transmission_rings

    class Bench:
        def ring_frame(self):
            return found

    assert transmission_rings(Bench(), {"geometry": {"incidence_deg": 0.0}}, False) == rings


def test_analyzes_numbers_without_a_model_say_when_the_frame_shows_powder_rings(qt_application, tmp_path, monkeypatch) -> None:
    """Analyze ▸ Results gives R_g and the Porod exponent of every transmission frame; over Bragg rings it says what
    they do not describe and where the rings' peaks are fitted."""
    from src.gimap.features.analyze.application.model_free import model_free_report
    from src.gimap.features.analyze.presentation.model_free_panel import ModelFreePanel

    frame = _powder(lamellar=True)
    geometry = DetectorGeometry(PIXEL_M, PIXEL_M, SAXS_DISTANCE_M, CENTRE[0], CENTRE[1], WAVELENGTH_A)
    rings = model_free_report(_analysis(frame, geometry))
    assert rings is not None and rings.powder_rings == 3 and rings.record()["powder_rings"] == 3
    spheres = model_free_report(_analysis(_spheres(15.0, 0.01, 2.0)[:SHAPE[0], :SHAPE[1]], geometry))
    assert spheres is None or spheres.powder_rings == 0

    class Page(QWidget):
        tasks = None

    page = Page()
    panel = ModelFreePanel(page)
    try:
        panel.report, panel._kind = rings, "transmission"
        panel.refresh_language()
        assert not panel.powder_label.isHidden() and "3 complete sharp rings" in panel.powder_label.text()
        assert "Run Automatic Analysis" in panel.powder_label.text()
        panel.report = spheres or rings.__class__(rings.result, rings.rows, rings.source)
        panel.refresh_language()
        assert panel.powder_label.isHidden()
    finally:
        page.deleteLater()


def _analysis(frame: np.ndarray, geometry: DetectorGeometry):
    """A transmission analysis of ``frame`` as Analyze makes it."""
    from types import SimpleNamespace

    from src.gimap.features.analyze.domain.transmission import reduce_transmission

    valid = np.ones(frame.shape, bool)
    return SimpleNamespace(data=frame.astype(float), valid=valid, geometry=geometry, path="frame.tif", frame_index=0,
                           reduction=reduce_transmission(frame.astype(float), valid, geometry))


def test_a_ring_stands_out_all_round_and_hot_pixels_in_one_place() -> None:
    """A powder ring narrower than three bins and far above the background looked like hot pixels to the peak search;
    the pixels tell them apart: a ring stands out in every direction, hot pixels in one."""
    from src.gimap.features.analyze.domain.peak_pixels import peak_pixels
    from src.gimap.features.analyze.domain.transmission import transmission_maps

    geometry = DetectorGeometry(PIXEL_M, PIXEL_M, DISTANCE_M, CENTRE[0], CENTRE[1], WAVELENGTH_A)
    maps = transmission_maps(SHAPE, geometry)
    q = maps.q.astype(float)
    image = 20.0 + 800.0 * np.exp(-4 * math.log(2) * ((q - 0.8) / 0.012) ** 2)
    hot = np.unravel_index(np.argmin(np.abs(q - 1.2) + 10 * (maps.chi_deg < 30)), SHAPE)
    image[hot[0]:hot[0] + 2, hot[1]:hot[1] + 2] = 5e4
    image = np.random.default_rng(2).poisson(image).astype(float)
    valid = np.ones(SHAPE, bool)
    ring = peak_pixels(q, maps.chi_deg, maps.above_horizon, valid, 0.8, 0.012, image=image)
    spot = peak_pixels(q, maps.chi_deg, maps.above_horizon, valid, float(q[hot]), 0.006, image=image)
    assert ring.presence > 0.9 and ring.record()["ring_presence"] == ring.presence
    assert spot.presence < 0.15
    assert "ring_presence" not in peak_pixels(q, maps.chi_deg, maps.above_horizon, valid, 0.8, 0.012).record()


def test_a_giwaxs_ring_narrower_than_three_bins_is_kept_as_a_ring(tmp_path, monkeypatch) -> None:
    """The same check in a GIWAXS run: a powder film's sharp rings run round every direction above the horizon."""
    from src.gimap.app.headless_assistant import open_headless_session

    monkeypatch.setenv("GIMAP_HOME", str(tmp_path / "home"))
    frame, poni = _frame(tmp_path, False)
    session = open_headless_session(frame, saved_profiles=False, out_dir=tmp_path / "out")
    try:
        report = session.run_pipeline(PipelineOptions(calibration=str(poni), technique="giwaxs", incidence_deg=0.2))
    finally:
        session.close()
    decisions = {item["what"]: item["decision"] for item in report["decisions"]}
    assert report["procedure"] != "transmission" and "powder" not in decisions.get("technique", "")
    assert decisions["spikes"].endswith("resolution-limited peaks far above the background kept as rings")
    assert not any("spike" in peak.get("flags", ()) for peak in report["peaks"])
