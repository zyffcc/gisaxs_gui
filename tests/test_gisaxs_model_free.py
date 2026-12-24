"""The numbers of a GISAXS frame's cuts without a model (Physics and Methods 8.8): d⊥ from fringes along the vertical
cut, the in-plane length 2π/q* of the horizontal cut and the Yoneda band (critical angle only with αi measured on the
frame). Synthetic cuts with known thickness, critical angle and noise; the public GALAXI frame as a frame without
fringes."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.gisaxs_model_free import (
    AT_END_VALUE,
    BELOW_VALUE,
    CRITICAL_VALUE,
    EXIT_VALUE,
    NEXT_BAND,
    NEXT_CRITICAL,
    NEXT_MEASURE,
    exit_angles,
    gisaxs_model_free_report,
    write_gisaxs_model_free,
)
from src.gimap.features.analyze.application.model_free import row_text
from src.gimap.features.analyze.domain.film_fringes import (
    FEW_FRINGES,
    NO_FRINGES,
    REASONS,
    exit_kz,
    film_fringes,
)
from src.gimap.features.analyze.domain.models import GISAXS, Curve, Reduction, YonedaEstimate
from src.gimap.shared.geometry import DetectorGeometry

WAVELENGTH, INCIDENCE, CRITICAL = 1.0, 0.30, 0.15


def _film(thickness_nm, *, visibility=0.6, counts=2e4, seed=0, rows=700, pixel_deg=0.0035, critical=CRITICAL,
          blur_deg=0.0):
    """Exit angles and Poisson counts of a film with correlated interfaces: fringes cos(k′z d) under the transmission
    function and a q⁻³ decay."""
    rng = np.random.default_rng(seed)
    alpha = 0.02 + pixel_deg * np.arange(rows)
    sine, sine_c = np.sin(np.radians(alpha)), math.sin(math.radians(critical))
    transmission = np.abs(2 * sine / (sine + np.sqrt((sine * sine - sine_c * sine_c).astype(complex)))) ** 2
    fringe = 1 + visibility * np.cos(exit_kz(alpha, WAVELENGTH, critical) * thickness_nm * 10.0 + 0.7)
    if blur_deg:
        from scipy.ndimage import gaussian_filter1d
        fringe = gaussian_filter1d(fringe, blur_deg / pixel_deg)
    qz = 2 * math.pi / WAVELENGTH * (math.sin(math.radians(INCIDENCE)) + sine)
    measured = rng.poisson(counts * transmission * fringe * (qz / qz[0]) ** -3.0 + 2.0).astype(float)
    return alpha, measured, np.sqrt(np.maximum(measured, 1.0))


def _spheres(radius_nm, spread, seed=1, rows=700, pixel_deg=0.0035):
    rng = np.random.default_rng(seed)
    alpha = 0.02 + pixel_deg * np.arange(rows)
    qz = 2 * math.pi / WAVELENGTH * (math.sin(math.radians(INCIDENCE)) + np.sin(np.radians(alpha)))
    radii = rng.normal(radius_nm * 10, spread * radius_nm * 10, 400)
    x = np.outer(qz, radii[radii > 1])
    shape = ((3 * (np.sin(x) - x * np.cos(x)) / x ** 3) ** 2 * radii[radii > 1] ** 6).mean(axis=1)
    measured = rng.poisson(2e4 * shape / shape[50] + 2.0).astype(float)
    return alpha, measured, np.sqrt(np.maximum(measured, 1.0))


@pytest.mark.parametrize("thickness", [20.0, 50.0, 120.0])
def test_the_thickness_of_a_film_from_its_fringes_with_the_critical_angle(thickness):
    found = film_fringes(*_film(thickness), WAVELENGTH, critical_deg=CRITICAL, critical_high_deg=0.25,
                         yoneda_deg=CRITICAL)
    d, error = found.thickness
    assert found.ok and not found.is_range
    assert d == pytest.approx(thickness, rel=0.02) and abs(d - thickness) < 3 * error
    assert found.window_deg[0] >= 2 * CRITICAL  # the extrema near αc are moved by the transmission function
    assert {e.kind for e in found.extrema} == {"max", "min"} and len(found.extrema) >= 6


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_without_the_critical_angle_the_thickness_is_a_range_that_holds_it(seed):
    found = film_fringes(*_film(50.0, seed=seed), WAVELENGTH, critical_high_deg=0.2, yoneda_deg=CRITICAL)
    lower, upper = found.lower[0], found.thickness[0]
    assert found.is_range and lower < upper
    assert lower - 2 * found.lower[1] <= 50.0 <= upper + 2 * found.thickness[1]
    assert upper / lower - 1 < 0.15  # above 2 αc ignoring αc moves d⊥ by at most ~15 %


@pytest.mark.parametrize("counts,visibility", [(2e3, 0.3), (5e2, 0.5)])
def test_noisy_fringes_give_a_thickness_whose_error_holds_the_truth(counts, visibility):
    found = film_fringes(*_film(50.0, counts=counts, visibility=visibility, seed=1), WAVELENGTH,
                         critical_deg=CRITICAL, critical_high_deg=0.25, yoneda_deg=CRITICAL)
    d, error = found.thickness
    assert found.ok and abs(d - 50.0) < 3 * error


def test_no_fringes_too_few_and_too_fine_ones_are_said_so():
    for seed in range(4):  # a smooth decay with counting noise only
        found = film_fringes(*_film(50.0, visibility=0.0, seed=seed), WAVELENGTH, critical_deg=CRITICAL,
                             critical_high_deg=0.25, yoneda_deg=CRITICAL)
        assert not found.ok and found.reason == NO_FRINGES
    thin = film_fringes(*_film(4.0), WAVELENGTH, critical_deg=CRITICAL, critical_high_deg=0.25, yoneda_deg=CRITICAL)
    assert not thin.ok and thin.reason in (FEW_FRINGES, NO_FRINGES)  # under two periods on the detector
    fine = film_fringes(*_film(500.0), WAVELENGTH, critical_deg=CRITICAL, critical_high_deg=0.25,
                        yoneda_deg=CRITICAL)
    assert not fine.ok  # under four pixels a period
    blurred = film_fringes(*_film(120.0, blur_deg=0.02), WAVELENGTH, critical_deg=CRITICAL, critical_high_deg=0.25,
                           yoneda_deg=CRITICAL)
    assert not blurred.ok  # the resolution washes them out
    for found in (thin, fine, blurred):
        assert found.reason in REASONS and "{" not in found.reason.format(**found.reason_values)


def test_objects_of_one_height_give_their_height_and_spread_ones_a_wide_error():
    """Spheres of one size along qz: minima nearly evenly spaced by π/R, so d⊥ is the height 2R. A 20 % spread of
    sizes moves the minima; the halves of the extrema then disagree and the error says so."""
    uniform = film_fringes(*_spheres(10.0, 0.05), WAVELENGTH, critical_deg=CRITICAL, critical_high_deg=0.25,
                           yoneda_deg=CRITICAL)
    assert uniform.ok and uniform.thickness[0] == pytest.approx(20.0, rel=0.03)
    for seed in (1, 2):
        spread = film_fringes(*_spheres(10.0, 0.2, seed=seed), WAVELENGTH, critical_deg=CRITICAL,
                              critical_high_deg=0.25, yoneda_deg=CRITICAL)
        if spread.ok:
            d, error = spread.thickness
            assert abs(d - 20.0) < 3 * error


def test_exit_angles_of_a_vertical_cut_in_vacuum_and_inside_the_film():
    alpha = np.array([0.2, 0.5, 1.0, 2.0])
    k = 2 * math.pi / WAVELENGTH
    vacuum = k * (math.sin(math.radians(INCIDENCE)) + np.sin(np.radians(alpha)))
    assert exit_angles(vacuum, WAVELENGTH, INCIDENCE) == pytest.approx(alpha, abs=1e-9)
    sine_c = math.sin(math.radians(CRITICAL))
    inside = exit_kz(alpha, WAVELENGTH, CRITICAL) + k * math.sqrt(math.sin(math.radians(INCIDENCE)) ** 2 - sine_c ** 2)
    assert exit_angles(inside, WAVELENGTH, INCIDENCE, CRITICAL) == pytest.approx(alpha, abs=1e-9)


# -- the report of a frame -----------------------------------------------------------------------------------------

GEOMETRY = DetectorGeometry(172e-6, 172e-6, 2.0, 500.0, 900.0, WAVELENGTH, INCIDENCE)


def _peak_cut():
    """A horizontal cut with a correlation peak at |qy| = 0.02 Å⁻¹ on a decay, both halves."""
    q = np.linspace(-0.12, 0.12, 481)
    q = q[np.abs(q) > 0.002]
    mean = 1e4 * (np.abs(q) / 0.01) ** -2.0 + 3e3 * np.exp(-0.5 * ((np.abs(q) - 0.02) / 0.001) ** 2) + 5.0
    measured = np.random.default_rng(3).poisson(mean).astype(float)
    return Curve("horizontal", "Yoneda cut I(qy)", q, measured, np.sqrt(measured), np.full(q.size, 5), "qy (Å⁻¹)")


def _frame(thickness=50.0, *, critical=0.0, measurement=None, preview=False, band=CRITICAL, at_end=False):
    alpha, intensity, sigma = _film(thickness)
    k = 2 * math.pi / WAVELENGTH
    qz = k * (math.sin(math.radians(INCIDENCE)) + np.sin(np.radians(alpha)))
    vertical = Curve("vertical", "Vertical cut I(qz)", qz, intensity, sigma, np.full(qz.size, 10), "qz (Å⁻¹)")
    geometry = GEOMETRY if not critical else DetectorGeometry(172e-6, 172e-6, 2.0, 500.0, 900.0, WAVELENGTH,
                                                              INCIDENCE, critical_angle_deg=critical)
    if critical:  # the cut in the film's q_z, as Analyze gives it with Refraction in the film
        sine_c = math.sin(math.radians(critical))
        exit_part = exit_kz(alpha, WAVELENGTH, critical)
        incident = k * math.sqrt(math.sin(math.radians(INCIDENCE)) ** 2 - sine_c ** 2)
        above = np.sin(np.radians(alpha)) > sine_c
        vertical = Curve("vertical", vertical.title, (exit_part + incident)[above], intensity[above], sigma[above],
                         np.full(int(above.sum()), 10), "qz (Å⁻¹)")
    yoneda = None if band is None else YonedaEstimate(800.0, band, (700, 890), ((380, 480), (520, 620)), at_end=at_end)
    reduction = Reduction(GISAXS, (_peak_cut(), vertical), {"yoneda": yoneda, "vertical_band": (515.0, 525.0),
                                                            "horizontal_band": (797.5, 802.5)})
    return SimpleNamespace(reduction=reduction, path="film_0001.tif", frame_index=0, geometry=geometry,
                           incidence_preview=preview, incidence_measurement=measurement)


def test_report_rows_of_a_film_frame_answer_first_and_save_with_their_record(tmp_path):
    report = gisaxs_model_free_report(_frame())
    rows = {row.key: row for row in report.rows}
    assert rows["thickness"].mark == "partial" and rows["thickness"].next == NEXT_CRITICAL
    assert "nm from" in row_text(rows["thickness"]) and "–" in row_text(rows["thickness"])
    assert rows["in_plane"].mark == "ok" and row_text(rows["in_plane"]).startswith("31.")  # 2π/0.02 Å⁻¹ = 31.4 nm
    assert " ± " in row_text(rows["in_plane"])  # a resolved maximum: the ± of its fitted position
    assert rows["thickness"].action == "critical_angle"  # the Results panel links Next to Refraction in the film
    assert rows["yoneda"].value == EXIT_VALUE and rows["yoneda"].next == NEXT_MEASURE
    for row in report.rows:
        assert "{" not in row_text(row)
    written = write_gisaxs_model_free(report, tmp_path / "film_model_free.csv", {"source": "film_0001.tif"})
    text = written.read_text(encoding="utf-8")
    assert text.startswith("# GIMaP numbers without a model of the GISAXS cuts") and '"fringes"' in text


def test_with_the_films_critical_angle_the_thickness_is_one_value():
    report = gisaxs_model_free_report(_frame(critical=CRITICAL))
    thickness = next(row for row in report.rows if row.key == "thickness")
    assert thickness.mark == "ok" and report.fringes.thickness[0] == pytest.approx(50.0, rel=0.02)


def test_the_critical_angle_of_the_band_needs_an_incidence_measured_without_it():
    from_specular = {"used_estimators": ["specular"], "decision": "measured", "deg": INCIDENCE, "error_deg": 0.002,
                     "applied_deg": INCIDENCE}
    report = gisaxs_model_free_report(_frame(measurement=from_specular, band=0.18))
    yoneda = next(row for row in report.rows if row.key == "yoneda")
    assert yoneda.value == CRITICAL_VALUE and report.yoneda["critical_angle_deg"] == pytest.approx(0.18)
    density = math.pi * math.sin(math.radians(0.18)) ** 2 / (2.8179403262e-5 * WAVELENGTH ** 2)
    assert report.yoneda["electron_density_e_per_A3"] == pytest.approx(density)
    # which layer it is: the substrates of the table at this λ say it (here above them all: the geometry or a denser
    # substrate; the other readings in test_yoneda_band_reading)
    from src.gimap.features.analyze.application.gisaxs_model_free import BAND_READINGS, NEXT_DENSER, SUBSTRATE_DENSITIES
    from src.gimap.features.analyze.application.model_free import row_text
    (template, compared), (reading, _said) = yoneda.notes
    assert template == SUBSTRATE_DENSITIES and set(compared) == {"si", "sio2", "glass"}
    assert reading == BAND_READINGS["denser"] and yoneda.next == NEXT_DENSER
    assert 0.6 < float(compared["si"]) < 0.8 and "Si 0." in row_text(yoneda)
    below = next(row for row in gisaxs_model_free_report(_frame(measurement=from_specular, band=-0.05)).rows
                 if row.key == "yoneda")  # a band at or below the horizon: the geometry is off, no αc
    assert below.mark == "check" and below.value == BELOW_VALUE  # the text, not only its tooltip, says it is none
    assert below.next == "Check αi and the beam centre (Geometry)."
    from_band = dict(from_specular, used_estimators=["yoneda", "specular"])
    report = gisaxs_model_free_report(_frame(measurement=from_band, band=0.18))
    assert next(row for row in report.rows if row.key == "yoneda").value == EXIT_VALUE  # circular: not αc
    from src.gimap.features.analyze.application.gisaxs_model_free import (
        CRITICAL_TIP, CRITICAL_TIP_SET, incidence_source)
    assert yoneda.tip == CRITICAL_TIP and incidence_source(_frame(measurement=from_specular)) == "measured on the frame"
    # αi typed and kept; the frame's measurement agrees within 3σ: said as set, with the measured value beside it
    agrees = dict(from_specular, deg=INCIDENCE - 0.004, applied_deg=None)
    yoneda = next(row for row in gisaxs_model_free_report(_frame(measurement=agrees, band=0.18)).rows
                  if row.key == "yoneda")
    assert yoneda.value == CRITICAL_VALUE and yoneda.tip == CRITICAL_TIP_SET
    assert " ± " in yoneda.tip_values["measured"] and float(yoneda.tip_values["measured"].split()[0]) == pytest.approx(
        INCIDENCE - 0.004, abs=0.001)
    assert incidence_source(_frame(measurement=agrees)) == "set; the frame's measurement agrees"


def test_a_measurement_that_also_took_the_band_but_was_not_applied_reads_the_band_by_its_spot_alone():
    from src.gimap.features.analyze.application.gisaxs_model_free import (
        CRITICAL_TIP_SET, EXIT_TIP, EXIT_TIP_BAND, NEXT_BAND, NEXT_MEASURE, measured_incidence)

    spot = {"deg": INCIDENCE - 0.001, "error_deg": 0.006}
    kept = {"used_estimators": ["specular", "yoneda"], "decision": "agreement", "deg": INCIDENCE - 0.001,
            "error_deg": 0.005, "applied_deg": None, "specular": spot, "yoneda": {"deg": INCIDENCE, "error_deg": 0.015}}
    measured = measured_incidence(_frame(measurement=kept))
    assert measured["features"] == ["specular"] and measured["error_deg"] == pytest.approx(0.006)
    yoneda = next(row for row in gisaxs_model_free_report(_frame(measurement=kept, band=0.18)).rows
                  if row.key == "yoneda")
    assert yoneda.value == CRITICAL_VALUE and yoneda.tip == CRITICAL_TIP_SET  # (the band is not circular here)
    # applied, its αi rests on the band: no αc, said so; kept with the band alone: as set, not "measured from it";
    # after a measurement the next step is no longer to measure: with the band alone the frame gives no other
    for record, tip, step in ((dict(kept, applied_deg=INCIDENCE), EXIT_TIP_BAND, NEXT_BAND),
                              (dict(kept, used_estimators=["yoneda"], specular=None), EXIT_TIP, "")):
        yoneda = next(row for row in gisaxs_model_free_report(_frame(measurement=record, band=0.18)).rows
                      if row.key == "yoneda")
        assert yoneda.value == EXIT_VALUE and yoneda.tip == tip and yoneda.next == step
    yoneda = next(row for row in gisaxs_model_free_report(_frame(band=0.18)).rows if row.key == "yoneda")
    assert yoneda.next == NEXT_MEASURE


def test_a_brightest_row_at_the_end_of_the_range_searched_is_no_band_and_no_critical_angle():
    from_specular = {"used_estimators": ["specular"], "decision": "measured", "deg": INCIDENCE, "error_deg": 0.002,
                     "applied_deg": INCIDENCE}
    report = gisaxs_model_free_report(_frame(measurement=from_specular, band=1.499, at_end=True))
    yoneda = next(row for row in report.rows if row.key == "yoneda")
    assert yoneda.mark == "check" and yoneda.value == AT_END_VALUE and yoneda.next == NEXT_BAND
    assert row_text(yoneda).startswith("none inside the range searched: the brightest row is at its end (αf = 1.4")
    assert not report.yoneda["found"] and "critical_angle_deg" not in report.yoneda


def test_without_incidence_angle_or_yoneda_band_the_rows_say_what_to_do():
    report = gisaxs_model_free_report(_frame(preview=True))
    rows = {row.key: row for row in report.rows}
    assert rows["thickness"].mark == "none" and rows["thickness"].next == "Enter αi in the command bar."
    assert rows["yoneda"].next == "Enter αi in the command bar."
    report = gisaxs_model_free_report(_frame(band=None))
    assert next(row for row in report.rows if row.key == "yoneda").mark == "none"


def test_no_report_outside_gisaxs():
    analysis = _frame()
    analysis.reduction = Reduction("transmission", analysis.reduction.curves)
    assert gisaxs_model_free_report(analysis) is None


def test_the_panel_shows_the_rows_draws_each_view_and_speaks_chinese(tmp_path, monkeypatch):
    from PyQt5.QtWidgets import QFileDialog, QWidget

    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.analyze.presentation import model_free_panel
    from src.gimap.features.analyze.presentation.model_free_panel import GISAXS_TITLE, ModelFreePanel

    analysis = _frame()
    report = gisaxs_model_free_report(analysis)
    host = QWidget()
    host.export_target = lambda: tmp_path
    panel = ModelFreePanel(host)
    panel._page = host
    try:
        panel._show(report, analysis)
        assert panel.title_label.text() == GISAXS_TITLE and "film_0001.tif" in panel.source_label.text()
        assert [panel.plot_choice.itemData(i) for i in range(panel.plot_choice.count())] == [
            "fringes", "orders", "horizontal"]
        panel.plots.toggle_button.setChecked(True)
        for kind, curves in (("fringes", 3), ("orders", 4), ("horizontal", 2)):
            panel.plot_choice.setCurrentIndex(panel.plot_choice.findData(kind))
            assert panel.plot.curve_count() == curves
        apply_language("zh", [panel])
        assert panel.title_label.text() != GISAXS_TITLE and "GISAXS" in panel.title_label.text()
        monkeypatch.setattr(model_free_panel, "export_stem", lambda _analysis: "film_0001")
        geometry = {"distance_m": 3.0, "beam_center_x_px": 300.0, "beam_center_y_px": 900.0,
                    "wavelength_angstrom": 1.0332, "incidence_deg": 0.2, "critical_angle_deg": 0.105}
        source = "computed from the composition C8H8 at 1.05 g/cm³"
        monkeypatch.setattr(model_free_panel, "analysis_metadata", lambda _analysis: {
            "source": "film_0001.tif", "geometry": geometry, "corrections": {"critical_angle_source": source}})
        monkeypatch.setattr(model_free_panel, "show_toast", lambda *args, **kwargs: None)
        target = tmp_path / "film_0001_model_free.csv"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(target), ""))
        panel._save()
        assert target.is_file() and target.with_suffix(".json").is_file()
        said = [line for line in target.read_text(encoding="utf-8").splitlines() if line.startswith("# geometry: ")]
        assert len(said) == 1 and said[0].endswith(f"q_z refracted, alpha_c 0.105 deg ({source})")  # αc and its source
    finally:
        apply_language("en", [panel])
        panel.dispose()
        host.deleteLater()


def test_the_fringe_marks_sit_on_a_cut_that_runs_down_from_the_top_row_and_a_saxs_frame_swaps_the_panel():
    from PyQt5.QtWidgets import QWidget

    from src.gimap.features.analyze.application.model_free import model_free_report
    from src.gimap.features.analyze.presentation.model_free_panel import (GISAXS_PLOTS, GISAXS_TITLE, PLOTS, TITLE,
                                                                          ModelFreePanel)

    analysis = _frame()
    cut = analysis.reduction.curve("vertical")  # as Analyze gives it: from the top row down, αf falling
    falling = Curve(cut.key, cut.title, cut.x[::-1], cut.intensity[::-1], cut.sigma[::-1], cut.pixels[::-1],
                    cut.x_label)
    analysis.reduction = Reduction(GISAXS, (analysis.reduction.curve("horizontal"), falling),
                                   analysis.reduction.markers)
    report = gisaxs_model_free_report(analysis)
    host = QWidget()
    panel = ModelFreePanel(host)
    panel._page = host
    drawn = []
    original = panel.plot.set_curves
    panel.plot.set_curves = lambda curves, *args, **kwargs: (drawn.append(curves), original(curves, *args, **kwargs))
    try:
        preview = _frame(preview=True)
        panel._show(gisaxs_model_free_report(preview), preview)
        assert "αi = —" in panel.source_label.text()  # no αi yet: not "αi = 0°"
        panel._show(report, analysis)
        assert "αi = —" not in panel.source_label.text()
        panel.plots.toggle_button.setChecked(True)
        panel.plot_choice.setCurrentIndex(panel.plot_choice.findData("fringes"))
        (_name, angles, intensity), *marks = drawn[-1]
        assert np.all(np.diff(angles) > 0)
        for _label, at, height in marks:
            assert np.allclose(height, np.interp(at, angles, intensity))
            near = np.abs(angles[:, None] - at[None, :]).argmin(axis=0)
            assert np.all(height <= intensity.max()) and np.all(height >= 0.5 * intensity[near])
        saxs_q = np.linspace(0.01, 0.3, 200)
        saxs = SimpleNamespace(reduction=Reduction("transmission", (Curve(
            "radial", "I(q)", saxs_q, 1e3 * np.exp(-(saxs_q * 30) ** 2 / 3) + 1.0, np.full(saxs_q.size, 1.0),
            np.full(saxs_q.size, 50), "q (Å⁻¹)"),)), path="saxs_0001.tif", frame_index=0,
            geometry=SimpleNamespace(wavelength_angstrom=1.0))
        panel._show(model_free_report(saxs), saxs)
        assert panel.title_label.text() == TITLE
        assert [panel.plot_choice.itemData(i) for i in range(panel.plot_choice.count())] == [k for k, _ in PLOTS]
        panel._show(report, analysis)
        assert panel.title_label.text() == GISAXS_TITLE
        assert [panel.plot_choice.itemData(i) for i in range(panel.plot_choice.count())] == [
            k for k, _ in GISAXS_PLOTS]
    finally:
        panel.dispose()
        host.deleteLater()


def _film_frame(thickness_nm: float, critical: float = 0.15, *, given: bool = True):
    """A detector frame of a film with correlated interfaces (invented): fringes in k′z under the Fresnel transmission
    function, a lateral Lorentzian squared with a broad correlation peak at |qy| = 0.030 Å⁻¹, a q_z⁻³ decay and
    Poisson counts; αi = 0.4°, λ = 1.0332 Å, 4.2 m."""
    from src.gimap.shared.geometry import grazing_q_map

    shape = (900, 480)
    plain = DetectorGeometry(172e-6, 172e-6, 4.2, 240.5, 860.5, 1.0332, 0.4)
    q = grazing_q_map(shape, plain)
    k = plain.wavevector_inv_angstrom
    alpha_f = np.degrees(np.arcsin(np.clip(q.qz / k - math.sin(plain.incidence_rad), -1, 1)))
    sine = np.sin(np.radians(np.maximum(alpha_f, 1e-6)))
    sine_c = math.sin(math.radians(critical))
    inside = np.sqrt((sine ** 2 - sine_c ** 2).astype(complex) + 2e-3j * sine_c ** 2)
    transmission = np.abs(2 * sine / (sine + inside)) ** 2
    fringes = 1 + 0.4 * np.cos(k * np.sqrt(np.maximum(sine ** 2 - sine_c ** 2, 0)) * thickness_nm * 10)
    lateral = 1 / (1 + (q.qy / 0.01) ** 2) ** 2 + 0.05 + 0.6 * np.exp(-0.5 * ((np.abs(q.qy) - 0.03) / 0.004) ** 2)
    mean = 2e3 * transmission * fringes * lateral * (np.maximum(q.qz, 0.02) / 0.05) ** -3 * (alpha_f > 0) + 2
    image = np.random.default_rng(1).poisson(mean).astype(np.float32)
    geometry = DetectorGeometry(172e-6, 172e-6, 4.2, 240.5, 860.5, 1.0332, 0.4,
                                critical_angle_deg=critical if given else 0.0)
    return image, geometry


@pytest.mark.parametrize("thickness", [40.0, 200.0])
def test_a_film_frame_through_the_analyze_reduction_gives_its_thickness_and_in_plane_length(thickness):
    from src.gimap.features.analyze.domain import reduce_gisaxs, valid_pixels

    for given in (True, False):
        image, geometry = _film_frame(thickness, given=given)
        analysis = SimpleNamespace(reduction=reduce_gisaxs(image, valid_pixels(image), geometry), path="film.tif",
                                   frame_index=0, geometry=geometry, incidence_preview=False,
                                   incidence_measurement=None)
        report = gisaxs_model_free_report(analysis)
        fringes = report.fringes
        assert fringes.ok and fringes.is_range is not given
        # The broad correlation peak, not the tail of the central peak where the search starts (PM 8.4): a maximum
        # of the cut itself, so a broad peak, not a shoulder.
        assert report.spacing.spacing.distance_nm == pytest.approx(2 * math.pi / 0.030 / 10, rel=0.03)
        assert report.spacing.spacing.kind == "broad_maximum"
        in_plane = next(row for row in report.rows if row.key == "in_plane")
        assert in_plane.mark == "partial" and "at a broad peak of the horizontal cut" in row_text(in_plane, str)
        if given:  # the q_z inside the film (Refraction in the film) inverted back to αf
            d, error = fringes.thickness
            assert d == pytest.approx(thickness, rel=0.005) and abs(d - thickness) < 4 * error + 0.002 * thickness
            # The ± leaves out αc: 0.01° more αc gives some 0.25 % less d⊥, said beside the value.
            assert 0.1 < 100 * fringes.critical_shift_nm / thickness < 0.5
            row = next(row for row in report.rows if row.key == "thickness")
            assert "nm less for an αc 0.01° higher" in row_text(row, str)
            assert "at αc = 0.15°" in row_text(row, str) and not row.action  # the αc it was read with
        else:
            assert fringes.lower[0] - 2 * fringes.lower[1] <= thickness <= fringes.thickness[0] + 2 * fringes.thickness[1]


def _broad_cut(amplitude: float, seed: int = 3):
    """A horizontal cut I(qy) in counts (invented): the central peak (Lorentzian squared, 0.01 Å⁻¹), a flat
    background and a broad correlation peak at |qy| = 0.025 Å⁻¹ (σ 0.004 Å⁻¹) of ``amplitude`` times the central
    peak's height, with Poisson noise."""
    q = np.arange(-240, 241) * 2.5e-4
    mean = 6e3 * (1 / (1 + (q / 0.01) ** 2) ** 2 + 0.05
                  + amplitude * np.exp(-0.5 * ((np.abs(q) - 0.025) / 0.004) ** 2))
    counts = np.random.default_rng(seed).poisson(mean).astype(float)
    return q, counts, np.sqrt(np.maximum(counts, 1.0)), np.full(q.size, 10.0)


def test_a_broad_correlation_peak_is_a_broad_peak_and_a_change_of_slope_stays_a_shoulder():
    """A maximum of the cut itself is a broad peak (PM 8.4), whether or not the peak search, which looks at the cut
    minus a background, finds it (at 0.1 it does not); a cut without one never gives a broad peak."""
    from src.gimap.shared.cut_spacing import cut_spacing

    for amplitude in (0.6, 0.1):
        for seed in (3, 4):
            spacing = cut_spacing(*_broad_cut(amplitude, seed)).spacing
            assert spacing.kind == "broad_maximum" and math.isnan(spacing.distance_err_nm)
            # The maximum of the cut, pulled a little towards the falling central peak: ≈, no ±.
            assert spacing.distance_nm == pytest.approx(2 * math.pi / 0.025 / 10, rel=0.04)
    for seed in (3, 4):  # a change of slope only: a shoulder, where the slope flattens
        spacing = cut_spacing(*_broad_cut(0.02, seed)).spacing
        assert spacing.kind == "shoulder" and spacing.distance_nm == pytest.approx(2 * math.pi / 0.025 / 10, rel=0.1)
        assert cut_spacing(*_broad_cut(0.0, seed)).spacing is None  # no structure at all: nothing


def test_a_weak_maximum_far_out_does_not_win_over_the_correlation_peak():
    """A broad correlation peak with a gap of the detector under it (the search cannot fit it there) and a weak sharp
    maximum far out (a form-factor ripple at the end of the cut): 2π/q* is the correlation peak's, the more
    significant maximum of the cut, not the weak one the search resolved. Invented counts."""
    from src.gimap.shared.cut_spacing import cut_spacing

    q = np.arange(-240, 241) * 2.5e-4
    mean = 6e3 * (1 / (1 + (q / 0.01) ** 2) ** 2 + 0.05 + 0.5 * np.exp(-0.5 * ((np.abs(q) - 0.025) / 0.006) ** 2)
                  + 0.012 * np.exp(-0.5 * ((np.abs(q) - 0.052) / 0.0008) ** 2))
    pixels = np.where((np.abs(q) > 0.0225) & (np.abs(q) < 0.0245), 0.0, 10.0)  # a module gap on the hump
    for seed in (3, 4, 5):
        counts = np.random.default_rng(seed).poisson(mean).astype(float) * (pixels > 0)
        spacing = cut_spacing(q, counts, np.sqrt(np.maximum(counts, 1.0)), pixels).spacing
        assert spacing.distance_nm == pytest.approx(2 * math.pi / 0.025 / 10, rel=0.08), (seed, spacing)


def _counts(mean, seed):
    q = np.arange(-240, 241) * 2.5e-4
    counts = np.random.default_rng(seed).poisson(mean(np.abs(q))).astype(float)
    return q, counts, np.sqrt(np.maximum(counts, 1.0)), np.full(q.size, 10.0)


def test_a_cut_without_side_structure_gives_no_length_scale():
    """The peak search finds a "shoulder" on the bend of any falling cut, a third of a central peak's width out
    (194 nm on a central peak 0.01 Å⁻¹ wide) — PM 8.4: a shoulder counts only where the log-log slope flattens between
    two steeper stretches. Central peaks, power laws into a flat background, a sphere's form factor and the noise of
    few counts give no length scale; a shoulder of particles keeps its place."""
    from src.gimap.shared.cut_spacing import cut_spacing

    def sphere(q, radius=60.0):  # Å
        x = np.maximum(q * radius, 1e-9)
        return (3 * (np.sin(x) - x * np.cos(x)) / x ** 3) ** 2

    plain = {
        "central peak 0.01": lambda q: 6e3 * (1 / (1 + (q / 0.01) ** 2) ** 2 + 0.05),
        "central peak 0.02": lambda q: 6e3 * (1 / (1 + (q / 0.02) ** 2) ** 2 + 0.05),
        "q⁻² into a flat background": lambda q: 1e3 * (1e-4 / (q ** 2 + 1e-6)) + 200.0,
        "q⁻⁴ into a flat background": lambda q: 1e4 * (1e-8 / (q ** 4 + 1e-10)) + 200.0,
        "sphere R 6 nm": lambda q: 5e3 * sphere(q) + 20.0,
    }
    for name, mean in plain.items():
        for seed in (3, 4, 5):
            found = cut_spacing(*_counts(mean, seed))
            assert found.spacing is None and found.rise is None, (name, seed, found.spacing, found.rise)
    for seed in range(20):  # few counts: no shoulder and no peak from noise
        assert cut_spacing(*_counts(lambda q: 60 * (1 / (1 + (q / 0.01) ** 2) ** 2 + 0.05), seed)).spacing is None
    tail = lambda q: 2e4 * (1 / (1 + (q / 0.01) ** 2) ** 2 + 0.05 + 0.1 * np.exp(-0.5 * ((q - 0.015) / 0.004) ** 2))
    for seed in (3, 4, 5):  # a shoulder on the steep tail, without a maximum (at 6000 counts: 14 of 20 draws)
        spacing = cut_spacing(*_counts(tail, seed)).spacing
        assert spacing.kind == "shoulder" and spacing.distance_nm == pytest.approx(2 * math.pi / 0.015 / 10, rel=0.1)


def test_cuts_of_noise_alone_give_no_broad_peak():
    """Flat, falling and central-peak cuts of few counts, 20 noise draws each: the dips either side are chosen on the
    same noisy cut among many local maxima, so the significance asked (5 σ) must leave noise alone without a maximum
    (at 3 σ some 7 % of such cuts gave one)."""
    from src.gimap.shared.cut_spacing import SPACING_MIN_POINTS, broad_maximum

    q = np.arange(240) * 2.5e-4
    for seed in range(20):
        rng = np.random.default_rng(seed)
        for mean in (np.full(q.size, 20.0), 40.0 * np.exp(-q / 0.03) + 2, 5e3 / (1 + (q / 0.01) ** 2) ** 2 + 30):
            counts = rng.poisson(mean).astype(float)
            assert broad_maximum(q, counts, np.sqrt(np.maximum(counts, 1.0)), SPACING_MIN_POINTS * 2.5e-4) is None


def test_next_for_the_film_critical_angle_opens_it_in_mask_and_corrections(qt_application, tmp_path):
    """The thickness range says where the film's αc goes; the link takes the user there (the corrections section
    opened at Refraction in the film, αc)."""
    del qt_application
    from PyQt5.QtWidgets import QApplication, QLabel

    from src.gimap.features.analyze.application import AnalyzeFrame, ExportAnalysis, SaveInstrumentProfile
    from src.gimap.features.analyze.infrastructure.adapters import CsvCurveWriter
    from src.gimap.features.analyze.presentation import AnalyzePage, AnalyzeViewModel
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository, InMemorySettingsRepository
    from src.gimap.shared.geometry import InstrumentProfile
    from tests.test_analyze_frames_and_center import FakeFrames

    image, geometry = _film_frame(60.0, given=False)
    frames = FakeFrames({"film.tif": [image]})
    profiles = InMemoryInstrumentProfileRepository([InstrumentProfile("Film", geometry, "Test", image.shape)])
    settings = InMemorySettingsRepository({})
    model = AnalyzeViewModel(analyze_frame=AnalyzeFrame(frames, profiles), export_analysis=ExportAnalysis(
        CsvCurveWriter()), save_profile=SaveInstrumentProfile(profiles), frames=frames, profiles=profiles,
        read_setting=settings.get, settings=settings)
    model.set_mode("gisaxs")
    page = AnalyzePage(model)
    panel = page.model_free_panel
    try:
        page.add_paths([tmp_path / "film.tif"])
        assert page.tasks.wait(30)
        page.show_right("results")
        for _ in range(300):
            QApplication.processEvents()
            if panel.report is not None and panel.report.fringes is not None and not page.tasks.is_busy():
                break
            page.tasks.wait(0.05)
        links = [label for label in panel._row_widgets
                 if isinstance(label, QLabel) and 'href="critical_angle"' in label.text()]
        assert len(links) == 1
        page.show_step("results")
        page.corrections_section.set_expanded(False)
        links[0].linkActivated.emit("critical_angle")
        QApplication.processEvents()
        assert page.step_stack.currentWidget() is page.step_pages["mask"] and page.corrections_section.is_expanded()
    finally:
        page.dispose()
        assert page.tasks.wait(10)
        page.close()


def test_analyze_and_the_automatic_run_read_the_same_in_plane_length():
    """One rule (``shared/cut_spacing``) for Run Automatic Analysis and for the numbers without a model."""
    from src.gimap.shared.cut_spacing import cut_spacing

    cut = _peak_cut()
    found = cut_spacing(cut.x, cut.intensity, cut.sigma, cut.pixels)
    report = gisaxs_model_free_report(_frame())
    assert report.spacing.spacing == found.spacing and found.spacing.kind == "maximum"


def test_a_very_small_critical_angle_still_gives_the_change_of_thickness_or_leaves_it_out():
    alpha, intensity, sigma = _film(50.0, critical=0.005)
    for critical in (0.005, 0.15):
        found = film_fringes(alpha, intensity, sigma, WAVELENGTH, critical_deg=critical, critical_high_deg=0.2)
        assert found.ok and math.isfinite(found.critical_shift_nm) and found.critical_shift_nm > 0
    plain = film_fringes(alpha, intensity, sigma, WAVELENGTH, critical_deg=None, critical_high_deg=0.2)
    assert math.isnan(plain.critical_shift_nm)  # a range: the clause is left out


def test_a_peak_that_the_end_of_the_detector_cuts_off_gives_a_bound_not_none():
    """Early in growth the correlation peak enters from beyond the end of the cut: the cut falls from qy = 0 and rises
    to its end. No maximum can be placed, but the length is bounded: 2π over the |qy| from which the cut is highest,
    or shorter (PM 8.4). Invented counts; a peak inside the range stays a broad peak."""
    from src.gimap.features.analyze.application.gisaxs_model_free import RISE_VALUE, _in_plane_row
    from src.gimap.shared.cut_spacing import cut_spacing

    def cut(centre):
        return lambda q: 400 * (0.2 / (1 + (q / 0.01) ** 2) + np.exp(-0.5 * ((q - centre) / (0.15 * centre)) ** 2)) + 10
    for seed in (3, 4, 5):
        found = cut_spacing(*_counts(cut(0.059), seed))
        assert found.spacing is None and found.rise is not None
        lowest, start, end, significance = found.rise
        assert lowest < 0.04 < start <= 0.059 and end == pytest.approx(0.06) and significance > 5
        row = _in_plane_row(found)
        assert row.value == RISE_VALUE
        assert float(row.values["d"]) == pytest.approx(2 * math.pi / start / 10, rel=0.01)
        inside = cut_spacing(*_counts(cut(0.04), seed))
        assert inside.spacing.kind == "broad_maximum" and inside.rise is None


def test_one_high_bin_beyond_a_gap_or_an_ordered_film_gives_no_bound():
    """The end stretch needs points: one high bin beyond a module gap is no rise to the end; and a cut whose maxima
    name an ordered structure keeps the structure, without a bound (PM 8.4). Invented counts."""
    from src.gimap.shared.cut_spacing import cut_spacing, rise_to_end

    q = np.arange(1, 241) * 2.5e-4
    intensity = 400 / (1 + (q / 0.01) ** 2) + 20.0
    error = np.sqrt(intensity)
    gap = (q > 0.045) & (q < q[-1] - 1e-9)  # a module gap up to the last bin, which is hot
    hot = intensity.copy()
    hot[-1] = 500.0
    assert rise_to_end(q[~gap], hot[~gap], error[~gap], 10 * 2.5e-4) is None
    def lattice(q):  # lamellae at 0.02 and 0.04 Å⁻¹ on a cut that rises to its end
        orders = sum(0.4 / order * np.exp(-0.5 * ((q - 0.02 * order) / 0.0006) ** 2) for order in (1, 2))
        return 6e3 * (1 / (1 + (q / 0.01) ** 2) ** 2 + 0.02 + orders) + 4800 * (q / 0.06) ** 6
    found = cut_spacing(*_counts(lattice, 3))
    assert found.structure is not None and found.rise is None


def test_a_beam_centre_counted_from_the_bottom_gives_no_yoneda_band_above_any_critical_angle() -> None:
    """The public GALAXI frame with its beam centre's y counted from the bottom edge instead of the top: the brightest
    row beside the specular rod lies at the top of the frame, above the critical angle of any material, so the card
    reads no band and points at the beam centre, without a critical angle (PM 8.8). With the right centre: the band."""
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.gisaxs_model_free import ABOVE_VALUE, NEXT_CENTRE
    from src.gimap.features.analyze.application.model_free import CHECK, OK
    from src.gimap.features.analyze.domain import reduce_gisaxs, valid_pixels
    from src.gimap.shared.detector_io.loading import load_detector_image
    from src.gimap.shared.geometry import DetectorGeometry
    from tests.insitu_frames import GALAXI

    data = np.asarray(load_detector_image(str(GALAXI)).data, dtype=float)
    rows = {}
    for name, y in (("right", 719.6), ("bottom", 323.4)):  # (the source documents 323.4 px from the bottom)
        geometry = DetectorGeometry(172e-6, 172e-6, 1.730, 597.1, y, 1.34, 0.463)
        reduction = reduce_gisaxs(data, valid_pixels(data), geometry)
        analysis = SimpleNamespace(reduction=reduction, path="galaxi_data.tif", frame_index=0, geometry=geometry,
                                   incidence_preview=False, incidence_measurement=None)
        rows[name] = gisaxs_model_free_report(analysis)
    right, wrong = rows["right"], rows["bottom"]
    assert right.rows[2].mark == OK and not right.yoneda.get("too_high")
    band = wrong.rows[2]
    assert band.mark == CHECK and band.value == ABOVE_VALUE and band.next == NEXT_CENTRE
    assert band.values["limit"] == "0.59" and band.values["angle"].startswith("1.36")
    assert wrong.yoneda["too_high"] and not wrong.yoneda["found"] and "critical_angle_deg" not in wrong.yoneda
    assert "y counts from the top edge" in band.tip
    # The usual cause: the brightest row is the row of the specular spot the frame's αi measurement found.
    from src.gimap.features.analyze.application.gisaxs_model_free import NEXT_DRAG, SPOT_AGREES_VALUE, SPOT_VALUE
    estimate = wrong.yoneda["row"]
    spot = {"specular": {"deg": 0.6, "error_deg": 0.02, "position_px": [597.0, estimate + 1.0]}}  # (αi 0.463 in use)
    geometry = DetectorGeometry(172e-6, 172e-6, 1.730, 597.1, 323.4, 1.34, 0.463)
    reduction = reduce_gisaxs(data, valid_pixels(data), geometry)
    for position, expected in ((estimate + 1.0, SPOT_VALUE), (estimate + 40.0, ABOVE_VALUE)):
        analysis = SimpleNamespace(reduction=reduction, path="galaxi_data.tif", frame_index=0, geometry=geometry,
                                   incidence_preview=False,
                                   incidence_measurement={"specular": {**spot["specular"],
                                                                       "position_px": [597.0, position]}})
        row = gisaxs_model_free_report(analysis).rows[2]
        assert row.value == expected and row.mark == CHECK and row.next == NEXT_CENTRE
    assert row.values.get("limit") == "0.59"
    analysis.incidence_measurement["specular"]["position_px"] = [597.0, estimate + 1.0]
    row = gisaxs_model_free_report(analysis).rows[2]
    assert row.values["measured"] == "0.600 ± 0.020" and row.values["incidence"] == "0.463"
    # The spot agrees with the αi in use (within 3σ): the reflected beam outshines the band; neither αi nor the centre
    # is said to be off, and the next step is to drag the band down.
    analysis.incidence_measurement["specular"].update(deg=0.4673, error_deg=0.0268)
    row = gisaxs_model_free_report(analysis).rows[2]
    assert row.value == SPOT_AGREES_VALUE and row.next == NEXT_DRAG and row.mark == CHECK
    assert row.values["measured"] == "0.467 ± 0.027" and row.values["limit"] == "0.59" and "off" not in row.value
    # Run Automatic Analysis is told the same (its point then does not ask to check the centre).
    from src.gimap.features.analyze.application.gisaxs_model_free import reflected_beam_row
    from src.gimap.features.analyze.presentation.automation_gisaxs import gisaxs_cut_status
    band = reduction.markers.get("yoneda")
    assert reflected_beam_row(analysis, band) and not reflected_beam_row(analysis, None)
    status = gisaxs_cut_status(reduction, "mean", None, geometry.wavelength_angstrom,
                               reflected_beam_row(analysis, band))
    assert status["yoneda_reflected_beam"] is True and status["yoneda_above_any"] is not None
    analysis.incidence_measurement["specular"].update(deg=0.6, error_deg=0.02)
    assert not reflected_beam_row(analysis, band)


def test_a_horizontal_cut_away_from_the_frames_yoneda_band_says_so_beside_the_length():
    from dataclasses import replace

    from src.gimap.features.analyze.application.gisaxs_model_free import OFF_BAND_NOTE

    analysis = _frame()  # the band at row 800, the cut over rows 797.5–802.5: on the band
    report = gisaxs_model_free_report(analysis)
    in_plane = next(row for row in report.rows if row.key == "in_plane")
    assert OFF_BAND_NOTE not in {template for template, _values in in_plane.notes}  # (the cut's one maximum: LONE_NOTE)
    assert "outside_horizontal_cut" not in report.record()["yoneda"]
    held = replace(analysis.reduction, markers={**analysis.reduction.markers, "horizontal_band": (847.5, 852.5)})
    report = gisaxs_model_free_report(SimpleNamespace(**{**vars(analysis), "reduction": held}))
    in_plane = next(row for row in report.rows if row.key == "in_plane")
    assert in_plane.notes[0] == (OFF_BAND_NOTE, {"row": 800, "angle": f"{CRITICAL:.3g}", "low": 847, "high": 852})
    assert "outside the horizontal cut (rows 847–852)" in row_text(in_plane)
    assert report.record()["yoneda"]["outside_horizontal_cut"] is True


def test_the_band_angle_taken_by_use_frame_alpha_i_is_said_and_a_broken_part_gives_no_measurement():
    import math

    from src.gimap.features.analyze.application.gisaxs_model_free import EXIT_TIP_BAND, measured_incidence

    # Review αi ▸ Use frame αi: the band's estimate entered by request (applied_deg None, override from the frame)
    taken = {"used_estimators": ["yoneda"], "decision": "user_override", "override_source": "frame estimate",
             "deg": INCIDENCE, "error_deg": 0.015, "applied_deg": None,
             "yoneda": {"deg": INCIDENCE, "error_deg": 0.015}}
    yoneda = next(row for row in gisaxs_model_free_report(_frame(measurement=taken, band=0.18)).rows
                  if row.key == "yoneda")
    assert yoneda.value == EXIT_VALUE and yoneda.tip == EXIT_TIP_BAND
    for broken in ({"deg": math.nan, "error_deg": 0.006}, {"deg": INCIDENCE, "error_deg": math.inf},
                   {"deg": INCIDENCE, "error_deg": 0.0}, {"deg": None, "error_deg": 0.006}):
        record = {"used_estimators": ["specular", "yoneda"], "decision": "agreement", "deg": INCIDENCE,
                  "error_deg": 0.005, "applied_deg": None, "specular": broken,
                  "yoneda": {"deg": INCIDENCE, "error_deg": 0.015}}
        assert measured_incidence(_frame(measurement=record)) is None
