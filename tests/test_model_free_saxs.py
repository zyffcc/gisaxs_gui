"""The numbers of an isotropic SAXS curve that need no model (Physics and Methods 6.10), on synthetic curves.

Each case states what the curve is made of and what a materials scientist must read from it: R_g of spheres, the
Porod exponent of sharp interfaces and of a mass fractal, the length of a peak, and — the important half — no number
where the curve cannot give one (interference at low q, particles too large for the lowest q, maxima in the high-q
range), each with a reason and a next step.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application import model_free_report, row_text, write_model_free
from src.gimap.features.analyze.domain.model_free import (
    MAXIMUM_IN_RANGE,
    RISES,
    TOO_LARGE,
    guinier,
    invariant,
    model_free,
    peak,
    power_law,
)
from src.gimap.features.analyze.domain.models import Curve, Reduction

Q = np.geomspace(0.004, 0.35, 600)
"""q in Å⁻¹, as a SAXS frame at a few metres gives it."""


def _sphere(q, radius):
    x = q * radius
    return (3 * (np.sin(x) - x * np.cos(x)) / x ** 3) ** 2


def _counted(intensity, counts=1e9, seed=1):
    rng = np.random.default_rng(seed)
    measured = rng.poisson(intensity / intensity.max() * counts).astype(float)
    return measured, np.sqrt(np.maximum(measured, 1.0))


@pytest.mark.parametrize("radius", [30.0, 100.0])
def test_guinier_gives_the_radius_of_gyration_of_spheres(radius):
    intensity, sigma = _counted(_sphere(Q, radius) + 2e-6)
    found = guinier(Q, intensity, sigma)
    assert found.ok
    assert found.rg == pytest.approx(math.sqrt(0.6) * radius, rel=0.01)
    assert found.q_high * found.rg <= 1.3 + 1e-9
    assert found.points >= 8


def test_no_radius_of_gyration_when_the_particles_are_too_large_for_the_lowest_q():
    intensity, sigma = _counted(_sphere(Q, 500.0) + 2e-6)
    found = guinier(Q, intensity, sigma)
    assert not found.ok and found.reason == TOO_LARGE
    assert "nm" in found.why and "{" not in found.why


def test_no_radius_of_gyration_when_intensity_rises_at_low_q():
    shape = _sphere(Q, 30.0) * (1 - 0.8 * np.exp(-(Q / 0.06) ** 2) + 0.6 * np.exp(-((Q - 0.08) / 0.012) ** 2))
    intensity, sigma = _counted(shape + 1e-6)
    result = model_free(Q, intensity, sigma)
    assert not result.guinier.ok and result.guinier.reason == RISES
    assert result.peak.ok and 2 * math.pi / result.peak.q == pytest.approx(2 * math.pi / 0.08, rel=0.08)


def test_porod_exponent_of_sharp_interfaces_and_the_long_period_of_layers():
    shape = 1e-3 * Q ** -4 * (1 + 3 * np.exp(-((Q - 0.04) / 0.006) ** 2)) + 0.5
    intensity, sigma = _counted(shape)
    result = model_free(Q, intensity, sigma)
    assert result.power_law.ok and result.power_law.exponent == pytest.approx(4.0, abs=0.05)
    assert result.power_law.exponent_range is None
    assert result.peak.ok and math.isfinite(result.peak.long_period)
    assert result.peak.long_period == pytest.approx(2 * math.pi / 0.04, rel=0.05)


def test_porod_exponent_of_a_mass_fractal():
    intensity, sigma = _counted(Q ** -2.3 + 0.2)
    law = power_law(Q, intensity, sigma)
    assert law.ok and law.exponent == pytest.approx(2.3, abs=0.02)
    assert not peak(Q, intensity, sigma).ok


def test_a_slope_that_still_changes_is_reported_as_a_range():
    rng = np.random.default_rng(2)
    radii = rng.normal(40.0, 8.0, 400)
    shape = np.mean([_sphere(Q, r) * r ** 6 for r in radii if r > 5], axis=0)
    intensity, sigma = _counted(shape / shape.max() + 1e-5)
    result = model_free(Q, intensity, sigma)
    assert result.guinier.ok
    low, high = result.power_law.exponent_range
    assert high - low > 0.3 and 3.0 < low < high < 4.5
    assert not result.peak.ok  # the I·q² maximum of particles is not a long period


def _layers(orders=(1, 2, 3), q=Q):
    """Bragg orders of a stack of layers of period 58.38 Å (silver behenate) on a q⁻³ background."""
    background = 1e3 * q ** -3 + 50.0
    peaks = sum(2e6 / order * np.exp(-((q - order * 0.1076) / 0.0015) ** 2) for order in orders)
    return _counted(background + peaks, counts=1e8)


def test_orders_of_layers_give_the_period_from_all_of_them_and_no_power_law():
    result = model_free(Q, *_layers())
    assert not result.power_law.ok and result.power_law.reason == MAXIMUM_IN_RANGE
    assert result.peak.orders == (1, 2, 3)
    assert result.peak.spacing == pytest.approx(2 * math.pi / 0.1076, rel=0.002)
    assert 0 < result.peak.spacing_err < 0.01 * result.peak.spacing
    # Symmetric lamellae lose their even orders: 1, 3, 4 still make a stack; 1 and 3 alone do not.
    wide = np.geomspace(0.004, 0.6, 900)
    assert model_free(wide, *_layers((1, 3, 4), wide)).peak.orders == (1, 3, 4)
    assert model_free(wide, *_layers((1, 3), wide)).peak.orders == ()


def test_a_curve_of_bragg_orders_says_guinier_and_porod_do_not_apply():
    curve = Curve("radial", "I(q)", Q, *_layers(), np.ones_like(Q), "q (Å⁻¹)")
    rows = {row.key: row for row in model_free_report(_analysis(curve)).rows}
    for key in ("rg", "porod"):
        assert row_text(rows[key]).startswith("does not apply: ") and not rows[key].next
    assert row_text(rows["spacing"]).startswith("d = 5.8") and "3 orders at 1:2:3" in row_text(rows["spacing"])
    tip = rows["spacing"].tip.format(**rows["spacing"].tip_values)  # where the orders are
    positions = [float(text) for text in tip.split("q = ")[1].split(" Å⁻¹")[0].split(", ")]
    assert positions == pytest.approx([0.1076, 0.2152, 0.3228], abs=0.001) and "The maxima at 1:2:3" in tip
    assert "counts/pixel·Å⁻³" in row_text(rows["invariant"])


def _bragg(ratios, q1=0.05, q=Q):
    """Bragg peaks at ``ratios`` × q1 of a mesophase on a q⁻³ background."""
    background = 1e2 * q ** -3 + 50.0
    peaks = sum(2e6 / ratio ** 2 * np.exp(-((q - ratio * q1) / 0.0012) ** 2) for ratio in ratios)
    return _counted(background + peaks, counts=1e8)


def test_cylinders_give_d10_and_the_centre_distance_and_say_when_bcc_fits_as_well():
    curve = Curve("radial", "I(q)", Q, *_bragg((1, math.sqrt(3), 2, math.sqrt(7))), np.ones_like(Q), "q (Å⁻¹)")
    rows = {row.key: row for row in model_free_report(_analysis(curve)).rows}
    text = row_text(rows["spacing"])
    assert text.startswith("consistent with hexagonally packed cylinders (1:√3:2:√7): d₁₀ = 12.5")
    assert "centre-to-centre distance 14.5" in text and rows["spacing"].mark == "ok"
    assert row_text(rows["rg"]).startswith("does not apply: ")
    three = Curve("radial", "I(q)", Q, *_bragg((1, math.sqrt(3), 2)), np.ones_like(Q), "q (Å⁻¹)")
    spacing = {row.key: row for row in model_free_report(_analysis(three)).rows}["spacing"]
    assert spacing.mark == "check" and spacing.next
    assert "also consistent with body-centred cubic spheres (BCC) if √2 is too weak to see" in row_text(spacing)


def test_the_structure_speaks_chinese():
    from src.gimap.app.presentation.i18n import apply_language, tr

    curve = Curve("radial", "I(q)", Q, *_bragg((1, math.sqrt(3), 2)), np.ones_like(Q), "q (Å⁻¹)")
    spacing = {row.key: row for row in model_free_report(_analysis(curve)).rows}["spacing"]
    apply_language("zh", [])
    try:
        text = row_text(spacing, tr)
    finally:
        apply_language("en", [])
    assert text.startswith("与六方堆积柱一致") and "体心立方堆积球" in text and "柱心间距" in text


def test_invariant_of_a_known_curve():
    q = np.linspace(0.01, 0.2, 400)
    found = invariant(q, np.full_like(q, 3.0), np.full_like(q, 0.1))
    assert found.value == pytest.approx(3.0 * (0.2 ** 3 - 0.01 ** 3) / 3, rel=1e-4)
    assert 0 < found.error < found.value


def _analysis(curve, kind="transmission"):
    return SimpleNamespace(reduction=Reduction(kind=kind, curves=(curve,)), path="frame_0001.tif", frame_index=0,
                           geometry=SimpleNamespace(wavelength_angstrom=1.0))


def test_report_rows_say_the_unit_or_why_there_is_no_number(tmp_path):
    intensity, sigma = _counted(_sphere(Q, 30.0) + 2e-6)
    curve = Curve("radial", "I(q)", Q, intensity, sigma, np.ones_like(Q), "q (Å⁻¹)")
    report = model_free_report(_analysis(curve))
    rows = {row.key: row for row in report.rows}
    assert rows["rg"].mark == "ok" and row_text(rows["rg"]).endswith(" nm")
    assert rows["porod"].mark == "none" and row_text(rows["porod"]).startswith("not determined: ")
    assert rows["porod"].next  # a way forward, not only what is wrong
    assert rows["spacing"].mark == "check" and "not a spacing" in row_text(rows["spacing"])
    assert "not extrapolated" in row_text(rows["invariant"])
    for row in report.rows:
        assert "{" not in row_text(row)
    written = write_model_free(report, tmp_path / "frame_model_free.csv", {"source": "frame_0001.tif"})
    text = written.read_text(encoding="utf-8")
    assert text.startswith("# GIMaP model-free numbers") and "# record: " in text and "frame_0001.tif" in text


def test_oscillations_in_the_porod_range_point_to_the_particle_fit():
    """Spheres of R = 8 nm with a 6 % spread: their form-factor oscillations fill the high-q range, so there is no
    Porod exponent; the next step names the particle fit (Fitting has no power law) and what a Porod exponent needs."""
    radii = np.linspace(60.0, 100.0, 61)
    weights = np.exp(-0.5 * ((radii - 80.0) / 4.8) ** 2) * radii ** 6
    intensity = sum(w * _sphere(Q, r) for w, r in zip(weights, radii)) / weights.sum() + 1e-7
    measured, sigma = _counted(intensity)
    curve = Curve("radial", "I(q)", Q, measured, sigma, np.ones_like(Q), "q (Å⁻¹)")
    porod = {row.key: row for row in model_free_report(_analysis(curve)).rows}["porod"]
    assert porod.mark == "none" and porod.values["reason"] == MAXIMUM_IN_RANGE
    assert porod.next.startswith("A Porod exponent needs a high-q range without peaks or oscillations")
    assert "fit spheres or another shape" in porod.next


def test_no_report_outside_transmission_or_without_q():
    intensity, sigma = _counted(_sphere(Q, 30.0) + 2e-6)
    curve = Curve("radial", "I(q)", Q, intensity, sigma, np.ones_like(Q), "q (Å⁻¹)")
    assert model_free_report(_analysis(curve, kind="gisaxs")) is None
    two_theta = Curve("radial", "I(2θ)", np.degrees(Q), intensity, sigma, np.ones_like(Q), "2θ (°)")
    analysis = _analysis(two_theta)
    analysis.geometry = SimpleNamespace(wavelength_angstrom=None)
    assert model_free_report(analysis) is None


def test_each_plot_view_chooses_its_axes_and_draws_only_a_determined_fit():
    """Log–log on logarithmic axes in q and I, the other views linear; a rejected power law draws no line."""
    from PyQt5.QtWidgets import QWidget

    from src.gimap.features.analyze.presentation.model_free_panel import ModelFreePanel

    curve = Curve("radial", "I(q)", Q, *_counted(_sphere(Q, 30.0) + 2e-6), np.ones_like(Q), "q (Å⁻¹)")
    analysis = _analysis(curve)
    report = model_free_report(analysis)
    assert report.result.guinier.ok and not report.result.power_law.ok
    host = QWidget()
    panel = ModelFreePanel(host)
    try:
        panel._show(report, analysis)
        panel.plots.toggle_button.setChecked(True)
        for kind, logarithmic, lines in (("loglog", True, 1), ("guinier", False, 2), ("kratky", False, 1),
                                          ("porod", False, 1), ("loglog", True, 1)):
            panel.plot_choice.setCurrentIndex(panel.plot_choice.findData(kind))
            assert panel.plot.log_check.isChecked() is logarithmic and panel.plot.log_x_check.isChecked() is logarithmic
            assert panel.plot.curve_count() == lines
    finally:
        panel.dispose()
        host.deleteLater()


def test_after_an_automatic_analysis_the_frame_has_one_spacing_the_fitted_rings_one(tmp_path):
    """The maxima of the curve and the fitted ring peaks give two estimates of one spacing: once Run Automatic
    Analysis named the structure on the fitted rings of this file and frames, the row gives that one, says where it
    is from, and writes it into the CSV; other frames of the series keep the curve's own estimate."""
    from PyQt5.QtWidgets import QWidget

    from src.gimap.features.analyze.presentation.bindings.results_state import results_key
    from src.gimap.features.analyze.presentation.model_free_panel import ModelFreePanel

    curve = Curve("radial", "I(q)", Q, *_layers((1, 2, 3, 4, 5)), np.ones_like(Q), "q (Å⁻¹)")
    analysis = _analysis(curve)
    analysis.frame_total = 1  # frame 1 of the file, not summed
    report = model_free_report(analysis)
    own = row_text({row.key: row for row in report.rows}["spacing"])
    found = {"template": "d = {d} nm from {count} orders at {ratios} (a lamellar stack)",
             "values": {"d": "5.8384(24)", "count": 5, "ratios": "1:2:3:4:5"}, "record": {"d1_A": 58.384},
             "notes": [["the fitted rings at q = {q} Å⁻¹ are not its reflections (another phase, or weaker rings)",
                        {"q": "0.13"}]]}
    host = QWidget()
    panel = ModelFreePanel(host)
    try:
        panel._show(report, analysis)
        assert _spacing_text(panel) == own and "fitted ring peaks" not in own
        panel.ordered_found(results_key(analysis.path), None, found)
        said = _spacing_text(panel)
        assert said.startswith("d = 5.8384(24) nm from 5 orders at 1:2:3:4:5") and own not in said
        assert "q = 0.13 Å⁻¹ are not its reflections" in said
        before = {row.key: row for row in report.rows}["spacing"].values["d"]  # the number it replaces, said first
        assert (f"(a lamellar stack); from the fitted ring peaks of Run Automatic Analysis (the maxima of the curve "
                f"gave d = {before} nm); the fitted rings") in said
        path = write_model_free(panel.report, tmp_path / "numbers.csv")
        text = path.read_text(encoding="utf-8")
        assert "5.8384(24)" in text and '"spacing_from_fitted_rings": {"d1_A": 58.384}' in text
        # Another frame of the series: the run's frames were 3–4, the panel shows frame 1.
        panel.ordered_found(results_key(analysis.path), {"first": 3, "summed": 2, "total": 10}, found)
        assert _spacing_text(panel) == own
        panel.ordered_found(results_key(analysis.path), None, None)  # a later run named none
        assert _spacing_text(panel) == own and panel.report.ordered is None
        # The run measured its rings in this geometry; once the distance is changed, its spacing is not the frame's.
        analysis.geometry = SimpleNamespace(wavelength_angstrom=1.0, distance_m=1.6, beam_center_x_px=500.5,
                                            beam_center_y_px=480.25, rot1_rad=0.0, rot2_rad=0.0, rot3_rad=0.0)
        measured = {"distance_mm": 1600.0, "wavelength_A": 1.0, "beam_center_px": [500.5, 480.25],
                    "rotations_deg": [0.0, 0.0, 0.0]}
        panel.ordered_found(results_key(analysis.path), None, {**found, "geometry": measured})
        assert _spacing_text(panel).startswith("d = 5.8384(24) nm")
        analysis.geometry.distance_m = 1.58
        panel._show(report, analysis)
        assert _spacing_text(panel) == own
    finally:
        panel.dispose()
        host.deleteLater()


def _spacing_text(panel) -> str:
    return row_text({row.key: row for row in panel.report.rows}["spacing"])


def test_the_porod_view_is_flat_where_the_curve_falls_as_q_to_the_minus_four():
    """I·q⁴ against q, with the power-law fit drawn in the same view: for sharp interfaces and no background the fit
    is flat at the Porod constant."""
    from PyQt5.QtWidgets import QWidget

    from src.gimap.features.analyze.presentation.model_free_panel import ModelFreePanel

    curve = Curve("radial", "I(q)", Q, *_counted(1e-3 * Q ** -4), np.ones_like(Q), "q (Å⁻¹)")
    analysis = _analysis(curve)
    report = model_free_report(analysis)
    assert report.result.power_law.ok
    host = QWidget()
    panel = ModelFreePanel(host)
    try:
        panel._show(report, analysis)
        panel.plots.toggle_button.setChecked(True)
        panel.plot_choice.setCurrentIndex(panel.plot_choice.findData("porod"))
        assert panel.plot.curve_count() == 2 and not panel.plot.log_check.isChecked()
        assert panel.plot.plot.getAxis("left").labelText.startswith("I·q⁴")
        (_name, q, data), (_fit, window, fitted) = panel.plot._source
        inside = (q >= window.min()) & (q <= window.max())
        assert np.ptp(fitted) < 0.05 * np.mean(fitted)  # flat: the Porod constant
        assert np.median(data[inside]) == pytest.approx(np.mean(fitted), rel=0.05)  # (where the points lie)
    finally:
        panel.dispose()
        host.deleteLater()
