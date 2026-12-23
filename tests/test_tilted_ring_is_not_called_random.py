"""A ring whose f is near 0 because its planes are tilted is not called possibly random when the pole fit resolves its
oriented part, the summary carries the pole fit's answer and the sector comparison defers to
the pole figures. A set direction reads "(set)", a failed fit at a set direction names the next step, the unticked
polarisation factor shows the source's, and the exported I(χ) says in words what it was divided by."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.export_record import ring_correction_line
from src.gimap.features.analyze.domain.crystal.pole_figure import PoleProfile, fit_pole_figure, strongest_direction
from src.gimap.features.assistant.application.giwaxs_summary import (ORIENTATION_ALIKE, orientation_line,
                                                                    orientation_text)
from src.gimap.features.assistant.application.pipeline_phases import pole_estimate
from src.gimap.features.assistant.domain.orientation import oriented_share
from src.gimap.shared.orientation_notes import MAGIC_F, RANDOM_INCLUDED, coverage_warning, resolved_part

ACROSS = {"range": [-0.06, 0.01]}
TILTED = {"ok": True, "quality_reasons": [], "systematics": ACROSS, "oriented_fraction": 0.6088,
          "oriented_fraction_err": 0.0049, "fwhm_deg": 15.2, "fwhm_deg_err": 0.12, "chi0_deg": 55.022,
          "chi0_deg_err": 0.051}


def test_a_resolved_tilted_part_replaces_random_not_excluded():
    text = coverage_warning(ACROSS, pole=TILTED)
    assert RANDOM_INCLUDED not in text
    assert "the pole fit resolves an oriented part (60.9 ± 0.5 % of the ring at χ ≈ 55°)" in text
    assert text.endswith(MAGIC_F)
    for away in (85.0, 47.0, 62.0):  # (more than 5° from 54.7°: |P₂| above 0.12, no sentence about the angle)
        assert MAGIC_F not in coverage_warning(ACROSS, pole={**TILTED, "chi0_deg": away})
    assert MAGIC_F in coverage_warning(ACROSS, pole={**TILTED, "chi0_deg": 59.0})


def test_without_a_resolved_part_random_stays_open():
    assert RANDOM_INCLUDED in coverage_warning(ACROSS, pole={"ok": False})
    assert RANDOM_INCLUDED in coverage_warning(ACROSS)


@pytest.mark.parametrize("change", [{"quality_reasons": ["χ² above 5"]}, {"oriented_fraction": 0.01},
                                    {"fwhm_deg": 120.0}, {"ok": False}])
def test_only_a_fit_that_passes_and_resolves_a_narrow_part_counts(change):
    assert resolved_part(TILTED) == pytest.approx((0.6088, 0.0049, 55.022))
    assert resolved_part({**TILTED, **change}) is None


def test_the_oriented_share_names_the_direction_of_the_planes():
    assert oriented_share(TILTED) == ("60.88 ± 0.49 % of the ring with these planes tilted 55.022 ± 0.051° from "
                                      "the substrate")
    assert oriented_share({**TILTED, "chi0_deg": 3.0}).endswith("parallel to the substrate")
    assert oriented_share({**TILTED, "chi0_deg": -88.0}).endswith("perpendicular to the substrate")
    assert oriented_share({}) == ""


def test_the_summary_line_of_a_ring_gives_the_pole_answer_beside_the_range():
    ring = {"q": 1.0, "herman": -0.033, "herman_err": 0.0026, "pole_figure": TILTED}
    assert orientation_text(ring, str) == ("f between −0.06 and 0.01 (systematic range) · 60.88 ± 0.49 % of the ring "
                                           "with these planes tilted 55.022 ± 0.051° from the substrate")
    weak = {**ring, "pole_figure": {**TILTED, "oriented_fraction": 0.01}}
    assert orientation_text(weak, str) == "f between −0.06 and 0.01 (systematic range)"


def test_sectors_alike_defer_to_the_pole_figures():
    peaks = [{"orientation": "both sectors (no strong preference)"}]
    assert orientation_line(peaks, str, measured=True).endswith(ORIENTATION_ALIKE)
    assert "no sign of preferred orientation" in orientation_line(peaks, str, measured=False)


def test_a_set_direction_reads_set_not_plus_minus_zero():
    pole = {"chi0_deg": 90.0, "chi0_deg_err": 0.0, "fixed": ["chi0_deg"], "fwhm_deg": 9.57, "fwhm_deg_err": 0.35}
    assert pole_estimate(pole, "chi0_deg", "°") == "90° (set)"
    assert pole_estimate(pole, "fwhm_deg", "°") == "9.57 ± 0.35°"


def _cone_profile(centre_deg=55.0, fwhm_deg=15.0, share=0.6):
    """N(χ) = ρ(χ) sin χ of a cone at ``centre_deg`` with a random part; |χ| < 7° unmeasured."""
    chi = np.arange(90) + 0.5
    s = math.radians(fwhm_deg) / (2 * math.sqrt(2 * math.log(2)))
    rho = share * np.exp(-np.radians(chi - centre_deg) ** 2 / (2 * s ** 2)) * 8.0 + (1 - share)
    value = 1000.0 * rho * np.sin(np.radians(chi))
    measured = chi > 7.0
    sigma = np.sqrt(np.maximum(value, 1.0))
    return PoleProfile(chi, np.where(measured, value, np.nan), sigma, measured, 0.0, False)


def test_a_failed_fit_at_a_set_direction_points_to_the_fitted_direction(qt_application):
    from src.gimap.features.analyze.presentation.indexing_texts import _direction_hint

    profile = _cone_profile()
    assert strongest_direction(profile) == pytest.approx(55.5, abs=2.0)
    along_normal = fit_pole_figure(profile, chi0_deg=0.0)
    hint = _direction_hint(SimpleNamespace(fixed=along_normal.fixed, values=along_normal.values, profile=profile))
    assert hint and "χ ≈ 5" in hint[0] and "set (0°)" in hint[0] and "Direction ▸ Fitted direction" in hint[0]
    near = SimpleNamespace(fixed=("chi0_deg",), values={"chi0_deg": 50.0}, profile=profile)
    assert _direction_hint(near) == []
    free = SimpleNamespace(fixed=(), values={"chi0_deg": 55.0}, profile=profile)
    assert _direction_hint(free) == []


def test_the_unticked_polarisation_factor_shows_the_source_s(qt_application):
    from PyQt5.QtWidgets import QDoubleSpinBox

    from src.gimap.features.analyze.presentation.bindings.options import OptionsMixin

    spin = QDoubleSpinBox()
    spin.setRange(-1.0, 1.0)
    spin.setDecimals(3)
    spin.setValue(0.99)

    def page(wavelength):
        state = SimpleNamespace(corrections=SimpleNamespace(polarization=None))
        return SimpleNamespace(polarization_spin=spin, view_model=SimpleNamespace(state=state))

    analysis = SimpleNamespace(geometry=SimpleNamespace(wavelength_angstrom=1.5406))
    assert OptionsMixin.follow_source_polarization(page(1.5406), analysis) is False
    assert spin.value() == 0.0
    analysis.geometry.wavelength_angstrom = 1.0
    OptionsMixin.follow_source_polarization(page(1.0), analysis)
    assert spin.value() == pytest.approx(0.99)
    spin.setValue(0.95)  # (typed: stays)
    analysis.geometry.wavelength_angstrom = 1.5406
    OptionsMixin.follow_source_polarization(page(1.5406), analysis)
    assert spin.value() == pytest.approx(0.95)


def test_the_exported_ring_profile_says_what_it_was_divided_by():
    region = {"q_window": [0.98, 1.02], "polarization": 0.0, "polarization_source": "laboratory",
              "polarization_line": "Cu Kα", "radial_sampling": {"factor_range": [0.87, 2.76]}, "min_exit_deg": 0.4}
    assert ring_correction_line(region) == (
        "I(chi) corrections: divided by the polarisation factor of P = 0 (unpolarised: one value around the ring, so "
        "the shape of I(chi) is unchanged), laboratory, Cu Kα; each 1 deg bin divided by its radial-sampling factor "
        "(0.87 to 2.76); pixels with alpha_f < 0.4 deg left out")
    off = ring_correction_line({"q_window": [0.98, 1.02], "polarization": None})
    assert "not divided by a polarisation factor" in off and "no radial-sampling correction" in off
    assert ring_correction_line({"x": 1}) == ""


def test_a_saved_report_is_readable_like_any_saved_file(tmp_path):
    import os
    import stat

    from src.gimap.features.assistant.infrastructure.storage import JsonResultStore

    path = JsonResultStore(None).save_text(tmp_path / "frame_report.html", "<html></html>")
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o644


def test_the_first_fit_takes_its_direction_from_the_strongest_bins_and_shows_it(qt_application):
    from PyQt5.QtWidgets import QComboBox, QDoubleSpinBox

    from src.gimap.features.analyze.application.pole_figure import AUTO_DIRECTION
    from src.gimap.features.analyze.domain.crystal.pole_figure import automatic_direction
    from src.gimap.features.analyze.presentation.indexing_panel import IndexingPanel
    from src.gimap.features.analyze.presentation.views.indexing_view import DIRECTION_ITEMS

    assert automatic_direction(_cone_profile()) is None  # (strongest at ≈ 55°: fitted)
    assert automatic_direction(_cone_profile(centre_deg=88.0, fwhm_deg=8.0)) == 90.0
    assert automatic_direction(_cone_profile(centre_deg=0.0, fwhm_deg=12.0)) == 0.0
    combo, spin = QComboBox(), QDoubleSpinBox()
    for key, text in DIRECTION_ITEMS:
        combo.addItem(text, key)
    panel = SimpleNamespace(direction_combo=combo, direction_spin=spin, _direction_from="default", _auto_window=None)
    panel._direction = lambda: IndexingPanel._direction(panel)
    panel._direction_chosen = lambda *_: IndexingPanel._direction_chosen(panel)
    window = (0.98, 1.02)
    assert IndexingPanel._fit_direction(panel, window) == AUTO_DIRECTION
    IndexingPanel._show_chosen_direction(panel, SimpleNamespace(direction_from_bins=True, chi0_request=None,
                                                                window=window))
    assert combo.currentData() == "fitted" and panel._direction_from == "auto"
    assert IndexingPanel._fit_direction(panel, window) is None  # (the same ring: the choice shown stays)
    assert IndexingPanel._fit_direction(panel, (1.58, 1.62)) == AUTO_DIRECTION  # (another ring: chosen again)
    IndexingPanel._direction_picked(panel)
    assert IndexingPanel._fit_direction(panel, (1.58, 1.62)) is None  # (picked by hand: kept)


def test_the_ring_orientation_table_has_a_row_per_ring_with_the_pole_fit():
    import csv
    import io

    from src.gimap.features.assistant.application.ring_export import COLUMNS, ring_table_csv

    assert ring_table_csv({"rings": []}) == ""
    tilted = {**TILTED, "model": "gaussian", "reduced_chi2": 0.785, "fixed": [], "background": 4.5,
              "polarization": 0.0, "polarization_source": "laboratory", "min_exit_deg": 0.4,
              "relative_crystallinity": {"measured": 0.66, "measured_err": 0.004}}
    plane = {**tilted, "chi0_deg": 90.0, "chi0_deg_err": 0.0, "fixed": ["chi0_deg"], "oriented_fraction": 0.098,
             "oriented_fraction_err": 0.003, "systematics": {"range": [-0.06, -0.01]}}
    report = {"frame": "film.tif", "software_version": "test",
              "rings": [{"q": 1.0, "q_window": [0.98, 1.02], "herman": -0.033, "herman_err": 0.0026,
                         "herman_isotropic": -0.066, "texture": "tilted", "pole_figure": tilted},
                        {"q": 1.6, "q_window": [1.58, 1.62], "herman": -0.048, "herman_err": 0.002,
                         "herman_isotropic": -0.0065, "texture": "a minor part", "pole_figure": plane}]}
    text = ring_table_csv(report)
    assert text.startswith("# GIMaP ring orientation") and '# frame: "film.tif"' in text
    rows = list(csv.DictReader(io.StringIO("\n".join(line for line in text.splitlines() if not line.startswith("#")))))
    assert list(rows[0]) == list(COLUMNS) and len(rows) == 2
    assert rows[0]["chi0 (deg)"] == "55.022" and rows[0]["chi0 set"] == "no"
    assert rows[0]["oriented part resolved"] == "yes"
    assert rows[0]["f range low"] == "-0.06" and rows[0]["f_iso"] == "-0.066" and rows[0]["pole fit"] == "determined"
    assert rows[1]["chi0 set"] == "yes" and rows[1]["rDoC"] == "0.66" and rows[1]["fraction parallel"] == ""
