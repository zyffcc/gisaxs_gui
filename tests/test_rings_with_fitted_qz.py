"""Rings with q′_z fitted (invented frames and maxima): four maxima or more of a cut on the film's Yoneda band are
fitted with q_y,j² = Q₁² m_j/m₁ − q′_z², one q′_z for all, so that the lattice and its spacing come out the same
whatever αi and film αc are entered; the Lattice window draws the rings at the film's αc to show a mismatch
(Physics and Methods 8.4)."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_rings_indexed_in_q import D10, _analysis, _frame

BRACKET = (0.0156, 0.0228)
"""Å⁻¹: the q′_z a cut on the band at αi ≈ 0.2° and 12 keV allows."""


@pytest.fixture(scope="module")
def frame():
    return _frame()


def _peaks(q_y, step: float = 0.0002):
    from src.gimap.shared.radial_peaks import Peak

    names = [field.name for field in dataclasses.fields(Peak)]

    def peak(q):
        values = {name: 0.0 for name in names}
        values.update(q=q, q_err=1e-4, fwhm=0.002, snr=10.0, height=100.0, flags=())
        return Peak(**{name: values[name] for name in names})
    return SimpleNamespace(peaks=[peak(float(q)) for q in q_y], q_min=0.005, step=step)


def _crossing(squares, d_nm: float, qz: float):
    q1 = 2 * math.pi / (10 * d_nm)
    return [math.sqrt(q1 ** 2 * m / squares[0] - qz ** 2) for m in squares]


def test_the_fit_takes_q_z_out_of_the_spacings():
    from src.gimap.shared.cut_spacing import ring_structure_fitted

    fitted = ring_structure_fitted(_peaks(_crossing((1, 3, 4, 7), D10, 0.019)), *BRACKET)
    assert fitted is not None and fitted.structure.lattice.key == "hexagonal"
    assert fitted.structure.matched == (1, 3, 4, 7) and not fitted.structure.also
    assert fitted.structure.d1 / 10.0 == pytest.approx(D10, rel=1e-3) and fitted.qz == pytest.approx(0.019, abs=2e-4)
    assert 0 < fitted.structure.d1_err / 10.0 < 0.1 and fitted.qz_err > 0
    assert ring_structure_fitted(_peaks(_crossing((1, 3, 4, 7), D10, 0.019)), 0.0205, 0.0228) is None  # (outside)
    assert ring_structure_fitted(_peaks(_crossing((1, 3, 4), D10, 0.019)), *BRACKET) is None  # three: q′_z unknown


def test_maxima_without_an_error_or_flagged_as_no_reflection_do_not_upset_the_fit():
    from src.gimap.shared.cut_spacing import ring_structure_fitted

    found = _peaks(_crossing((1, 3, 4, 7), D10, 0.019))
    spike = replace(found.peaks[1], q=0.0333, flags=("spike",))  # (not a reflection: left out, as by the indexing)
    found.peaks = [replace(found.peaks[0], q_err=math.nan), *found.peaks[1:], spike]
    fitted = ring_structure_fitted(found, *BRACKET)
    assert fitted is not None and fitted.structure.matched == (1, 3, 4, 7)
    assert math.isfinite(fitted.structure.d1_err) and math.isfinite(fitted.qz_err)
    found.peaks = [*found.peaks, replace(found.peaks[2])]  # (two maxima at one q: no lattice, and no error)
    assert ring_structure_fitted(found, *BRACKET) is None


def test_a_cubic_lattice_needs_six_maxima_with_q_z_fitted():
    """Five maxima fall on a cubic lattice's close reflections by chance about one time in thirty with q′_z free."""
    from src.gimap.shared.cut_spacing import FITTED_MIN_CUBIC, ring_structure_fitted

    assert FITTED_MIN_CUBIC == 6
    bcc = (2, 4, 6, 8, 10, 12)
    assert ring_structure_fitted(_peaks(_crossing(bcc[:5], 25.0, 0.019)), *BRACKET) is None
    fitted = ring_structure_fitted(_peaks(_crossing(bcc, 25.0, 0.019)), *BRACKET)
    assert fitted is not None and fitted.structure.lattice.key == "bcc" and fitted.structure.matched == bcc


@pytest.mark.parametrize("critical, incidence", [(0.10, 0.2), (0.0, 0.2), (0.16, 0.2), (0.10, 0.185), (0.0, 0.21)])
def test_fitted_rings_give_one_spacing_whatever_alpha_i_and_alpha_c(frame, critical, incidence):
    from src.gimap.features.analyze.application.gisaxs_model_free import gisaxs_model_free_report
    from src.gimap.features.analyze.application.model_free import row_text
    from src.gimap.features.analyze.domain import reduce_gisaxs
    from src.gimap.shared.rod_ring_text import RINGS_TEXT_FITTED, rod_ring_text

    analysis = _analysis(frame, critical)
    if incidence != 0.2:  # (αi entered off the frame's 0.2°)
        analysis.geometry = replace(analysis.geometry, incidence_deg=incidence)
        analysis.reduction = reduce_gisaxs(*frame, analysis.geometry)
    report = gisaxs_model_free_report(analysis)
    rows = {row.key: row for row in report.rows}
    rings = report.rod_ring["rings"]
    assert rings["qz_cut"] == "fitted" and not rings["tentative"] and rings["structure"] == "hexagonal"
    assert abs(rings["d1_A"] / 10.0 - D10) < 3 * rings["d1_err_A"] / 10.0 < 0.3
    assert rings["critical_from"] == ("film" if 0 < critical < incidence else "band")
    in_plane = rows["in_plane"]
    assert in_plane.mark == "ok" and not in_plane.next
    assert row_text(in_plane).startswith("rings of hexagonally packed cylinders (1:√3:2:√7 in |q|): d₁₀ = ")
    assert "Neither αi nor the film's αc enters d" in in_plane.tip.format(**in_plane.tip_values)
    orientation = rows["orientation"]
    assert orientation.mark == "ok" and row_text(orientation).startswith("rings (every orientation)")
    assert rod_ring_text(report.rod_ring)[0] == RINGS_TEXT_FITTED


def test_the_lattice_window_draws_fitted_rings_at_the_films_critical_angle():
    from src.gimap.features.analyze.application.lattice_overlay import (FROM_RINGS_FITTED, FROM_RINGS_FITTED_BAND,
                                                                       LatticeSetup, setup_from_rings)

    rings = {"structure": "hexagonal", "q1_inv_A": 2 * math.pi / 200.0, "critical_deg": 0.1, "tentative": False,
             "qz_cut": "fitted", "critical_from": "film"}
    started, values, banner = setup_from_rings(rings, LatticeSetup())
    assert banner == FROM_RINGS_FITTED and started.critical_angle_deg == pytest.approx(0.1)
    assert started.d1_nm == pytest.approx(D10) and "drawn at the film's αc = 0.100°" in banner.format(**values)
    banner = setup_from_rings({**rings, "critical_deg": 0.094, "critical_from": "band"}, LatticeSetup())[2]
    assert banner == FROM_RINGS_FITTED_BAND and "the exit angle of the cut's band" in banner


def test_the_methods_say_the_spacing_needs_neither_alpha_i_nor_alpha_c():
    from src.gimap.shared.methods_text import RINGS_FITTED, _numbers

    rings = {"structure": "hexagonal", "name": "hexagonally packed cylinders", "ratios": "1:√3:2:√7",
             "critical_deg": 0.1, "tentative": False, "qz_cut": "fitted", "critical_from": "film",
             "first_reflection": "10"}
    record = {"numbers_without_model": {"rod_or_ring": {"verdict": "not_rod", "qz_range_inv_A": [0.08, 0.11],
                                                        "rings": rings}}}
    said = [sentence for sentence in _numbers(record) if sentence.template == RINGS_FITTED]
    assert said and said[0].values["ratios"] == "1:√3:2:√7" and "neither α_i nor α_c enters d{index}" in RINGS_FITTED
    assert said[0].values["index"] == "₁₀"


def test_the_run_summary_leads_with_the_rings_spacing_not_2_pi_over_q_star():
    """The step's one line gives d₁₀ of the rings, not 2π/q* of the cut's strongest maximum, which is no spacing of
    rings seen at q′_z ≠ 0."""
    from src.gimap.features.assistant.presentation.guided_gisaxs import outcome_summary

    structure = {"structure": "hexagonal", "name": "hexagonally packed cylinders", "first_reflection": "10",
                 "d1_A": 220.08, "d1_err_A": 0.50, "rings": True}
    report = {"gisaxs": {"halves": {"side": "mean"}, "structure": structure,
                         "spacing": {"distance_nm": 29.1, "kind": "broad_maximum"}}}
    line = outcome_summary(report)
    assert line.startswith("rings of hexagonally packed cylinders: d₁₀ = 22.008 ± 0.050 nm") and "29.1" not in line
    suggested = {"gisaxs": {**report["gisaxs"], "structure": {**structure, "tentative": True}}}
    assert "rings of" not in outcome_summary(suggested)  # (only suggested at the band's αc: no d₁ in the line)
