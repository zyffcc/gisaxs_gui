"""Known-cell recovery, absolute errors, degeneracies, the transmitted branch and fibre strains."""

from dataclasses import replace
import json

import numpy as np
import pytest

from src.gimap.features.analyze.domain.crystal.assignment import Candidate, assign
from src.gimap.features.analyze.domain.crystal.cell import UnitCell
from src.gimap.features.analyze.domain.crystal.cell_observations import corrected
from src.gimap.features.analyze.domain.crystal.fibre import TRANSMITTED, observed_qz
from src.gimap.features.analyze.domain.crystal.refinement import (
    CellPeak, Refraction, refine_cell, refine_fibre_strain, select_peaks, system_for_cell,
)
from src.gimap.features.analyze.domain.crystal.reflections import ReflectionFamily
from tools.benchmarks.cell_coverage import coverage


def test_noisy_cells_recover_all_free_parameters_and_one_sigma_coverage():
    summary = coverage(64)
    fractions = []
    for case in summary.values():
        for param in case["parameters"].values():
            assert abs(param["truth"] - param["mean"]) < .55 * param["mean_sigma"]
            assert .42 < param["coverage"] < .94
            fractions.append(param["coverage"])
    assert .65 < np.mean(fractions) < .82
    blind = summary["unlabelled_overlapping_positions"]
    assert blind["overlaps_per_draw"] > 0 and blind["successful_with_offset"] == 64
    assert all(r["retained_overlaps"] == r["wrong_singletons"] == 0 for r in blind["draws"])


def test_singular_and_exactly_determined_designs_and_absolute_errors():
    cell = UnitCell(5., 5., 7.)
    hkls = [(0, 0, i) for i in range(1, 6)]
    peaks = [CellPeak(h, q, .001) for h, q in zip(hkls, cell.q_of(hkls))]
    assert "independently" in refine_cell(cell, "tetragonal", peaks)["reason"]
    harmonics = [(2, 0, 2), (4, 0, 4)]
    tied = refine_cell(cell, "tetragonal", [CellPeak(h, q, .001) for h, q in zip(harmonics, cell.q_of(harmonics))])
    assert not tied["ok"] and tied["metric_rank"] == 1 and tied["metric_parameters"] == 2
    assert not tied["strain"]
    assert "Fewer" in refine_cell(cell, "tetragonal", peaks[:1])["reason"]
    basal = CellPeak((1, 0, 0), 2 * np.pi / cell.a, .002)
    result = refine_cell(cell, "tetragonal", [basal, peaks[0]])
    assert result["ok"] and result["dof"] == 0 and result["chi2_red"] is None
    assert not result["zero_shift_fitted"] and result["zero_shift_error"] is None
    assert result["errors"]["a"] == pytest.approx(cell.a * basal.sigma / basal.q)
    assert result["errors"]["c"] == pytest.approx(cell.c * peaks[0].sigma / peaks[0].q)
    relvar = (2 * basal.sigma / basal.q)**2 + (peaks[0].sigma / peaks[0].q)**2
    assert result["errors"]["V"] == pytest.approx(cell.volume * np.sqrt(relvar))
    # Four measurements but only two distinct q centres. Cell is determined, shift is not.
    assert not refine_cell(cell, "tetragonal", [basal, peaks[0]] * 2)["zero_shift_fitted"]
    typed = replace(basal, q=np.float32(basal.q), sigma=np.float32(basal.sigma), source_index=np.int64(2))
    bad = replace(typed, q=np.nan)
    assert json.loads(json.dumps(refine_cell(cell, "tetragonal", [typed, peaks[0], bad]),
                                 allow_nan=False))["excluded"][0]["q"] is None


def test_chi_square_inflates_covariance_and_strain_against_fixed_cif():
    cell = UnitCell(4., 4., 4.)
    hkls = [(i, 0, 0) for i in range(1, 5)]
    measured = UnitCell(4.04, 4.04, 4.04).q_of(hkls) + .002
    measured += np.array([1, -3, 3, -1]) * .001
    fits = [refine_cell(cell, "cubic", [CellPeak(h, q, sigma) for h, q in zip(hkls, measured)])
            for sigma in (.001, .010)]
    fit, large_sigma = fits
    json.dumps(fit, allow_nan=False)
    assert fit["chi2_red"] == pytest.approx(10.)
    assert fit["strain"]["a"] == pytest.approx(.01)
    assert fit["strain_errors"]["a"] == fit["errors"]["a"] / 4
    assert fit["zero_shift"] == pytest.approx(.002)
    assert fit["errors"]["a"] / large_sigma["errors"]["a"] == pytest.approx(np.sqrt(10) / 10)
    for record in fit["residuals"]:
        assert record["q_corrected"] - record["q_calc"] == pytest.approx(record["residual"])


def test_selection_excludes_same_phase_multiplets_even_with_a_dominant_powder_intensity():
    weak = ReflectionFamily((0, 0, 2), 2., ((0, 0, 2), (0, 0, -2)))
    strong = ReflectionFamily((1, 1, 0), 9., ((1, 1, 0), (1, -1, 0)))
    candidates = [Candidate("p", "002", 1., components=(weak,)),
                  Candidate("p", "110", 1.01, components=(strong,))]
    item = assign(1.0001, .0003, .03, candidates)
    assert item.match.label == "002"
    records = [dict(item.record(), q_parallel=.8, qz=.6)]
    for inputs in ([item], records):
        peaks, excluded = select_peaks("p", inputs, with_atoms=True)
        assert not peaks and "Several reflection families" in excluded[0]["reason"]
        assert not select_peaks("p", inputs)[0]
    single = dict(assign(1., .0003, .01, candidates).record(), q_parallel=.8, qz=.6)
    assert select_peaks("p", [single])[0][0].qz == .6
    assert "tentative" in select_peaks("p", [dict(records[0], tentative=True)], with_atoms=True)[1][0]["reason"]
    joined = Candidate("p", "002, 110", 1., components=(weak, strong))
    assert not select_peaks("p", [assign(1., .001, .03, [joined]).record()], with_atoms=True)[0]
    extra = Candidate("other", "010", 1.002, components=(weak,))
    unresolved = assign(1., .001, .03, [joined, extra]).record()
    for name in ("p", "other"):
        assert select_peaks(name, [unresolved], with_atoms=True)[1][0]["reason"].startswith("Reflections from")


def test_cif_standard_uncertainties_propagate_into_tetragonal_axis_and_volume_strains(tmp_path):
    from src.gimap.features.analyze.application.indexing import phase_from_cif

    cif = tmp_path / "standard.cif"
    cif.write_text("data_standard\n_cell_length_a 5.00(2)\n_cell_length_b 5.00\n_cell_length_b_esd .02\n_cell_length_c 7.000(3)E0\n"
                   "_space_group_name_H-M_alt 'P 4'\n", encoding="utf-8")
    spec = phase_from_cif(cif)
    assert spec.cell_errors == (.02, .02, .003, None, None, None)
    ref = spec.reference_cell
    hkls = [(1, 0, 0), (0, 0, 1), (1, 1, 0), (1, 1, 1), (0, 0, 2)]
    measured = UnitCell(5.01, 5.01, 7.02).q_of(hkls) + .001
    peaks = [CellPeak(h, q, .0001) for h, q in zip(hkls, measured)]
    fit = refine_cell(ref, "tetragonal", peaks, cell_errors=spec.cell_errors)
    assert fit["reference_errors"]["V"] == pytest.approx(ref.volume*np.hypot(2*.02/5., .003/7.))
    for name in ("a", "c", "V"):
        x, x0 = fit["values"][name], fit["reference"][name]
        error = np.hypot(fit["errors"][name]/x0, x*fit["reference_errors"][name]/x0**2)
        assert fit["strain_errors"][name] == pytest.approx(error)


def test_radiating_transmitted_spot_refraction_and_propagation_near_horizon():
    optics = Refraction(5., .18, .15)
    true_z, true_par = .012, .9
    z_map = float(observed_qz(true_z, optics.k, optics.incidence_deg, optics.critical_deg, 0., TRANSMITTED))
    peak = CellPeak((1, 0, 0), np.hypot(z_map, true_par), 1.e-4, true_par, z_map)
    q, sigma, direction = corrected(peak, optics)
    assert q == pytest.approx(np.hypot(true_z, true_par))
    assert direction[1] == pytest.approx(true_z / q)
    dq = peak.sigma * .001
    derivative = (corrected(replace(peak, q=peak.q+dq), optics)[0]
                  - corrected(replace(peak, q=peak.q-dq), optics)[0]) / (2*dq)
    assert sigma == pytest.approx(derivative * peak.sigma, rel=1e-7)
    no_angle = replace(peak, q_parallel=None, qz=None)
    result = refine_cell(UnitCell(5, 5, 5), "cubic", [no_angle], refraction=optics)
    assert not result["ok"] and "direction" in result["excluded"][0]["reason"]
    assert corrected(no_angle, replace(optics, map_critical_deg=.15))[:2] == (peak.q, peak.sigma)
    dark = replace(peak, qz=.002)
    assert "propagating" in refine_cell(UnitCell(5, 5, 5), "cubic", [dark], refraction=optics)["excluded"][0]["reason"]


def test_directional_strain_selects_equivalent_pole_and_requires_both_directions():
    ref = UnitCell(5., 5., 5.)
    ep, ez = .012, -.007
    axis, peaks = (0, 0, 1), []
    for h in ((1, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 1), (2, 0, 2)):
        vector = 2 * np.pi * np.asarray(h) / ref.a
        par, z = np.hypot(*vector[:2]) / (1 + ep), vector[2] / (1 + ez)
        family = ((1, 0, 0), (0, 1, 0), (0, 0, 1)) if sum(h) == 1 else (h,)
        peaks.append(CellPeak(family[0], np.hypot(par, z), .0005, par, z, equivalents=family))
    result = refine_fibre_strain(ref, axis, peaks)
    assert result["ok"] and result["axis_hkl"] == list(axis)
    assert result["values"] == pytest.approx({"in_plane": ep, "out_of_plane": ez}, abs=1e-9)
    assert result["errors"]["in_plane"] > 0 and result["errors"]["out_of_plane"] > 0
    assert result["residuals"][1]["hkl"] == [0, 0, 1]
    with_cif = refine_fibre_strain(ref, axis, peaks, cell_errors=(.01, .01, .01, None, None, None),
                                  system="cubic")
    # A common cubic reference scale changes both (1 + strain) inversely.
    reference_shift = np.array([-(1+ep)*.01/ref.a, -(1+ez)*.01/ref.a, 0.])
    np.testing.assert_allclose(with_cif["reference_covariance"], np.outer(reference_shift, reference_shift),
                               rtol=1e-6, atol=1e-12)
    assert with_cif["errors"]["in_plane"] > result["errors"]["in_plane"]
    assert not refine_fibre_strain(ref, axis, [peaks[0]] * 3)["ok"]
    parallel_only = [replace(p, q_parallel=p.q, qz=0.) for p in peaks]
    assert not refine_fibre_strain(ref, axis, parallel_only)["ok"]
    assert not refine_fibre_strain(ref, axis, [replace(p, qz=None) for p in peaks])["ok"]
    # The sectors each measure a radius over an aperture, not an invented 2D centre.
    basal = replace(peaks[0], q_parallel=None, qz=None, chi_range_deg=(80., 90.))
    up = replace(peaks[1], q_parallel=None, qz=None, chi_range_deg=(0., 10.))
    sector_fit = refine_fibre_strain(ref, axis, [basal, up])
    assert sector_fit["values"] == pytest.approx(result["values"], abs=1e-9)
    assert sector_fit["residuals"][0]["chi_range_deg"] == (80., 90.)
    assert sector_fit["residuals"][0]["q_parallel"] is None
    for unavailable in ((0., 90.), (50., 55.)):
        rejected = refine_fibre_strain(ref, axis, [replace(up, chi_range_deg=unavailable)])
        assert "sector" in rejected["excluded"][0]["reason"]


def test_system_inference_respects_declared_symmetry_of_an_accidentally_cubic_metric():
    cell = UnitCell(5, 5, 5)
    assert system_for_cell(cell) == "cubic"
    assert system_for_cell(cell, number=1) == "triclinic"
    assert system_for_cell(cell, symbol="P 4") == "tetragonal"
    assert system_for_cell(cell, operations=("x,y,z", "-x,-y,-z")) == "triclinic"
    assert system_for_cell(cell, operations=("x,y,z", "z,x,y", "y,z,x")) == "trigonal"
    peak = CellPeak((1, 0, 0), 2*np.pi/5, .001, equivalents=((1, 0, 0), (0, 1, 0)))
    assert "coincident" in refine_cell(cell, "orthorhombic", [peak])["excluded"][0]["reason"]


def test_omitting_a_centre_compares_the_same_model_with_its_q_offset():
    """With the fewest centres that still fit a q offset, a centre left out leaves too few to refit it: such a trial
    is another model (the cell absorbs the offset) and is undetermined, never a range beside the main value (the
    walkthrough saw "a = 6.8853–6.90854 Å" for a main a = 6.830 Å). With more centres the main value lies inside."""
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.cell_assignments import OFFSET_NOT_REFIT, _omissions

    cell = UnitCell(6.46, 6.46, 6.46, 90, 90, 90)
    true = UnitCell(6.83, 6.83, 6.83, 90, 90, 90)
    spec = SimpleNamespace(reference_cell=cell)
    rng = np.random.default_rng(3)
    for hkls, determined in ((((2, 0, 0), (2, 2, 0), (2, 2, 2)), False),
                             (((1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (2, 2, 2), (4, 0, 0)), True)):
        measured = true.q_of(hkls) - 0.02 + rng.normal(0, 3e-4, len(hkls))
        peaks = [CellPeak(h, q, 3e-4) for h, q in zip(hkls, measured)]
        fit = refine_cell(cell, "cubic", peaks)
        assert fit["ok"] and fit["zero_shift_fitted"] and fit["values"]["a"] == pytest.approx(6.83, abs=0.01)
        omitted = _omissions(spec, fit, peaks)
        if determined:
            low, high = omitted["range_A"]["a"]
            assert low <= fit["values"]["a"] <= high
        else:
            assert all(trial["reason"] == OFFSET_NOT_REFIT for trial in omitted["fits"]) and not omitted["range_A"]


def test_the_report_keeps_the_calibration_like_warning_and_an_edited_starting_cell():
    """What the Unit Cell window warns on screen goes into the report: every length changed the same way beyond 2 %,
    and a starting cell edited away from the CIF (the changes are against the CIF)."""
    from src.gimap.features.assistant.application.pipeline_cell import cell_lines

    phase = {"ok": True, "phase": "Rock salt", "system": "cubic", "values": {"a": 6.830}, "errors": {"a": 0.022},
             "strain": {"a": 0.0569}, "strain_errors": {"a": 0.0034}, "reference": {"a": 6.462}, "zero_shift": None,
             "zero_shift_error": None, "chi2_red": 0.54, "dof": 3, "residuals": [], "uniform_change": [0.0569, 0.0569],
             "phase_spec": {"cell": [6.9, 6.9, 6.9, 90, 90, 90], "reference_cell": [6.462, 6.462, 6.462, 90, 90, 90]}}
    text = "\n".join(cell_lines([phase]))
    assert "Every cell length is larger than the reference (+5.7 %)" in text and "check the geometry" in text
    assert "Starting cell edited from the CIF: a = 6.9 Å, b = 6.9 Å, c = 6.9 Å (CIF a = 6.462 Å" in text
    plain = dict(phase, uniform_change=None, phase_spec={"cell": [6.462] * 3 + [90] * 3,
                                                         "reference_cell": [6.462] * 3 + [90] * 3})
    text = "\n".join(cell_lines([plain]))
    assert "Every cell length" not in text and "edited" not in text
