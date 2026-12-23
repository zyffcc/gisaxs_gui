"""Rods or rings (invented frames): the first in-plane reflection of an ordered film that continues at its q_y above
the top of every ring through it, in each part of the range and on both sides, is a Bragg rod; one that does not may
be a ring, with spacing 2π/|q| (Physics and Methods 8.4)."""

import math

import numpy as np

from src.gimap.features.analyze.domain.gisaxs import gisaxs_maps
from src.gimap.features.analyze.domain.rod_ring import NOT_ROD, RODS, UNDETERMINED, rod_or_ring, span_of
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.rod_ring_text import rod_ring_row, rod_ring_text

GEOMETRY = DetectorGeometry(172e-6, 172e-6, 3.0, 300.0, 900.0, 1.0332, incidence_deg=0.2)
SHAPE = (920, 600)
Q1, FWHM = 0.0251, 0.0019
QZ_CUT = 0.032  # the horizontal cut through the Yoneda band (vacuum q_z)
SIGMA = FWHM / 2.3548
RADIUS = math.hypot(Q1, QZ_CUT)
INCIDENT = GEOMETRY.wavevector_inv_angstrom * math.sin(GEOMETRY.incidence_rad)  # K_i without refraction


def _frame(rod=0.0, ring=0.0, reflected=0.0, seed=1, background=4.0, form=40.0):
    """Counts: a rod, a ring through (Q1, QZ_CUT) and its branch through the wave reflected at the substrate
    (q_z − 2 K_i on the ring), on the smooth form factor of discs, which bends down across the ring's place in each
    row (the curvature a window against its flanks takes for a peak)."""
    maps = gisaxs_maps(SHAPE, GEOMETRY)
    qy, qz = maps.qy.astype(float), maps.qz.astype(float)
    fall = np.exp(-np.clip(qz, 0, None) / 0.08)
    x = np.maximum(np.abs(qy) * 72.0, 1e-9)
    smooth = form * (1.0 - x * x / 8.0).clip(0.0)
    expected = background + fall * (smooth + rod * np.exp(-0.5 * ((np.abs(qy) - Q1) / SIGMA) ** 2)
                                    + ring * np.exp(-0.5 * ((np.hypot(qy, qz) - RADIUS) / SIGMA) ** 2)
                                    + reflected * np.exp(-0.5 * ((np.hypot(qy, qz - 2 * INCIDENT) - RADIUS)
                                                                 / SIGMA) ** 2))
    image = np.random.default_rng(seed).poisson(expected).astype(float)
    valid = maps.above_horizon.copy()
    valid[:, 195:202] = False  # a module gap
    valid[300:317] = False
    return image, valid, qy, qz


REFERENCE = 4.0
"""About the contrast of the maximum on the cut of these frames (a rod or ring of 200 above 44 counts)."""


def _verdict(**amounts):
    image, valid, qy, qz = _frame(**amounts)
    return rod_or_ring(image, valid, qy, qz, Q1, FWHM, QZ_CUT, INCIDENT, reference=REFERENCE)


def test_a_bragg_rod_continues_above_the_top_of_every_ring():
    for seed in (1, 2, 3):
        found = _verdict(rod=200.0, seed=seed)
        assert found.verdict == RODS and found.rod_z > 10 and min(found.parts_z) > 2 and min(found.sides_z) > 2
        assert found.qz_range[0] > RADIUS + 2 * INCIDENT and found.rows >= 5
        assert rod_ring_row(found.record())[2] == "ok"


def test_a_ring_and_its_reflected_branch_have_no_rod_above_their_top():
    for seed in (1, 2, 3):
        found = _verdict(ring=200.0, reflected=200.0, seed=seed)
        assert found.verdict == NOT_ROD and found.rod_z < 2
        template, values = rod_ring_text(found.record())
        assert values["d"] == f"{2 * math.pi / RADIUS / 10:.4g}"
        unknown = {**found.record(), "ring_spacing_range_nm": [16.4, 22.0], "critical_upper_deg": 0.1}
        template, values = rod_ring_text(unknown)  # without the film's αc: no single number
        assert "set the film's critical angle for one value" in template and "{d}" not in template
        assert (values["low_d"], values["high_d"], values["critical"]) == ("16.4", "22", "0.1")
        assert rod_ring_row(unknown)[2] == "check"


def test_the_smooth_scattering_alone_is_no_rod():
    for seed in (1, 2, 3):
        assert _verdict(seed=seed).verdict == NOT_ROD


def test_a_spot_or_a_streak_on_one_side_is_not_a_rod():
    image, valid, qy, qz = _frame()
    start = RADIUS + 2 * INCIDENT + 2 * FWHM
    rod = np.exp(-0.5 * ((np.abs(qy) - Q1) / SIGMA) ** 2)
    spot = image + np.random.default_rng(5).poisson(400.0 * rod * (np.abs(qz - start - 0.002) < 0.0006))
    found = rod_or_ring(spot, valid, qy, qz, Q1, FWHM, QZ_CUT, INCIDENT)
    assert found.verdict == UNDETERMINED and "a spot or a streak" in found.record()["reason"]
    streak = image + np.random.default_rng(6).poisson(100.0 * rod * (qy > 0))
    found = rod_or_ring(streak, valid, qy, qz, Q1, FWHM, QZ_CUT, INCIDENT)
    assert found.verdict == UNDETERMINED and found.sides_z[0] < 2 < found.sides_z[1]


def test_the_rows_span_a_fringe_period_of_a_thin_film():
    assert span_of(FWHM) == 0.03 and abs(span_of(FWHM, 15.0) - 2 * math.pi / 150.0) < 1e-12
    assert span_of(FWHM, 5.0) == 0.06


def test_out_of_reach_or_too_close_is_not_determined():
    image, valid, qy, qz = _frame(rod=200.0)
    near = rod_or_ring(image, valid, qy, qz, 0.004, FWHM, QZ_CUT, INCIDENT)
    assert near.verdict == UNDETERMINED and "specular rod" in near.record()["reason"]
    low = valid & (qz < RADIUS + 2 * INCIDENT)
    unreached = rod_or_ring(image, low, qy, qz, Q1, FWHM, QZ_CUT, INCIDENT)
    assert unreached.verdict == UNDETERMINED and "does not reach" in unreached.record()["reason"]


def test_analyze_results_show_the_orientation_beside_the_structure():
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.gisaxs_model_free import _orientation_row
    from src.gimap.features.analyze.application.rod_ring_check import rod_ring_of

    image, valid, _qy, qz = _frame(rod=200.0)
    edges = [QZ_CUT - 0.001, QZ_CUT + 0.001]
    rows = np.flatnonzero(np.abs(np.nanmedian(qz, axis=1) - QZ_CUT) < 0.001)  # the cut's rows: the reference
    horizontal = SimpleNamespace(region={"qz_edges": edges, "rows": [int(rows.min()), int(rows.max()) + 1]})
    reduction = SimpleNamespace(kind="gisaxs", curve=lambda key: horizontal if key == "horizontal" else None)
    analysis = SimpleNamespace(reduction=reduction, geometry=GEOMETRY, data=image, valid=valid)
    record = rod_ring_of(analysis, Q1, FWHM)
    assert record["verdict"] == RODS and record["vacuum_qz"] and abs(record["qz_cut_inv_A"] - QZ_CUT) < 0.001
    assert abs(record["incident_inv_A"] - INCIDENT) < 1e-12
    row = _orientation_row(record)
    assert row.name == "Rod or ring" and row.mark == "ok" and "a rod at q_z" in row.value
    assert "above the top of every ring" in row.tip and "arranged in the plane" in row.tip
    ring = rod_ring_of(SimpleNamespace(**{**vars(analysis), "data": _frame(ring=200.0)[0]}), Q1, FWHM)
    assert _orientation_row(ring).mark == "check" and "compare with the image" in _orientation_row(ring).value
    horizontal.region.pop("rows")  # without the cut's rows there is nothing to judge a missing rod against
    unknown = rod_ring_of(SimpleNamespace(**{**vars(analysis), "data": _frame(ring=200.0)[0]}), Q1, FWHM)
    assert unknown["verdict"] == UNDETERMINED and "rows of the horizontal cut" in unknown["reason"]
    assert rod_ring_of(SimpleNamespace(reduction=reduction, geometry=GEOMETRY), Q1, FWHM) == {}  # no pixels


def test_with_the_films_critical_angle_the_cut_and_the_rings_are_in_the_film():
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.rod_ring_check import _cut_qz

    film = GEOMETRY.with_critical_angle(0.10)
    k = film.wavevector_inv_angstrom
    incident = k * math.sqrt(math.sin(film.incidence_rad) ** 2 - math.sin(math.radians(0.10)) ** 2)
    for angles in ([0.05, 0.09], [0.15, 0.25]):  # below α_c the exit wave is evanescent: K_f = 0 over the band
        horizontal = SimpleNamespace(region={"qz_edges": [0.01, 0.02], "alpha_f_edges_deg": angles})
        reduction = SimpleNamespace(curve=lambda key, curve=horizontal: curve)
        qz_cut, k_i, half = _cut_qz(SimpleNamespace(reduction=reduction, geometry=film))
        exits = k * np.sqrt(np.clip(np.sin(np.radians(np.linspace(*angles, 2001))) ** 2
                                    - math.sin(math.radians(0.10)) ** 2, 0.0, None))
        assert abs(k_i - incident) < 1e-12 and abs(qz_cut - (incident + exits.mean())) < 2e-5
        assert abs(half - 0.5 * (exits.max() - exits.min())) < 1e-9


def test_a_faint_frame_does_not_count_as_no_rod():
    image, valid, qy, qz = _frame(rod=200.0, background=0.0, form=0.0)
    faint = np.random.default_rng(9).poisson(image * 0.002).astype(float)  # a rod of well under one count
    found = rod_or_ring(faint, valid, qy, qz, Q1, FWHM, QZ_CUT, INCIDENT, reference=REFERENCE)
    assert found.verdict == UNDETERMINED and "too faint to rule out a rod" in found.record()["reason"]
    ring = rod_or_ring(*_frame(ring=200.0)[:4], Q1, FWHM, QZ_CUT, INCIDENT, reference=REFERENCE)
    assert ring.verdict == NOT_ROD and ring.contrast[0] + 2 * ring.contrast[1] < 0.25 * REFERENCE
    assert rod_or_ring(*_frame(ring=200.0)[:4], Q1, FWHM, QZ_CUT, INCIDENT).verdict == UNDETERMINED  # no reference


def test_only_a_structure_or_a_narrow_maximum_is_looked_for_up_the_frame():
    from types import SimpleNamespace

    from src.gimap.shared.cut_spacing import BROAD_WIDTH, first_reflection

    def cut(kind, peaks, structure=None):
        return SimpleNamespace(structure=structure, spacing=SimpleNamespace(kind=kind, q=0.02), peaks=peaks)

    def peak(fwhm):
        return SimpleNamespace(q=0.0201, fwhm=fwhm)

    assert first_reflection(cut("broad_maximum", (peak(0.004),))) == (0.02, 0.004)  # a resolved peak on it
    assert first_reflection(cut("broad_maximum", (peak(0.008),))) is None  # a hump of particles: 0.4 q wide
    assert first_reflection(cut("broad_maximum", ())) is None
    assert first_reflection(cut("shoulder", (peak(0.004),))) is None
    lattice = SimpleNamespace(positions=(0.02,), q1=0.02)
    assert first_reflection(cut("maximum", (), lattice)) == (0.02, BROAD_WIDTH * 0.02)


def test_a_rolled_sample_counts_detector_rows_not_heights():
    image, valid, qy, qz = _frame(rod=200.0)
    level = rod_or_ring(image, valid, qy, qz, Q1, FWHM, QZ_CUT, INCIDENT, reference=REFERENCE)
    rolled = qz + 2e-5 * np.sign(qy)  # the two sides of each row at slightly different q_z
    found = rod_or_ring(image, valid, qy, rolled, Q1, FWHM, QZ_CUT, INCIDENT, reference=REFERENCE)
    assert found.verdict == RODS and abs(found.rows - level.rows) <= 1


def test_the_ring_length_is_a_range_only_for_a_cut_below_the_incidence_angle():
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.rod_ring_check import rod_ring_of

    image, valid, _qy, qz = _frame(ring=200.0)
    rows = np.flatnonzero(np.abs(np.nanmedian(qz, axis=1) - QZ_CUT) < 0.001)
    for angles, ranged in (([0.08, 0.12], True), ([0.25, 0.30], False)):  # α_i = 0.2°
        region = {"qz_edges": [QZ_CUT - 0.001, QZ_CUT + 0.001], "rows": [int(rows.min()), int(rows.max()) + 1],
                  "alpha_f_edges_deg": angles}
        horizontal = SimpleNamespace(region=region)
        reduction = SimpleNamespace(kind="gisaxs", curve=lambda key, curve=horizontal: curve)
        record = rod_ring_of(SimpleNamespace(reduction=reduction, geometry=GEOMETRY, data=image, valid=valid), Q1, FWHM)
        template, values = rod_ring_text(record)
        assert record["verdict"] == NOT_ROD and ("low_d" in values) is ranged
        assert ranged or "from the vacuum q_z of the cut" in template
