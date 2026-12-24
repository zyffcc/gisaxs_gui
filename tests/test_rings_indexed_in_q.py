"""Rings indexed in |q| (invented frames and curves): when no rod continues above the rings through the horizontal
cut's maximum, its maxima are taken to |q| = (q_y² + q′_z²)^½ with q′_z of the cut in the film and indexed there, so
a film of randomly oriented domains gets its lattice and 2π/|q| spacing; the vertical cut's maxima where it crosses
those rings are not fringes of one thickness (Physics and Methods 8.4, 8.8). Four maxima or more first try a q′_z
fitted with them (tests/test_rings_with_fitted_qz.py); the tests here switch that off (``at_film_qz``), as three
maxima do."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.shared.geometry import DetectorGeometry

GEOMETRY = DetectorGeometry(172e-6, 172e-6, 3.0, 300.0, 900.0, 1.0332, incidence_deg=0.2)
SHAPE = (920, 600)
CRITICAL = 0.10
"""The film's critical angle (°) of the invented frame."""
D10 = 20.0
"""nm: d₁₀ of the invented film of hexagonally packed cylinders in every orientation."""
SQUARES, HEIGHTS, WIDTH = (1, 3, 4, 7), (150.0, 60.0, 45.0, 25.0), 0.0012


def _frame(seed: int = 1):
    """Rings of the cylinders at |q| = (q_y² + (K_i + K_f)²)^½ in the film, with the transmission |T(αf)|² that makes
    the Yoneda band, on diffuse scattering that falls away from the specular rod."""
    from src.gimap.features.analyze.domain.gisaxs import gisaxs_maps

    maps = gisaxs_maps(SHAPE, GEOMETRY)
    qy, qz = maps.qy.astype(float), maps.qz.astype(float)
    k = GEOMETRY.wavevector_inv_angstrom
    sin_i = math.sin(GEOMETRY.incidence_rad)
    sin_f = qz / k - sin_i
    floor = math.sin(math.radians(CRITICAL)) ** 2
    q = np.hypot(qy, k * np.sqrt(np.clip(sin_f ** 2 - floor, 0.0, None)) + k * math.sqrt(sin_i ** 2 - floor))
    q1 = 2 * math.pi / (10 * D10)
    transmission = np.abs(2 * sin_f / (sin_f + np.sqrt(sin_f.astype(complex) ** 2 - floor) + 1e-12)) ** 2
    transmission *= sin_f > 0
    rings = sum(h * np.exp(-0.5 * ((q - q1 * math.sqrt(s)) / WIDTH) ** 2) for s, h in zip(SQUARES, HEIGHTS))
    diffuse = 500.0 * np.exp(-np.abs(qy) / 0.012) * np.exp(-np.clip(qz, 0, None) / 0.03)
    image = np.random.default_rng(seed).poisson(3.0 + transmission * (rings + diffuse)).astype(float)
    valid = maps.above_horizon.copy()
    valid[:, 195:202] = False  # a module gap
    return image, valid


@pytest.fixture(scope="module")
def frame():
    return _frame()


@pytest.fixture
def at_film_qz(monkeypatch):
    """q′_z from the film's αc set, or the band's exit angle, as with three maxima: no q′_z fitted."""
    from src.gimap.features.analyze.application import rod_ring_check

    monkeypatch.setattr(rod_ring_check, "_fitted", lambda *args: None)


def _analysis(frame, critical: float):
    from src.gimap.features.analyze.domain import reduce_gisaxs

    image, valid = frame
    geometry = GEOMETRY.with_critical_angle(critical)
    return SimpleNamespace(reduction=reduce_gisaxs(image, valid, geometry), path="ring_film.tif", frame_index=0,
                           geometry=geometry, incidence_preview=False, incidence_measurement=None, data=image,
                           valid=valid)


def _report(frame, critical: float):
    from src.gimap.features.analyze.application.gisaxs_model_free import gisaxs_model_free_report

    report = gisaxs_model_free_report(_analysis(frame, critical))
    return report, {row.key: row for row in report.rows}


def test_with_the_films_critical_angle_the_rings_give_the_lattice_and_its_spacing(frame, at_film_qz):
    from src.gimap.features.analyze.application.model_free import row_text

    report, rows = _report(frame, CRITICAL)
    rings = report.rod_ring["rings"]
    assert report.rod_ring["verdict"] == "not_rod" and rings["structure"] == "hexagonal" and not rings["tentative"]
    assert abs(rings["d1_A"] / 10.0 - D10) < 0.3 and 0 < rings["d1_err_A"] / 10.0 < 0.5
    assert rings["critical_deg"] == pytest.approx(CRITICAL) and rings["d1_shift_per_0.01deg_critical_nm"] > 0
    in_plane = row_text(rows["in_plane"])
    assert in_plane.startswith("rings of hexagonally packed cylinders (1:√3:2:√7 in |q|, film αc 0.1°): d₁₀ = ")
    assert "is not the ring spacing" in in_plane and rows["in_plane"].mark == "ok"
    assert "an αc 0.01° higher changes d by +" in rows["in_plane"].tip.format(**rows["in_plane"].tip_values)
    orientation = rows["orientation"]
    assert orientation.mark == "ok" and row_text(orientation).startswith("rings (every orientation): no rod above")
    assert report.record()["rod_or_ring"]["rings"]["ratios"] == "1:√3:2:√7"  # the export carries the lattice


def test_without_the_critical_angle_the_rings_are_only_suggested(frame, at_film_qz):
    from src.gimap.features.analyze.application.gisaxs_model_free import NEXT_CRITICAL
    from src.gimap.features.analyze.application.model_free import row_text

    report, rows = _report(frame, 0.0)
    rings = report.rod_ring["rings"]
    yoneda = report.yoneda["alpha_f_deg"]
    assert rings["tentative"] and abs(rings["critical_deg"] - yoneda) < 0.01 and rings["structure"] == "hexagonal"
    in_plane = rows["in_plane"]  # not determined first, then the rings' d₁₀ at the suggested αc, as the procedure gives
    assert in_plane.mark == "none" and not in_plane.next
    assert row_text(in_plane).startswith("not determined until the film's αc is set: rings with d₁₀ = ")
    assert f"nm if it is about {rings['critical_deg']:.3g}° (row Rod or ring)" in row_text(in_plane)
    assert "2π/q_y of the cut's maximum, 24.8 nm, is not the ring spacing" in row_text(in_plane)
    orientation = rows["orientation"]
    assert orientation.mark == "check" and orientation.next == NEXT_CRITICAL and orientation.action == "critical_angle"
    assert "rings of hexagonally packed cylinders if the film's αc is about" in row_text(orientation)


def test_a_maximum_wide_in_qy_is_judged_by_its_width_in_q(frame, at_film_qz):
    from src.gimap.shared.cut_spacing import ordered_structure, ring_structure

    report, _rows = _report(frame, CRITICAL)
    found, qz = report.spacing, report.rod_ring["rings"]["qz_cut_inv_A"]
    first = min((peak for peak in found.peaks if not peak.flags and peak.q >= found.q_min), key=lambda p: p.q)
    # a ring crosses the cut aslant: its width in q_y is |q|/q_y times its width in |q|
    oblique = replace(first, fwhm=0.2 * first.q, flags=("broad",))
    peaks = tuple(oblique if peak is first else peak for peak in found.peaks)
    wide = replace(found, peaks=peaks)
    assert ordered_structure([p for p in peaks if p.q >= found.q_min], q_min=0.0, step=found.step) is None
    lattice = ring_structure(wide, qz)
    assert lattice is not None and lattice.lattice.key == "hexagonal"


def test_maxima_where_the_vertical_cut_crosses_the_rings_are_no_thickness(frame, at_film_qz):
    from src.gimap.features.analyze.application.gisaxs_model_free import _on_rings
    from src.gimap.features.analyze.application.rod_ring_check import ring_lattice
    from src.gimap.features.analyze.domain.film_fringes import Extremum, Fringes, LineFit

    analysis = _analysis(frame, CRITICAL)
    report, _rows = _report(frame, CRITICAL)
    rings = ring_lattice(analysis, report.spacing, dict(report.rod_ring))
    qy = 0.012
    vertical = SimpleNamespace(region={"qy_edges": [qy - 0.001, qy + 0.001]})
    probe = SimpleNamespace(reduction=SimpleNamespace(curve=lambda key: vertical), geometry=analysis.geometry)
    k, floor = GEOMETRY.wavevector_inv_angstrom, math.sin(math.radians(CRITICAL)) ** 2
    incident = k * math.sqrt(math.sin(GEOMETRY.incidence_rad) ** 2 - floor)
    structure = rings.structure
    exits = sorted(math.sqrt(structure.q1 ** 2 * s - qy ** 2) + sign * incident
                   for s in (1, 3, 4, 7) for sign in (-1, 1) if structure.q1 ** 2 * s > qy ** 2)
    exits = [value for value in exits if value > 0][:4]
    period = float(np.median(np.diff(exits)))
    thickness = 2 * math.pi / period / 10.0

    def fringes(shift: float) -> Fringes:
        angles = [math.degrees(math.asin(math.sqrt(((value + shift * period) / k) ** 2 + floor))) for value in exits]
        extrema = tuple(Extremum(angle, "max", float(n)) for n, angle in enumerate(angles))
        return Fringes(True, window_deg=(angles[0], angles[-1]), critical_deg=CRITICAL, extrema=extrema,
                       fits=(LineFit(CRITICAL, thickness, 0.5, 0.0, period, 0.05),))

    seen = (tuple(structure.positions), rings.critical_deg)
    assert _on_rings(probe, fringes(0.0), *seen)
    assert not _on_rings(probe, fringes(0.5), *seen)  # half a period off every crossing: fringes of a film


def test_fringes_whose_two_halves_differ_are_not_one_thickness():
    from src.gimap.features.analyze.domain.film_fringes import IRREGULAR, exit_kz, film_fringes

    wavelength = 1.0332
    alpha = np.linspace(0.12, 0.60, 700)
    kz = exit_kz(alpha, wavelength, CRITICAL)

    def cut(low_nm: float, high_nm: float):
        d = np.where(kz < 0.5 * (kz.min() + kz.max()) + 0.004, low_nm, high_nm) * 10.0
        phase = np.concatenate([[0.0], np.cumsum(np.diff(kz) * d[1:])])
        value = 1e4 * np.exp(-kz / 0.01) * (1.0 + 0.6 * np.cos(phase)) + 5.0
        return value, 0.2 * np.sqrt(value)

    even = film_fringes(alpha, *cut(70.0, 70.0), wavelength, critical_deg=CRITICAL, critical_high_deg=0.2,
                        yoneda_deg=CRITICAL)
    assert even.ok and abs(even.thickness[0] - 70.0) < 1.0
    uneven = film_fringes(alpha, *cut(80.0, 62.0), wavelength, critical_deg=CRITICAL, critical_high_deg=0.2,
                          yoneda_deg=CRITICAL)
    assert not uneven.ok and uneven.reason == IRREGULAR


def test_the_methods_say_how_rings_were_indexed():
    from src.gimap.shared.methods_text import (RINGS_INDEXED, RINGS_INDEXED_BAND, RINGS_SUGGESTED, RINGS_SUGGESTED_SET,
                                               _numbers)

    rings = {"structure": "hexagonal", "name": "hexagonally packed cylinders", "ratios": "1:√3:2:√7",
             "critical_deg": 0.1, "tentative": False}
    record = {"numbers_without_model": {"rod_or_ring": {"verdict": "not_rod", "qz_range_inv_A": [0.075, 0.11],
                                                        "rings": rings}}}
    said = _numbers(record)
    assert [phrase.template for phrase in said] == [RINGS_INDEXED]
    assert said[0].values["critical"] == "0.1" and said[0].values["ratios"] == "1:√3:2:√7"
    record["numbers_without_model"]["rod_or_ring"]["rings"] = {**rings, "qz_cut": "K_i"}  # on the film's band
    assert [phrase.template for phrase in _numbers(record)] == [RINGS_INDEXED_BAND]
    record["numbers_without_model"]["rod_or_ring"]["rings"] = {  # a suggestion: the αc it was read at, and the set one
        **rings, "tentative": True, "qz_cut": "K_i", "d1_shift_per_0.01deg_critical_nm": 0.084,
        "critical_set_deg": 0.105}
    said = _numbers(record)
    assert [phrase.template for phrase in said] == [RINGS_SUGGESTED, RINGS_SUGGESTED_SET]
    assert said[0].values["shift"] == "+0.084" and said[1].values["set"] == "0.105"


QZ = 0.0185
"""Å⁻¹: q′_z of the invented cut in the film."""


def _ring_cut(q):
    """The rings of cylinders crossing a cut at q′_z = ``QZ``: maxima at q_y = (Q² − q′_z²)^½, which stand at no
    lattice's ratios in q_y."""
    clean = 5.0 + 3000.0 * np.exp(-q / 0.004)
    sigma = 0.0022 / 2.3548
    q1 = 2 * math.pi / (10 * D10)
    for square, height in zip(SQUARES, (2000.0, 300.0, 200.0, 120.0)):
        clean = clean + height * np.exp(-0.5 * ((q - math.sqrt(q1 ** 2 * square - QZ ** 2)) / sigma) ** 2)
    return clean


def _run(tentative: bool):
    from src.gimap.features.assistant.application import (
        GOALS, PERMISSION_AUTO, AnalysisGoals, PipelineOptions, RunResults, StandardPipeline, ToolCatalog,
    )
    from src.gimap.features.assistant.application.giwaxs_decisions import uncertainty_decision
    from src.gimap.shared.cut_spacing import ring_structure
    from tests.assistant_fakes import FakeWorkbench, _curve

    q = np.linspace(0.0015, 0.09, 246)
    looked = []

    class RingWorkbench(FakeWorkbench):
        def curve(self, key):
            return _curve(key, q, _ring_cut(q), pixels=40.0, label="qy (Å⁻¹)", seed=3)

        def status(self):
            return {**super().status(), "gisaxs": {"horizontal_source": "yoneda", "yoneda_alpha_f_deg": 0.1}}

        def rod_or_ring(self, q1, width, found=None):
            looked.append(found)
            lattice = ring_structure(found, QZ)
            rings = {**lattice.record(), "critical_deg": 0.1, "tentative": tentative, "qz_cut_inv_A": QZ,
                     "qz_cut_half_span_inv_A": 0.001, "d1_shift_per_0.01deg_critical_nm": 0.12}
            return {"verdict": "not_rod", "qz_range_inv_A": [0.08, 0.11], "rings": rings}

    workbench = RingWorkbench(measurement="gisaxs")
    catalog = ToolCatalog(workbench, AnalysisGoals(tuple(GOALS), permission=PERMISSION_AUTO),
                          RunResults(status=workbench.status()), fitter=lambda *args, **kwargs: [])
    pipeline = StandardPipeline(catalog, PipelineOptions())
    pipeline._decide(**uncertainty_decision("poisson", "gisaxs"))
    ordered = pipeline._spacing()
    pipeline._uncertainties_without_fit(workbench.status())
    assert looked and looked[0] is not None  # the cut's maxima go to the look up the frame
    return ordered, pipeline._report()


def test_a_run_reads_the_rings_as_the_structure_and_fits_no_particles():
    from src.gimap.features.assistant.application.gisaxs_report import gisaxs_sections

    ordered, report = _run(tentative=False)
    structure = report["gisaxs"]["structure"]
    assert ordered == "rings" and structure["rings"] and structure["structure"] == "hexagonal"
    assert structure["text"].startswith("rings of hexagonally packed cylinders (1:√3:2:√7 in |q|, film αc 0.1°)")
    decisions = {item["what"]: item for item in report["decisions"]}
    assert "domains of every orientation" in decisions["ordered structure"]["why"]
    assert any("for rings is not a spacing" in item["why"] for item in report["decisions"])  # (2π/q*)
    assert not report["needs_attention"]
    errors = decisions["uncertainties"]["why"]  # (no model fitted: no intervals of R, h and D to speak of)
    assert "no model was fitted" in errors and "R, h and D" not in errors
    lines = "\n".join(gisaxs_sections(report))
    assert "(rings: domains of every orientation" in lines and "Not fitted: the maxima of the cut are rings" in lines


def test_suggested_rings_ask_for_the_films_critical_angle(qt_application):
    from src.gimap.app.presentation.i18n import apply_language, current_language
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows
    from src.gimap.features.assistant.presentation.guided_words import words

    ordered, report = _run(tentative=True)
    assert ordered == "rings" and [item["item"] for item in report["needs_attention"]] == ["film critical angle"]
    rows = {row.name: row for row in gisaxs_rows(report)}
    structure = rows["Ordered structure"]
    assert structure.mark == "check" and "if the film's αc is about 0.1°" in structure.value
    assert "to confirm them" in structure.tip
    length = rows["Length scale 2π/q*"]  # 2π/q_y of the maximum is not the rings' spacing: after the lattice
    assert length.mark == "none" and length.value.endswith("nm at the cut's maximum: not the ring spacing")
    names = list(rows)
    assert names.index("Ordered structure") < names.index("Length scale 2π/q*")
    assert rows["Model"].value.startswith("Not fitted: rings of an ordered structure")
    original = current_language()
    try:
        apply_language("zh")
        decision = next(item for item in report["decisions"] if item["what"] == "ordered structure")
        assert words(decision["decision"]).startswith("六方堆积柱的环")
        why = report["needs_attention"][0]["why"]
        assert words(why) != why and words(why).startswith("环是在 αc = 0.1°")
    finally:
        apply_language(original)


def test_the_runs_record_holds_the_rings_its_methods_describe(frame, monkeypatch):
    """The record of a run's report (Record section, Methods) holds the numbers Results read, as Export writes them."""
    from src.gimap.app import headless_record
    from src.gimap.features.analyze.application import export_record
    from src.gimap.shared.methods_text import RINGS_FITTED, RINGS_INDEXED, RINGS_INDEXED_BAND, _numbers

    monkeypatch.setattr(export_record, "analysis_metadata", lambda analysis: {"source": analysis.path})
    session = SimpleNamespace(page=SimpleNamespace(view_model=SimpleNamespace(
        state=SimpleNamespace(analysis=_analysis(frame, CRITICAL)))))
    record = headless_record.analysis_record(session)
    assert record["source"] == "ring_film.tif"
    rings = record["numbers_without_model"]["rod_or_ring"]["rings"]
    assert rings["structure"] == "hexagonal" and not rings["tentative"]
    assert any(sentence.template in (RINGS_FITTED, RINGS_INDEXED, RINGS_INDEXED_BAND) for sentence in _numbers(record))


def test_a_film_critical_angle_within_the_band_reads_the_rings_at_its_maximum(frame, at_film_qz):
    """On the film's Yoneda band the maxima come from the band's maximum, at αc where K_f = 0: an αc set a little
    below the film's own, within the cut's rows, still indexes the rings (q′_z = K_i), the rows above it in the ±."""
    from src.gimap.features.analyze.application.rod_ring_check import _cut_exit_deg

    low = _cut_exit_deg(_analysis(frame, CRITICAL), "bottom")
    for critical in (CRITICAL - 0.004, CRITICAL):
        report, _rows = _report(frame, critical)
        rings = report.rod_ring["rings"]
        assert not rings["tentative"] and "critical_set_deg" not in rings, critical
        assert critical >= low and abs(rings["d1_A"] / 10.0 - D10) < 2.5 * rings["d1_err_A"] / 10.0
        k = GEOMETRY.wavevector_inv_angstrom
        incident = k * math.sqrt(math.sin(GEOMETRY.incidence_rad) ** 2 - math.sin(math.radians(critical)) ** 2)
        assert rings["qz_cut_inv_A"] == pytest.approx(incident)


def test_a_film_critical_angle_at_which_no_lattice_indexes_leaves_the_rings_suggested_and_says_so(frame, at_film_qz):
    from src.gimap.features.analyze.application.gisaxs_model_free import NEXT_FILM_CRITICAL, RINGS_PENDING_SET
    from src.gimap.features.analyze.application.lattice_overlay import (FROM_RINGS_TENTATIVE_SET, LatticeSetup,
                                                                       setup_from_rings)
    from src.gimap.features.analyze.application.model_free import row_text
    from src.gimap.shared.rod_ring_text import rings_structure

    suggested = _report(frame, 0.0)[0].rod_ring["rings"]
    for critical in (0.16, 0.25):  # (far above the band; above αi: the beam does not enter the film)
        report, rows = _report(frame, critical)
        rings = report.rod_ring["rings"]
        assert rings["tentative"] and rings["critical_set_deg"] == pytest.approx(critical)
        assert rings["critical_deg"] == pytest.approx(suggested["critical_deg"])
        assert rings["d1_A"] == pytest.approx(suggested["d1_A"])
        orientation = rows["orientation"]
        assert orientation.mark == "check" and orientation.next == NEXT_FILM_CRITICAL
        assert f"if the film's αc is about {rings['critical_deg']:.3g}°, not {critical:.3g}°: check αc" in row_text(
            orientation)
        assert f"index no lattice in |q| at the film's αc of {critical:.3g}°" in orientation.tip.format(
            **orientation.tip_values)
        assert rows["in_plane"].value == RINGS_PENDING_SET and rows["in_plane"].mark == "none"
        assert row_text(rows["in_plane"]).startswith(f"not determined at the film's αc of {critical:.3g}°")
        template, values = rings_structure(rings)
        assert f"not {critical:.3g}°: d₁₀" in template.format(**values)
        if critical >= GEOMETRY.incidence_deg:  # (no beam would enter: the rod is looked for above the rings in vacuum)
            assert report.rod_ring["vacuum_qz"] and report.rod_ring["qz_cut_inv_A"] > 0.01
        started = setup_from_rings(rings, LatticeSetup())
        assert started[2] == FROM_RINGS_TENTATIVE_SET and started[1]["set"] == f"{critical:.3g}"
        assert started[0].critical_angle_deg == pytest.approx(round(rings["critical_deg"], 3))


def test_rings_that_index_no_lattice_leave_no_tick_on_a_length_or_a_thickness(frame, monkeypatch, at_film_qz):
    """αi entered 0.01° low: no rod continues above the rings, yet their maxima index no lattice at that αi. The
    cut's 2π/q_y then gets no ✓ (it is no spacing of the plane), and fringes of the vertical cut get none either,
    since the rings still cross it; the rings seen start at the cut's first reflection."""
    from src.gimap.features.analyze.application import gisaxs_model_free as model_free
    from src.gimap.features.analyze.application.rod_ring_check import seen_rings
    from src.gimap.features.analyze.domain import reduce_gisaxs
    from src.gimap.features.analyze.domain.film_fringes import exit_kz, film_fringes

    analysis = _analysis(frame, CRITICAL)
    analysis.geometry = replace(analysis.geometry, incidence_deg=0.19)
    analysis.reduction = reduce_gisaxs(*frame, analysis.geometry)
    alpha = np.linspace(0.12, 0.60, 700)
    kz = exit_kz(alpha, 1.0332, CRITICAL)
    value = 1e4 * np.exp(-kz / 0.01) * (1.0 + 0.6 * np.cos(700.0 * kz)) + 5.0  # (fringes of a 70 nm film)
    fringes = film_fringes(alpha, value, 0.2 * np.sqrt(value), 1.0332, critical_deg=CRITICAL, critical_high_deg=0.2,
                           yoneda_deg=CRITICAL)
    assert fringes.ok
    shown = model_free._vertical_fringes(analysis)
    monkeypatch.setattr(model_free, "_vertical_fringes", lambda _analysis: (fringes, *shown[1:]))
    monkeypatch.setattr(model_free, "_on_rings", lambda *_args: False)  # (crossings not shown: the rings still there)
    plain = model_free._in_plane_row
    monkeypatch.setattr(model_free, "_in_plane_row", lambda found: replace(  # (as if the cut had one maximum)
        plain(found), notes=(*plain(found).notes, (model_free.LONE_NOTE, {}))))
    report = model_free.gisaxs_model_free_report(analysis)
    rows = {row.key: row for row in report.rows}
    assert report.rod_ring["verdict"] == "not_rod" and "rings" not in report.rod_ring
    assert rows["in_plane"].mark == "check" and (model_free.FOR_RINGS_NOTE, {}) in rows["in_plane"].notes
    assert not {template for template, _values in rows["in_plane"].notes} & set(model_free.LONE_TEMPLATES)  # (rings)
    assert rows["thickness"].mark == "check" and (model_free.RINGS_CROSS_NOTE, {}) in rows["thickness"].notes
    radii, critical = seen_rings(analysis, report.spacing, report.rod_ring)
    assert critical == CRITICAL and len(radii) >= 3 and radii[0] > 0.9 * 2 * math.pi / (10 * D10)  # (from q₁₀ on)
