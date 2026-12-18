"""A GISAXS run whose horizontal cut shows the Bragg reflections of an ordered film (standing cylinders of a block
copolymer) names the structure, fits no particle model to them and says where they are fitted; particles' maxima name
none. All curves are invented."""
from __future__ import annotations

import math

import numpy as np

from src.gimap.shared.radial_peaks import Peak

Q1 = 0.0242
"""Å⁻¹: the first reflection of the invented film (d₁₀ ≈ 26 nm, centre distance ≈ 30 nm)."""


def _peak(q: float, flags=()) -> Peak:
    return Peak(q, 1e-5, 2 * math.pi / q, 0.0, 0.0025, 0.0, 100.0, 1.0, 0.0, 20.0, 1.0, tuple(flags))


def test_sharp_side_maxima_at_the_cylinder_ratios_name_the_structure_and_halos_do_not() -> None:
    from src.gimap.features.assistant.domain import ordered_structure

    found = ordered_structure([_peak(Q1 * r) for r in (1, math.sqrt(3), 2, math.sqrt(7))], q_min=0.005, step=0.00036)
    assert found is not None and found.lattice.key == "hexagonal" and found.ratios() == "1:√3:2:√7"
    assert abs(found.a / 10.0 - 2 / math.sqrt(3) * 2 * math.pi / Q1 / 10.0) < 0.05
    # a halo (the correlation peak of particles) or a spike is no reflection; maxima inside q_min are not judged
    halo = [_peak(Q1, ("broad",)), _peak(Q1 * math.sqrt(3)), _peak(Q1 * 2)]
    assert ordered_structure(halo, q_min=0.005, step=0.00036) is None
    assert ordered_structure([_peak(0.004), _peak(0.008), _peak(0.012)], q_min=0.005, step=0.00036) is None


def _ordered_cut(q):
    """Beam tail, the strong first reflection and weak higher ones of standing hexagonal cylinders."""
    clean = 5.0 + 3000.0 * np.exp(-q / 0.004)
    sigma = 0.0025 / 2.3548
    for ratio, height in ((1, 3000.0), (math.sqrt(3), 60.0), (2, 40.0), (math.sqrt(7), 400.0)):
        clean = clean + height * np.exp(-0.5 * ((q - Q1 * ratio) / sigma) ** 2)
    return clean


def _particle_cut(q):
    """Polydisperse spheres (R 5 nm ± 10 %) with a broad correlation peak: maxima, but no lattice."""
    radii = np.linspace(35.0, 65.0, 31)
    weights = np.exp(-0.5 * ((radii - 50.0) / 5.0) ** 2)
    x = np.outer(q, radii)
    form = ((3 * (np.sin(x) - x * np.cos(x)) / x ** 3) ** 2 * radii ** 6 * weights).sum(axis=1) / weights.sum()
    structure = 1.0 + 0.8 * np.exp(-0.5 * ((q - 0.05) / 0.012) ** 2)
    return 2.0 + 4000.0 * form / form[0] * structure


def _run(clean, **options):
    from src.gimap.features.assistant.application import (
        GOALS, PERMISSION_AUTO, AnalysisGoals, PipelineOptions, RunResults, StandardPipeline, ToolCatalog,
    )
    from tests.assistant_fakes import FakeWorkbench, _curve

    q = np.linspace(0.0015, 0.09, 246)

    class CutWorkbench(FakeWorkbench):
        def curve(self, key):
            return _curve(key, q, clean(q), pixels=40.0, label="qy (Å⁻¹)", seed=3)

        def status(self):
            return {**super().status(), "gisaxs": {"horizontal_source": "yoneda", "yoneda_alpha_f_deg": 0.15}}

    fitted = []
    workbench = CutWorkbench(measurement="gisaxs")
    catalog = ToolCatalog(workbench, AnalysisGoals(tuple(GOALS), permission=PERMISSION_AUTO),
                          RunResults(status=workbench.status()),
                          fitter=lambda *args, **kwargs: fitted.append(1) or [])
    pipeline = StandardPipeline(catalog, PipelineOptions(**options))
    ordered = pipeline._spacing()
    return ordered, pipeline._report()


def test_a_run_on_an_ordered_film_names_the_structure_and_points_to_fit_peaks() -> None:
    ordered, report = _run(_ordered_cut)
    assert ordered
    structure = report["gisaxs"]["structure"]
    assert structure["structure"] == "hexagonal" and structure["ratios"].startswith("1:√3")
    decisions = {item["what"]: item for item in report["decisions"]}
    assert decisions["ordered structure"]["decision"].startswith("consistent with hexagonally packed cylinders")
    assert "in-plane spacings only" in decisions["ordered structure"]["why"]


def test_a_run_on_particles_names_no_structure() -> None:
    ordered, report = _run(_particle_cut)
    assert not ordered and report["gisaxs"].get("structure") is None
    assert "ordered structure" not in {item["what"] for item in report["decisions"]}


def test_the_results_show_the_structure_offer_the_shape_and_fit_nothing(qt_application) -> None:
    from src.gimap.app.presentation.i18n import apply_language, current_language
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    _ordered, report = _run(_ordered_cut)
    original = current_language()
    try:
        for language, structure, model in (("en", "Ordered structure", "Not fitted: Bragg reflections"),
                                           ("zh", "有序结构", "未拟合")):
            apply_language(language)
            rows = {row.name: row for row in gisaxs_rows(report)}
            row = rows[structure]
            assert "1:√3" in row.value and row.mark == "ok"
            assert ("Fit Peaks in a Window" if language == "en" else "窗口内拟合峰") in row.tip
            assert next(r for name, r in rows.items() if name in ("Model", "模型")).value.startswith(model)
    finally:
        apply_language(original)


def test_the_structure_row_asks_for_a_look_when_another_structure_fits_as_well(qt_application) -> None:
    from src.gimap.features.assistant.presentation.guided_glance import gisaxs_rows

    _ordered, report = _run(_ordered_cut)
    report["gisaxs"]["structure"] = {**report["gisaxs"]["structure"],
                                     "also": [["body-centred cubic spheres (BCC)", "√2"]]}
    row = next(row for row in gisaxs_rows(report) if row.name == "Ordered structure")
    assert row.mark == "check" and "also consistent with body-centred cubic spheres (BCC)" in row.tip
    assert "A reflection only one of them has decides" in row.tip
