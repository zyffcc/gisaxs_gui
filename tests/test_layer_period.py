"""The layer period from the orders q_h = h q₁ of one spacing (Physics and Methods 7.4, "Layer period"):

- the orders are found from q₁ fitted to all of them, not from the lowest peak alone: a first order 3 % high, as on
  the public Xeuss frame, keeps the series;
- a strict series (every order within 2 % of q₁, or 3σ) gives D ± σ; orders further off give only the range of 2π h/q_h,
  and only with four or more orders;
- a shift common to every order (refraction, the beam centre) gives D from the slope;
- out-of-plane and in-plane peaks are never one series; sparse orders (1, 5, 9) and the rings of a crystal are none;
- out of plane, D depends on the film's critical angle: the row gives D on the other q_z axis too when the two differ,
  and a ✓ only when αc was given and not taken from a crystal's density; a stack seen only inside the largest common
  film is reported with four strict orders; a phase scale moves D as it moves every d;
- on the public Xeuss frame the run reports D between 2.84 and 2.97 nm from orders 1–4, out of plane, as a range, and
  about 3.07 nm inside the largest common film.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.assistant.application.pipeline_layers import layer_series
from src.gimap.shared.layer_orders import find_orders
from src.gimap.shared.refraction_notes import film_qz, vacuum_qz

EXTERNAL = Path(__file__).parent / "data" / "external"
Q1 = 0.31
PUBLIC_Q = [0.2212, 0.4249, 0.6348, 0.8638, 1.3149, 1.5673, 1.8200, 2.5811, 2.7053]
PUBLIC_ERR = [0.0008, 0.0003, 0.0007, 0.0012, 0.0011, 0.0076, 0.0025, 0.0004, 0.0010]
"""Peaks of the public Xeuss PbTe frame (rounded): four along the normal, then in-plane and other peaks."""
CU = {"wavelength": 1.5406, "incidence": 0.235}
CRYSTAL = "computed from the composition and crystal density of a CIF: PbTe"


def _rows(q, side="", err=4e-4, poor=()):
    return [{"q": value, "q_err": err, "side": side, "poor_fit": value in poor} for value in q]


def test_a_strict_series_gives_the_period_with_its_error():
    rng = np.random.default_rng(3)
    series = find_orders([h * Q1 + rng.normal(0, 5e-4) for h in range(1, 6)], [5e-4] * 5)
    assert series.orders == (1, 2, 3, 4, 5) and series.strict and not series.from_slope
    assert series.period_A == pytest.approx(2 * math.pi / Q1, rel=1e-3) and 0 < series.period_err_A < 0.02
    record = series.record()
    assert record["period_nm"] == pytest.approx(series.period_A / 10) and "period_range_nm" not in record


def test_a_first_order_off_by_a_few_percent_keeps_the_series_but_not_its_error_bar():
    """Anchored on the lowest peak, 0.4249 / 0.2212 = 1.92 and 0.6348 / 0.2212 = 2.87 fall outside 2 %; fitted to all
    four, q₁ = 0.2144 and every order lies within 4 %: a series, but not a strict one."""
    series = find_orders(PUBLIC_Q[:4], PUBLIC_ERR[:4])
    assert series.orders == (1, 2, 3, 4) and series.q1 == pytest.approx(0.21435, abs=1e-4)
    assert not series.strict and series.deviation == pytest.approx(0.0385, abs=1e-3)
    assert [round(value / 10, 2) for value in series.spacings_A] == [2.84, 2.96, 2.97, 2.91]
    assert find_orders(PUBLIC_Q, PUBLIC_ERR).orders == (1, 2, 3, 4)  # (the other peaks do not pull q₁ away)


def test_missing_and_sparse_orders():
    assert find_orders([2 * Q1, 3 * Q1, 4 * Q1 + 0.001], [5e-4] * 3).orders == (2, 3, 4)  # (first order missing)
    assert find_orders([Q1, 2 * Q1, 3 * Q1, 5 * Q1, 1.21, 1.77], [5e-4] * 6).orders == (1, 2, 3, 5)
    assert find_orders([Q1, 5 * Q1, 9 * Q1], [5e-4] * 3) is None
    assert find_orders([Q1, 2 * Q1], [5e-4] * 2) is None
    assert find_orders([0.2, 0.4, 0.6], below=0.15) is None  # (q₁ above the limit; 2, 4, 6 of 0.1 is that series)
    assert find_orders([Q1, 3 * Q1, 5 * Q1]).orders == (1, 3, 5)  # (even orders extinct)


def test_the_rings_of_a_cubic_crystal_are_no_series():
    rng = np.random.default_rng(11)
    for _ in range(100):
        a = rng.uniform(4, 8)
        rings = sorted({2 * math.pi * math.sqrt(n) / a for n in (3, 4, 8, 11, 12, 16, 19, 20, 24, 27)})
        assert find_orders([q for q in rings if q < 3], below=0.5) is None


def test_a_shift_of_every_order_gives_the_period_from_the_slope():
    rows = _rows([h * Q1 + 0.008 for h in range(1, 6)], side="out")
    layer, = layer_series(rows, refraction_removed=False)
    assert layer["strict"] and layer["period_from"].startswith("slope")
    assert layer["period_nm"] == pytest.approx(2 * math.pi / Q1 / 10, rel=1e-4)
    assert "the refraction of the incident beam, not removed here" in layer["text"]
    layer, = layer_series(rows, refraction_removed=True)
    assert "the beam centre or the geometry" in layer["text"]


def test_a_series_ends_before_two_missing_orders():
    """The public MAPbI3 frame: a broad hump at 0.452 Å⁻¹, PbI₂ (001) at 0.899 and a perovskite peak at 2.225 lie at
    1, 2 and 5 times one spacing; without the third and fourth order that is no series."""
    assert find_orders([0.4524, 0.8989, 0.9972, 1.4091, 1.7247, 1.9902, 2.2255, 2.4382],
                       [7e-4, 3e-4, 1e-4, 2e-4, 3e-4, 3e-4, 3e-4, 4e-4], below=0.5, data_from=0.15) is None
    series = find_orders([0.1, 0.2, 0.4, 0.5, 0.7], [3e-4] * 5)  # (single missing orders: 3 and 6)
    assert series.orders == (1, 2, 4, 5, 7)


def test_exact_positions_show_no_shift_and_the_record_agrees_with_the_period():
    for q1 in (0.1, 0.29, 0.31):
        series = find_orders([h * q1 for h in range(1, 5)])
        assert series.strict and not series.from_slope  # (no shift of 1e-16 from rounding)
    shifted = find_orders([h * Q1 + 0.008 for h in range(1, 6)], [4e-4] * 5)
    record = shifted.record()
    assert shifted.from_slope and record["q1_A^-1"] == pytest.approx(Q1, rel=1e-6)
    assert 2 * math.pi / record["q1_A^-1"] / 10 == pytest.approx(record["period_nm"])
    assert record["q1_through_origin_A^-1"] > Q1 and record["offset_A^-1"] == pytest.approx(0.008, abs=1e-6)


def test_a_line_that_misses_as_much_claims_no_shift():
    """Orders off by 3–4 % about any line: neither the line through the origin nor a shifted one is a strict series,
    so the range is about h q₁ and no shift is claimed."""
    series = find_orders(PUBLIC_Q[:4], PUBLIC_ERR[:4])
    assert not series.strict and not series.from_slope and "offset_A^-1" not in series.record()


def test_a_strict_series_wins_over_a_loose_one_with_as_many_orders():
    """Strict orders 1–3 of 0.20 and three peaks near 1, 2, 3 × 0.31 (4 % off): the strict one is kept, although
    the other has the larger q₁."""
    series = find_orders([0.20, 0.31, 0.40, 0.60, 0.645, 0.90], [3e-4] * 6)
    assert series.strict and series.q1 == pytest.approx(0.20, abs=1e-3) and series.orders == (1, 2, 3)


def test_out_of_plane_and_in_plane_peaks_are_never_one_series():
    out = _rows([Q1, 2 * Q1], side="out")
    inside = _rows([3 * Q1, 4 * Q1], side="in")
    assert layer_series(out + inside) == []
    both = _rows([3 * Q1], side="")  # (seen alike in both sectors: may join either)
    layer, = layer_series(out + both)
    assert layer["orders"] == [1, 2, 3] and layer["orientation"] is None


def test_the_public_frames_orders_give_a_range_and_name_the_poor_fits():
    rows = [{"q": q, "q_err": e, "side": side, "poor_fit": poor}
            for q, e, side, poor in zip(PUBLIC_Q, PUBLIC_ERR, ["out"] * 4 + ["in", "", "", "", ""],
                                        [True, True] + [False] * 7)]
    layer, = layer_series(rows, refraction_removed=False)
    assert layer["text"].startswith("D between 2.84 and 2.97 nm from orders 1–4 at q = 0.2212, 0.4249, 0.6348, "
                                    "0.8638 Å⁻¹ (out of plane: layers parallel to the substrate): they lie up to 3.9 %")
    assert layer["text"].endswith("The fits of the peaks at q = 0.2212, 0.4249 Å⁻¹ are poor; their positions are used.")
    assert layer["period_range_nm"] == pytest.approx([2.8405, 2.9694], abs=1e-3) and "period_nm" not in layer


def test_three_orders_off_by_more_than_their_errors_are_not_reported():
    assert layer_series(_rows([0.2212, 0.4249, 0.6348])) == []  # (a range needs four orders)


def test_the_results_row_and_its_chinese():
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.presentation.guided_glance import CHECK, OK, _layer_row

    strict, = layer_series(_rows([h * Q1 for h in range(1, 4)], side="out"))
    rough, = layer_series(_rows(PUBLIC_Q[:4], side="out"))
    row = _layer_row(strict)
    assert row.mark == OK and row.value.startswith("2.0268") and row.value.endswith(" nm · orders 1–3 · out of plane")
    row = _layer_row(rough)
    assert row.mark == CHECK and row.value == ("2.84–2.97 nm · orders 1–4 · out of plane · not one strict spacing "
                                               "(up to 3.9 % off)")
    apply_language("zh")
    try:
        assert _layer_row(rough).value == "2.84–2.97 nm · 第 1–4 级 · 面外 · 不是严格的同一间距（最多偏离 3.9 %）"
        assert _layer_row(rough).name == "层周期"
    finally:
        apply_language("en")


def test_the_public_xeuss_frame_reports_its_layer_period_as_a_range(tmp_path):
    """The four peaks along the normal of the public frame (orders of a stack of about 2.9 nm, the first 3 % high)
    give the range, out of plane, in Decisions, report.md and the Results row."""
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.features.assistant.application import PipelineOptions
    from src.gimap.features.assistant.application.pipeline_report import pipeline_markdown
    from src.gimap.features.assistant.presentation.guided_glance import CHECK, giwaxs_rows

    info = json.loads((EXTERNAL / "manifest.json").read_text("utf-8"))["giwaxs_xeuss_pbte"]
    frame = EXTERNAL / info["frame"]
    options = PipelineOptions(technique="giwaxs", calibration=str(EXTERNAL / info["poni"]),
                              incidence_deg=info["incidence_deg"])
    session = open_headless_session(frame, saved_profiles=False, out_dir=tmp_path)
    try:
        session.apply_mask(EXTERNAL / info["mask"])
        report = session.run_pipeline(options)
    finally:
        session.close()
    layer, = report["layer_periods"]
    assert layer["orders"] == [1, 2, 3, 4] and layer["orientation"] == "out" and not layer["strict"]
    assert layer["period_range_nm"] == pytest.approx([2.84, 2.97], abs=0.01)
    decision, = [entry for entry in report["decisions"] if entry["what"] == "layer period"]
    assert decision["decision"].startswith("D between 2.84 and 2.97 nm from orders 1–4")
    markdown = pipeline_markdown(report)
    assert "Layer period: D between 2.84 and 2.97 nm" in markdown
    record = {"measurement": "giwaxs", "geometry": {"distance_m": 0.3, "wavelength_angstrom": 1.5406,
                                                    "incidence_deg": 0.235}}  # (a run writes its frame's record)
    methods = pipeline_markdown({**report, "analysis_record": record}).split("## Methods", 1)[1]
    assert ("The orders q_h = h q₁ (h = 1, 2, 3, 4) of the peaks along the surface normal lie further from one spacing "
            "than their errors allow; the range of 2π h/q_h is given for the layer period. It was also calculated with "
            "q_z inside a film of critical angle 0.385°") in methods
    row, = [row for row in giwaxs_rows(report) if row.name == "Layer period"]
    assert row.mark == CHECK and row.value.startswith("2.84–2.97 nm · orders 1–4 · out of plane")
    assert row.value.endswith(" · 3.066 ± 0.013 nm with αc 0.385°")
    assert "Refraction is not removed: with q_z inside a film of αc = 0.385°" in decision["decision"]


def test_without_the_films_critical_angle_the_row_also_gives_d_inside_the_largest_common_film():
    from src.gimap.features.assistant.presentation.guided_glance import CHECK, _layer_row

    layer, = layer_series(_rows(PUBLIC_Q[:4], side="out"), refraction_removed=False, optics=CU)
    other = layer["other_q_axis"]
    assert other["critical_angle_deg"] == pytest.approx(0.385, abs=5e-4) and other["orders"] == [1, 2, 3]
    assert other["strict"]
    assert other["period_nm"] == pytest.approx(3.066, abs=0.002) and layer["check"]
    assert ("Refraction is not removed: with q_z inside a film of αc = 0.385° (the largest of common films at this "
            "wavelength) these peaks give D = 3.06") in layer["text"]
    assert layer["text"].endswith("before reporting D.")
    row = _layer_row(layer)
    assert row.mark == CHECK and row.value.endswith(" nm with αc 0.385°")


def test_a_critical_angle_from_a_crystals_density_is_no_check_mark_and_the_order_it_drops_is_named():
    from src.gimap.features.assistant.presentation.guided_glance import CHECK, OK, _layer_row

    film = [film_qz(q, CU["wavelength"], CU["incidence"], 0.3724) for q in PUBLIC_Q[:4]]
    for source, mark in ((CRYSTAL, CHECK), ("entered in Mask & Corrections", OK)):
        optics = {**CU, "critical": 0.3724, "source": source}
        layer, = layer_series(_rows(film, side="out"), optics=optics)
        assert layer["orders"] == [1, 2, 3] and layer["strict"] and layer["check"] == (mark == CHECK)
        assert "lies 13 % of q₁ from order 4 and is left out." in layer["text"]
        assert "With q_z in vacuum (no refraction) these peaks give D between 2.84 and 2.97 nm (orders 1–4)." \
            in layer["text"]
        assert ("that of the crystal, from the density in its CIF" in layer["text"]) == (source == CRYSTAL)
        row = _layer_row(layer)
        assert row.mark == mark and row.value.endswith(" · 2.84–2.97 nm without refraction")


def test_the_two_axes_agreeing_add_nothing():
    q = [vacuum_qz(h * Q1, CU["wavelength"], 2.0, 0.2) for h in range(1, 4)]
    layer, = layer_series(_rows(q, side="out"), optics={"wavelength": CU["wavelength"], "incidence": 2.0,
                                                        "critical": 0.2})
    assert "other_q_axis" not in layer and not layer["check"] and "vacuum" not in layer["text"]


def test_a_stack_seen_only_inside_the_largest_common_film_needs_four_strict_orders():
    from src.gimap.features.assistant.presentation.guided_glance import CHECK, _layer_row

    q = [vacuum_qz(h * 0.20944, CU["wavelength"], CU["incidence"], 0.30) for h in range(1, 5)]
    assert layer_series(_rows(q, side="out"), refraction_removed=False) == []
    layer, = layer_series(_rows(q, side="out"), refraction_removed=False, optics=CU)
    assert layer["q_axis_critical_angle_deg"] == pytest.approx(0.385, abs=5e-4) and layer["check"]
    assert layer["orders"] == [1, 2, 3, 4]
    assert "in vacuum q_z these peaks are no series of one spacing" in layer["text"]
    assert _layer_row(layer).mark == CHECK and "q_z in a film of αc 0.385° (αc not given)" in _layer_row(layer).value
    assert layer_series(_rows(q[:3], side="out"), refraction_removed=False, optics=CU) == []


def test_a_phase_scale_is_named_beside_d():
    from src.gimap.features.assistant.presentation.guided_glance import CHECK, _layer_row

    scale = {"phase": "PbTe", "relative_d": -0.07}
    layer, = layer_series(_rows([h * Q1 for h in range(1, 4)], side="out"), scales=[scale])
    assert layer["check"] and layer["text"].endswith("(PbTe: every one of its d 7.0 % smaller) is a changed lattice or "
                                                     "an error of the geometry; an error of the geometry moves D by "
                                                     "the same share.")
    assert _layer_row(layer).mark == CHECK
    assert _layer_row(layer).value.endswith("see the common scale of d under To check")


def test_the_decision_reads_in_chinese():
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.presentation.guided_words import words

    rows = _rows(PUBLIC_Q[:4], side="out", poor=PUBLIC_Q[:2])
    layer, = layer_series(rows + _rows([1.25], side="out"), refraction_removed=False, optics=CU)
    apply_language("zh")
    try:
        text = words(layer["text"])
    finally:
        apply_language("en")
    assert text.startswith("D 在 2.84 到 2.97 nm 之间，来自第 1–4 级")
    assert "折射未去除" in text and "D = 3.065 ± 0.012 nm（第 1–3 级）" in text and "q₁ 的" in text
    assert not any(word in text for word in ("Refraction", "The fits", "Give the", "left out", "these peaks"))


@pytest.mark.parametrize("ratio", [1.0005, 1.05, 1.15, 2.0, 10.0])
def test_vacuum_qz_inverts_film_qz_also_just_above_the_critical_exit(ratio):
    """The inverse is exact: a fixed-point iteration would oscillate where sin αf < 1.155 sin αc."""
    wavelength, critical = 1.5406, 0.385
    k = 2 * math.pi / wavelength
    for incidence in (0.1, 0.235, 0.6):
        kinematic = k * (math.sin(math.radians(incidence)) + ratio * math.sin(math.radians(critical)))
        film = film_qz(kinematic, wavelength, incidence, critical)
        assert vacuum_qz(film, wavelength, incidence, critical) == pytest.approx(kinematic, rel=1e-12)


def test_the_fields_starting_value_is_never_a_check_mark():
    from src.gimap.features.assistant.presentation.guided_glance import CHECK, _layer_row
    from src.gimap.shared.refraction_notes import CRITICAL_DEFAULT

    q = [vacuum_qz(h * Q1, CU["wavelength"], 2.0, 0.15) for h in range(1, 4)]
    layer, = layer_series(_rows(q, side="out"), optics={"wavelength": CU["wavelength"], "incidence": 2.0,
                                                        "critical": 0.15, "source": CRITICAL_DEFAULT})
    assert layer["check"] and layer["default_critical"] and "the field's starting value" in layer["text"]
    row = _layer_row(layer)
    assert row.mark == CHECK and row.value.endswith(" · αc is the field's starting value")


def test_peaks_no_sector_puts_near_the_normal_get_no_other_q_z_axis():
    q = [vacuum_qz(h * 0.20944, CU["wavelength"], CU["incidence"], 0.30) for h in range(1, 5)]
    assert layer_series(_rows(q), refraction_removed=False, optics=CU) == []  # (only a film axis series: needs "out")
    layer, = layer_series(_rows(PUBLIC_Q[:4]), refraction_removed=False, optics=CU)
    assert "other_q_axis" not in layer and "Refraction is not removed" not in layer["text"]


def test_no_series_on_the_other_axis_is_said_without_a_range_of_two():
    from src.gimap.features.assistant.presentation.guided_glance import CHECK, _layer_row

    layer, = layer_series(_rows([0.06, 0.12, 0.18], side="out"), refraction_removed=False, optics=CU)
    assert layer["strict"] and layer["check"] and not layer["other_q_axis"].get("orders")
    assert "these peaks are no series of one spacing, so D holds for a film of small αc only." in layer["text"]
    assert "between the two" not in layer["text"]
    row = _layer_row(layer)
    assert row.mark == CHECK and row.value.endswith(" · no series with αc 0.385°")


def test_a_left_out_peak_is_measured_from_the_shifted_line():
    rows = _rows([h * Q1 + 0.008 for h in range(1, 5)] + [5 * Q1 + 0.008 - 0.026], side="out")
    layer, = layer_series(rows, refraction_removed=True)
    assert layer["period_from"].startswith("slope") and layer["orders"] == [1, 2, 3, 4]
    assert "lies 8.4 % of q₁ from order 5 and is left out." in layer["text"]  # (5.8 % from h b alone)
