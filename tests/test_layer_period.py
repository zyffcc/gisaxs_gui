"""The layer period from the orders q_h = h q₁ of one spacing (Physics and Methods 7.4, "Layer period"):

- the orders are found from q₁ fitted to all of them, not from the lowest peak alone: a first order 3 % high, as on
  the public Xeuss frame, keeps the series;
- a strict series (every order within 2 % of q₁, or 3σ) gives D ± σ; orders further off give only the range of 2π h/q_h,
  and only with four or more orders;
- a shift common to every order (refraction, the beam centre) gives D from the slope;
- out-of-plane and in-plane peaks are never one series; sparse orders (1, 5, 9) and the rings of a crystal are none;
- on the public Xeuss frame the run reports D between 2.84 and 2.97 nm from orders 1–4, out of plane, as a range.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.assistant.application.pipeline_layers import layer_series
from src.gimap.shared.layer_orders import find_orders

EXTERNAL = Path(__file__).parent / "data" / "external"
Q1 = 0.31
PUBLIC_Q = [0.2212, 0.4249, 0.6348, 0.8638, 1.3149, 1.5673, 1.8200, 2.5811, 2.7053]
PUBLIC_ERR = [0.0008, 0.0003, 0.0007, 0.0012, 0.0011, 0.0076, 0.0025, 0.0004, 0.0010]
"""Peaks of the public Xeuss PbTe frame (rounded): four along the normal, then in-plane and other peaks."""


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
    assert "Layer period: D between 2.84 and 2.97 nm" in pipeline_markdown(report)
    row, = [row for row in giwaxs_rows(report) if row.name == "Layer period"]
    assert row.mark == CHECK and row.value.startswith("2.84–2.97 nm · orders 1–4 · out of plane")
