"""A beam tail whose shoulder lies beyond the first fitted point is flat there: it takes up scattering of the
sample (the spread of sizes in the decoupling approximation, large clusters) instead of a beam's wing, and a fit can
then look good with wrong particle values. Results and the report say so. Invented islands, as BornAgain computes
them in DA (``test_fit_coupling_choice``)."""

from __future__ import annotations

import math

import numpy as np

from src.gimap.features.fitting.application.fit_quality import with_coupling
from src.gimap.features.fitting.application.fit_report import report
from src.gimap.features.fitting.domain import beam_tail
from src.gimap.features.fitting.domain import fit_engine as fe
from src.gimap.features.fitting.domain.fit_model import evaluate
from tests.test_fit_coupling_choice import _islands


def _with_tail(model, amplitude: float, width: float):
    return model.with_values({("globals", "res_amplitude"): amplitude, ("globals", "res_width"): width,
                              ("globals", "res_exponent"): 3.0})


def test_only_a_tail_wider_than_the_first_point_with_a_real_share_is_said() -> None:
    islands = _islands("da").with_values({(0, "R"): 4.0, (0, "D"): 14.0})
    top = float(evaluate(islands, np.array([0.08]))[0]) / float(islands.globals["k"].value)
    assert math.isnan(beam_tail.tail_reach(islands, 0.04))  # no tail
    assert math.isnan(beam_tail.tail_reach(_with_tail(islands, 5 * top, 0.04), 0.04))  # a wing from the first point
    assert math.isnan(beam_tail.tail_reach(_with_tail(islands, 0.01 * top, 0.3), 0.04))  # wide, but a few per cent
    share = beam_tail.tail_reach(_with_tail(islands, top, 0.3), 0.04)
    assert 0.3 < share < 0.7  # about half of the model at 2 q_min


def test_a_tail_that_took_up_the_spread_of_sizes_is_named_in_the_report() -> None:
    truth = _islands("da").with_values({(0, "R"): 4.0, (0, "D"): 14.0})
    q = np.linspace(0.04, 2.0, 300)
    clean = evaluate(truth, q)
    counts = np.random.default_rng(3).poisson(clean / clean.max() * 1e5).astype(float)
    data = fe.FitData.prepare(q, counts, np.sqrt(np.maximum(counts, 1)))
    start = beam_tail.tied_to_curve(with_coupling(truth, "lma").with_values({(0, "R"): 4.4, (0, "aspect"): 0.6}),
                                    data, with_start=True)
    lma = fe.fit(start, data)  # the wrong coupling: the free tail takes up DA's term at low q
    share = beam_tail.tail_reach(lma.model, 0.04)
    assert lma.chi2_reduced < 2 and share > 0.3 and lma.model.globals["res_width"].value > 0.1
    text = report(lma.model, data, None, side="mean", q_range=(0.04, 2.0), result=lma)
    assert "The beam tail is wider than the first point" in text and "first point 0.04 nm⁻¹" in text
    da = fe.fit(beam_tail.tied_to_curve(truth.with_values({(0, "R"): 4.4, (0, "aspect"): 0.6}), data,
                                        with_start=True), data)
    assert math.isnan(beam_tail.tail_reach(da.model, 0.04))  # the right coupling needs no tail


def test_the_results_step_says_it_for_a_curve_that_starts_at_the_shoulder(tmp_path) -> None:
    from tests.test_fit_page import _page, _wait

    truth = _islands("da").with_values({(0, "R"): 4.0, (0, "D"): 14.0})
    q = np.linspace(0.04, 2.0, 300)  # nm⁻¹; the file in Å⁻¹, as Analyze writes it
    clean = evaluate(truth, q)
    counts = np.random.default_rng(3).poisson(clean / clean.max() * 1e5).astype(float)
    path = tmp_path / "islands_fit_input.dat"
    np.savetxt(path, np.column_stack([q / 10.0, counts, np.sqrt(np.maximum(counts, 1.0))]))
    page = _page()
    try:
        assert page.open_curve(path)
        page.set_model(with_coupling(truth, "lma").with_values({(0, "R"): 4.4, (0, "aspect"): 0.6}))
        page.run_fit("local")
        _wait(page)
        assert page.session.model.globals["res_width"].value > 0.1
        assert "⚠ The beam tail is wider than the first point" in page.warnings_label.text()
    finally:
        page.dispose()
