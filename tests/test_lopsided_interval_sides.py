"""A Predict value far from the middle of its 68 % interval (the interval is extended to include the least-squares
value, which can then be one end of it) gives the interval's two sides in the ± column, + and −, not half its width,
which reads as an error the same on both sides (5.56 ± 0.52 for [5.56, 6.59]). Invented solutions."""

from __future__ import annotations

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.fitting.presentation.single.solution_texts import SIDES_TIP, sides_cell


def test_a_lopsided_interval_gives_both_sides_and_a_centred_one_none():
    text, tip = sides_cell(5.56, (5.56, 5.56, 5.56, 6.59, 5.0, 7.0, 0.3), {})
    assert text == "+1.03 / −0.00" and "[5.56, 6.59]" in tip
    assert sides_cell(6.0, (6.0, 6.0, 5.6, 6.5, 5.0, 7.0, 0.3), {}) is None  # (0.4 against 0.5: ± half the width)
    assert sides_cell(6.0, None, {"low68": 5.9, "high68": 7.0})[0] == "+1.00 / −0.10"  # (sampled interval)
    assert sides_cell(6.0, (6.0, 6.0, None, None, None, None, None), {}) is None
    text, tip = sides_cell(5.0, None, {"low68": 5.5, "high68": 6.5})  # a sampled interval that leaves the value out
    assert text == "+1.50 / −0.00" and "5.0" in tip  # (extended to the value, and the tooltip says so)
    assert translate(SIDES_TIP, "zh")


def test_the_parameters_table_gives_both_sides(tmp_path):
    from src.gimap.features.fitting.domain import fit_model as fm
    from src.gimap.features.fitting.presentation.single.session import Solution
    from tests.test_fit_page import _curve_file, _page

    page = _page()
    try:
        assert page.open_curve(_curve_file(tmp_path))
        model = fm.FitModel((fm.new_component("sphere", radius=5.56, distance=30.0),))
        intervals = (("R_1", (5.56, 5.56, 5.56, 6.59, 5.0, 7.0, None)), ("D_1", (30, 30, 29, 31, 28, 32, None)))
        summary = {"R_1": {"median": 6.28, "low68": 5.8, "high68": 6.59},
                   "D_1": {"median": 30, "low68": 29, "high68": 31}}
        for flags, expected in (((), "+1.03 / −0.00"), (("at_bound:R_1",), "+1.03 / −0.00 ⚠")):
            solution = Solution(model, 1.2, "Predict parameters · sphere (S)", probability=1., flags=flags,
                                intervals=intervals, posterior_summary=summary)
            page.session.solutions = [solution]
            page.session.solutions_selection = page.session.selection()
            page.set_model(model)
            page.render_results()
            cell = page.parameters_table.item(page._row_paths.index((0, "R")), 2)
            assert cell.text() == expected, (flags, cell.text())
            assert "far from the middle of its 68 % interval" in cell.toolTip() or flags, cell.toolTip()
            d_cell = page.parameters_table.item(page._row_paths.index((0, "D")), 2).text()
            assert d_cell.startswith("± ") or flags, d_cell  # (centred; with R at a bound D is not determined)
    finally:
        page.dispose()
