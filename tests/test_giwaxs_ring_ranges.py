"""A GIWAXS ring's orientation as the automatic analysis reports it: f as its systematic range when the measured χ range
leaves it open, a failed pole fit as a missing width (not a point to check), and an undetermined crystal orientation as
a result check with a next step that fits its reason (Physics and Methods 7.7 and 7.11)."""

from __future__ import annotations

from src.gimap.features.assistant.application.pipeline_phases import (
    CRYSTAL_HINT, CRYSTAL_RANDOM_HINT, CRYSTAL_RIVAL_HINT, crystal_hint, orientation_checks_only)
from src.gimap.features.assistant.application.giwaxs_summary import orientation_text
from src.gimap.features.assistant.presentation.guided_glance import CHECK, NONE, OK, PARTIAL, giwaxs_rows
from src.gimap.shared.orientation_notes import coverage_warning, range_ends


def _ring(*, herman=0.14, limits=(0.13, 0.15), reasons=(), coverage=None):
    pole = {"ok": True, "quality_reasons": list(reasons), "fwhm_deg": 12.0, "fwhm_deg_err": 0.5,
            "oriented_fraction": 0.3, "oriented_fraction_err": 0.02, "systematics": {"range": list(limits)}}
    return {"q": 1.0, "herman": herman, "herman_err": 0.003, "weighted_coverage": coverage, "texture": "tilted",
            "pole_figure": pole}


def _row(ring):
    report = {"peaks": [{"q": 1.0, "flags": []}], "peak_search": {"status": "ok"}, "rings": [ring]}
    return next(row for row in giwaxs_rows(report) if row.name.startswith("Ring"))


def test_a_wide_systematic_range_is_the_answer_given_to_two_decimals() -> None:
    assert coverage_warning({"range": [0.13, 0.15]}) == ""  # 0.05 wide or less: f is a value
    assert coverage_warning({"range": [0.0711, 0.157]}) == (
        "f lies between 0.07 and 0.16 (systematic range): the measured χ range does not fix it more closely.")
    crossing = coverage_warning({"range": [-0.031, 0.08]})
    assert crossing.startswith("f lies between −0.03 and 0.08") and crossing.endswith(
        "The range includes 0: a random orientation is not excluded.")
    assert range_ends((-0.001, 0.0888)) == ("0.00", "0.09")  # never “−0.00”


def test_each_ring_row_is_marked_by_how_much_of_its_answer_is_given() -> None:
    row = _row(_ring())
    assert row.mark == OK
    assert row.value == "f = 0.1400 ± 0.0030 · orientation FWHM 12.00 ± 0.50° · 30.0 ± 2.0 % of the ring oriented"
    normal = _ring()
    normal["pole_figure"]["chi0_deg"] = 0.0
    assert _row(normal).value.endswith("30.0 ± 2.0 % of the ring with these planes parallel to the substrate")
    normal["pole_figure"]["chi0_deg"] = 88.0
    assert _row(normal).value.endswith("30.0 ± 2.0 % of the ring with these planes perpendicular to the substrate")
    normal["pole_figure"].update(chi0_deg=55.02, chi0_deg_err=0.31)
    assert _row(normal).value.endswith("30.0 ± 2.0 % of the ring with these planes tilted 55.02 ± 0.31° from the "
                                       "substrate")
    row = _row(_ring(limits=(0.0711, 0.157)))
    assert row.mark == PARTIAL and row.value.startswith("f between 0.07 and 0.16 · orientation FWHM 12.00")
    row = _row(_ring(reasons=["reduced χ² exceeds 5"]))
    assert row.mark == PARTIAL and row.value == "f = 0.1400 ± 0.0030 — width not determined (reduced χ² exceeds 5)"
    assert "f stands without the pole fit" in row.tip and "Phases ▸ Pole Figure" in row.tip
    row = _row(_ring(herman=None, coverage=0.6, reasons=["reduced χ² exceeds 5"]))
    assert row.mark == CHECK and row.value.startswith("f not determined: 60 % of the χ range measured")
    # Too little measured for one value, but the range is known (Pole Figure gives it): the range is the answer, as
    # in the window, not "f not determined" beside a window that says "f between 0.05 and 0.33".
    open_ring = _ring(herman=None, coverage=0.77, limits=(0.052, 0.334))
    row = _row(open_ring)
    assert row.mark == PARTIAL and row.value.startswith("f between 0.05 and 0.33 (77 % of the χ range measured)")
    assert orientation_text(open_ring, str) == "f between 0.05 and 0.33 (systematic range)"


def test_a_ring_that_is_not_there_is_an_answer_and_not_a_point_to_check() -> None:
    """No ring above the background (Analyze's test): the row gives rDoC, near 0, and no f or coverage."""
    note = "f not determined: rDoC is not above 3 times its error (no ring above the background in this frame)"
    ring = {"q": 1.0, "herman": None, "weighted_coverage": 0.98, "texture": "", "reason": note,
            "pole_figure": {"ok": False, "quality_reasons": [], "ring_not_determined": note,
                            "relative_crystallinity": {"measured": 0.002, "measured_err": 0.004, "filled": None}}}
    row = _row(ring)
    assert row.mark == NONE and row.value == "No ring above the background · rDoC = 0.0020 ± 0.0040"
    assert note in row.tip and "%" not in row.value
    assert orientation_text(ring, str) == "no ring above the background"
    # Far below zero (the walkthrough's −2.935 ± 0.017 at a low-q peak): no absent ring does that. The row is a point to
    # check that says what to do, not the answer "no ring".
    from src.gimap.shared.orientation_notes import NO_RING_BELOW

    below = {**ring, "reason": NO_RING_BELOW, "pole_figure": {
        **ring["pole_figure"], "ring_not_determined": NO_RING_BELOW,
        "relative_crystallinity": {"measured": -2.935, "measured_err": 0.017, "filled": None}}}
    row = _row(below)
    assert row.mark == CHECK and row.value == "Background beside the ring above it"  # (no bare negative rDoC)
    assert "no ring above the background" not in row.tip and "-2.935 ± 0.017" in row.tip
    assert orientation_text(below, str) == "background beside the ring above it"
    from src.gimap.shared.orientation_notes import crystallinity_text

    said = crystallinity_text(below["pole_figure"]["relative_crystallinity"])
    assert "lies above its q band" in said and "Phases ▸ Pole Figure" in said
    assert "no ring is at this q" in crystallinity_text({"measured": -0.01, "measured_err": 0.02})  # (barely below)


def test_an_undetermined_crystal_orientation_says_what_to_do_by_its_reason() -> None:
    assert crystal_hint(["joint or ring reduced χ² exceeds 5"]) == CRYSTAL_HINT
    assert crystal_hint(["the isotropic model has the lowest BIC"]) == CRYSTAL_RANDOM_HINT
    assert crystal_hint(["the competing orientation is within 6 BIC units or unavailable"]) == CRYSTAL_RIVAL_HINT
    assert crystal_hint(["fit parameters are not identifiable"]).startswith("Inspect the assigned rings")


def test_an_undetermined_crystal_orientation_qualifies_a_completed_run() -> None:
    point = {"item": "crystal orientation", "why": "MAPbI3: joint or ring reduced χ² exceeds 5", "option": None,
             "hint": CRYSTAL_HINT}
    refraction = {"item": "refraction", "why": "…", "option": "critical_angle_deg", "hint": "…"}
    assert orientation_checks_only({"ok": True, "needs_attention": [point, refraction]})
    assert not orientation_checks_only({"ok": True, "needs_attention": [point, {**refraction, "item": "X-ray energy"}]})


def test_a_partly_measured_ring_heads_with_its_range_of_f_not_an_undetermined_orientation() -> None:
    """Results give f between … for it; the line above its details says the same, and that the width and oriented
    share beside it are this ring's (they are not contradicted by “orientation not determined”)."""
    from src.gimap.features.assistant.presentation.guided_text import ring_summary

    reason = "Only 77% of the orientation range Hermans f weighs (sin χ) is measured at this q (|χ| 4–75°)."
    ring = dict(_ring(herman=None, limits=(0.05, 0.33), coverage=0.77), reason=reason, missing=[[0.0, 4.0]])
    text, _detail = ring_summary(ring)
    assert text.startswith("Ring q ≈ 1 Å⁻¹: f between 0.05 and 0.33 — only 77% of the χ range Hermans f weighs is "
                           "measured (missing wedge below 4°).")
    assert "orientation not determined" not in text



def test_the_partly_measured_ring_texts_have_their_chinese():
    from src.gimap.app.presentation.i18n import translate
    from src.gimap.features.assistant.presentation import guided_tables

    for text in (guided_tables.RING_PART, guided_tables.RING_PART_GAPS):
        zh = translate(text, "zh")
        assert zh not in ("", text) and set(_fields(zh)) == set(_fields(text))


def _fields(template):
    import string

    return [name for _, name, _, _ in string.Formatter().parse(template) if name]
