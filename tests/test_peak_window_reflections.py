"""Fit Peaks in a Window names the reflection of the phases shown each fitted peak lies on (invented cells).

A cubic cell of a = 6 Å has its (100), (110) and (111) rings at q = 2π/6 · (1, √2, √3) = 1.0472, 1.4810 and
1.8138 Å⁻¹.
A peak is assigned to the nearest ring within δ = max(3σ(q), FWHM/2), the rule of Run Automatic Analysis, with the
FWHM as observed (its own and the footprint's).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.indexing import IndexingSettings, PhaseSpec, phase_overlay
from src.gimap.features.analyze.application.window_reflections import (
    BY_Q_ONLY,
    LABEL_GAP,
    WIDE_NOT_INDEXED,
    MAX_LABELS,
    assign_window,
    assigned_reflections,
    reflection_cell,
    reflection_comments,
    reflection_lines,
    under_peak,
)
from src.gimap.features.analyze.domain.peak_window import AS_WIDE, NOT_SIGNIFICANT
from tests.test_peak_window_dialog import _app, _fit, _ring_window, page  # noqa: F401  (the fixture)

Q100, Q110 = 2 * math.pi / 6.0, 2 * math.pi * math.sqrt(2) / 6.0


def _overlay(name="A", cell=(6.0, 6.0, 6.0, 90.0, 90.0, 90.0), q_max=2.6, **spec):
    return phase_overlay(PhaseSpec(name, cell, orientation="powder", **spec), IndexingSettings(q_max=q_max), None)


def _row(number, q, *, q_err=0.0005, fwhm=0.01, broadening=0.0, note=""):
    return SimpleNamespace(number=number, q=q, q_err=q_err, fwhm=fwhm, broadening=broadening, note=note)


def test_lines_inside_the_window_and_labels_that_do_not_crowd():
    lines = reflection_lines([_overlay()], (0.9, 1.9))
    assert [line.label for line in lines] == ["100", "110", "111"] and all(line.labelled for line in lines)
    assert not any(line.labelled for line in reflection_lines([_overlay()], (0.9, 1.9), labels=False))
    crowded = reflection_lines([_overlay("L", (12.1, 13.3, 17.9, 90.0, 90.0, 90.0), q_max=2.0)], (1.0, 2.0))
    named = [line for line in crowded if line.labelled]
    assert len(crowded) > 30 and 0 < len(named) <= MAX_LABELS
    gaps = np.diff(sorted(line.q for line in named))
    assert np.all(gaps >= LABEL_GAP * 1.0 - 1e-12)
    strongest = max(crowded, key=lambda line: line.relative)
    assert strongest.labelled and strongest.relative == pytest.approx(1.0)


def test_each_peak_gets_the_nearest_reflection_within_delta():
    rows = [_row(1, Q100 + 0.001), _row(2, Q110 + 0.05), _row(3, 1.30, note=NOT_SIGNIFICANT),
            _row(4, Q110 + 0.008, fwhm=0.002, broadening=0.02)]  # observed FWHM 0.0201: δ = 0.010
    found = assign_window(rows, [_overlay()])
    first, second, third, fourth = found["peaks"]
    assert first["assigned"] and first["hkl"] == "100" and first["delta_q"] == pytest.approx(0.001)
    assert first["tolerance"] == pytest.approx(0.005) and reflection_cell(first) == "A (100)"
    assert not second["assigned"] and reflection_cell(second) == "—"
    assert third is None and reflection_cell(third) == ""
    assert fourth["assigned"] and fourth["hkl"] == "110" and fourth["tolerance"] == pytest.approx(0.01005, rel=1e-3)
    assert found["rule"] == "nearest reflection within max(3 σ(q0), FWHM/2)" and found["matched_by"] == "|q|"
    lines = reflection_comments(found)
    assert lines[0].startswith("reflections of the phases shown (A): nearest reflection within")
    assert "peak 1: A (100), q - q_hkl = +0.0010 1/A, delta = 0.0050 1/A" in lines
    assert "peak 2: no reflection within delta = 0.0050 1/A" in lines
    assert "peak 3: not significant, not assigned" in lines
    no_error = assign_window([_row(1, Q100 + 0.004, q_err=None)], [_overlay()])["peaks"][0]
    assert no_error["assigned"] and no_error["tolerance"] == pytest.approx(0.005)  # δ = FWHM/2 without σ(q)


def test_a_peak_too_wide_to_name_one_reflection_is_not_indexed():
    """A weak order fitted 0.3 Å⁻¹ wide would reach a ring 10 % away within FWHM/2; at its width limit likewise."""
    rows = [_row(1, Q100 * 1.1, fwhm=0.3), _row(2, Q110, fwhm=0.01, note=AS_WIDE), _row(3, Q110, fwhm=0.2)]
    found = assign_window(rows, [_overlay()])["peaks"]
    assert [record["not_indexed"] for record in found[:2]] == [WIDE_NOT_INDEXED] * 2
    assert not found[0]["assigned"] and reflection_cell(found[0]) == "—" and under_peak(found[0]) == 0
    assert found[2]["assigned"] and found[2]["hkl"] == "110"  # (0.2 < 15 % of 1.48 Å⁻¹)
    assert reflection_comments(assign_window(rows, [_overlay()]))[1] == "peak 1: " + WIDE_NOT_INDEXED
    assert assigned_reflections(assign_window(rows, [_overlay()])) == (("A", "110"),)


def test_several_reflections_within_delta_tentative_phases_and_sectors():
    other = _overlay("B", (6.02, 6.02, 6.02, 90.0, 90.0, 90.0))  # its (100) 0.0035 Å⁻¹ below A's
    found = assign_window([_row(1, Q100 - 0.001)], [_overlay(), other], sector=True)
    record = found["peaks"][0]
    assert record["phase"] == "A" and [item["phase"] for item in record["alternatives"]] == ["B"]
    assert reflection_cell(record) == "A (100) (+1)" and record["ambiguous"]
    assert found["matched_by"] == BY_Q_ONLY and "also within delta: B (100)" in reflection_comments(found)[1]
    loose = assign_window([_row(1, Q100)], [_overlay("P", symmetry="none", q_max=1.2)])
    assert loose["peaks"][0]["tentative"] and reflection_cell(loose["peaks"][0]) == "P (100) ?"
    assert "tentative (the phase gives positions only)" in reflection_comments(loose)[1]


def test_two_reflections_of_one_phase_within_delta_keep_one_name_whichever_is_nearer():
    """A walkthrough saw one peak named 002/110 by Run Automatic Analysis, (110) (+1) in Fit Peaks and (002) once αc
    moved q: the cell joins the hkl of the same phase within δ by q_hkl, as the automatic table and the plot do."""
    tetragonal = _overlay("T", (6.0, 6.0, 6.06, 90.0, 90.0, 90.0))
    lines = [line for line in reflection_lines([tetragonal], (0.9, 1.2), labels=False)]
    q001, q100 = sorted(line.q for line in lines)[:2]
    cells = {reflection_cell(assign_window([_row(1, q, fwhm=0.03)], [tetragonal])["peaks"][0])
             for q in (q001 + 1e-4, q100 - 1e-4)}
    assert cells == {"T (001/100)"}  # the same name on either side of the midpoint
    other = _overlay("B", (6.03, 6.03, 6.03, 90.0, 90.0, 90.0))
    both = assign_window([_row(1, q001 + 1e-4, fwhm=0.03)], [tetragonal, other])["peaks"][0]
    assert reflection_cell(both) == "T (001/100) (+1)"  # (+n) counts the other phases only


def test_after_a_fit_the_assigned_reflections_are_labelled_first():
    """Two rings 0.0035 Å⁻¹ apart get one label: the one a fitted peak was assigned to, not the other."""
    overlays = [_overlay(), _overlay("B", (6.02, 6.02, 6.02, 90.0, 90.0, 90.0))]
    before = {(line.phase, line.label) for line in reflection_lines(overlays, (0.9, 1.9)) if line.labelled}
    assert ("B", "100") in before and ("A", "100") not in before  # equal strength: the lower q first
    found = assign_window([_row(1, Q100 - 0.0005)], overlays)
    assert assigned_reflections(found) == (("A", "100"),)
    after = {(line.phase, line.label) for line in reflection_lines(overlays, (0.9, 1.9),
                                                                    assigned=assigned_reflections(found))
             if line.labelled}
    assert ("A", "100") in after and ("B", "100") not in after
    assert assigned_reflections({}) == ()


def test_a_reflection_under_the_peak_is_said_with_the_size():
    from src.gimap.features.analyze.presentation.peak_window_reflections import under_peak_note

    overlays = [_overlay(), _overlay("B", (6.02, 6.02, 6.02, 90.0, 90.0, 90.0))]  # B (100) 0.0035 Å⁻¹ below A's
    found = assign_window([_row(1, Q100 - 0.001, fwhm=0.01)], overlays)  # B (100) 0.0025 from it, FWHM/2 = 0.005
    assert under_peak(found["peaks"][0]) == 1
    assert "1 of them within FWHM/2 (under the peak: L may be too small)" in reflection_comments(found)[1]
    narrow = assign_window([_row(1, Q100 - 0.001, q_err=0.002, fwhm=0.004)], overlays)  # δ = 3σ = 0.006 > FWHM/2
    assert narrow["peaks"][0]["alternatives"] and under_peak(narrow["peaks"][0]) == 0
    assert under_peak(None) == 0 and under_peak({"assigned": False}) == 0
    assert under_peak_note(0) == "" and "Another reflection" in under_peak_note(1)
    assert under_peak_note(3).startswith("3 more reflections") and "L may be too small" in under_peak_note(3)


def test_only_a_chi_sector_is_matched_by_q_only():
    from src.gimap.features.analyze.application.peak_window import window_curves
    from src.gimap.features.analyze.domain import GIWAXS, TRANSMISSION

    def curve(key, region):
        return SimpleNamespace(key=key, title=key, x=np.linspace(0.5, 2.0, 50), intensity=np.ones(50), sigma=None,
                               x_label="q (Å⁻¹)", is_empty=False, region=region)

    for kind, full in ((TRANSMISSION, {"sector": "full", "chi_deg": (-180.0, 180.0)}), (GIWAXS, {"sector": "full"})):
        reduction = SimpleNamespace(kind=kind, curves=[curve("full", full), curve("oop", {"chi_deg": (-10.0, 10.0)})])
        analysis = SimpleNamespace(reduction=reduction, path="frame.tif", frame_index=0, frame_count=1, geometry=None)
        assert [item.sector for item in window_curves(analysis)] == [False, True], kind


def test_no_phase_and_cuts_along_qy_get_nothing():
    assert assign_window([_row(1, Q100)], []) == {} and reflection_comments({}) == []
    assert assign_window([_row(1, Q100)], [_overlay()], lateral=True) == {}
    hidden = phase_overlay(PhaseSpec("A", (6.0, 6.0, 6.0, 90.0, 90.0, 90.0), orientation="powder", visible=False),
                           IndexingSettings(q_max=2.0), None)
    assert assign_window([_row(1, Q100)], [hidden]) == {} and reflection_lines([hidden], (0.9, 1.9)) == ()


def test_the_dialog_draws_the_lines_and_fills_the_column(page, tmp_path: Path, monkeypatch) -> None:
    from PyQt5.QtWidgets import QFileDialog

    from src.gimap.features.analyze.presentation.views.peak_window_view import REFLECTION_COLUMN

    page.fit_peaks_button.click()
    dialog = page._peak_window_dialog
    low, high = _ring_window(dialog)
    dialog.low_spin.setValue(low)
    dialog.high_spin.setValue(high)
    dialog.find_peaks()
    dialog.set_seeds(dialog._seeds[:1])
    assert dialog._reflection_lines == [] and dialog.peak_table.isColumnHidden(REFLECTION_COLUMN)
    _fit(page, dialog)
    top = dialog._result.rows[0].q
    page.indexing.add(PhaseSpec("cubic", (2 * math.pi / top,) * 3 + (90.0, 90.0, 90.0), orientation="powder"))
    page.indexing_changed()
    _app().processEvents()
    assert len(dialog._reflection_lines) >= 1
    assert not dialog.peak_table.isColumnHidden(REFLECTION_COLUMN)
    cell = dialog.peak_table.item(0, REFLECTION_COLUMN)
    assert cell.text() == "cubic (100)" and "δ =" in cell.toolTip()
    assert dialog.peak_table.item(0, REFLECTION_COLUMN + 1) is not None  # the Note column after it

    target = tmp_path / "out" / "film_peaks.csv"
    target.parent.mkdir()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args, **_kw: (str(target), ""))
    dialog.save_table()
    text = target.read_text(encoding="utf-8")
    assert "# peak 1: cubic (100), q - q_hkl = " in text
    assert text.splitlines()[[line.startswith("#") for line in text.splitlines()].index(False)].count(",") == 16
    record = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["reflections"]["peaks"][0]["hkl"] == "100"

    # A second phase whose (100) lies under the peak (a tenth of its FWHM away): said beside L and in the note.
    row = dialog._result.rows[0]
    shifted = top + 0.1 * row.fwhm
    page.indexing.add(PhaseSpec("near", (2 * math.pi / shifted,) * 3 + (90.0, 90.0, 90.0), orientation="powder"))
    page.indexing_changed()
    _app().processEvents()
    assert dialog.peak_table.item(0, REFLECTION_COLUMN).text().endswith("(+1)")
    assert row.size_nm is not None
    assert "L may be too small" in dialog.peak_table.item(0, 5).toolTip()
    assert "L may be too small" in dialog.peak_table.item(0, REFLECTION_COLUMN + 1).text()
    labelled = [line for line in dialog._phase_lines() if line.labelled]
    assert ("cubic", "100") in {(line.phase, line.label) for line in labelled}  # the assigned one keeps its label
    page.indexing.replace(1, visible=False)
    page.indexing_changed()

    page.indexing.replace(0, visible=False)
    page.indexing_changed()
    assert dialog._reflection_lines == [] and dialog.peak_table.isColumnHidden(REFLECTION_COLUMN)
    assert dialog._result.reflections == {}
    assert "areas are not the phases' amounts" not in dialog.details_label.text()

    # Peaks of two phases side by side: their areas are said not to be the phases' amounts.
    page.indexing.replace(0, visible=True)
    page.indexing.replace(1, visible=True)
    page.indexing_changed()
    _app().processEvents()
    from dataclasses import replace

    two = dict(dialog._result.reflections)
    first = dict(two["peaks"][0])
    two["peaks"] = [first, {**first, "phase": "near", "peak": 2}]
    dialog._result = replace(dialog._result, reflections=two)
    dialog._show_result()
    assert "Peaks of 2 phases: their areas are not the phases' amounts" in dialog.details_label.text()
