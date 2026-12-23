"""A phase given that matches no peak at its own cell is tested at one common scale of every d (Physics and Methods
7.10, eq. 7.42g–h): a wrong distance or wavelength, or a lattice changed by that factor, keeps it from matching.

- an fcc phase whose rings all lie 6.5 % lower in q is found at that factor, with its hkl, and its chance corrected
  for the factors searched (reported below p_K = 0.1); the same rings within 1.5 % of their place are left to
  the assignment;
- a phase whose strong ring has no peak at the factor, or that matches fewer than three peaks, is not reported;
- on the public Xeuss PbTe frame with the bulk rock-salt CIF, the run says that PbTe matches 111, 200 and 220 if
  every d is about 7 % larger, in Needs attention, the report and the Phases row of Results.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.gimap.features.analyze.domain.crystal.common_scale import NEAR_ONE, common_scale
from src.gimap.features.analyze.domain.crystal.phase_ranking import MeasuredPeak, Ring

EXTERNAL = Path(__file__).parent / "data" / "external"
A = 6.0
FCC = [(hkl, math.sqrt(sum(i * i for i in hkl)), weight) for hkl, weight in
       (((1, 1, 1), 8.0), ((2, 0, 0), 10.0), ((2, 2, 0), 6.0), ((3, 1, 1), 3.0), ((2, 2, 2), 2.0))]


def _rings(drop=()):
    return [Ring(2 * math.pi * norm / A, weight * 1000 * (2 * math.pi * norm / A) ** 2, "".join(map(str, hkl)))
            for hkl, norm, weight in FCC if hkl not in drop]


def _peaks(factor, rings=None, extra=()):
    rings = rings or _rings()
    found = [MeasuredPeak(ring.q * factor, 2e-4, 0.02, 10.0) for ring in rings if ring.q * factor < 3.0]
    return found + [MeasuredPeak(q, 2e-4, 0.02, 10.0) for q in extra]


def test_rings_all_lower_by_one_factor_are_found_at_that_factor_with_their_hkl():
    match = common_scale(_peaks(0.935, extra=(0.31, 0.62)), _rings(), (0.2, 3.0))
    assert match.found and match.factor == pytest.approx(0.935, abs=1e-6)
    assert match.relative_d == pytest.approx(1 / 0.935 - 1)
    assert match.labels == ("111", "200", "220") and len(match.explained) == 3  # (311 and 222 lie beyond 3 Å⁻¹)
    assert match.corrected_p == pytest.approx(1 - (1 - match.chance_p) ** match.trials)
    assert match.trials > 1 and match.corrected_p < 0.05
    near = common_scale(_peaks(1 - NEAR_ONE / 2), _rings(), (0.2, 3.0))
    assert near is None or not near.found  # (within 1.5 %: the assignment's own windows decide)


def test_a_strong_ring_without_a_peak_or_too_few_peaks_is_not_reported():
    missing = _peaks(0.935, rings=_rings(drop=((2, 0, 0),)))  # the strongest ring, 200, has no peak
    match = common_scale(missing, _rings(), (0.2, 3.0))
    assert not match.found and "200" in match.strong_missing
    two = [MeasuredPeak(ring.q * 0.935, 2e-4, 0.02, 10.0) for ring in _rings()[:2]]
    assert not common_scale(two, _rings()[:2], (0.2, 3.0)).found
    assert common_scale([], _rings(), (0.2, 3.0)) is None


def test_the_public_xeuss_pbte_frame_says_the_rock_salt_rings_match_if_every_d_is_about_7_percent_larger(tmp_path):
    """The shipped Xeuss geometry puts PbTe's 111, 200 and 220 6–7 % low in q (the data's README): the run names the
    common scale instead of only "no phase matched", and says to check the geometry first."""
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.features.assistant.application import PipelineOptions
    from src.gimap.features.assistant.application.pipeline_assignment import assignment_lines
    from src.gimap.features.assistant.presentation.guided_glance import giwaxs_rows

    info = json.loads((EXTERNAL / "manifest.json").read_text("utf-8"))["giwaxs_xeuss_pbte"]
    frame = EXTERNAL / info["frame"]
    options = PipelineOptions(technique="giwaxs", calibration=str(EXTERNAL / info["poni"]),
                              incidence_deg=info["incidence_deg"],
                              phases=(str(frame.parent / "PbTe_bulk_reference.cif"),))
    session = open_headless_session(frame, saved_profiles=False, out_dir=tmp_path)
    try:
        session.apply_mask(EXTERNAL / info["mask"])
        report = session.run_pipeline(options)
    finally:
        session.close()
    assert not any(row.get("assigned") for row in report["phase_assignment"]["assignments"])
    geometry, = [entry for entry in report["decisions"] if entry["what"] == "geometry"]
    assert "; the file's own comments: Calibration done on" in geometry["why"] and "Calibrant: AgBh" in geometry["why"]
    match, = report["phase_scale"]
    assert match["hkl"] == ["111", "200", "220"] and 0.06 < match["relative_d"] < 0.08
    assert match["corrected_probability"] < 0.1  # (broad peaks: three matches are a pointer, not proof)
    point, = [item for item in report["needs_attention"] if item["item"] == "phase scale"]
    assert "explains no peak at its own cell, but 3 peaks (111, 200, 220" in point["why"]
    assert "% larger: an error of the sample–detector distance or the wavelength" in point["why"]
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.presentation.guided_words import words

    apply_language("zh")
    try:
        assert words(point["why"]).startswith("PbTe (bulk rock salt) 按自己的晶胞能解释的峰：没有；但它的每个 d 都大 ")
    finally:
        apply_language("en")
    assert "Distance from a known peak" in point["hint"]
    assert any("at one common scale of every d (+" in line for line in assignment_lines(report))
    from src.gimap.features.analyze.application.indexing import phase_from_cif
    from src.gimap.features.analyze.application.phase_ranking import scale_matches
    from src.gimap.features.analyze.domain.crystal.phase_library import LIBRARY

    rows = [{"q": peak["q"], "q_err": (peak.get("fit") or {}).get("q_err"), "fwhm": peak["fwhm"]}
            for peak in report["peaks"]]
    q_range = report["peak_search"]["q_range"]
    assert [match["phase"] for match in scale_matches(rows, [phase_from_cif(entry.source) for entry in LIBRARY],
                                                      q_range)] == []  # (no common phase passes on these peaks)
    phases = [row for row in giwaxs_rows(report) if row.name == "Phases"]
    assert phases[0].value.startswith("None at its own cell; ")
    assert "% larger: check the distance first" in phases[0].value


def test_the_matcher_pairs_each_peak_with_its_nearest_ring_in_any_order() -> None:
    """``_matches`` (sorted search) gives what the nearest-ring loop gave, also for rings not in order."""
    import numpy as np

    from src.gimap.features.analyze.domain.crystal.common_scale import _matches

    rings = np.array([2.0, 1.0, 1.52, 3.0])
    peaks = np.array([0.5, 1.03, 1.49, 2.9, 3.2])
    windows = np.array([0.1, 0.05, 0.05, 0.05, 0.25])
    looped = [(i, int(np.argmin(np.abs(rings - v)))) for i, v in enumerate(peaks)
              if np.min(np.abs(rings - v)) <= windows[i]]
    assert _matches(peaks, windows, rings) == looped == [(1, 1), (2, 2), (4, 3)]


def test_a_phase_indexed_with_a_cell_edited_from_its_cif_is_a_point_to_check():
    """A trial cell 7 % larger than the CIF's that indexes the peaks hides the common scale of d: the run lists it
    under To check with the change and the geometry check, and says it in Chinese too."""
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.application.pipeline_phases import EDITED_CELL, edited_cell_changes
    from src.gimap.features.assistant.presentation.guided_words import words

    phase = {"name": "Rock salt (invented)", "cell": [6.91, 6.91, 6.91, 90, 90, 90],
             "reference_cell": [6.462, 6.462, 6.462, 90, 90, 90]}
    assert edited_cell_changes(phase) == "a = b = c 6.462 → 6.91 Å (+6.9 %)"
    assert edited_cell_changes(dict(phase, cell=phase["reference_cell"])) == ""
    text = EDITED_CELL.format(phase=phase["name"], changes=edited_cell_changes(phase), n=2)
    apply_language("zh")
    try:
        assert words(text).startswith("Rock salt (invented) 的晶胞改自其 CIF（a = b = c 6.462 → 6.91 Å (+6.9 %)）")
    finally:
        apply_language("en")


def test_the_phases_row_of_an_edited_cell_is_to_check():
    """Both peaks indexed by a phase with an edited cell: the Phases row is not a tick, it points to To check."""
    from src.gimap.features.assistant.presentation.guided_glance import CHECK, EDITED_CELL, giwaxs_rows

    peaks = [{"q": 1.68, "phase": "Rock salt (invented), cell edited: a = 6.91 Å", "hkl": "111"},
             {"q": 1.94, "phase": "Rock salt (invented), cell edited: a = 6.91 Å", "hkl": "200"}]
    report = {"peaks": peaks, "needs_attention": [{"item": "edited cell", "why": "", "option": None, "hint": ""}]}
    row = next(row for row in giwaxs_rows(report) if row.name == "Phases")
    assert row.mark == CHECK and row.value.endswith(EDITED_CELL) and "distance or the wavelength" in row.tip
    report["needs_attention"] = []
    assert next(row for row in giwaxs_rows(report) if row.name == "Phases").mark != CHECK

