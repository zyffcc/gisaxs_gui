"""Phases ▸ Rank Phases…: candidate phases ranked by how well their powder rings explain the peaks of I(q).

- the merit is the explained share of the peak area times the seen share of the phase's powder intensity; a phase
  whose explained peaks rings at random would match with probability above 0.05 is marked (also for broad peaks a
  phase with few rings is not), strong rings without a peak are named, and a phase known only by positions gets no
  invented intensities;
- the CIFs of a folder and its subfolders are read (unreadable ones listed last with the reason; beyond the cap the
  count is reported), the common phases are added on request, and the peaks the listed phases explain can be left out
  (which phase is missing);
- in the Phases window the ranking runs on the task runner, fills its table, Add Selected adds a phase once, Save
  writes the table and its record, and the texts follow the language.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtWidgets import QFileDialog

from src.gimap.features.analyze.application import phase_ranking
from src.gimap.features.analyze.application.phase_ranking import (
    FramePeaks, candidate_sources, rank_phases, unexplained,
)
from src.gimap.features.analyze.application.indexing import phase_from_cif
from src.gimap.features.analyze.domain.crystal.phase_ranking import (
    MeasuredPeak, Ring, ranked, score_phase, tail_probability,
)
from tests.test_crystal_indexing import MAPI_CIF, PBI2_CIF

P08_PEAKS = tuple(MeasuredPeak(q, 3e-4, fwhm, area) for q, fwhm, area in (
    (0.452, 0.02, 1.0), (0.8989, 0.012, 3.0), (0.9972, 0.014, 10.0), (1.4091, 0.016, 6.0), (1.9902, 0.02, 3.0),
    (2.2255, 0.022, 4.0)))
"""Peaks of I(q) placed like those of the public P08 frame (Physics and Methods 7.10), with invented widths and
areas."""


def test_a_phase_on_every_peak_ranks_above_one_on_a_single_peak_and_many_rings_can_be_chance():
    peaks = [MeasuredPeak(q, 1e-4, 0.01, area) for q, area in ((1.0, 5.0), (1.5, 3.0), (2.0, 2.0))]
    right = [Ring(1.002, 10.0, "100"), Ring(1.498, 8.0, "110"), Ring(2.0, 4.0, "200")]
    partial = [Ring(1.0, 10.0, "100"), Ring(1.73, 20.0, "111")]
    dense = [Ring(0.8 + 0.004 * k, 1.0, str(k)) for k in range(400)]
    scores = [score_phase(peaks, rings, (0.5, 2.5)) for rings in (partial, right, dense)]
    assert ranked(scores)[0] == 1
    assert scores[1].explained == (0, 1, 2) and scores[1].explained_share == pytest.approx(1.0)
    assert scores[1].relative_d == pytest.approx(0.0, abs=2e-3) and not scores[1].coincidence
    assert scores[0].explained_share == pytest.approx(0.5) and scores[0].strong_missing == ("111",)
    assert scores[2].coincidence and scores[2].chance > 2.0 and scores[2].seen_share < 0.05
    assert scores[1].chance_p < 1e-4 and scores[2].chance_p > 0.3
    nothing = score_phase(peaks, [Ring(3.0, 1.0, "300")], (0.5, 2.5))
    assert nothing.seen_share is None and nothing.merit == 0.0 and nothing.rings_in_range == 0
    assert not nothing.coincidence and nothing.chance_p == 1.0
    broad = [MeasuredPeak(q, None, 0.14, 1.0) for q in (1.0, 1.5, 2.0)]  # three rings on three broad peaks
    assert not score_phase(broad, right, (0.5, 2.5)).coincidence
    positions = score_phase(peaks, partial, (0.5, 2.5), intensities=False)
    assert positions.seen_share == pytest.approx(0.5) and positions.strong_missing == () and not positions.intensities
    unweighted = score_phase(peaks, [Ring(1.0, 0.0, "100"), Ring(1.73, 0.0, "111")], (0.5, 2.5), intensities=False)
    assert unweighted.rings_in_range == 2 and unweighted.seen_share == pytest.approx(0.5)


def test_the_chance_of_explaining_as_many_peaks_is_the_poisson_binomial_tail():
    assert tail_probability([0.5, 0.5], 1) == pytest.approx(0.75)
    assert tail_probability([0.5, 0.5], 2) == pytest.approx(0.25)
    assert tail_probability([0.2, 0.3], 0) == 1.0 and tail_probability([0.2], 2) == 0.0
    from math import comb
    assert tail_probability([0.1] * 10, 3) == pytest.approx(sum(comb(10, k) * 0.1 ** k * 0.9 ** (10 - k)
                                                               for k in range(3, 11)))


def test_a_small_p_among_many_phases_ranked_is_marked_as_possibly_chance():
    """p is the chance for one phase; among N_ph phases ranked one reaches it with p_N = 1 − (1 − p)^N_ph (eq. 7.42f).
    A phase at p = 0.015 is no coincidence alone, but among 12 phases (p_N ≈ 0.17) it is, and the cell and the note
    give both numbers."""
    from dataclasses import replace

    from src.gimap.features.analyze.domain.crystal.phase_ranking import PhaseScore
    from src.gimap.features.analyze.presentation.phase_ranking_dialog import _chance_cell, _chance_note

    alone = PhaseScore((0, 1, 2), 0.25, 0.84, 0.21, 0.6, 0.015, (), 0.001, 30)
    among = replace(alone, trials=12)
    assert not alone.coincidence and alone.family_p == pytest.approx(0.015)
    assert among.coincidence and among.family_p == pytest.approx(1 - 0.985 ** 12)
    assert _chance_cell(among) == "≈ 0.6 (p = 0.015; 0.17 among the 12 phases)"
    from dataclasses import replace as _replace

    tiny = _replace(among, chance_p=5e-5, trials=2000)  # (p_N about 0.1: never “p = 5e-05”)
    assert "(p < 0.001 for this phase alone)" in _chance_note(tiny) and "e-0" not in _chance_note(tiny)
    assert _chance_note(among) == ("could be chance: among the 12 phases ranked, one explains as many peaks at random "
                                   "with probability 0.17 (p = 0.015 for this phase alone)")
    assert replace(alone, chance_p=1e-9, trials=2000).family_p == pytest.approx(2e-6, rel=1e-3)  # (no 1 − 1 = 0)


def test_a_folder_of_cifs_and_the_common_phases_are_ranked_and_the_listed_phases_peaks_can_be_left_out(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "MAPbI3.cif").write_text(MAPI_CIF, encoding="utf-8")
    (tmp_path / "sub" / "PbI2.CIF").write_text(PBI2_CIF, encoding="utf-8")
    (tmp_path / "broken.cif").write_text("data_x\n_cell_length_a 5\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not a CIF", encoding="utf-8")
    found = candidate_sources(tmp_path, library=False)
    sources = found.sources
    assert [Path(source).name for source in sources] == ["broken.cif", "MAPbI3.cif", "PbI2.CIF"]
    assert found.cif_total == 3 and not found.truncated
    assert len(candidate_sources(tmp_path, library=True).sources) == 3 + 12
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(phase_ranking, "MAX_FILES", 2)
        capped = candidate_sources(tmp_path, library=False)
    assert len(capped.sources) == 2 and capped.cif_total == 3 and capped.truncated
    frame = FramePeaks(P08_PEAKS, (0.3, 2.6), len(P08_PEAKS))
    results = rank_phases(sources, frame)
    assert results[0].name == "MAPbI3 (tetragonal)" and results[1].name == "PbI2"
    # Each phase after the first is scored again against the peaks the first leaves (0.45 and PbI2 001): as if the
    # first were added and the ranking run again, in the same table.
    assert results[0].given_score is None and results[1].given == "MAPbI3 (tetragonal)"
    assert results[1].given_peaks == 2 and len(results[1].given_score.explained) == 1
    record = phase_ranking.ranking_record(frame, results)
    assert record["phases"][1]["given_first_peaks_left"] == 2 and "given_first" not in record["phases"][0]
    assert results[-1].score is None and results[-1].note_text.startswith("not read: ")
    rest = unexplained(frame, [phase_from_cif(tmp_path / "MAPbI3.cif")])
    assert rest.found == 6 and rest.listed == ("MAPbI3 (tetragonal)",)
    assert [round(peak.q, 2) for peak in rest.peaks] == [0.45, 0.9]  # what MAPbI3 leaves: PbI2 001 and 0.45
    assert rest.all_peaks == P08_PEAKS
    best = rank_phases(sources, rest)[0]
    assert best.name == "PbI2"
    alone = score_phase(rest.peaks, [Ring(0.9972, 1.0, "110")], rest.q_range)
    under = score_phase(rest.peaks, [Ring(0.9972, 1.0, "110")], rest.q_range, seen_peaks=rest.all_peaks)
    assert alone.strong_missing == ("110",) and under.strong_missing == () and under.seen_share == 1.0
    cancelled = iter([None, InterruptedError("Cancelled")])

    def check_cancel():
        error = next(cancelled)
        if error:
            raise error

    with pytest.raises(InterruptedError):
        rank_phases(sources, frame, check_cancel)


def test_rank_phases_in_the_phases_window_adds_the_best_phase_then_ranks_what_it_leaves(tmp_path, monkeypatch):
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.analyze.presentation import phase_ranking_dialog
    from tests.test_analyze_workspace import _context, _done, _page
    from tests.test_review_analyze_run_and_clear import _frames, _profiles

    apply_language("en")
    (tmp_path / "cifs").mkdir()
    (tmp_path / "cifs" / "MAPbI3.cif").write_text(MAPI_CIF, encoding="utf-8")
    (tmp_path / "cifs" / "PbI2.cif").write_text(PBI2_CIF, encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(tmp_path / "cifs"))
    monkeypatch.setattr(phase_ranking_dialog, "frame_peaks", lambda analysis, specs=(): unexplained(
        FramePeaks(P08_PEAKS, (0.3, 2.6), len(P08_PEAKS)), specs))  # (the synthetic frame has one ring)
    paths = _frames(tmp_path, 1)
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(paths[0])])
        _done(page)
        panel = page.open_indexing()
        panel.rank_phases_button.click()
        dialog = panel._ranking_dialog
        assert not dialog.rest_check.isEnabled()  # no phase listed yet
        dialog.folder_picker.browse_button.click()
        assert dialog.folder_picker.path() == str(tmp_path / "cifs")
        dialog.library_check.setChecked(False)
        dialog.rank_button.click()
        page.tasks.wait(60)
        table = dialog.ranking_table
        assert table.rowCount() == 2 and table.item(0, 0).text() == "MAPbI3 (tetragonal)"
        assert table.item(0, 1).text().startswith("4 of 6 peaks (") and table.item(0, 6).text() == "MAPbI3.cif"
        assert "not an amount of the phase" in table.item(0, 1).toolTip()
        assert "6 peaks of I(q)" in dialog.ranking_status.text()
        assert table.item(0, 3).text().startswith("≈ ") and "(p" in table.item(0, 3).text()
        assert "p = <" not in table.item(0, 3).text()
        assert "among its 20 most prominent maxima" in dialog.ranking_status.text()
        said = dialog.ranking_peaks_label
        assert said.text() == "Select phases in the table to see which peaks of I(q) they explain."
        table.selectRow(0)
        explained = said.text().splitlines()
        assert explained[0].startswith("MAPbI3 (tetragonal) explains q = ") and explained[0].count(",") == 3
        assert explained[1].startswith("Not explained by the selected phases: q = ") and explained[1].count(",") == 1
        record = json.loads(json.dumps(phase_ranking.ranking_record(dialog._frame, dialog._results)))
        assert len(record["phases"][0]["explained_q"]) == 4
        dialog.add_ranked_button.click()
        assert [spec.name for spec in page.indexing.phases] == ["MAPbI3 (tetragonal)"]
        dialog.add_ranked_button.click()  # a second click adds nothing
        assert len(page.indexing.phases) == 1 and "Already in the phases" in dialog.ranking_status.text()
        assert dialog.rest_check.isEnabled() and dialog.rest_check.isChecked()  # checked with the first phase
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(tmp_path / "out" / "rank.csv"), ""))
        dialog.save_ranking_button.click()
        saved = (tmp_path / "out" / "rank.csv").read_text(encoding="utf-8")
        assert "chance_probability" in saved and "MAPbI3 (tetragonal)" in saved and "PbI2" in saved
        assert f"# frame: {paths[0].name}" in saved  # the frame ranked against, by its file
        assert "given_first" in saved.splitlines()[next(i for i, line in enumerate(saved.splitlines())
                                                        if not line.startswith("#"))]
        assert (tmp_path / "out" / "rank.json").exists()
        dialog.rank_button.click()
        page.tasks.wait(60)
        assert table.item(0, 0).text() == "PbI2" and "that MAPbI3 (tetragonal) leave" in dialog.ranking_status.text()
        apply_language("zh")
        assert "比对排序" in dialog.ranking_status.text() and table.item(0, 1).text().startswith("2 个峰中的")
        apply_language("en")
        assert "phases ranked against" in dialog.ranking_status.text()
        dialog.close()
    finally:
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_a_clear_peak_no_phase_explains_goes_under_to_check_with_rank_phases_as_the_next_step():
    """The automatic analysis matched a phase but a clear, unflagged peak is left (the walkthrough's 0.452 Å⁻¹ beside
    MAPbI₃): one point to check names its q and d and points to Rank Phases. A flagged peak, and a run where no
    phase matched at all, add none."""
    import math as _math
    from types import SimpleNamespace

    from src.gimap.features.assistant.application.pipeline_phases import UNASSIGNED_NEXT, PhaseStepsMixin
    from src.gimap.shared.radial_peaks import Peak

    def peak(q, flags=()):
        return Peak(q, 0.001, 2 * _math.pi / q, 0.01, 0.01, 0.001, 100.0, 1.0, 1.0, 30.0, 1.0, flags=flags)

    def run(assigned_first):
        found = {"phases": [{"name": "A"}], "q_axis": {}, "assignments": [
            {"q": 1.0, "q_err": 0.001, "assigned": assigned_first, "phase": "A", "hkl": "100", "q_hkl": 1.0,
             "delta_q": 0.0, "tolerance": 0.01},
            {"q": 0.452, "q_err": 0.001, "assigned": False, "tolerance": 0.01},
            {"q": 1.5, "q_err": 0.001, "assigned": False, "tolerance": 0.01}]}

        class Host(PhaseStepsMixin):
            def __init__(self):
                self.points, self.catalog = [], SimpleNamespace(results=SimpleNamespace(status={}))

            def _workbench_with(self, _name):
                return SimpleNamespace(assign_peaks=lambda _rows: found)

            def _attention(self, item, why, option, hint):
                self.points.append((item, why, option, hint))

            def _decide(self, *_args):
                pass

        host = Host()
        host._assign(SimpleNamespace(peaks=[peak(1.0), peak(0.452), peak(1.5, ("edge",))], step=0.005))
        return host.points

    points = run(True)
    assert len(points) == 1 and points[0][0] == "unassigned peaks" and points[0][2] is None
    assert "1 clear peak(s)" in points[0][1] and "q = 0.452" in points[0][1] and "d = 13.9 Å" in points[0][1]
    assert points[0][3] == UNASSIGNED_NEXT and "Rank Phases" in UNASSIGNED_NEXT
    assert run(False) == []


def test_a_minor_phase_that_is_chance_among_all_peaks_says_what_it_explains_of_those_the_first_leaves() -> None:
    """Among all the peaks a dense minor phase can look like chance (most of what its rings match are the first
    phase's peaks); among those the first leaves it can stand out. The note says both, and what to do."""
    from types import SimpleNamespace

    from src.gimap.features.analyze.presentation.phase_ranking_dialog import _given_notes

    def score(p, explained):
        return SimpleNamespace(chance_p=p, explained=explained, coincidence=bool(explained) and p > 0.05)

    minor = SimpleNamespace(score=score(0.24, (1, 3)), given_score=score(0.015, (0,)), given="MAPbI3", given_peaks=3)
    said = _given_notes(minor)
    assert len(said) == 1 and said[0].startswith(
        "alone it could be chance (p = 0.24), but it explains 1 of the 3 peaks MAPbI3 leaves (p = 0.015): add MAPbI3 "
        "and rank again")
    other = SimpleNamespace(score=score(0.5, (2,)), given_score=score(1.0, ()), given="MAPbI3", given_peaks=3)
    assert _given_notes(other)[1] == "given MAPbI3: explains none of the 3 peaks it leaves"
    first = SimpleNamespace(score=score(1e-5, (0, 1, 2)), given_score=None, given="", given_peaks=0)
    assert _given_notes(first) == []
    # Scored again over the peaks left with the other 13 phases: p_N there too, so a small p is not read alone.
    import math
    family = -math.expm1(13 * math.log1p(-0.015))
    leftover = SimpleNamespace(chance_p=0.015, explained=(0,), coincidence=True, trials=13, family_p=family)
    pbi2 = SimpleNamespace(score=score(0.24, (1, 3)), given_score=leftover, given="MAPbI3", given_peaks=3)
    assert _given_notes(pbi2)[1] == ("given MAPbI3: explains 1 of the 3 peaks it leaves (p = 0.015; 0.18 among the "
                                     "13 phases)")
    strong = SimpleNamespace(chance_p=0.001, explained=(0,), coincidence=False, trials=13,
                             family_p=-math.expm1(13 * math.log1p(-0.001)))
    alone = SimpleNamespace(score=score(0.24, (1, 3)), given_score=strong, given="MAPbI3", given_peaks=3)
    assert _given_notes(alone) == ["alone it could be chance (p = 0.24), but it explains 1 of the 3 peaks MAPbI3 "
                                   "leaves (p = 0.001; 0.013 among the 13 phases): add MAPbI3 and rank again to check"]



def test_rank_fits_more_peaks_than_the_results_table_by_default_as_its_status_and_the_manual_say() -> None:
    from src.gimap.features.assistant.application.giwaxs_decisions import MAX_PEAKS

    assert phase_ranking.RANK_PEAKS == 20 and MAX_PEAKS == 12  # the numbers the User Manual gives (section 7)
