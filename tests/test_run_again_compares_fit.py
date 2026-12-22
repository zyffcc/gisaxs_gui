"""A run again on the same frame (with a substrate or a shape given) says the χ²ᵣ of the run before beside its own,
also when the new run expired the earlier results as it began (it does, whenever it runs on the frame shown)."""

from __future__ import annotations

import copy

from tests.test_analyze_workspace import _app
from tests.test_guided_gisaxs import _guided, galaxi_run  # noqa: F401 (fixture)


def test_the_run_before_is_kept_for_the_comparison_when_it_expired(galaxi_run) -> None:  # noqa: F811
    from src.gimap.features.assistant.application import chosen_solution

    _app()
    session, report = galaxi_run
    guided, _written = _guided(session)
    first = copy.deepcopy(report)
    guided.frame_shown(first["frame"])
    guided._finished(first)
    guided._expire()  # as a new run on the frame shown does when it begins
    assert guided.report is None
    again = copy.deepcopy(report)
    again["gisaxs"]["fit"]["substrate"] = {"material": "Si"}
    guided._finished(again)
    _index, best = chosen_solution(first["gisaxs"]["fit"])
    before = again["gisaxs"]["fit"].get("before")
    assert before and before["chi2"] == best["chi2"] and before["substrate"] is None
    third = copy.deepcopy(report)
    guided._finished(third)  # (the run after compares with the run just before, not with an older one)
    assert third["gisaxs"]["fit"]["before"]["substrate"] == "Si"


def test_no_comparison_across_frames_or_after_analyze_s_inputs_changed(galaxi_run) -> None:  # noqa: F811
    _app()
    session, report = galaxi_run
    guided, _written = _guided(session)
    first = copy.deepcopy(report)
    guided.frame_shown(first["frame"])
    guided._finished(first)
    guided._expire()
    elsewhere = copy.deepcopy(report)
    elsewhere["frame"] = str(first["frame"]) + ".other.tif"
    guided._finished(elsewhere)  # another frame: the run kept for the comparison is not its own
    assert "before" not in elsewhere["gisaxs"]["fit"]
    guided.frame_shown(first["frame"])
    guided._finished(copy.deepcopy(report))
    guided._expire(("the mask",))  # Analyze's inputs changed: the χ²ᵣ before is of other data
    again = copy.deepcopy(report)
    guided._finished(again)
    assert "before" not in again["gisaxs"]["fit"]
