"""Model-written evidence is not a substitute for tool output: what no calculation backs is marked, not hidden."""

import json

import pytest

from src.gimap.features.assistant.application import AnalysisGoals, RunAssistantTask, RUN_COMPLETED
from src.gimap.features.assistant.application.tools import results_payload
from src.gimap.features.assistant.presentation.panel import AssistantPanel
from src.gimap.features.assistant.presentation.report_view import CHECK, report_html
from tests.assistant_fakes import FakeWorkbench, ScriptedLlm, call, report, turn


def run(*calls, goals=("peaks",)):
    client = ScriptedLlm([turn(item) for item in calls])
    outcome = RunAssistantTask(client, FakeWorkbench(), retry_delays=())(AnalysisGoals(goals=goals))
    assert outcome.state == RUN_COMPLETED
    return outcome


@pytest.mark.parametrize("required", [("peaks",), ("peaks", "crystallite_size")])
def test_uncomputed_size_is_shown_as_not_checked_beside_the_real_peak_table(required):
    text = "18.7 nm"
    submission = call("submit_report", summary=text, items=[
        dict(item="peaks", status="done", findings="Four peaks.", evidence="find_peaks", reason=""),
        dict(item="crystallite_size", status="done", findings=text, evidence="crystallite_size", reason=text),
    ], caveats=[text], suggestions=[text])
    outcome = run(call("find_peaks", curve="radial"), submission, goals=required)
    assert outcome.results.report.summary == text
    payload = results_payload(outcome.results)
    evidence = payload["report_evidence"]
    assert evidence["unsupported"] == ["crystallite_size"] and evidence["summary_unchecked"]
    assert not evidence["model_text_withheld"]
    assert payload["report"]["items"][1]["findings"] == text  # recorded as written, marked by report_evidence
    assert len(payload["peaks"]["radial"]["peaks"]) == 4
    for language, warning, note in [("English", "Missing calculation", "Not checked against this run&#x27;s results"),
                                    ("中文", "缺少计算结果", "未与本次计算结果核对")]:
        page = report_html(outcome, language=language)
        assert text in page and warning in page and note in page and "poor_fit" in page
        assert page.index(warning) < page.index("radial")
        size = page.index(text, page.index("Crystallite size" if language == "English" else "晶粒尺寸"))
        assert page.rfind("color:#888888", 0, size) > page.rfind("</div>", 0, size)  # the size claim is grey
        assert "Four peaks." in page and page.rfind("color:#888888", 0, page.index("Four peaks.")) < page.rfind(
            "</div>", 0, page.index("Four peaks."))  # the backed peak finding is not
        assert "Layer period: D = " in page and "from orders 1–3 at q = " in page and "lamellar" not in page
        assert ("峰形拟合欠佳" if language == "中文" else "peak shape fits poorly") in page
    assert text not in AssistantPanel._tooltip(outcome.steps[-1])


def test_a_search_or_size_that_found_nothing_is_a_result():
    outcome = run(call("find_peaks", curve="radial", q_min=2.0, q_max=2.2),
                  call("crystallite_size", q_center=2.1),
                  report(("peaks", "done"), ("crystallite_size", "partial")))
    record = results_payload(outcome.results)
    assert record["peaks"]["radial"]["peaks"] == []
    # No peak near 2.1 Å⁻¹: the size tool refused, so no size was computed; the empty search is a result.
    assert record["report_evidence"]["unsupported"] == ["crystallite_size"]


def test_computed_lower_bound_and_explicit_refusal_are_preserved():
    outcome = run(call("find_peaks", curve="radial"), call("crystallite_size", q_center=1.2),
                  report(("crystallite_size", "partial"), ("orientation", "not_available"), summary="Lower bound."))
    assert "Lower bound." in report_html(outcome)
    assert "≥ " in report_html(outcome)
    assert CHECK not in report_html(outcome)  # nothing unbacked: no warning line
    assert results_payload(outcome.results)["report_evidence"]["unsupported"] == []
    for item in (("other", "done"), ("peaks", "not_available")):
        outcome = run(report(item, summary="Cannot infer this from a single frame."))
        assert "Cannot infer this" in report_html(outcome)


def test_skipped_request_and_empty_gisaxs_results():
    outcome = run(report(("gisaxs_fit", "done"), ("in_plane_spacing", "done")), goals=("gisaxs_cut",))
    outcome.results.gisaxs = {"fit": {"solutions": []}}
    review = results_payload(outcome.results)["report_evidence"]
    assert review["unsupported"] == ["gisaxs_fit", "in_plane_spacing"]
    assert review["missing"] == ["gisaxs_cut"]
    outcome.results.gisaxs = {"spacing": None}  # the search ran and found no length scale: a result
    review = results_payload(outcome.results)["report_evidence"]
    assert review["unsupported"] == ["gisaxs_fit"] and review["missing"] == []
    outcome.results.gisaxs = {"spacing": {"distance_nm": 10.1}, "fit": {"solutions": [{"radius": 4.2}]}}
    review = results_payload(outcome.results)["report_evidence"]
    assert review["unsupported"] == review["missing"] == []


def test_silent_omission_greys_the_summary_and_keeps_it_out_of_the_follow_up():
    outcome = run(call("find_peaks", curve="radial"), report(("peaks", "done"), summary="18.7 nm"),
                  goals=("peaks", "crystallite_size"))
    payload = results_payload(outcome.results)
    assert payload["report_evidence"]["missing"] == ["crystallite_size"]
    assert payload["report_evidence"]["summary_unchecked"] and not payload["report_evidence"]["model_text_withheld"]
    page = report_html(outcome)
    assert "18.7 nm" in page and CHECK in page and "Not checked against this run&#x27;s results" in page


def test_claims_of_a_run_that_computed_nothing_are_withheld():
    outcome = run(report(("peaks", "done"), summary="Twelve sharp peaks."))
    payload = results_payload(outcome.results)
    assert payload["report_evidence"]["model_text_withheld"]
    page = report_html(outcome)
    assert "Twelve sharp peaks." not in page + json.dumps(payload)
    assert "Missing calculation" in page and "computed nothing" in page
