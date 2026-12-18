"""The radius limit at the cut's q_z·R stays beside the reported radius, also with a single solution."""

from src.gimap.features.assistant.presentation.guided_results import GuidedResultsPanel, automatic_outcome
from tests.test_guided_gisaxs import _fit_report, _weighted_row


def _report(by_bic=True, count=2):
    key = "bic_weight" if by_bic else "probability"
    models = ("sphere + cylinder", "sphere + sphere")
    rows = [_weighted_row(i + 1, models[i if by_bic else 0], prob, prob if by_bic else 1.0,
                          1 if by_bic else 2, key, composition_count=2)
            for i, prob in enumerate((0.52, 0.48)[:count])]
    report = _fit_report(rows)
    report.update(ok=True, procedure="gisaxs")
    best = report["gisaxs"]["fit"]["solutions"][0]
    best["flags"] = ["qzR_cov:R_1", "qzR_fail:R_1"]
    best["points"] = {"fitted": 87, "given": 92}
    best["more_warnings"] = ["Background at 0"]
    return report


def test_one_solution_warns_before_reporting_radius(qt_application):
    report = _report(count=1)
    report["needs_attention"] = []
    state, summary = automatic_outcome(report)
    # The radius the model does not describe at this q_z·R is said first, this fit's number after (``guided_populations``).
    assert state == "warn" and "R not determined (this fit 3.0 nm; sphere) / 6.0 nm (cylinder)" in summary
    panel = GuidedResultsPanel(lambda: None)
    panel.show_report(report)
    panel._dispose()
