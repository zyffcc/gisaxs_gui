"""A deliberate switch to a candidate is reversible, including the refined solution's provenance."""
import json

from tests.test_fit_results_kept import _predicted
from tests.test_fit_page import _curve_file, _page, _wait


def test_switch_undo_redo_restores_the_fit_and_its_errors_without_refitting(tmp_path):
    p = _predicted(tmp_path)
    try:
        p.run_fit("local")
        _wait(p)
        session = p.session
        before = session.result
        original = session.refined_from.copy()
        summary = p.quality_label.text()
        errors = p.parameters_table.item(0, 2).text()
        assert errors.startswith("± ")
        p.show_uncertainty()
        matrix = p.correlation_table.rowCount()
        p.choose_equivalent_solution(2)
        assert session.result is None and session.model_from == 1
        assert p.correlation_table.rowCount() == 0
        assert p.export_data_dialog(tmp_path / "candidate.csv")
        assert not json.loads((tmp_path / "candidate.json").read_text(encoding="utf-8")).get("fit")
        p.undo()
        assert session.result is before and session.result_is_current()
        assert session.refined_from == original and session.model_from == 0
        assert p.quality_label.text() == summary
        assert p.parameters_table.item(0, 2).text() == errors
        assert p.correlation_table.rowCount() == matrix > 0
        assert p.solution_selector.currentData() is None
        p.redo()
        assert session.result is None and session.model_from == 1
        assert p.correlation_table.rowCount() == 0
        p.undo()
        assert session.result is before and session.result_is_current()
        assert p.export_data_dialog(tmp_path / "restored.csv")
        assert json.loads((tmp_path / "restored.json").read_text(encoding="utf-8"))["fit"]["chi2_reduced"] == before.chi2_reduced
        restored = _page()
        try:
            assert restored.apply_project_state(json.loads(json.dumps(p.project_state()))) == []
            assert restored.session.result_is_current()
            assert restored.quality_label.text() == summary
            assert not restored.session.can_undo()
        finally:
            restored.dispose()
    finally:
        p.uncertainty_dialog.close()
        p.dispose()


def test_candidate_switch_cannot_restore_another_curves_fit(tmp_path):
    p = _predicted(tmp_path)
    try:
        p.run_fit("local")
        _wait(p)
        p.choose_equivalent_solution(2)
        assert p.open_curve(_curve_file(tmp_path, name="different.dat"))
        p.undo()
        assert p.session.result is None and p.session.refined_from is None
        assert p.session.model_from is None
    finally:
        p.dispose()


def test_return_crosses_only_consecutive_solution_switches_and_redo_still_works(tmp_path):
    p = _predicted(tmp_path)
    try:
        p.run_fit("local")
        _wait(p)
        original = p.session.result
        assert p.solution_hint.isVisible()
        p.choose_equivalent_solution(2)
        p.choose_equivalent_solution(0)
        assert p.session.model_from == 0 and p.restore_fit_button.isVisible()
        p.restore_fit_button.click()
        assert p.session.result is original and p.session.result_is_current()
        assert not p.restore_fit_button.isVisible()
        p.redo()
        assert p.session.model_from == 1 and p.session.result is None
        p.redo()
        assert p.session.model_from == 0 and p.session.result is None
        p.set_range((.2, 1.))
        assert not p.restore_fit_button.isVisible() and not p.session.steps_to_fit()
        p.undo()
        assert p.session.steps_to_fit() == 2
        p.set_side("positive")
        assert not p.session.steps_to_fit()
    finally:
        p.dispose()
