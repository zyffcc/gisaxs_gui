"""Solutions of Predict parameters belong to the substrate and angles they were searched with: an Undo or an edit of
these in Model makes them solutions of another model (said in Results; not Refine's start), and a change of the
substrate after Predict offers Predict Parameters again."""

from __future__ import annotations

from tests.test_fit_systematic_misfit import _spheres


def test_undo_past_a_change_of_substrate_leaves_the_solutions_of_the_other_substrate(tmp_path, monkeypatch) -> None:
    from src.gimap.features.fitting.application.single_fit import FitModel, new_component
    from src.gimap.features.fitting.presentation.single.page import SUBSTRATE_AFTER_PREDICT
    from src.gimap.features.fitting.presentation.single.results import OTHER_MODEL
    from src.gimap.features.fitting.presentation.single.session import Solution
    from tests.test_fit_page import _page

    page = _page()
    try:
        assert page.open_curve(_spheres(tmp_path)), page.status_label.text()
        monkeypatch.setattr(page, "predict_available", lambda: True)
        bare = FitModel((new_component("sphere", radius=4.0),))
        page.set_model(bare)
        page._solutions_found([Solution(bare, 1.1, "Predict parameters · sphere", probability=1.0, tried=1)])
        assert page.session.solutions_are_current() and page.method() == "local"  # next: Refine

        page.model_editor.set_substrate("Si")  # an edit of what the search was made with
        assert page.session.model.substrate is not None
        assert not page.session.solutions_are_current() and OTHER_MODEL in page.warnings_label.text()
        assert page.step_rail.state("fit") == "warn" and page.step_rail.state("results") == "warn"
        assert page.status_label.text() == SUBSTRATE_AFTER_PREDICT  # (with the button that predicts again)
        assert page._start_of_fit(page.session.model, "local") is None  # not “edited from solution 1”

        page.undo()  # back to the substrate of the search
        assert page.session.model.substrate is None and page.session.solutions_are_current()
        assert page._start_of_fit(page.session.model, "local") == {"solution": 1, "method": "local", "edited": False}
    finally:
        page.dispose()
