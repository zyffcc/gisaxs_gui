"""An exported graph must say whether the displayed line was fitted to these points."""

import json

import numpy as np
from PyQt5.QtWidgets import QApplication

from tests.test_fit_page import _curve_file, _page, _wait, with_structure


def test_trial_and_stale_graphs_identify_the_displayed_model(tmp_path, monkeypatch):
    page = _page()
    try:
        path = _curve_file(tmp_path)
        data = np.loadtxt(path)
        np.savetxt(path, data[:, [0, 2, 1]], header="columns: q (1/A) sigma I")
        assert page.open_curve(path)
        assert "q 1 · I 3 · σ 2" in page.curve_info.text()
        page.set_model(with_structure(page.session.model))  # the curve has an interference peak
        page.show_step("model")
        value = page.model_editor.row(("globals", "background")).value
        value.setValue(.00025)
        QApplication.processEvents()
        assert value.lineEdit().contentsRect().width() > value.fontMetrics().horizontalAdvance("0.00025")
        saved = []
        monkeypatch.setattr(page, "_save_path", lambda title, name, filters: saved.append(name))
        def check(state, title, suffix, dashed):
            page.export_plot_dialog()
            assert saved[-1].endswith(suffix)
            req = page.figure_request(tmp_path / f"{state}.png")
            model = next(s for s in req.series if s.label == "model")
            assert model.dashed == dashed
            assert title in req.caption and "I (column 3)" in req.caption
            assert page.export_plot_dialog(str(req.path))
            page.export_data_dialog(str(tmp_path / f"{state}.csv"))
            r = json.loads((tmp_path / f"{state}.json").read_text(encoding="utf-8"))
            assert r["displayed_model_state"] == state
            assert r["curve"]["columns_read"]["intensity"] == 2
            assert bool(r.get("fit")) == (state == "fitted")
        check("unfitted", "Trial model", "_trial.png", True)
        page.set_method("local")
        page.run_fit()
        _wait(page)
        check("fitted", "Fitted model", "_fit.png", False)
        caption = page.figure_request(tmp_path / "named.png").caption  # the model drawn and its χ²ᵣ, in its title
        assert caption.startswith("Fitted model: sphere + 1D paracrystal\nχ²ᵣ ") and caption.endswith(" · I (column 3)")
        page.set_model(page.session.model.with_values({(0, "R"): 8.0}))
        check("stale", "out of date", "_stale.png", True)
    finally:
        page.dispose()


def test_single_open_reports_which_intensity_was_used(tmp_path):
    page = _page()
    try:
        path = _curve_file(tmp_path)
        q, i, _ = np.loadtxt(path).T
        np.savetxt(path, np.column_stack([q, i, 1.3 * i]), header="columns: q (1/A) I_1 I_2")
        assert page.open_curve(path)
        assert "Columns left out: 3" in page.curve_info.text()
        assert "I_1 (column 2)" in page.figure_request(tmp_path / "plot.svg").caption
        assert page.session.curve.sigma is None
    finally:
        page.dispose()
