"""The numbers without a model of a frame whose geometry puts a named standard's rings off its lines (the Geometry
step's check): R_g, the spacing and the invariant move with the distance and are marked to check, with a link to
calibrate on this image; the Porod exponent, a slope in log–log, is not."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.gimap.features.analyze.application import model_free_report  # noqa: E402
from src.gimap.features.analyze.domain.models import Curve  # noqa: E402

import test_model_free_saxs as saxs  # noqa: E402


def _marks(panel) -> dict:
    """Row name → mark shown (the panel keeps name, mark, value, and a hint under rows that have one)."""
    widgets = panel._row_widgets
    return {widgets[index - 1].text(): widget.text() for index, widget in enumerate(widgets)
            if index and widget.text() in ("✓", "!", "—", "≈")}


def test_a_standard_off_its_lines_marks_the_numbers_that_move_with_the_distance(qt_application):
    from PyQt5.QtWidgets import QWidget

    from src.gimap.features.analyze.presentation.model_free_panel import STANDARD_NEXT, ModelFreePanel

    class Page(QWidget):
        note = ""

        def _standard_step_note(self):
            return self.note

    curve = Curve("radial", "I(q)", saxs.Q, *saxs._counted(saxs._sphere(saxs.Q, 30.0) + 2e-6), np.ones_like(saxs.Q),
                  "q (Å⁻¹)")
    analysis = saxs._analysis(curve)
    report = model_free_report(analysis)
    host = Page()
    panel = ModelFreePanel(host)
    try:
        panel._show(report, analysis)
        before = _marks(panel)
        assert before["Radius of gyration R_g"] == "✓" and before["Invariant Q (measured q)"] == "✓"
        host.note = "Geometry off the standard's rings"
        panel.refresh_language()
        after = _marks(panel)
        assert after["Radius of gyration R_g"] == "!" and after["Invariant Q (measured q)"] == "!"
        assert after["Porod exponent p"] == before["Porod exponent p"]  # a slope: the same at any distance
        hints = [widget.text() for widget in panel._row_widgets if 'href="calibrate"' in widget.text()]
        moved = [name for name, mark in after.items() if mark == "!" and before[name] != "!"]
        assert len(hints) == len(moved) >= 2 and all(STANDARD_NEXT[:25] in text for text in hints)
        assert {row.key: row for row in panel.report.rows}["rg"].mark == "ok"  # the report itself is unchanged
    finally:
        panel.dispose()
        host.deleteLater()
