"""The numbers of a SAXS frame's full-ring I(q) that need no model, at the top of the Results tab (transmission).

A card of four rows — R_g (Guinier), the Porod exponent, the characteristic length 2π/q* and the invariant over the
measured q — each a name, a mark (✓ usable, ≈ a range, ! needs a look, — nothing applies) and the value; under a row
that is missing or needs a look, muted, what to do next. **Plots** (closed) shows the curve as a Guinier plot, on
log–log axes or as I·q², with the fitted line or window; **Save…** writes the rows as CSV with the full record and
the analysis's source beside it. The numbers follow the curve: they are computed again in the background whenever
the frame or its reduction changes (``domain/model_free``, Physics and Methods 6.10).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from src.gimap.app.presentation.components import AdvancedSection, CurvePlot, show_toast
from src.gimap.app.presentation.i18n import tr, trf

from ..application import (analysis_metadata, curve_in_q, export_stem, intensity_unit, model_free_report, row_text,
                           write_model_free)

MARKS = {"ok": ("✓", "success"), "check": ("!", "warning"), "none": ("—", "muted"), "partial": ("≈", "info")}
TITLE = "Without a model: full-ring I(q)"
SOURCE = "{file} · {curve} in {unit} · q = {low}–{high} Å⁻¹ · {points} points"
PLOTS = (("guinier", "Guinier: ln I against q²"), ("loglog", "log I against log q"), ("kratky", "I·q² against q"),
         ("porod", "Porod: I·q⁴ against q"))
"""The views of Plots. Porod: flat where I falls as q⁻⁴ (sharp interfaces); a flat background makes it rise as q⁴."""


class ModelFreePanel(QFrame):
    """See the module docstring. ``page``: the Analyze page (its view model, tasks and export folder)."""

    def __init__(self, page):
        super().__init__(page)
        self.setObjectName("analyzeModelFree")
        self.setProperty("gimapSection", True)
        self._page = page
        self.report = None
        self._data = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        head = QHBoxLayout()
        self.title_label = QLabel(tr(TITLE), self)
        self.title_label.setProperty("gimapInspectorTitle", True)
        self.save_button = QPushButton(tr("Save…"), self)
        self.save_button.setObjectName("analyzeModelFreeSave")
        self.save_button.setToolTip(tr("Write these numbers as CSV, with the full record and the curve's source"))
        self.save_button.clicked.connect(self._save)
        head.addWidget(self.title_label, 1)
        head.addWidget(self.save_button)
        layout.addLayout(head)
        self.source_label = QLabel("", self)
        self.source_label.setProperty("gimapRole", "muted")
        self.source_label.setWordWrap(True)
        layout.addWidget(self.source_label)
        self.grid = QGridLayout()  # per row: mark | name, then under the name the value and what to do next
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(2)
        self.grid.setColumnStretch(1, 1)
        layout.addLayout(self.grid)
        self.plots = AdvancedSection(tr("Plots"), tr("The curve as a Guinier plot, on log–log axes, as I·q² or as I·q⁴ (Porod)"), self)
        self.plot_choice = QComboBox(self.plots)
        for key, text in PLOTS:
            self.plot_choice.addItem(tr(text), key)
        self.plot_choice.currentIndexChanged.connect(self._draw)
        self.plot = CurvePlot("", self.plots, log_y=False, sides=False)
        self.plot.log_check.hide()  # each plot chooses its own axes (ln I, log–log, linear)
        self.plot.setMinimumHeight(220)
        self.plots.content_layout.addWidget(self.plot_choice, 0, Qt.AlignLeft)
        self.plots.content_layout.addWidget(self.plot)
        self.plots.expandedChanged.connect(lambda _open: self._draw())
        layout.addWidget(self.plots)
        self._row_widgets: list = []
        self.hide()

    # -- following the frame ---------------------------------------------------------------------------------------

    def follow(self, analysis) -> None:
        """Compute the numbers for ``analysis`` in the background (transmission frames only; else hide)."""
        reduction = getattr(analysis, "reduction", None)
        if reduction is None or reduction.kind != "transmission":
            self._page.tasks.cancel("model-free")
            self.report = None
            self.hide()
            return
        self._page.tasks.submit("model-free", lambda: model_free_report(analysis),
                                on_done=lambda report: self._show(report, analysis), on_error=self._failed)

    def _failed(self, _kind: str, _message: str) -> None:
        self.report = None
        self.hide()

    def _show(self, report, analysis) -> None:
        self.report = report
        if report is None:
            self.hide()
            return
        geometry = getattr(analysis, "geometry", None)
        self._data = curve_in_q(analysis.reduction.curve("radial"), getattr(geometry, "wavelength_angstrom", None))
        self._analysis = analysis
        self.refresh_language()
        self._draw()
        self.show()

    # -- texts ------------------------------------------------------------------------------------------------------

    def refresh_language(self) -> None:
        self.title_label.setText(tr(TITLE))
        self.save_button.setText(tr("Save…"))
        self.save_button.setToolTip(tr("Write these numbers as CSV, with the full record and the curve's source"))
        for index, (_key, text) in enumerate(PLOTS):
            self.plot_choice.setItemText(index, tr(text))
        report = self.report
        if report is None:
            return
        source = report.source
        low, high = source["q_range_inv_A"]
        unit = intensity_unit(source.get("y_label"))
        self.source_label.setText(trf(SOURCE, file=Path(source["file"]).name, curve=tr(source["curve"]), unit=tr(unit),
                                      low=f"{low:.3g}", high=f"{high:.3g}", points=report.result.points))
        for widget in self._row_widgets:
            self.grid.removeWidget(widget)
            widget.deleteLater()
        self._row_widgets = []
        line = 0
        for row in report.rows:
            name = QLabel(tr(row.name), self)
            name.setProperty("gimapRole", "muted")
            symbol, role = MARKS.get(row.mark, MARKS["none"])
            mark = QLabel(symbol, self)
            mark.setProperty("gimapRole", role)
            font = mark.font()
            font.setWeight(QFont.DemiBold)
            mark.setFont(font)
            mark.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
            value = QLabel(row_text(row, tr), self)
            value.setWordWrap(True)
            value.setTextInteractionFlags(Qt.TextSelectableByMouse)
            tip = tr(row.tip).format(**row.tip_values) if row.tip else ""
            for widget in (name, mark, value):
                widget.setToolTip(tip)
            if line:
                self.grid.setRowMinimumHeight(line, 6)  # a gap between the answers
                line += 1
            self.grid.addWidget(mark, line, 0, Qt.AlignTop)
            self.grid.addWidget(name, line, 1)
            self.grid.addWidget(value, line + 1, 1)
            self._row_widgets += [name, mark, value]
            line += 2
            if row.next:
                hint = QLabel(trf("Next: {hint}", hint=tr(row.next)), self)
                hint.setProperty("gimapRole", "muted")
                hint.setWordWrap(True)
                self.grid.addWidget(hint, line, 1)
                self._row_widgets.append(hint)
                line += 1

    # -- plots ------------------------------------------------------------------------------------------------------

    def _draw(self, *_args) -> None:
        if self.report is None or self._data is None or not self.plots.toggle_button.isChecked():
            return
        q, intensity, _sigma = self._data
        keep = np.isfinite(q) & np.isfinite(intensity) & (q > 0)
        q, intensity = q[keep], intensity[keep]
        kind = self.plot_choice.currentData()
        result = self.report.result
        unit = tr(intensity_unit(self.report.source.get("y_label")))
        for check, logarithmic in ((self.plot.log_check, kind == "loglog"), (self.plot.log_x_check, kind == "loglog")):
            if check.isChecked() != logarithmic:
                check.setChecked(logarithmic)  # each view chooses its axes; the toggles stay hidden
        if kind == "guinier":
            found = result.guinier
            top = found.q_high * 3.0 if found.ok else q[min(q.size - 1, q.size // 4)]
            near = (q <= top) & (intensity > 0)
            curves = [(tr("I(q)"), q[near] ** 2, np.log(intensity[near]))]
            if found.ok:
                x, line = found.line
                curves.append((tr("Guinier fit"), np.asarray(x), np.asarray(line)))
            self.plot.set_labels("q² (Å⁻²)", "ln I")
            self.plot.set_curves(curves, markers=[True, False][: len(curves)])
        elif kind == "loglog":
            positive = intensity > 0
            curves = [(tr("I(q)"), q[positive], intensity[positive])]
            law = result.power_law
            if law.ok:  # a rejected fit is not drawn: it would look like a slope that was measured
                window = (q >= law.q_low) & (q <= law.q_high)
                fitted = law.amplitude * q[window] ** (-law.exponent) + law.background
                good = fitted > 0
                curves.append((tr("Power-law fit"), q[window][good], fitted[good]))
            self.plot.set_labels("q (Å⁻¹)", f"I ({unit})")
            self.plot.set_curves(curves, markers=[True, False][: len(curves)])
        elif kind == "kratky":
            self.plot.set_labels("q (Å⁻¹)", f"I·q² ({unit}·Å⁻²)")
            self.plot.set_curves([(tr("I·q²"), q, intensity * q ** 2)], markers=[True])
        else:
            curves = [(tr("I·q⁴"), q, intensity * q ** 4)]
            law = result.power_law
            if law.ok:  # the fit in this view: A·q^(4−p) + B·q⁴, flat for p = 4 without a background
                window = (q >= law.q_low) & (q <= law.q_high)
                fitted = (law.amplitude * q[window] ** (-law.exponent) + law.background) * q[window] ** 4
                curves.append((tr("Power-law fit"), q[window], fitted))
            self.plot.set_labels("q (Å⁻¹)", f"I·q⁴ ({unit}·Å⁻⁴)")
            self.plot.set_curves(curves, markers=[True, False][: len(curves)])

    # -- saving -----------------------------------------------------------------------------------------------------

    def _save(self) -> None:
        report, analysis = self.report, getattr(self, "_analysis", None)
        if report is None or analysis is None:
            return
        folder = self._page.view_model.default_export_dir() or Path.home()
        suggested = str(Path(folder) / f"{export_stem(analysis)}_model_free.csv")
        path, _filter = QFileDialog.getSaveFileName(self, tr("Save Numbers Without a Model"), suggested,
                                                    tr("CSV files (*.csv)"))
        if not path:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = analysis_metadata(analysis)
        header = {"source": record.get("source") or str(analysis.path), "frame": record.get("frame"),
                  "software": record.get("software_version") or record.get("software")}
        write_model_free(report, path, header)
        payload = {"kind": "GIMaP model-free numbers", "analysis": record, "model_free": report.record()}
        path.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")
        show_toast(self._page, trf("Wrote {name} and its record", name=path.name), level="ok")

    def dispose(self) -> None:
        self.plot.dispose()


__all__ = ["ModelFreePanel"]
