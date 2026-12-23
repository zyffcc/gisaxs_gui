"""The numbers that need no model, at the top of the Results tab: of a SAXS frame's full-ring I(q) (transmission) and
of a GISAXS frame's cuts.

SAXS: a card of four rows — R_g (Guinier), the Porod exponent, the characteristic length 2π/q* and the invariant over
the measured q. GISAXS: three rows — the thickness or height d⊥ from fringes along the vertical cut, the in-plane
length 2π/q* of the horizontal cut and the Yoneda band (``application/gisaxs_model_free``). Each row is a name, a mark
(✓ usable, ≈ a range, ! needs a look, — nothing applies) and the value; under a row that is missing or needs a look,
muted, what to do next. **Plots** (closed) shows the curve as a Guinier plot, on
log–log axes or as I·q², with the fitted line or window; **Save…** writes the rows as CSV with the full record and
the analysis's source beside it. The numbers follow the curve: they are computed again in the background whenever
the frame or its reduction changes (``domain/model_free``, Physics and Methods 6.10).
"""

from __future__ import annotations

import html
import json
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from src.gimap.app.presentation.components import AdvancedSection, CurvePlot, show_toast
from src.gimap.app.presentation.i18n import tr, trf

from ..application import (analysis_metadata, curve_in_q, export_stem, intensity_unit, model_free_report, row_text,
                           with_ordered_structure, write_model_free)
from ..application.export_record import provenance_lines
from ..application.gisaxs_model_free import gisaxs_model_free_report, write_gisaxs_model_free
from ..domain.film_fringes import exit_kz
from .frames_model import band_rows

MARKS = {"ok": ("✓", "success"), "check": ("!", "warning"), "none": ("—", "muted"), "partial": ("≈", "info")}
TITLE = "Without a model: full-ring I(q)"
SOURCE = "{file} · {curve} in {unit} · q = {low}–{high} Å⁻¹ · {points} points"
PLOTS = (("guinier", "Guinier: ln I against q²"), ("loglog", "log I against log q"), ("kratky", "I·q² against q"),
         ("porod", "Porod: I·q⁴ against q"))
"""The views of Plots. Porod: flat where I falls as q⁻⁴ (sharp interfaces); a flat background makes it rise as q⁴."""
GISAXS = "gisaxs"
POWDER_NOTE = ("This frame shows {rings} complete sharp rings (a powder, calibrant or ordered mesophase): R_g and the "
               "Porod exponent describe particles, not Bragg rings. Run Automatic Analysis fits every ring's peak; Fit "
               "Peaks in a Window (Analyze menu) fits one.")
"""Above the rows of a transmission frame with powder rings (``ModelFreeReport.powder_rings``)."""
LINKS = {"critical_angle": "show_film_critical_angle", "calibrate": "_open_calibration"}
"""A row's ``action`` and the Analyze page's method that opens its control."""
STANDARD_NEXT = ("Calibrate on this image: with this geometry the rings of the standard the file name names lie off "
                 "its lines (Geometry step), and every q with them")
"""Under the rows that move with the distance, on a frame whose geometry puts a named standard's rings off its lines."""
GEOMETRY_ROWS = ("rg", "spacing", "invariant", "in_plane", "thickness", "yoneda")
"""Rows that move with a wrong distance (every q and angle does); the Porod exponent, a slope in log–log, does not."""
GISAXS_TITLE = "Without a model: the cuts of the GISAXS frame"
GISAXS_SOURCE = "{file} · αi = {incidence}° · vertical cut over columns {columns} · horizontal cut over rows {rows}"
GISAXS_PLOTS = (("fringes", "Vertical cut and its fringes"),
                ("orders", "Fringes: k′z against order"), ("horizontal", "Horizontal cut: I against |qy|"))
GISAXS_PLOTS_TIP = "The vertical cut with its fringes, the straight line through them, the horizontal cut with q*"
SAXS_PLOTS_TIP = "The curve as a Guinier plot, on log–log axes, as I·q² or as I·q⁴ (Porod)"


def _pixels(band) -> str:
    """The pixel rows or columns a band covers, both ends included (“806–810”), as the Cuts step names them."""
    covered = band_rows(None, tuple(band)) if len(band) == 2 else None
    return "—" if covered is None else f"{covered[0]}–{covered[1]}"


def _same_geometry(measured, geometry) -> bool:
    """Whether the geometry an automatic analysis measured its rings in (``distance_mm``, ``wavelength_A``,
    ``beam_center_px``, ``rotations_deg``; ``None``: not given) is still the frame's."""
    if not measured:
        return True
    if geometry is None:
        return False
    now = {"distance_mm": [geometry.distance_m * 1e3], "wavelength_A": [geometry.wavelength_angstrom],
           "beam_center_px": [geometry.beam_center_x_px, geometry.beam_center_y_px],
           "rotations_deg": list(np.degrees([geometry.rot1_rad, geometry.rot2_rad, geometry.rot3_rad]))}
    tolerance = {"distance_mm": 1e-6, "wavelength_A": 1e-6, "beam_center_px": 1e-3, "rotations_deg": 1e-4}
    for key, values in now.items():
        then = measured.get(key)
        if then is None:
            continue
        then = np.atleast_1d(np.asarray(then, dtype=float))
        scale = np.abs(then) if key in ("distance_mm", "wavelength_A") else 1.0
        if then.shape != (len(values),) or not np.all(np.abs(np.asarray(values) - then) <= tolerance[key] * scale):
            return False
    return True


class ModelFreePanel(QFrame):
    reportShown = pyqtSignal(object)
    """The numbers of a frame are shown (its analysis): the Lattice window can follow its rings."""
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
        self.title_label.setWordWrap(True)  # a long title must not widen the Results column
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
        self.powder_label = QLabel("", self)  # Bragg rings: what these numbers do not describe, and the next step
        self.powder_label.setObjectName("analyzeModelFreePowder")
        self.powder_label.setProperty("gimapRole", "info")
        self.powder_label.setWordWrap(True)
        self.powder_label.hide()
        layout.addWidget(self.powder_label)
        self.grid = QGridLayout()  # per row: mark | name, then under the name the value and what to do next
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(2)
        self.grid.setColumnStretch(1, 1)
        layout.addLayout(self.grid)
        self._kind = "transmission"
        self.plots = AdvancedSection(tr("Plots"), tr(SAXS_PLOTS_TIP), self)
        self.plot_choice = QComboBox(self.plots)
        self.plot_choice.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.plot_choice.setMinimumContentsLength(24)  # the longest view's name is cut, not the column widened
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
        self._analysis = None
        self._plain = None  # the report as computed, before an automatic analysis's ordered structure replaced a row
        self._ordered: dict = {}  # results key → (frames, powder structure) of the automatic analyses
        self.hide()

    # -- following the frame ---------------------------------------------------------------------------------------

    def follow(self, analysis) -> None:
        """Compute the numbers for ``analysis`` in the background (transmission and GISAXS frames; else hide)."""
        reduction = getattr(analysis, "reduction", None)
        kind = getattr(reduction, "kind", None)
        if kind not in ("transmission", GISAXS):
            self._page.tasks.cancel("model-free")
            self.report = self._plain = None
            self.hide()
            return
        build = model_free_report if kind == "transmission" else gisaxs_model_free_report
        self._page.tasks.submit("model-free", lambda: build(analysis),
                                on_done=lambda report: self._show(report, analysis), on_error=self._failed)

    def report_of(self, analysis):
        """The report shown when it is that of ``analysis`` (else ``None``: another frame, or still computing)."""
        return self.report if analysis is not None and self._analysis is analysis else None

    def _failed(self, _kind: str, _message: str) -> None:
        self.report = self._plain = None
        self.hide()

    def ordered_found(self, key, frames, found) -> None:
        """The ordered structure Run Automatic Analysis named on the fitted rings of the file ``key`` (``frames``: the
        frames it analysed), or ``None``: the spacing row gives it instead of its own estimate, for those frames."""
        if found:
            self._ordered[key] = (frames, found)
        else:
            self._ordered.pop(key, None)
        if self._plain is not None and self._analysis is not None:
            self._show(self._plain, self._analysis)

    def forget_ordered(self) -> None:
        """No files any more: no automatic analysis's structure stands in for a spacing."""
        self._ordered.clear()

    def _ordered_for(self, analysis):
        from .bindings.results_state import other_frames, results_key

        entry = self._ordered.get(results_key(getattr(analysis, "path", None)))
        if entry is None or analysis.reduction.kind != "transmission" or other_frames(entry[0], analysis):
            return None
        if not _same_geometry((entry[1] or {}).get("geometry"), getattr(analysis, "geometry", None)):
            return None  # measured before the distance, wavelength, centre or tilt was changed
        return entry[1]

    def _show(self, report, analysis) -> None:
        self._plain = report
        if report is not None:
            report = with_ordered_structure(report, self._ordered_for(analysis))
        self.report = report
        if report is None:
            self.hide()
            return
        geometry = getattr(analysis, "geometry", None)
        kind = analysis.reduction.kind
        if kind != self._kind:
            self._kind = kind
            self._fill_plot_choice()
        self._data = (None if kind == GISAXS else
                      curve_in_q(analysis.reduction.curve("radial"), getattr(geometry, "wavelength_angstrom", None)))
        self._analysis = analysis
        self.refresh_language()
        self._draw()
        self.show()
        self.reportShown.emit(analysis)

    # -- texts ------------------------------------------------------------------------------------------------------

    def _plot_views(self):
        return GISAXS_PLOTS if self._kind == GISAXS else PLOTS

    def _fill_plot_choice(self) -> None:
        self.plot_choice.blockSignals(True)
        self.plot_choice.clear()
        for key, text in self._plot_views():
            self.plot_choice.addItem(tr(text), key)
        self.plot_choice.blockSignals(False)

    def refresh_language(self) -> None:
        gisaxs = self._kind == GISAXS
        self.title_label.setText(tr(GISAXS_TITLE if gisaxs else TITLE))
        self.save_button.setText(tr("Save…"))
        self.save_button.setToolTip(tr("Write these numbers as CSV, with the full record and the curve's source"))
        self.plots.toggle_button.setToolTip(tr(GISAXS_PLOTS_TIP if gisaxs else SAXS_PLOTS_TIP))
        for index, (_key, text) in enumerate(self._plot_views()):
            self.plot_choice.setItemText(index, tr(text))
        report = self.report
        if report is None:
            return
        rings = 0 if gisaxs else int(getattr(report, "powder_rings", 0) or 0)
        self.powder_label.setText(trf(POWDER_NOTE, rings=rings) if rings else "")
        self.powder_label.setVisible(bool(rings))
        source = report.source
        if gisaxs:
            columns, rows = source.get("vertical_columns") or (), source.get("horizontal_rows") or ()
            self.source_label.setText(trf(
                GISAXS_SOURCE, file=Path(source["file"]).name,
                incidence="—" if report.inputs.get("incidence_missing") else f"{report.inputs['incidence_deg']:.4g}",
                columns=_pixels(columns), rows=_pixels(rows)))
        else:
            low, high = source["q_range_inv_A"]
            unit = intensity_unit(source.get("y_label"))
            self.source_label.setText(trf(SOURCE, file=Path(source["file"]).name, curve=tr(source["curve"]),
                                          unit=tr(unit), low=f"{low:.3g}", high=f"{high:.3g}",
                                          points=report.result.points))
        for widget in self._row_widgets:
            self.grid.removeWidget(widget)
            widget.deleteLater()
        self._row_widgets = []
        line = 0
        off = self._standard_off()
        for row in report.rows:
            if off and row.key in GEOMETRY_ROWS and row.mark in ("ok", "partial"):
                row = replace(row, mark="check", next=STANDARD_NEXT, action="calibrate")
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
                hint = QLabel(self)
                if row.action in LINKS:  # the control the step names, one click away
                    hint.setTextFormat(Qt.RichText)
                    hint.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
                    hint.setText(trf("Next: {hint}", hint=f'<a href="{row.action}">{html.escape(tr(row.next))}</a>'))
                    hint.linkActivated.connect(self._follow)
                else:
                    hint.setText(trf("Next: {hint}", hint=tr(row.next)))
                hint.setProperty("gimapRole", "muted")
                hint.setWordWrap(True)
                self.grid.addWidget(hint, line, 1)
                self._row_widgets.append(hint)
                line += 1

    def _standard_off(self) -> bool:
        """The Geometry step found the rings of the standard the file name names off its lines with this geometry."""
        note = getattr(self._page, "_standard_step_note", None)
        return bool(note()) if callable(note) else False

    def _follow(self, action: str) -> None:
        method = getattr(self._page, LINKS.get(action, ""), None)
        if callable(method):
            method()

    # -- plots ------------------------------------------------------------------------------------------------------

    def _draw(self, *_args) -> None:
        if self.report is None or not self.plots.toggle_button.isChecked():
            return
        if self._kind == GISAXS:
            self._draw_gisaxs(self.plot_choice.currentData())
            return
        if self._data is None:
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

    def _axes(self, logarithmic_y: bool, logarithmic_x: bool) -> None:
        for check, wanted in ((self.plot.log_check, logarithmic_y), (self.plot.log_x_check, logarithmic_x)):
            if check.isChecked() != wanted:
                check.setChecked(wanted)

    def _draw_gisaxs(self, kind) -> None:
        report = self.report
        unit = tr(intensity_unit(report.source.get("y_label")))
        fringes = report.fringes
        if kind == "fringes":
            self._axes(True, False)
            curves, marks = [], []
            if report.vertical:
                angles, intensity, _sigma = report.vertical
                keep = np.isfinite(angles) & (intensity > 0)
                order = np.argsort(angles[keep])  # the cut runs from the top row down: αf falls
                angles, intensity = angles[keep][order], intensity[keep][order]
                curves.append((tr("Vertical cut"), angles, intensity))
                marks.append(True)
                for label, which, symbol in ((tr("Maxima"), "max", "t1"), (tr("Minima"), "min", "t")):
                    chosen = [e.alpha_f_deg for e in (fringes.extrema if fringes else ()) if e.kind == which]
                    if chosen and angles.size:
                        curves.append((label, np.asarray(chosen), np.interp(chosen, angles, intensity)))
                        marks.append(symbol)
            self.plot.set_labels("αf (°)", f"I ({unit})")
            self.plot.set_curves(curves, markers=marks)
        elif kind == "orders":
            self._axes(False, False)
            curves, marks = [], []
            if fringes is not None and fringes.fits:
                wavelength = report.inputs["wavelength_A"]
                orders = np.asarray([e.order for e in fringes.extrema])
                angles = np.asarray([e.alpha_f_deg for e in fringes.extrema])
                for fit in fringes.fits:
                    label = f"αc = {fit.critical_deg:.3g}°"
                    curves.append((label, orders, exit_kz(angles, wavelength, fit.critical_deg)))
                    marks.append(True)
                    curves.append((f"d⊥ = {fit.thickness_nm:.4g} nm", orders,
                                   fit.intercept + fit.slope * orders))
                    marks.append(False)
            self.plot.set_labels("order m", "k′z (Å⁻¹)")
            self.plot.set_curves(curves, markers=marks)
        else:
            self._axes(True, True)
            curves, marks = [], []
            if report.horizontal:
                q, intensity = report.horizontal
                keep = (q > 0) & (intensity > 0)
                curves.append((tr("Horizontal cut"), q[keep], intensity[keep]))
                marks.append(True)
                spacing = report.spacing.spacing if report.spacing is not None else None
                if spacing is not None and keep.any():
                    order = np.argsort(q[keep])
                    level = float(np.interp(spacing.q, q[keep][order], intensity[keep][order]))
                    curves.append(("q*", np.asarray([spacing.q]), np.asarray([level])))
                    marks.append("o")
            self.plot.set_labels("|qy| (Å⁻¹)", f"I ({unit})")
            self.plot.set_curves(curves, markers=marks)

    # -- saving -----------------------------------------------------------------------------------------------------

    def _save(self) -> None:
        report, analysis = self.report, getattr(self, "_analysis", None)
        if report is None or analysis is None:
            return
        folder = self._page.export_target() or Path.home()
        suggested = str(Path(folder) / f"{export_stem(analysis)}_model_free.csv")
        path, _filter = QFileDialog.getSaveFileName(self, tr("Save Numbers Without a Model"), suggested,
                                                    tr("CSV files (*.csv)"))
        if not path:
            return
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = analysis_metadata(analysis)
        header = {"source": record.get("source") or str(analysis.path), "frame": record.get("frame")}
        geometry = next((line.split(": ", 1)[1] for line in provenance_lines(record, "Analyze")
                         if line.startswith("geometry: ")), None)  # (with the film's α_c and where it came from)
        if geometry:
            header["geometry"] = geometry
        header["software"] = record.get("software_version") or record.get("software")
        (write_gisaxs_model_free if self._kind == GISAXS else write_model_free)(report, path, header)
        payload = {"kind": "GIMaP model-free numbers", "analysis": record, "model_free": report.record()}
        path.with_suffix(".json").write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str),
                                             encoding="utf-8")
        show_toast(self._page, trf("Wrote {name} and its record", name=path.name), level="ok")

    def dispose(self) -> None:
        self.plot.dispose()


__all__ = ["ModelFreePanel"]
