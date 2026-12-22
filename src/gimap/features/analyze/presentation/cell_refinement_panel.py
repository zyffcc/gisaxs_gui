"""Display the cell fitted from indexed peaks and the measurements supporting it."""

from __future__ import annotations

import json
import weakref
from pathlib import Path
from threading import Event
from typing import Optional

from PyQt5.QtCore import QSignalBlocker, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QApplication, QFileDialog, QTableWidgetItem

from src.gimap.app.presentation.components.toast import show_toast
from src.gimap.app.presentation.i18n import current_language, tr, trf
from src.gimap.shared.numbers import format_number

from ..application.cell_refinement import frame_cell_refinement
from ..application.crystal_methods import NO_CELL_METHODS, cell_methods_text
from ..application.export_record import analysis_metadata, export_stem
from .bindings.methods_copy import COPIED, in_chinese
from .indexing_export import _finite
from .indexing_texts import percent_text


def _table(table, rows):
    table.setRowCount(len(rows))
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            table.setItem(i, j, item)


def _units(name):
    return {"alpha": "α (°)", "beta": "β (°)", "gamma": "γ (°)", "V": "V (Å³)"}.get(name, name + " (Å)")


def _fibre_text(fit):
    if not fit:
        return tr("Fit one resolved fibre axis in Pole Figure to measure directional strain from the sectors.")
    if not fit["ok"]:
        return trf("Directional strain unavailable. {reason}", reason=tr(fit["reason"]))
    return trf("Fibre ({axis}) · in-plane strain {ip}% · out-of-plane strain {op}%",
               axis=" ".join(map(str, fit["axis_hkl"])),
               ip=percent_text(fit["values"]["in_plane"], fit["errors"]["in_plane"]),
               op=percent_text(fit["values"]["out_of_plane"], fit["errors"]["out_of_plane"]))


GEOMETRY_NOT_IN_ERRORS = ("± is from the peak positions alone: a wavelength 1 % off changes every length by 1 %, a "
                          "sample–detector distance 1 % off by up to 1 % (less at wide angles).")


def _sensitivity(fit):
    lines = [tr(GEOMETRY_NOT_IN_ERRORS)] if fit.get("ok") else []
    sensitivity = fit.get("assignment_sensitivity", {})
    if sensitivity:
        bounds = ", ".join(f"{k} = {lo:.6g}–{hi:.6g} Å" for k, (lo, hi) in sensitivity["range_A"].items())
        lines.append(trf("Omit one centre: {values} ({n}/{total} subsets determined).",
                         values=bounds or "—", n=sum(not r["reason"] for r in sensitivity["fits"]),
                         total=len(sensitivity["fits"])))
    optics = fit.get("refraction_sensitivity", {})
    if optics.get("available"):
        for key, angle in (("off", 0.), ("on", optics["critical_angle_deg"])):
            trial = optics[key]
            values = ", ".join(f"{k} = {v:.6g} Å" for k, v in trial["values"].items() if k in ("a", "b", "c"))
            lines.append(trf("αc = {angle}° · {n} centres · {values}", angle=format_number(angle),
                             n=len(trial["seeds"]), values=values or tr("Cell undetermined")))
    return lines


CALIBRATION_LIKE_TEXT = (
    "Every cell length is {direction} than the reference ({change} %). An error of the sample–detector distance "
    "or the wavelength moves every q the same way and gives this; strain or a change of composition of this size is "
    "rarer. Check the geometry first: Geometry… ▸ Distance from a known peak, with a reflection of the substrate or "
    "a calibrant.")


EDITED_CELL = "Starting cell edited from the CIF: {cell} (CIF {reference}); the changes are against the CIF."


def _cell_text(cell):
    a, b, c, alpha, beta, gamma = (float(value) for value in cell)
    text = f"a = {a:.6g} Å, b = {b:.6g} Å, c = {c:.6g} Å"
    if any(abs(angle - 90.0) > 1e-6 for angle in (alpha, beta, gamma)):
        text += f", α = {alpha:.6g}°, β = {beta:.6g}°, γ = {gamma:.6g}°"
    return text


def cell_notes(fit):
    """What the Unit Cell window says beside the numbers, as (template, values) pairs: a starting cell edited away from
    the CIF, and every length changed the same way beyond 2 % (``uniform_change``)."""
    notes = []
    spec = fit.get("phase_spec") or {}
    start, reference = spec.get("cell"), spec.get("reference_cell")
    if start and reference and any(abs(float(x) - float(y)) > 1e-6 for x, y in zip(start, reference)):
        notes.append((EDITED_CELL, {"cell": _cell_text(start), "reference": _cell_text(reference)}))
    if fit.get("ok") and fit.get("uniform_change"):
        low, high = (f"{100.0 * change:+.1f}" for change in fit["uniform_change"])
        notes.append((CALIBRATION_LIKE_TEXT, {"change": low if low == high else f"{low} … {high}",
                                              "direction": "larger" if fit["uniform_change"][0] > 0 else "smaller"}))
    return notes


class CellRefinementMixin:
    def _setup_cell(self):
        self._cell_key = self._cell_cancel = None
        self._cells = []
        self._cell_message = ""
        self.tabs.currentChanged.connect(self._refresh_cell)
        self.cell_phase_combo.currentIndexChanged.connect(self._show_cell)
        self.cell_export_button.clicked.connect(self._export_cell)
        self.cell_methods_button.clicked.connect(lambda: self.copy_cell_methods())
        self.cell_cancel_button.clicked.connect(self._stop_or_restart_cell)
        self.cell_series_button.clicked.connect(self._start_cell_series)
        self.finished.connect(self._cancel_cell)

    def _stop_or_restart_cell(self):
        if self._cell_cancel is None:
            self._refresh_cell()
        else:
            self._cancel_cell()
            self._cell_message = "Cancelled"
            self._show_cell()

    def _cancel_cell(self, *_args):
        if self._cell_cancel is not None:
            self._cell_cancel.set()
            self._page.tasks.cancel("cell_refinement")
            self._cell_cancel = self._cell_key = None

    def forget_cells(self) -> None:
        """No frame (Clear, frames replaced): the refined cells of the frame before go."""
        self._cancel_cell()
        self._cell_key = None
        self._cells = []
        self._cell_message = ""
        with QSignalBlocker(self.cell_phase_combo):
            self.cell_phase_combo.clear()
        self._show_cell()

    def _cell_source(self):
        """What the cells shown were refined from, compared by ``_same_cell``: the analysis by a weak reference and
        the assignment and orientations themselves (by identity; their ids alone could be those of objects freed)."""
        analysis = self._page.view_model.state.analysis
        assignment, orientations = self.model.cell_inputs(analysis)
        return (None if analysis is None else weakref.ref(analysis), tuple(self.model.phases), self.model.settings,
                self._crystal_result or orientations, assignment)

    def _same_cell(self, key) -> bool:
        if self._cell_key is None or key is None:
            return False
        (old, *same, old_orientations, old_assignment), (new, *now, orientations, assignment) = self._cell_key, key
        if (old is None) != (new is None) or (old is not None and (old() is None or old() is not new())):
            return False  # (an analysis freed since is never the one now, nor is none)
        return same == now and old_orientations is orientations and old_assignment is assignment

    def _refresh_cell(self, *_args):
        if self.tabs.currentWidget() is not self.cell_tab:
            return
        key = self._cell_source()
        if self._same_cell(key):
            self._show_cell()
            return
        self._cancel_cell()
        self._cell_key = key
        self._cells = []
        self.cell_phase_combo.clear()
        analysis = self._page.view_model.state.analysis
        if not self.model.active or analysis is None or analysis.kind != "giwaxs" or analysis.geometry is None:
            self._cell_message = "Open a GIWAXS frame and show a reference phase."
            self._show_cell()
            return
        cancelled = self._cell_cancel = Event()
        self._cell_message = "Refining unit cells"
        self._show_cell()
        phases, settings = key[1], key[2]
        assignment, automatic_axes = self.model.cell_inputs(analysis)
        orientations = self._crystal_result or automatic_axes

        def check_cancel():
            if cancelled.is_set():
                raise InterruptedError("Cancelled")

        self._page.tasks.submit(
            "cell_refinement",
            lambda: frame_cell_refinement(analysis, phases, settings, assignment=assignment,
                                          orientations=orientations, check_cancel=check_cancel),
            on_done=self._cell_ready, on_error=self._cell_failed)

    def _cell_ready(self, results):
        self._cell_cancel = None
        if not self._same_cell(self._cell_source()):
            self._refresh_cell()
            return
        self._cells = results
        self._cell_message = ""
        with QSignalBlocker(self.cell_phase_combo):
            self.cell_phase_combo.clear()
            self.cell_phase_combo.addItems([r["phase"] for r in results])
        self._show_cell()

    def _cell_failed(self, message, _details):
        self._cell_key = self._cell_cancel = None
        self._cell_message = message
        self._show_cell()

    def _show_cell(self, *_args):
        i = self.cell_phase_combo.currentIndex()
        fit = self._cells[i] if 0 <= i < len(self._cells) else None
        self.cell_export_button.setEnabled(bool(fit))
        self.cell_methods_button.setEnabled(bool(fit and cell_methods_text(fit)))
        self.cell_series_button.setEnabled(any(r["seeds"] for r in self._cells)
                                           and self._page.view_model.listed_frames() > 1)
        self.cell_cancel_button.setVisible(self._cell_cancel is not None or self._cell_key is None)
        self.cell_cancel_button.setText(tr("Cancel") if self._cell_cancel is not None else tr("Refine Cell"))
        self.cell_summary.setText(tr(self._cell_message))
        self.cell_fibre_label.clear()
        self.cell_calibration_label.hide()
        parameters, peaks = [], []
        if fit:
            self.cell_summary.setText(tr(fit["reason"]))
            if fit["ok"]:
                shift = (format_number(fit["zero_shift"], fit["zero_shift_error"])
                         if fit["zero_shift_error"] is not None else tr("0 (fixed)"))
                self.cell_summary.setText(trf("{system} · {n} peaks · χ²red {chi} · q shift {shift} Å⁻¹",
                                              system=tr(fit["system"]), n=len(fit["residuals"]),
                                              chi=format_number(fit["chi2_red"]), shift=shift))
                for key, value in fit["values"].items():
                    parameters.append((_units(key), format_number(value, fit["errors"][key]),
                                       format_number(fit["reference"][key], fit.get("reference_errors", {}).get(key),
                                                     compact=True, digits=5),
                                       percent_text(fit["strain"].get(key), fit["strain_errors"].get(key))))
                for row in fit["residuals"]:
                    residual = format_number(row["residual"], row["sigma"], value_only=True)
                    peaks.append((" ".join(map(str, row["hkl"])), format_number(row["q"], row["sigma"]),
                                  residual, tr("Yes")))
            else:
                for row in fit["seeds"]:
                    peaks.append((" ".join(map(str, row["hkl"])), format_number(row["q"], row["sigma"]),
                                  "—", tr("Available")))
            critical = fit["q_axis"].get("critical_angle_deg")
            basis = trf("Transmitted q (αc = {angle}°)", angle=f"{critical:g}") if critical else tr("Kinematic q")
            rank = trf("metric rank {rank}/{total}", rank=fit["metric_rank"], total=fit["metric_parameters"])
            self.cell_summary.setText(" · ".join((self.cell_summary.text(), rank, basis)))
            for row in fit.get("excluded", ()):
                peaks.append((str(row.get("candidate_hkl") or "—"), format_number(row["q"], row.get("sigma")),
                              "—", tr(row["reason"])))
            self.cell_fibre_label.setText("\n".join([*_sensitivity(fit), _fibre_text(fit.get("fibre_strain"))]))
        if fit:
            warnings = [trf(template, **{k: tr(v) if k == "direction" else v for k, v in values.items()})
                        for template, values in cell_notes(fit)]
            if warnings:
                self.cell_calibration_label.setText("\n".join(warnings))
                self.cell_calibration_label.show()
        _table(self.cell_values, parameters)
        self.cell_values.setVisible(bool(parameters))
        height = self.cell_values.horizontalHeader().sizeHint().height()
        self.cell_values.setMaximumHeight(height + sum(self.cell_values.rowHeight(i) for i in range(len(parameters))) + 4)
        _table(self.cell_peaks, peaks)

    def cell_methods(self, language: Optional[str] = None) -> str:
        """The frame's Methods paragraph and the cell refinement's of the phase shown after it, in ``language``
        (``en``, ``zh``; ``None``: the program's); ``""`` without a refined cell."""
        i = self.cell_phase_combo.currentIndex()
        fit = self._cells[i] if 0 <= i < len(self._cells) else None
        translate = in_chinese if (language or current_language()) == "zh" else str
        cell = cell_methods_text(fit, translate) if fit else ""
        if not cell:
            return ""
        frame = self._page.methods_text_of_frame(language)
        return f"{frame}\n\n{cell}" if frame else cell

    def copy_cell_methods(self, language: Optional[str] = None) -> None:
        language = language or current_language()
        text = self.cell_methods(language)
        if not text:
            self.cell_summary.setText(tr(NO_CELL_METHODS))
            return
        QApplication.clipboard().setText(text)
        name = f"{export_stem(self._page.view_model.state.analysis)}_cell_methods.txt"
        show_toast(self, tr(COPIED["zh" if language == "zh" else "en"]), level="ok",
                   action=(tr("Show"), lambda: self._page.show_methods_text(text, name)))

    def _cell_provenance(self):
        return {"analysis": analysis_metadata(self._page.view_model.state.analysis),
                "settings": self.model.settings.record(), "q_axis": self._cells[0]["q_axis"]}

    def _start_cell_series(self):
        from .cell_series_dialog import open_cell_series

        open_cell_series(self, tuple(self.model.phases), self._cells, self._cell_provenance())

    def _export_cell(self):
        analysis = self._page.view_model.state.analysis
        folder = self._page.export_target() or Path.home()
        name, _ = QFileDialog.getSaveFileName(self, tr("Export Refined Cells"),
                                              str(folder / (export_stem(analysis) + "_cells.json")),
                                              tr("JSON files (*.json)"))
        if not name:
            return
        path = Path(name)
        notes = {fit["phase"]: [template.format(**values) for template, values in cell_notes(fit)]
                 for fit in self._cells if cell_notes(fit)}
        payload = {**self._cell_provenance(), "cell_refinement": self._cells, **({"notes": notes} if notes else {})}
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_finite(payload), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        except OSError as error:
            self.cell_summary.setText(trf("Could not write {file}. {error}", file=path.name, error=str(error)))
            return
        show_toast(self, trf("Wrote {files}.", files=path.name), level="ok",
                   action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))))
