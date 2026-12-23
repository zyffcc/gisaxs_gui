"""Showing a comparison: the summary, the tables, the three plots, and saving them.

Long series names (“abc_xy_runA_10s_5hz_012_00001”) are shortened for the legends, the result tables,
the summary and the rail (``display_names``: “runA_012”); the editable Series table, the tooltips, the
CSV and the JSON keep the full names.

The change plot marks each series' odd frames with a × in its colour; the paths plot marks where each path
starts (a hollow ○: its first kept frame) and ends (a filled ■: its last). These marks have no legend entry of
their own (``CurvePlot.set_curves(legend=…)``). Plots are saved on the light plot palette (``export_plot``).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt5.QtCore import QUrl, Qt
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QFileDialog, QTableWidgetItem

from src.gimap.app.presentation.components import text_color
from src.gimap.app.presentation.components.curve_plot import CURVE_COLORS, Marker
from src.gimap.app.presentation.components.curve_plot_parts import LineStyle
from src.gimap.app.presentation.components.plot_export import PLOT_FILE_FILTER, export_plot
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.stage_text import axis_symbol, change_text, odd_reason

from ..application import DIFFERENCE_NOTE, METHOD
from .errors import error_text
from .labels import _frame_ranges, _same_text, difference_text, display_names
from .samples import SAMPLES_APART_TIP, intensity_label, is_sample, sample_title, samples_only
from .views.compare_page_view import EMPTY_TEXT, EMPTY_TITLE, GROUP_COLUMN, fit_columns, fit_to_rows

FAILED_TITLE = "Could not compare these series"
FAILED_HINT = ("Remove the series that does not fit (Series step) or widen the range (Whole Range, Compare step): "
               "the series are compared again by themselves.")
WAITING_TEXT = "The comparison appears here when it is ready."
LONE_TITLE = "One curve"
NOT_LEVELLED_CELL = "not yet"
NOT_LEVELLED_TIP = "Still changing at the last frame: the change has not levelled off."
PEAK_MOVING_TIP = "Still changing at the last frame: its strongest peak still moves."
"""The “not yet” tip of a series whose strongest peak still moves (``SeriesResult.peak_moving``)."""
DRIFT_LINE = ("strongest peak: moves steadily from about {start} to {end} {unit} ({widths} of its widths) without "
              "changing course; the stage boundaries may come from that move, not from a change of course in the "
              "sample.")
"""Under the stages of a series whose strongest peak drifts steadily (``SeriesResult.drift``)."""
LONE_TEXT = "Add another sample or a series to compare this curve with."
METHOD_LINE = "Method: log I on the shared q range, odd frames left out"
"""The Compare step's one line on the method; the whole of it (``METHOD``, also in every record) is its tooltip."""
ODD_LEFT_OUT = ("1 odd frame left out (below).", "{n} odd frames left out (below).")
START_MARK = Marker("o", 9.0, hollow=True)
"""Where a path starts: the series' first kept frame."""
END_MARK = Marker("s", 9.0)
"""Where a path ends: the series' last kept frame."""
SAMPLE_LEVEL = LineStyle(width=1.4, style=Qt.DashLine)
"""A sample (one curve) on the change plot: a level across the series, where it lies along the main change."""
SAMPLE_MARK = Marker("d", 11.0)
"""A sample (one curve) on the paths plot: one point, where it lies among the paths of the series."""
ODD_MARK = Marker("x", 10.0)
"""An odd frame on the change plot (left out of the comparison), in the colour of its series (big enough to
read as a ×, not a dot, on a line of the same colour)."""

def series_color(index: int) -> str:
    return CURVE_COLORS[index % len(CURVE_COLORS)]


CHANGED = "How much each series changed from its start to its end state (curves about x % apart): {changes}."
"""How much each series changed itself (``SeriesResult.change_percent``), the same measure as “% apart”."""
SUDDEN = "{name} changed suddenly between frames {before} and {after}: {share} % of its overall change."
GRADUAL = "{name}: no sudden step."
SKIPPED = "{text} (Odd frames between them are left out.)"
APART_TIP = ("“x % apart”: the two curves differ by about x % in intensity, on average over q (10 % apart: about "
             "10 %). The end state is the mean of the last fifth of a series' frames (at most {frames}), the start "
             "state of the first fifth, odd frames left out. The curves are compared as log₁₀ I on the q range every "
             "series covers (in shape: each frame's mean level removed); x = 100 × (10^RMS − 1), with RMS the root "
             "mean square of the difference of two states. “From start to end state”: the same x between a series' "
             "own start and end states.")
MAIN_CHANGE = "Main change {n} ({share} % of the variation)"
"""A principal component of the frames of every series (PCA), with its share of their variation."""
PLOT_TITLES = {"change": "Save Change Plot", "paths": "Save Paths Plot", "end_states": "Save End States Plot",
               "curves": "Save Curves Plot"}


EXCLUDED_POINTS = "{n} points left out, where the series do not all have data ({where}): a peak there is not compared."
SHOWN_POSITIONS = 4
"""Runs of positions named in that warning, at most (the record lists all of them: ``excluded_x``)."""


def axis_unit(label) -> str:
    """The unit in brackets at the end of an axis label (“q (Å⁻¹)” → “Å⁻¹”); empty without one."""
    label = str(label or "")
    return label[label.rfind("(") + 1:label.rfind(")")] if label.endswith(")") and "(" in label else ""


def _positions(label: str, values) -> str:
    """``q (Å⁻¹) = 0.152–0.159, 0.31``: where points were left out, neighbouring grid points as one run."""
    values = sorted(float(value) for value in values)
    steps = np.diff(values)
    step = float(steps[steps > 0].min()) if np.any(steps > 0) else 0.0
    runs = []
    for value in values:
        if runs and value - runs[-1][1] <= 1.5 * step:
            runs[-1][1] = value
        else:
            runs.append([value, value])
    shown = ", ".join(f"{low:.4g}" if low == high else f"{low:.4g}–{high:.4g}" for low, high in runs[:SHOWN_POSITIONS])
    return f"{label} = {shown}" + (", …" if len(runs) > SHOWN_POSITIONS else "")

class CompareRenderMixin:
    """Needs the widgets of ``ComparePageView``, ``series``, ``comparison`` with ``_compared`` (the series it
    was made from), ``failure_reason()``, ``service`` and ``_status``."""

    def _connect_result_controls(self) -> None:
        for spin in (self.q_low_spin, self.q_high_spin):
            spin.valueChanged.connect(lambda _value: self._range_edited())
        self.whole_range_button.clicked.connect(self.whole_range)
        self.end_spin.valueChanged.connect(lambda _value: self._schedule())
        self.shape_check.toggled.connect(lambda _on: self._schedule())
        self.x_axis_combo.currentIndexChanged.connect(lambda _index: self._x_axis_chosen())
        self.component_combo.currentIndexChanged.connect(lambda _index: self._draw_change())
        self.distance_combo.currentIndexChanged.connect(lambda _index: self._fill_distances() if self.comparison else None)
        self.save_series_action.triggered.connect(lambda: self.save_series_table())
        self.save_frames_action.triggered.connect(lambda: self.save_frames_table())
        self.save_change_action.triggered.connect(lambda: self._save_plot(self.change_plot, "change"))
        self.save_paths_action.triggered.connect(lambda: self._save_plot(self.paths_plot, "paths"))
        self.save_end_action.triggered.connect(  # (samples of one curve each: their curves, no end states)
            lambda: self._save_plot(self.end_plot, "curves" if samples_only(self.comparison) else "end_states"))

    def _render(self) -> None:
        comparison = self.comparison if self.comparison_current() else None
        self.end_spin.setSuffix(" " + tr("frame" if self.end_spin.value() == 1 else "frames"))
        self.method_label.setText(tr(METHOD_LINE))
        self.method_label.setToolTip(tr(METHOD))
        has = comparison is not None
        self.plot_stack.setCurrentWidget(self.plots_page if has else self.empty_page)
        for combo in (self.x_axis_combo, self.component_combo):
            combo.setEnabled(has)
        for widget in (self.results_table, self.details_section):
            widget.setVisible(has)
        if not has:
            self.window_warning.hide()
            self.window_frames.hide()
            self._shown_names = []
            self._show_waiting()
            self.results_table.setRowCount(0)
            self.results_table.setColumnHidden(GROUP_COLUMN, True)
            self.distance_table.setRowCount(0)
            self.distance_table.setColumnCount(0)
            for table in (self.results_table, self.distance_table):
                fit_to_rows(table)
            self.distance_row.hide()
            self.distance_table.hide()
            self.details_label.setText("")
            self.details_label.setToolTip("")
            for plot in (self.change_plot, self.paths_plot, self.end_plot):
                plot.set_curves([])
                plot.reset_view()
            self.component_combo.clear()
            self._arrange(None)
            return
        self._shown_names = display_names(comparison.names)
        self._show_windows(comparison)
        only = self._arrange(comparison)
        self.summary_card.show()
        note = tr(DIFFERENCE_NOTE) if len(comparison.results) >= 2 else ""
        self.summary_label.setText("\n".join(filter(None, (self.window_warning.text(), self._summary(), note))))
        self.summary_label.setToolTip(tr(SAMPLES_APART_TIP) if only else trf(APART_TIP, frames=comparison.end_frames)
                                      if len(comparison.results) >= 2 else "")
        self._fill_results()
        self._fill_distances()
        self.details_label.setText(self._details())
        self.details_label.setToolTip(self._stage_changes())  # where each stage changed most (also in the record)
        with_signals_blocked = self.component_combo.blockSignals(True)
        current = max(0, self.component_combo.currentIndex())
        self.component_combo.clear()
        for index in range(comparison.results[0].scores.shape[1]):
            share = 100.0 * float(comparison.explained[index])
            self.component_combo.addItem(trf(MAIN_CHANGE, n=index + 1, share=f"{share:.0f}"), index)
        self.component_combo.setCurrentIndex(min(current, self.component_combo.count() - 1))
        self.component_combo.blockSignals(with_signals_blocked)
        self._keep_time_axis()
        self._draw_change()
        self._draw_paths()
        self._draw_end()

    def _show_waiting(self) -> None:
        """No comparison to show: the empty state and the summary say why — no series yet, a comparison on
        its way, or the reason the listed series could not be compared."""
        reason = self.failure_reason()  # the English of the error (“no common q range”): said in zh too
        failure = error_text(reason) if reason else ""
        if self._reading:
            self.empty_state.set_content(tr("Reading curve files …"),
                                         tr("The comparison continues after the queued imports finish."), "")
            self.summary_label.setText(tr("Reading curve files …"))
        elif failure:
            self.empty_state.set_content(tr(FAILED_TITLE), failure + "\n" + tr(FAILED_HINT), "")
            self.summary_label.setText(tr("Could not compare: {reason}").format(reason=failure))
        elif self.lone_curve():
            self.empty_state.set_content(tr(LONE_TITLE), tr(LONE_TEXT), tr("Add"))
            self.summary_label.setText(tr(LONE_TEXT))
        elif self.series:
            self.empty_state.set_content(tr("Comparing …"), tr(WAITING_TEXT), "")
            self.summary_label.setText(tr(WAITING_TEXT))
        else:  # no series: the empty state on the right and the rail's “Add a series” say it, not a third line
            self.empty_state.set_content(tr(EMPTY_TITLE), tr(EMPTY_TEXT), tr("Add"))
            self.summary_label.setText("")
        self.summary_card.setVisible(bool(failure) or bool(self.series))

    def _shown(self, index: int) -> str:
        """The name shown for series ``index`` of the comparison (short when the names are long)."""
        names = getattr(self, "_shown_names", None) or []
        return names[index] if index < len(names) else self.comparison.results[index].name

    # -- text and tables ------------------------------------------------------------------------

    def _label(self, index: int, row: Optional[int]) -> str:
        """A short name of a frame: “frame 89” for a frame of a multi-frame file, else the file's stem
        (``index``: a series of the comparison, whose frames may no longer be the page's)."""
        labels = self._compared[index].labels if index < len(self._compared) else ()
        if row is None:
            return "—"
        label = labels[row] if row < len(labels) else str(row + 1)
        frame = re.search(r" frames? (\d+)(?:[–-](\d+))? of \d+(?: \(\+\d+ summed\))?$", str(label))
        if frame is not None:
            if frame[2] is not None:
                return tr("frames {first}–{last}").format(first=frame[1], last=frame[2])
            return tr("frame {n}").format(n=frame[1])
        if " #" in label:
            return tr("frame {n}").format(n=label.rsplit(" #", 1)[1].split(" ")[0])
        stem = Path(label).stem
        return stem if len(stem) <= 22 else stem[:9] + "…" + stem[-12:]

    def _set_result_step(self, comparison):
        self.step_rail.set_state("results", "ok", self._results_detail(comparison))

    def _show_windows(self, comparison):
        lines = [tr("Frames used · Start → End")]
        same = []
        for i, result in enumerate(comparison.results):
            if is_sample(result):  # one curve: no start and end of its own
                continue
            first, last = result.start_frame_numbers, result.end_frame_numbers
            name = self._shown(i)
            line = f"{name} · {_frame_ranges(first)} → {_frame_ranges(last)}"
            points = self._compared[i].file_points
            if points:
                low, high = min(points), max(points)
                count = str(low) if low == high else f"{low}–{high}"
                line += " · " + trf("{n} input points per frame", n=count)
            lines.append(line)
            if first == last:  # (one usable frame: each state takes at most half the kept frames)
                same.append(name)
        if len(comparison.results) >= 2:
            lines.append(tr(DIFFERENCE_NOTE))
        self.window_frames.setText("\n".join(lines))
        self.window_frames.show()
        warnings = []
        if same:
            warnings.append(trf("Start and end use the same frames for {names}.", names=", ".join(same)))
            warnings.append(tr("Each series needs two usable frames to compare separate states."))
        if comparison.excluded_x:
            warnings.append(trf(EXCLUDED_POINTS, n=len(comparison.excluded_x),
                                where=_positions(comparison.x_label, comparison.excluded_x)))
        mixed = [self._shown(i) for i, item in enumerate(self._compared) if any(item.mixed_separators)]
        if mixed:
            warnings.append(trf("Mixed separators in {names}. Check point counts. Mark missing intensities with nan.",
                                names=", ".join(mixed)))
        self.window_warning.setText("\n".join(warnings))
        self.window_warning.setVisible(bool(warnings))

    def _summary(self) -> str:
        comparison = self.comparison
        count = len(comparison.results)
        names = [self._shown(index) for index in range(count)]
        lines = []
        converted = [names[i] for i, item in enumerate(self._compared) if "nm" in item.file_q_units or item.missing_q_unit == "nm"]
        for index, item in enumerate(self._compared):
            if item.missing_q_unit:
                unit = "nm⁻¹" if item.missing_q_unit == "nm" else "Å⁻¹"
                lines.append(trf("{name} · chosen for files without units: {unit}", name=names[index], unit=unit))
        if converted:
            lines.append(trf("Converted q from nm⁻¹ to Å⁻¹ for {names}.", names=", ".join(converted)))
        if samples_only(comparison):
            lines += self._sample_summary(names)
        elif count == 2:
            lines.append(tr("{a} and {b}: end states {end} % apart ({start} % at the start).").format(
                a=names[0], b=names[1], end=difference_text(comparison.distance[0, 1]),
                start=difference_text(comparison.start_distance[0, 1])))
        elif count >= 3:
            lines += self._group_lines(names)
            if len(set(comparison.groups)) > 1:
                lines.append(self._apart_line(comparison.distance, names, start=False))
            lines.append(self._apart_line(comparison.start_distance, names, start=True))
        series = [index for index, result in enumerate(comparison.results) if not is_sample(result)]
        if series:  # each series against itself, after the series against each other (a sample has one curve)
            lines.append(trf(CHANGED, changes=", ".join(
                f"{names[index]} {difference_text(comparison.results[index].change_percent)} %" for index in series)))
        lines += [text for text in (self._step_text(index, names[index]) for index in series) if text]
        if count >= 2 and not comparison.shape_only:
            lines.append(tr("The percentage shows how much the curves differ. Check the intensities to see which is stronger."))
        # (The share of the first main change: the change plot's “Component 1 (… %)”.)
        odd = sum(len(result.odd) for result in comparison.results)
        if odd:
            lines.append(trf(ODD_LEFT_OUT[0] if odd == 1 else ODD_LEFT_OUT[1], n=odd))
        lines += self._sample_notes(names)
        return "\n".join(lines)

    def _step_text(self, index: int, name: str) -> str:
        """Whether series ``index`` changed suddenly (between which frames) or gradually: one sentence, or ``""``."""
        step = getattr(self.comparison.results[index], "step", None)
        if step is None:
            return ""
        text = trf(SUDDEN if step.sudden else GRADUAL, name=name, before=step.before + 1, after=step.after + 1,
                   share=f"{step.percent:.0f}")
        return trf(SKIPPED, text=text) if step.sudden and step.after - step.before > 1 else text

    def _group_lines(self, names: list[str]) -> list[str]:
        members: dict[int, list[str]] = {}
        for name, group in zip(names, self.comparison.groups):
            members.setdefault(int(group), []).append(name)
        if len(members) == 1:
            return [tr("No clear groups. Check pairwise differences between end states.")]
        return [tr("Group {n}: {names}").format(n=group, names=", ".join(found)) for group, found in sorted(members.items())]

    @staticmethod
    def _apart_line(matrix: np.ndarray, names: list[str], *, start: bool) -> str:
        """Which series differs most, with one value when its distances print the same."""
        values = np.array(matrix, dtype=float)
        np.fill_diagonal(values, np.nan)
        apart = values[np.isfinite(values)]
        if apart.size and _same_text(float(apart.min()), float(apart.max())):  # no series stands out
            return (tr("At the start, every two series are {value} % apart.") if start else
                    tr("The end states of every two series are {value} % apart.")).format(value=difference_text(apart.min()))
        far = int(np.nanargmax(np.nanmean(values, axis=1)))
        low, high = float(np.nanmin(values[far])), float(np.nanmax(values[far]))
        if _same_text(low, high):
            return (tr("At the start, {name} differs most ({value} %).") if start else
                    tr("{name} differs most from the others (end states {value} % apart).")).format(
                name=names[far], value=difference_text(low))
        return (tr("At the start, {name} differs most ({low}–{high} %).") if start else
                tr("{name} differs most from the others (end states {low}–{high} % apart).")).format(
            name=names[far], low=difference_text(low), high=difference_text(high))

    def _fill_results(self) -> None:
        comparison = self.comparison
        table = self.results_table
        table.setRowCount(len(comparison.results))
        for row, result in enumerate(comparison.results):
            group = str(comparison.groups[row]) if len(comparison.results) >= 3 else "—"  # (groups of 3 or more)
            cells = self._sample_cells(row, [self._shown(row), group, str(result.rows),
                                             str(len(result.odd)), str(result.stages.count) if result.stages else "—",
                                             self._label(row, result.half_row), self._label(row, result.ninety_row)])
            going_on = result.half_row is not None and result.ninety_row is None and cells[-1] == "—"
            if going_on:  # (the change has not levelled off by the last frame)
                cells[-1] = tr(NOT_LEVELLED_CELL)
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if column == 0:
                    item.setToolTip(result.name)
                elif going_on and column == len(cells) - 1:
                    item.setToolTip(tr(PEAK_MOVING_TIP if getattr(result, "peak_moving", False) else NOT_LEVELLED_TIP))
                table.setItem(row, column, item)
        table.setColumnHidden(GROUP_COLUMN, len(comparison.results) < 3)
        self._color_names(table)
        fit_columns(table)
        fit_to_rows(table)

    def _color_names(self, *tables) -> None:
        """The series' names in the colour of their curves — lighter on a dark theme, where the curve colours
        are too faint for text (again on every switch of the theme)."""
        for table in tables or (self.results_table, self.distance_table):
            for row in range(table.rowCount()):
                item = table.item(row, 0)
                if item is not None:
                    item.setForeground(_brush(text_color(series_color(row))))

    def _fill_distances(self) -> None:
        comparison = self.comparison
        table = self.distance_table
        count = len(comparison.results)
        self.distance_row.setVisible(count >= 2)
        table.setVisible(count >= 2)
        names = [self._shown(index) for index in range(count)]
        table.setColumnCount(count + 1)
        table.setHorizontalHeaderLabels([""] + names)
        for column, result in enumerate(comparison.results, start=1):
            table.horizontalHeaderItem(column).setToolTip(result.name)
        table.setRowCount(count)
        start = self.distance_combo.currentData() == "start" and not samples_only(comparison)
        values = comparison.start_distance if start else comparison.distance
        for row, name in enumerate(names):
            item = QTableWidgetItem(name)
            item.setToolTip(comparison.results[row].name)
            table.setItem(row, 0, item)
            for column in range(count):
                table.setItem(row, column + 1, QTableWidgetItem("—" if row == column else f"{difference_text(values[row, column])} %"))
        self._color_names(table)
        fit_columns(table)
        fit_to_rows(table)

    def _refit_names(self) -> None:
        """The columns fitted to their names and titles again (after a font change)."""
        if self.comparison is None:
            return
        for table in (self.results_table, self.distance_table):
            fit_columns(table)
            fit_to_rows(table)

    def _details(self) -> str:
        comparison = self.comparison
        axis = axis_symbol(comparison.x_label)
        lines = []
        for index, result in enumerate(comparison.results):
            stages = result.stages
            if stages is not None:
                ranges = ", ".join(f"{self._label(index, first)}–{self._label(index, last)}" for first, last in stages.ranges())
                lines.append(tr("{name}: {count} stages ({ranges})").format(name=result.name, count=stages.count, ranges=ranges)
                             if stages.count > 1 else tr("{name}: one stage").format(name=result.name))
                drift = getattr(result, "drift", None)
                if drift is not None and stages.count > 1:
                    lines.append("   " + trf(DRIFT_LINE, start=f"{drift[0]:.3g}", end=f"{drift[1]:.3g}",
                                             unit=axis_unit(comparison.x_label), widths=f"{drift[2]:.2g}"))
            for frame in result.odd:
                lines.append("   " + tr("odd: {label} — {why}").format(label=self._label(index, frame.row),
                                                                       why=odd_reason(frame, axis)))
        return "\n".join(lines)

    def _stage_changes(self) -> str:
        """“film_A — Stage 1 → 2: grows most at qy …”: what changed most from one stage to the next, every series
        (the tooltip of the folded details, as In-situ series does for its stages line)."""
        axis = axis_symbol(self.comparison.x_label)
        return "\n".join(f"{result.name} — {change_text(change, axis)}" for result in self.comparison.results
                         if result.stages is not None for change in result.stages.stage_changes())

    # -- plots ------------------------------------------------------------------------------------

    def _draw_change(self) -> None:
        comparison = self.comparison
        if comparison is None:
            return
        component = max(0, self.component_combo.currentData() or 0)
        key = self.x_axis_combo.currentData() or "frame"
        lines, marks = [], []  # ``(curve, colour)``: a line per series; its odd frames as ×, over every line
        levels = []  # ``(name, score, colour)``: each sample, drawn across the series once their x range is known
        for index, result in enumerate(comparison.results):
            if component >= result.scores.shape[1]:
                continue
            if is_sample(result):
                if np.isfinite(result.scores[0, component]):
                    levels.append((self._shown(index), float(result.scores[0, component]), series_color(index)))
                continue
            odd = sorted({frame.row for frame in result.odd})
            rows = np.setdiff1d(np.arange(result.rows), odd).astype(int)
            name, color = self._shown(index), series_color(index)
            times = self._times(index) if key == "time" else None
            if key == "time" and times is None:
                continue  # (a series added since, without time: the axis goes back to frames)
            for kept, chosen, label in ((lines, rows, name), (marks, np.array(odd, dtype=int), f"{name} (odd)")):
                chosen = chosen[np.isfinite(result.scores[chosen, component])]
                if times is not None:
                    chosen = chosen[np.isfinite(times[chosen])]
                if chosen.size:
                    x = (times[chosen] if times is not None else chosen / max(result.rows - 1, 1) if key == "share"
                         else chosen + 1.0)
                    kept.append(((label, x.astype(float), result.scores[chosen, component]), color))
        xs = [x for (_name, x, _y), _color in lines]
        span = (min(float(x.min()) for x in xs), max(float(x.max()) for x in xs)) if xs else (0.0, 1.0)
        flat = [((name, np.array(span), np.array([score, score])), color) for name, score, color in levels]
        shown = lines + flat + marks
        self.change_plot.set_labels(tr({"share": "share of the series", "time": "time (s)"}.get(key, "frame")),
                                    trf("main change {n}", n=component + 1))
        self.change_plot.set_curves([curve for curve, _color in shown], [color for _curve, color in shown],
                                    markers=[False] * (len(lines) + len(flat)) + [ODD_MARK] * len(marks),
                                    legend=[True] * (len(lines) + len(flat)) + [False] * len(marks),
                                    line_styles=[None] * len(lines) + [SAMPLE_LEVEL] * len(flat) + [None] * len(marks))

    def _draw_paths(self) -> None:
        comparison = self.comparison
        self.paths_plot.set_title(tr("Paths through the two main changes"))
        if comparison.results[0].scores.shape[1] < 2:
            self.paths_plot.set_curves([])  # its empty text (the view): a second main change is needed
            return
        clouds, ends = [], []  # ``(curve, colour, marker)``: the kept frames as dots; where each path starts and ends
        for index, result in enumerate(comparison.results):
            odd = {frame.row for frame in result.odd}
            rows = [row for row in range(result.rows) if row not in odd]
            name, color = self._shown(index), series_color(index)
            if is_sample(result):  # one point, no path
                clouds.append(((name, result.scores[:1, 0], result.scores[:1, 1]), color, SAMPLE_MARK))
                continue
            clouds.append(((name, result.scores[rows, 0], result.scores[rows, 1]), color, True))
            for row, mark, which in ((rows[:1], START_MARK, "first"), (rows[-1:], END_MARK, "last")):
                if row:
                    ends.append(((f"{name} ({which})", result.scores[row, 0], result.scores[row, 1]), color, mark))
        shown = clouds + ends  # the marks over every cloud
        self.paths_plot.set_curves([curve for curve, _color, _mark in shown], [color for _curve, color, _mark in shown],
                                   markers=[mark for _curve, _color, mark in shown],
                                   legend=[True] * len(clouds) + [False] * len(ends))

    def _draw_end(self) -> None:
        comparison = self.comparison
        # Crop the displayed common grid, never the source or the full mean intensity curves.
        # Keep interior bins (including missing values) so a range change cannot bridge a gap.
        span = slice(None)
        if self._compared_settings.q_range is not None:
            low, high = comparison.compared[[0, -1]]
            span = slice(comparison.q.searchsorted(low), comparison.q.searchsorted(high, side="right"))
        x = comparison.q[span]
        curves = [(self._shown(index), x, result.end_curve[span]) for index, result in enumerate(comparison.results)]
        counts = [len(result.end_frame_numbers) for result in comparison.results]
        used = str(min(counts)) if min(counts) == max(counts) else f"{min(counts)}–{max(counts)}"
        title = sample_title(comparison) or (tr("End states · Last usable frame") if max(counts) == 1
                                             else trf("End states · Mean intensity ({n} frames)", n=used))
        self.end_plot.set_title(title)
        self.end_plot.set_labels(comparison.x_label, intensity_label(self._compared))  # (as measured)
        self.end_plot.set_curves(self._offset(curves), [series_color(index) for index in range(len(curves))])

    def _end_description(self) -> str:
        """Record the comparison window and contributing frames, without adding paths to the plot."""
        result = self.comparison
        low, high = result.compared[[0, -1]]
        mode = "shape only" if result.shape_only else "shape and overall intensity"
        what = "Curves of the samples" if samples_only(result) else "End states"
        lines = [f"GIMaP Compare. {what} on the original intensity scale.",
                 f"Comparison: {mode}. {result.x_label} {low:.12g}–{high:.12g}.", DIFFERENCE_NOTE]
        if self.offset_check.isChecked() and len(result.results) > 1:
            lines.append("Drawn offset: each curve 10 times (log axis) or one step (linear axis) above the one before; "
                         "the legend gives the factor.")
        if result.excluded_x:
            lines.append(f"{len(result.excluded_x)} points excluded for insufficient shared data.")
        for i, series in enumerate(result.results, 1):
            if not is_sample(series):
                lines.append(f"Series {i} end frames: {_frame_ranges(series.end_frame_numbers)}")
        return "\n".join(lines)

    # -- saving -------------------------------------------------------------------------------------

    def save_series_table(self, path=None) -> Optional[Path]:
        return self._save_table(path, "compare_series.csv", tr("Save Table of Every Series"), self.service.export_series_table)

    def save_frames_table(self, path=None) -> Optional[Path]:
        return self._save_table(path, "compare_frames.csv", tr("Save Table of Every Frame"), self.service.export_frames_table)

    def _save_table(self, path, name: str, title: str, write) -> Optional[Path]:
        if self.comparison is None:
            return None
        if not self.comparison_current():  # a series added, removed or renamed since: the rows would not match
            self._status(lambda: tr("The series or settings changed: save when they are compared again."), "warning")
            return None
        path = path or QFileDialog.getSaveFileName(self, title, self._suggest_export(name), "CSV (*.csv)")[0]
        if not path or not self.comparison_current():
            return None  # a modal file dialog can deliver callbacks that change the series
        try:
            written = write(list(self._compared), self.comparison, Path(path))  # the series it was made from
        except (OSError, ValueError) as exc:
            self._status(lambda error=str(exc): tr("Could not save: {error}").format(error=error), "error")
            return None
        self._written(lambda: tr("Saved {name} and its record.").format(name=written.name), written)
        return written

    def _save_plot(self, plot, name: str, path=None) -> Optional[Path]:
        if not self.comparison_current():
            if self.comparison is not None:
                self._status(lambda: tr("The series or settings changed: save when they are compared again."), "warning")
            return None
        title = tr(PLOT_TITLES.get(name, "Save Plot"))  # which of the three plots: the dialogs look alike
        path = path or QFileDialog.getSaveFileName(self, title, self._suggest_export(f"compare_{name}.png"),
                                                   PLOT_FILE_FILTER)[0]
        if not path or not self.comparison_current():
            return None  # a modal file dialog can deliver callbacks that change the series
        try:
            description = self._end_description() if plot is self.end_plot else ""
            export_plot(plot, path, description=description)
        except (OSError, ValueError, RuntimeError) as exc:
            self._status(lambda error=str(exc): tr("Could not save: {error}").format(error=error), "error")
            return None
        self._written(lambda name=Path(path).name: tr("Saved {name}.").format(name=name), Path(path))
        return Path(path)

    def _written(self, text, path: Path) -> None:
        """A file was written: say so (``text``: the line, or a function that makes it), with Open Folder."""
        folder = Path(path).resolve().parent
        self._export_folder = folder
        if getattr(self, "_saving_all", None) is not None:  # Save All: one message when it is done
            self._saving_all.append(Path(path))
            return
        self._status(text, "ok", toast=True,
                     action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))))


def _brush(color: str):
    from PyQt5.QtGui import QBrush, QColor

    return QBrush(QColor(color))


__all__ = ["END_MARK", "FAILED_HINT", "FAILED_TITLE", "ODD_MARK", "START_MARK", "WAITING_TEXT", "CompareRenderMixin",
           "display_names", "series_color"]
