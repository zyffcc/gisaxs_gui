"""The state shown: its pattern, its values and the ranked angles for the next frame."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtWidgets import QTableWidgetItem

from src.gimap.app.presentation.components.plot_export import PLOT_FILE_FILTER, export_plot
from src.gimap.app.presentation.i18n import tr, trf

from ..application import pictures
from ..application.record import image_entry
from ..application.models import MISFIT_LIMIT, Advice, Result
from ..application.summary import bar, is_indication, other_solutions, radius_distribution
from .angle_rows import AngleRow, AngleRows
from .reference_frames import BareFramesDialog
from .texts import EXCESS, GROUPS, NAMES, interval, joined, name_of, number
from .values_table import Interval, Row
from .views.spray_page_view import ImageFramesDialog

DIVERGING = "CET-D1"
RESIDUAL_LIMIT = 5.0
"""The residual's colours end at this many standard deviations."""


def _image_suffixes(paths: list[Path]) -> str:
    """Short, literal identifiers for long names with one shared prefix and extension."""
    if not 1 <= len(paths) <= 4 or all(len(path.name) <= 40 for path in paths):
        return ""
    matches = [re.fullmatch(r"(.*\D)(\d{1,9})", path.stem) for path in paths]
    if not all(matches) or len({path.suffix for path in paths}) != 1:
        return ""
    numbers = [match[2] for match in matches]
    if len({match[1] for match in matches}) != 1 or len(set(numbers)) != len(paths):
        return ""
    return ", ".join(numbers)


class PanelsMixin:
    """Needs the widgets of the view, ``analysis`` and ``draw_course``."""

    def _init_panels(self) -> None:
        self.bare_dialog = None
        self.chips["substrate"].clicked.connect(self._show_bare_frames)
        self.frames_dialog = None
        self.frames_button.clicked.connect(self._show_image_frames)
        self._save_anchor = None
        self._number_shown: int | None = None
        self._angle_state: int | None = None
        self._picture_kind, self._colormap = "measured", self.pattern_view.colormap_combo.currentText()
        self._fitting: int | None = None
        self._angle_rows = AngleRows(self.angles_box, self.choose_angle)
        self.picture_control.activated.connect(lambda _index: self._show_picture())
        self.angle_combo.activated.connect(lambda _index: self._show_picture())
        self.previous_button.clicked.connect(lambda: self.step_state(-1))
        self.next_button.clicked.connect(lambda: self.step_state(1))
        self.newest_check.toggled.connect(lambda on: self.show_state() if on else None)
        self.values_table.quantityChosen.connect(lambda _key: self.draw_course())
        self.fit_button.clicked.connect(self.fit_shown)
        self.sem_button.clicked.connect(self.compare_with_sem)
        self.values_table.choose(EXCESS)
        self.pattern_view.levels.state_for("residual").auto = False
        self.pattern_view.levels.state_for("residual").fixed = (-RESIDUAL_LIMIT, RESIDUAL_LIMIT)

    # -- which state -------------------------------------------------------------------------------------------

    def shown(self) -> Result | None:
        """The result shown."""
        results = self.analysis.run.results if self.analysis is not None else []
        if not results:
            return None
        if self.newest_check.isChecked() and self._save_anchor is not None:
            owner, index = self._save_anchor
            if owner is self.analysis and index < len(results):
                return results[index]
        if self.newest_check.isChecked() or self._number_shown is None or self._number_shown >= len(results):
            return results[-1]
        return results[self._number_shown]

    def results_cleared(self) -> None:
        """Another run (or the same one again): nothing is shown of the one before."""
        if self.bare_dialog is not None:
            self.bare_dialog.close()
        if self.frames_dialog is not None:
            self.frames_dialog.close()
        self._number_shown = self._angle_state = None
        with QSignalBlocker(self.newest_check):
            self.newest_check.setChecked(True)
        self.pattern_view.clear()
        self.show_state()
        self.draw_course()

    def results_changed(self, number: int | None) -> None:
        """A new state (``None``), or a fit of state ``number``."""
        shown = self.shown()
        if number is None or (shown is not None and shown.number == number):
            self.show_state()
        self.draw_course()

    def choose_state(self, position: int) -> None:
        """Show one state; the page then stays with it."""
        results = self.analysis.run.results if self.analysis is not None else []
        if not results:
            return
        self._number_shown = min(max(position, 0), len(results) - 1)
        with QSignalBlocker(self.newest_check):
            self.newest_check.setChecked(False)
        self.show_state()
        self.draw_course()

    def step_state(self, step: int) -> None:
        shown = self.shown()
        if shown is not None:
            self.choose_state(shown.number + step)

    def show_state(self) -> None:
        """The pattern, the values and the angles of the state shown."""
        result = self.shown()
        count = len(self.analysis.run.results) if self.analysis is not None else 0
        self.previous_button.setEnabled(result is not None and result.number > 0)
        self.next_button.setEnabled(result is not None and result.number + 1 < count)
        if result is None:
            self.state_label.setText(tr("No state yet"))
            self.frame_label.setText("")
            self.frame_label.setToolTip("")
        else:
            self.state_label.setText(trf("State {n} of {total}", n=result.number + 1, total=count))
            self.frame_label.setText(self._frame_text(result))

        self._fill_angles(result)
        self._show_picture()
        self._show_values(result)
        self.show_advice()

    @staticmethod
    def _frame_text(result: Result) -> str:
        parts = [trf("State αi {angle}°", angle=f"{result.facts.alpha_deg:.6g}"), Path(result.facts.path).name]
        if result.since_pulse is not None:
            parts.append(trf("{seconds} s after pulse {n}", seconds=f"{result.since_pulse:.1f}", n=result.pulse))
        if len(result.files) > 1:
            parts.append(trf("{n} frames at {angles}", n=len(result.files),
                             angles=joined(f"{angle:.3g}°" for angle in result.angles)))
        if result.latency is not None:
            parts.append(trf("estimate {seconds} s after the exposure", seconds=f"{result.latency:.1f}"))
        return " · ".join(parts)

    # -- the pattern -------------------------------------------------------------------------------------------------

    def _fill_angles(self, result: Result | None) -> None:
        angles = result.angles if result is not None else ()
        number = result.number if result is not None else None
        # The first group contains this state's newest frame. An older view
        # remains selected only while refreshing the very same state.
        position = self.angle_combo.currentIndex() if number == self._angle_state else 0
        self._angle_state = number
        texts = [trf("Image {angle}°", angle=f"{angle:.6g}") for angle in angles]
        with QSignalBlocker(self.angle_combo):
            self.angle_combo.clear()
            self.angle_combo.addItems(texts)
            self.angle_combo.setCurrentIndex(max(0, position))
        self.angle_combo.setVisible(len(texts) > 1)

    @staticmethod
    def _exposure_title(info):
        if info["assumed_frames"]:
            return trf("{n} frames · exposure unknown…", n=info["frame_count"])
        template = "1 frame · {seconds} s…" if info["frame_count"] == 1 else "{n} frames · {seconds} s…"
        return trf(template, n=info["frame_count"], seconds=f"{info['exposure_s']:.7g}")

    def _show_bare_frames(self) -> None:
        if self.analysis is None or self.analysis.run.bare is None:
            return
        if self.bare_dialog is None or not self.bare_dialog.isVisible():
            if self.bare_dialog is not None:
                self.bare_dialog.deleteLater()
            self.bare_dialog = BareFramesDialog(self)
            self.bare_dialog.save.clicked.connect(self.record_copy_action.trigger)
        self.bare_dialog.update_run(self.analysis.run, self.record_copy_action.isEnabled())
        self.bare_dialog.showNormal()
        self.bare_dialog.raise_()
        self.bare_dialog.activateWindow()

    def _show_image_frames(self) -> None:
        result = self.shown()
        if result is None or not result.image_frames:
            return
        if self.frames_dialog is not None and not self.frames_dialog.isVisible():
            self.frames_dialog.deleteLater()
            self.frames_dialog = None
        if self.frames_dialog is None:
            self.frames_dialog = ImageFramesDialog(self)
        self._frame_snapshot = result, max(0, self.angle_combo.currentIndex()), self.analysis.run.pulses
        self._fill_frame_list()
        self.frames_dialog.showNormal()
        self.frames_dialog.raise_()
        self.frames_dialog.activateWindow()

    def _fill_frame_list(self) -> None:
        dialog = self.frames_dialog
        result, index, pulses = self._frame_snapshot
        frames = result.image_frames[index]
        info = image_entry(frames)
        dialog.setWindowTitle(trf("Image frames · state {n} · {angle}°", n=result.number + 1,
                                  angle=f"{info['angle_deg']:.6g}"))
        span = info["end_span_s"]
        summary = trf("State {n} · {count} sample frames at {angle}° · time between first and last ends {span} s",
                      n=result.number + 1, count=len(frames), angle=f"{info['angle_deg']:.6g}",
                      span=f"{span:g}" if span is not None else "–")
        if info["assumed_frames"]:
            known = sum(frame.seconds for frame in frames if not frame.exposure_assumed)
            total = trf("Total exposure unknown. Recorded {known} s. Missing durations: {missing}. Assumed 1 s each "
                        "({used} s in the calculation).", known=f"{known:.7g}", missing=info["assumed_frames"],
                        used=f"{info['used_exposure_s']:.7g}")
        else:
            total = trf("Total exposure {seconds} s", seconds=f"{info['exposure_s']:.7g}")
        dialog.summary.setText(summary + "\n" + total)
        dialog.note.setText(tr("The measured image shows counts per pixel per second. Bare substrate frames "
                               "are separate. Select rows to copy."))
        table = dialog.table
        columns = ["Exposure file", "αi (°)", "Exposure (s)", "Time after pulse (s)", "SHA-256"]
        table.setColumnCount(len(columns))
        table.setHorizontalHeaderLabels([tr(label) for label in columns])
        table.setRowCount(len(frames))
        for row, frame in enumerate(frames):
            since = pulses.since(frame.time)
            values = [Path(frame.path).name, f"{frame.alpha_deg:.6g}",
                      tr("1 (assumed)") if frame.exposure_assumed else f"{frame.seconds:.7g}",
                      "–" if since is None else f"{since:.6g}", frame.sha256 or "–"]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                table.setItem(row, column, item)
        table.setTextElideMode(Qt.ElideMiddle)
        table.resizeColumnsToContents()
        table.setColumnWidth(0, min(300, table.columnWidth(0)))
        table.setColumnWidth(4, 140)

    def _show_picture(self) -> None:
        result, run = self.shown(), self.analysis.run if self.analysis is not None else None
        position = max(0, self.angle_combo.currentIndex())
        state = run.state(result.number) if result is not None else None
        available = pictures.kinds(result, position) if state is not None else ()
        for index in range(self.picture_control.count()):
            self.picture_control.button(index).setEnabled(self.picture_control.itemData(index) in available)
        self.frames_button.setVisible(state is not None)
        if state is None:
            self.angle_combo.setToolTip("")
            self.pattern_view.clear()
            return
        cells = state.cells[position]
        self.frames_button.setText(self._exposure_title(image_entry(cells.frames)))
        # Show literal suffixes of the displayed angle's files. Never infer intervening frames.
        paths = [Path(frame.path) for frame in cells.frames]
        names = _image_suffixes(paths)
        if names:
            self.frame_label.setText(trf("Image files ending in {numbers}", numbers=names)
                                     + " · " + self._frame_text(result))
        else:
            self.frame_label.setText(self._frame_text(result))
        self.frame_label.setToolTip("\n".join([self._frame_text(result), *(path.name for path in paths)]))
        detail = tr("Earlier angle in this state") if position else tr("Angle of the newest frame in this state")
        self.angle_combo.setToolTip("\n".join([detail, *(Path(frame.path).name for frame in cells.frames)]))
        wanted = self.picture_control.currentData()
        kind = wanted if wanted in available else "measured"
        shown = pictures.picture(kind, state, result, position, run.bare_at(result.angles[position]),
                                 run.overview.geometry.energy_kev)
        self._style_picture(kind)
        titles = {"measured": tr("Measured"), "compare": tr("Left: measured · right: model"),
                  "residual": tr("(Measured − model) / σ")}
        self.pattern_view.value_label = titles[kind] if kind == "residual" else "I"
        self.pattern_view.set_image(shown.image, rect=shown.rect, y_down=False, title=titles[kind],
                                    x_label="q_y (nm⁻¹)", y_label="q_z (nm⁻¹)", keep_view=self.pattern_view.has_image(),
                                    context="residual" if kind == "residual" else "pattern")

    def _style_picture(self, kind: str) -> None:
        """Counts in log display with the chosen colours; residuals in linear display, blue below and red above 0."""
        view, before = self.pattern_view, self._picture_kind
        self._picture_kind = kind
        if (kind == "residual") == (before == "residual"):
            return
        residual = kind == "residual"
        with QSignalBlocker(view.log_check):
            view.log_check.setChecked(not residual)
        for widget in (view.log_check, view.colormap_combo):
            widget.setEnabled(not residual)
        view.set_colormap(DIVERGING if residual else view.colormap_combo.currentText())

    # -- the values ------------------------------------------------------------------------------------------------------

    def _show_values(self, result: Result | None) -> None:
        self.values_table.set_rows(self._value_rows(result))
        fitted = result is not None and result.fit is not None
        if fitted:
            source = trf("fit, model error {error} %", error=f"{100.0 * result.fit.model_error:.1f}")
        elif result is not None and result.network is not None:
            source = tr("estimate of the network")
        else:
            source = "" if result is None else tr("not fitted yet")
        self.source_label.setText(source)
        warnings = self._warnings(result)
        self.warning_label.setText("\n".join(warnings))
        self.warning_label.setVisible(bool(warnings))
        notes = []
        if result is not None and result.shown:
            notes.append(tr("Pale: the data say little about this value."))
            if fitted and result.network is not None:
                notes.append(tr("Diamond: the network's estimate."))
            if self.settings.substrate == "cnf":
                notes.append(self._film_note(result))
                if fitted:
                    notes.append(tr("On a cellulose film a fit can end at a wrong state without a warning: compare "
                                    "it with the states before and after."))
        self.values_note.setText(" ".join(notes))
        self.values_note.setVisible(bool(notes))
        self._show_fit_button(result)
        self.sem_button.setEnabled(result is not None and bool(result.shown))

    def _film_note(self, result: Result) -> str:
        """Which dry film the fit (or, before it, the next fit) takes."""
        share, thickness = result.fit.dry_film if result.fit is not None else self.settings.dry_film
        template = ("Dry film: {thickness} nm, {share} % cellulose." if self.settings.film_is_known else
                    "Dry film assumed: {thickness} nm, {share} % cellulose. Enter what you measured under Options.")
        return trf(template, thickness=number(thickness), share=number(100.0 * share))

    def _show_fit_button(self, result: Result | None) -> None:
        run = self.analysis.run if self.analysis is not None else None
        usable = result is not None and not self.analysis.stopped and run.state(result.number) is not None
        waits = usable and run.waits_for_fit(result.number)
        fitting = usable and "fits" in self.analysis.busy and self._fitting == result.number
        self.fit_button.setText(tr("Fitting …") if fitting or waits else tr("Fit This State"))
        self.fit_button.setEnabled(usable and not fitting and not waits)
        self.fit_button.setToolTip(tr("Fit the model to this state now (before the states that wait)"))

    @staticmethod
    def _warnings(result: Result | None) -> list[str]:
        if result is None or result.fit is None:
            return []
        out = []
        if is_indication(result):
            out.append(trf("Model and measurement differ by {error} % beyond the noise (limit {limit} %): take these "
                           "values as indications only.", error=f"{100.0 * result.fit.model_error:.0f}",
                           limit=f"{100.0 * MISFIT_LIMIT:.0f}"))
        for other in other_solutions(result):
            values = joined(f"{name_of(key)} {number(value)}" for key, value in list(other.items())[:4])
            out.append(trf("Another solution fits nearly as well: {values}", values=values))
        edges = [name_of(one.name) for one in result.shown if one.at_edge and one.determined and one.name != "water_film"]
        if edges:
            out.append(trf("At the end of the model's range, the true value may lie beyond: {names}",
                           names=joined(edges)))
        return out

    def _value_rows(self, result: Result | None) -> list[Row]:
        shown = {one.name: one for one in result.shown} if result is not None else {}
        network = {}
        if result is not None and result.fit is not None and result.network is not None:
            network = {one.name: one for one in result.network.estimates}
        rows = []
        for group, keys in GROUPS:
            lines = []
            for key in keys:
                tip = tr(NAMES[key][2])
                if key == EXCESS:
                    value = result.excess if result is not None else None
                    lines.append(Row(key, name_of(key, unit=True), "–" if value is None else f"{100.0 * value:.0f}", "",
                                     None, tip))
                elif key in shown:
                    one = shown[key]
                    place, other = bar(one), network.get(key)
                    lines.append(Row(
                        key, name_of(key, unit=True), *interval(one.value, one.low, one.high), Interval(place.low, place.value, place.high, one.determined,
                                 bar(other).value if other is not None else None), tip))
            if lines:
                rows += [Row("", tr(group)), *lines]
        return rows

    def fit_shown(self) -> None:
        result = self.shown()
        if result is not None and self.analysis.want_fit(result.number):
            if not self.newest_check.isChecked():
                self._number_shown = result.number
            self._pump()
            self._show_fit_button(self.shown())

    def compare_with_sem(self) -> None:
        result = self.shown()
        sizes = radius_distribution(result) if result is not None else None
        if sizes is not None:
            self.semComparisonRequested.emit(sizes)

    # -- the next angle ----------------------------------------------------------------------------------------------------

    def advice_shown(self) -> Advice | None:
        """The newest ranking, or that of the state shown when the page stays with one."""
        if self.analysis is None or not self.analysis.run.advice:
            return None
        advice = self.analysis.run.advice
        if self.newest_check.isChecked():
            return advice[-1]
        result = self.shown()
        return next((one for one in reversed(advice) if result is not None and one.number == result.number), None)

    def show_advice(self) -> None:
        advice = self.advice_shown()
        run = self.analysis.run if self.analysis is not None else None
        live = run is not None and run.live and not self.analysis.stopped
        newest = advice is not None and advice is run.advice[-1]
        if advice is None or not advice.gains:
            self._angle_rows.show([])
            self.angles_source.setText("")
            self.angles_text.setText(self._no_advice_text())
        else:
            self.angles_source.setText(trf("after state {n}, from the {basis}", n=advice.number + 1, basis=tr(advice.based_on)))
            self.angles_text.setText(trf(
                "What another frame of {seconds} s would add, in bits: one bit halves the uncertainty of one value.",
                seconds=number(advice.seconds)))
            decided = run.decisions[-1] if run.decisions and run.decisions[-1].number == advice.number else None
            best = advice.gains[0].alpha_deg
            self._angle_rows.show([AngleRow(
                gain.alpha_deg, f"{gain.alpha_deg:.3g}°", gain.bits, gain.low, gain.high,
                trf("{bits} bits", bits=f"{gain.bits:.1f}"),
                trf("narrows: {names}", names=joined(name_of(name) for name in gain.sharpened)) if gain.sharpened else "",
                gain.alpha_deg == best, tr("Choose") if live and newest else "",
                decided is not None and decided.chosen == gain.alpha_deg) for gain in advice.gains])
        self._show_decision(live)

    def _no_advice_text(self) -> str:
        run = self.analysis.run if self.analysis is not None else None
        if run is None or not run.results:
            return ""
        if len(run.candidates()) < 2:
            return tr("The run has frames of the bare substrate at one angle only, so there is nothing to choose from.")
        if self.newest_check.isChecked():
            return tr("Appears after the first fit or estimate.")
        return tr("This state was not ranked; a fit of it ranks the angles.")

    def choose_angle(self, angle: float) -> None:
        """The operator chose an angle: it is recorded, GIMaP moves nothing."""
        if self.analysis is not None and self.analysis.decide(angle) is not None:
            self.show_advice()

    def _show_decision(self, live: bool) -> None:
        run = self.analysis.run if self.analysis is not None else None
        if run is None or not run.decisions:
            self.decision_label.hide()
            return
        decision = run.decisions[-1]
        when = time.strftime("%H:%M:%S", time.localtime(decision.time))
        if run.measured_since(decision):
            text = trf("{angle}° was chosen at {time} and has been measured.", angle=number(decision.chosen), time=when)
        elif live:
            text = trf("{angle}° was chosen at {time}: set it at the beamline, GIMaP does not move anything.",
                       angle=number(decision.chosen), time=when)
        else:
            text = trf("{angle}° was chosen at {time}.", angle=number(decision.chosen), time=when)
        self.decision_label.setText(text)
        self.decision_label.show()

    # -- saving ------------------------------------------------------------------------------------------------------------

    def save_pattern(self, path: str = "") -> None:
        result = self.shown()
        if result is None or not self.pattern_view.has_image():
            return
        state = self.analysis.run.state(result.number)
        if state is None:
            return
        index, kind = self.angle_combo.currentIndex(), self._picture_kind
        cells = state.cells[index]
        angle = f"{cells.alpha_deg:.6g}"
        name = f"state{result.number + 1}_{angle}deg_{kind}_pattern.png"
        analysis = self.analysis
        self._save_anchor = (analysis, result.number)
        try:
            self._save_selected_image(path, name, result, cells, angle, index, kind)
        finally:
            self._save_anchor = None
            if self.analysis is analysis and self.newest_check.isChecked() and self.shown() is not result:
                self.show_state()
                self.draw_course()

    def _same_pattern(self, pixels: np.ndarray) -> bool:
        shown = self.pattern_view.display_state()
        return shown is not None and np.array_equal(pixels, shown["image"], equal_nan=True)

    def _save_selected_image(self, path, name, result, cells, angle, index, kind):
        # The file chooser runs a nested event loop. Keep receiving frames and verify the actual plot
        # against a copy of the pixels and the serialized provenance captured when Save was pressed.
        pixels = np.array(self.pattern_view.display_state()["image"], copy=True)
        info = image_entry(cells.frames)
        description = json.dumps(dict(state=result.number + 1, image_angle_deg=cells.alpha_deg,
                                      state_angle_deg=result.facts.alpha_deg, kind=kind,
                                      pulse=result.pulse, sum_limit_s=self.analysis.run.settings.sum_seconds,
                                      total_exposure_s=info["exposure_s"], **info))
        path = path or self._save_name(tr("Picture of the Pattern"), name, PLOT_FILE_FILTER)
        if not path:
            return
        if (result is not self.shown() or index != self.angle_combo.currentIndex() or kind != self._picture_kind
                or not self._same_pattern(pixels)):
            self.say(lambda: tr("The image changed. Select the state and save again."), "warning")
            return

        def write():
            plot = self.pattern_view.plot
            title = plot.titleLabel.text
            try:
                count = len(cells.frames)
                exposure = "exposure unknown" if info["assumed_frames"] else f"{cells.seconds:.7g} s"
                plot.setTitle(f"State {result.number + 1} · {kind} · αi {angle}°<br>{count} "
                              f"{'frame' if count == 1 else 'frames'} · {exposure}")
                plot.titleLabel.setMaximumHeight(46)
                plot.layout.setRowFixedHeight(0, 46)
                plot.layout.activate()
                export_plot(plot, path, description=description)
            finally:
                if not title:
                    plot.titleLabel.setText("")
                plot.setTitle(title or None)
                plot.layout.activate()

        self._saved(path, write, state=result.number + 1)


__all__ = ["PanelsMixin"]
