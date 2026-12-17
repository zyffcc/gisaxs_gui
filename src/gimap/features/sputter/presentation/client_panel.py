"""The main screen: one time window of an Analyze result, and the solution chosen for it (a mixin of ``SputterPage``).

A result is a list of time windows; each has several solutions (the network's candidates and, when the analysis
refined, the refined one). The page shows one window at a time — the slider, the arrows or a click on the evolution
choose it — and one solution of it: the measured image beside that solution's model image (or, with the switch
Patterns | Real Space | Components, the solution drawn in real space: ``real_space_view.py``, or its model split into
its physical terms with their shares over the scan: ``components_view.py``), its values on the tiles
and its fit deviation. The solution shown first is the window's default (the one the smooth evolution over the scan
selects, else the lowest fit deviation). Choosing another one is kept per window in ``main/choices.json`` next to the
result (only where it differs from the default) and read again when the result is opened; the evolution plots follow
the choices. A quantity a solution does not have hides its tile; a window without a solution says why instead of its
images. Nothing here grades a solution: when the data cannot tell solutions apart, they are simply all offered.

Two kinds of result are shown with the same parts. On a porous substrate the tiles are the island radius (said to be
a relative size), the width, the island, cap and film shares and the two correlation lengths; the evolution draws
those. A series of static samples has one sample in the place of a time window: the selector names the sample and
its nominal thickness, the evolution runs along the series' axis, and no text speaks of time; a range the analysis
gives for a value is in the tooltip of its tile.
"""

from __future__ import annotations

import math
from typing import Optional

from PyQt5.QtCore import QTimer

from src.gimap.app.presentation.components import SegmentedControl
from src.gimap.app.presentation.i18n import tr
from src.gimap.app.presentation.theme import set_role

from ..application import (COMPONENT_NAMES, ClientResult, ClientWindow, arrangement, grown, real_space, top_grains,
                           visible)
from .client_texts import (NO_RANGE_TIP, NOT_DETERMINED, NOT_DETERMINED_TIP, REPEAT_FITS, JOINT_FAILED, PRELIMINARY, CHOICE_NOT_SAVED, EMPTY_ACTION, EMPTY_MESSAGE, EMPTY_TITLE,
                           PACKAGE_ACTION, PACKAGE_TITLE,
                           MASK_AUTO, MASK_AUTO_ONLY, MASK_FILE, RELATIVE_RADIUS_TIP, RESULT_NAME, SAMPLE_CONTROLS, SAMPLE_ERROR, WINDOW_CONTROLS,
                           WINDOW_ERROR, entry_name, entry_segment, entry_tip, solution_hint, range_text, shown_number, stop_hint_text,
                           window_text, window_tip)
from .components_view import ComponentsPicture
from .evolution_view import RELATIVE_RADIUS, EvolutionPlot, axis_label
from .pattern_line import PatternLine
from .pattern_view import COLOUR_LABEL, MEASURED_TITLE, MODEL_TITLE, X_LABEL, Y_LABEL, PatternPair
from .real_space_view import RealSpacePicture
from .texts import message_text, text
from .views.sputter_main_view import CONNECTED_HIDDEN, CONNECTED_TILES, ENTRY_HINT, TILES

TILE_DIGITS = {"width": 2, "coverage": 2, "f_islands": 2, "cap_share": 2, "film_share": 2}
"""Significant digits of a tile's value (3 where not named)."""
PATTERN_CACHE = 8


def mask_text(mask: dict) -> str:
    """The pixel mask of a result in words ("" when the package does not say)."""
    if not mask or not mask.get("file"):
        return ""
    if not mask.get("automatic"):
        return text(MASK_FILE, file=mask["file"])
    counts = {key: f"{int(mask.get(key) or 0):,}" for key in ("shadow", "dead", "hot")}  # shadow includes the holder
    return text(MASK_AUTO if mask.get("base_used", True) else MASK_AUTO_ONLY, file=mask["file"], **counts)


SPACE_KEYS = ("R_nm", "D_nm", "width", "H_nm", "base_nm", "coverage")
"""The values a real-space picture of grains is drawn from (``domain.real_space.real_space``)."""


def _space_values(entry) -> Optional[dict]:
    return {key: entry.value(key) for key in SPACE_KEYS} if entry is not None else None


def _joined(entry, series=None, index: int = 0) -> bool:
    """The solution is a joined film: a continuous layer under the grains, or grains joined into a network across the
    real-space picture (``domain.real_space.arrangement``; of the growing film when the series is given)."""
    space = real_space(_space_values(entry))
    if space is None:
        return False
    if space.continuous:
        return True
    growing = grown([real_space(item) if item else None for item in series], index) if series else None
    if growing is not None:
        return arrangement(*growing) == "network"
    return arrangement(space, visible(space, top_grains(space))) == "network"


PICTURE_DELAY = 90
"""ms the slider rests before the pictures of its window are drawn while it is dragged."""


class ClientPanelMixin:
    """Needs the widgets of ``views/sputter_main_view.py``, ``service`` and ``_notify``."""

    def _init_client_panel(self) -> None:
        self.client_result: Optional[ClientResult] = None
        self.client_choices: dict = {}
        self.client_window_index = 0
        self.entry_control: Optional[SegmentedControl] = None
        self._entry_labels: tuple = ()
        self._pattern_cache: dict = {}
        self._empty_kind = ""
        self.patterns = PatternPair(self.pattern_image_layout)
        self.pattern_line = PatternLine(self.patterns, self._line_shown)  # a line drawn on the images, its curves
        self.line_clear.clicked.connect(self.pattern_line.clear)
        self.real_space = RealSpacePicture(self.space_layout)
        self.components = ComponentsPicture(self.components_layout)
        self.image_switch.currentIndexChanged.connect(self._show_image_kind)
        self.evolution = EvolutionPlot(self.evolution_layout, self.select_window)
        self.window_slider.valueChanged.connect(self.select_window)
        # 2026-11-22 (the result view was slow to browse): while the slider is dragged only the window line, the tiles
        # and the mark follow at once; the pictures are drawn once it rests (PICTURE_DELAY ms) or is released
        self._picture_timer = QTimer(self)
        self._picture_timer.setSingleShot(True)
        self._picture_timer.setInterval(PICTURE_DELAY)
        self._picture_timer.timeout.connect(self._show_pictures)
        self.window_slider.sliderReleased.connect(self._pictures_now)
        self._patterns_stale = False
        self.window_previous.clicked.connect(lambda: self.select_window(self.client_window_index - 1))
        self.window_next.clicked.connect(lambda: self.select_window(self.client_window_index + 1))
        self.default_button.clicked.connect(self._back_to_default)
        self.client_empty.actionRequested.connect(self._empty_action)
        self.entry_hint.set_full_text(tr(ENTRY_HINT))
        self._show_result_kind()
        self._show_client_empty()

    # -- the empty states ----------------------------------------------------------------------------------------
    def _show_client_empty(self) -> None:
        """Without a result: how to get one — or, without the analysis package, how to give it. While Analyze runs the
        live view stays (it shows this again when the run ends)."""
        if self.live_running():
            return
        if self.client_result is not None:
            self.result_stack.setCurrentIndex(1)
            self.at_time_row.setVisible(self.service.client.can_analyse_time(self.client_result))
            return
        self.at_time_row.setVisible(False)
        client = self.service.client
        problem = client.package().problem if client is not None else ""
        self._empty_kind = "package" if problem else "result"
        if problem:
            self.client_empty.set_content(tr(PACKAGE_TITLE), message_text(problem), tr(PACKAGE_ACTION))
        else:
            self.client_empty.set_content(tr(EMPTY_TITLE), tr(EMPTY_MESSAGE), tr(EMPTY_ACTION))
        self.result_stack.setCurrentIndex(0)

    def _empty_action(self) -> None:
        if self._empty_kind == "package":
            self._choose_package()
        else:
            self._choose_client_result()

    # -- a result ------------------------------------------------------------------------------------------------
    def show_client_result(self, result: Optional[ClientResult], *, sample: str = "") -> None:
        """Show ``result`` with the choices kept for it (None: the empty state). ``sample``: the sample of a static
        series to show first (else the first window that has a solution)."""
        if result is not None and not result.windows:
            result = None  # nothing to show: the empty state
        self.client_result = result
        self._pattern_cache = {}
        self.client_choices = {}
        self._report_grades = {}
        self._report_unmatched = False
        self.evolution.set_overlay(None, redraw=False)  # the joint fit at work belongs to the result it was drawn on
        has_report = result is not None and result.file("report_md") is not None
        self.report_button.setEnabled(has_report)
        self.result_folder_button.setEnabled(result is not None)
        if hasattr(self, "sync_export_buttons"):
            self.sync_export_buttons()
        self._show_result_kind()
        if result is None:
            self.result_note.setVisible(False)
            self.evolution.draw(None, None, None)
            self.patterns.show(None, "", "")
            self._show_client_empty()
            self._at_time_result_shown()
            self.show_result_details()
            return
        self.client_choices = self.service.client.choices(result)
        self._show_result_name()
        self.window_slider.blockSignals(True)
        self.window_slider.setRange(0, len(result.windows) - 1)
        first = next((index for index, window in enumerate(result.windows) if window.entries), 0)
        if sample:
            first = next((index for index, window in enumerate(result.windows) if window.label == sample), first)
        self.window_slider.setValue(first)
        self.window_slider.blockSignals(False)
        self.client_window_index = first
        self.result_stack.setCurrentIndex(1)
        self._draw_evolution()
        self._show_window()
        self.show_result_details()  # Details ▸ Windows, Report and Log
        self._at_time_result_shown()  # a time between the windows, on demand

    def _show_result_name(self) -> None:
        """The scan, the sample and the network of the result shown, and on a line under the window selector the
        package's notes on it (in the interface language: drawn again when it changes)."""
        result = self.client_result
        named = "/".join(part for part in (result.metal, result.substrate) if part) or "?"  # the metal on its substrate
        key = result.source_sha256[:10]
        self.result_source.set_full_text(f"SHA-256 {key}  ·  {result.folder.name}" if key else result.folder.name)
        self.result_source.setToolTip(f"{result.folder}\n{result.source_sha256}".strip())
        self.result_name.setText(RESULT_NAME.format(scan=result.scan or result.folder.name, sample=named,
                                                    family=result.family or "?"))
        self.result_name.setToolTip("\n".join(part for part in (str(result.folder), mask_text(result.mask)) if part))
        notes, tips = [], []
        if result.joint_failed:  # the package's joint fit did not finish: the network's solutions are shown
            notes.append(tr(JOINT_FAILED))
        if result is getattr(self, "_live_preliminary", None):  # the run's preliminary result: its joint fit is running
            notes.append(tr(PRELIMINARY))
        hint = result.stop_hint  # no duration given, but the deposition seems to have stopped
        if hint is not None:
            notes.append(stop_hint_text(hint))
            tips.append(stop_hint_text(hint, detail=True))
        self.result_note.setText("  ·  ".join(notes))
        self.result_note.setToolTip("\n".join(tips))
        self.result_note.setVisible(bool(notes))
        set_role(self.result_note, "warning" if result.joint_failed or hint is not None else "info")

    def _show_result_kind(self) -> None:
        """What depends on the kind of result: the words of the selector and the caption of the radius."""
        result = self.client_result
        static = result is not None and result.static
        porous = result is not None and result.porous
        previous, following, shown = (tr(words) for words in (SAMPLE_CONTROLS if static else WINDOW_CONTROLS))
        self.window_previous.setToolTip(previous)
        self.window_next.setToolTip(following)
        self.window_slider.setToolTip(shown)
        for key, caption, _unit, _tip in TILES:
            name = self.tile_captions[key]
            name.set_full_text(tr(RELATIVE_RADIUS if porous and key == "R_nm" else caption))
            name.setToolTip("")  # the tile's own tooltip explains the quantity

    def client_window(self) -> Optional[ClientWindow]:
        result = self.client_result
        if result is None or not 0 <= self.client_window_index < len(result.windows):
            return None
        return result.windows[self.client_window_index]

    def client_entry_label(self) -> str:
        """The label of the solution shown for the window shown ("" without one)."""
        window = self.client_window()
        return window.chosen_label(self.client_choices) if window is not None else ""

    # -- which window --------------------------------------------------------------------------------------------
    def select_window(self, index: int) -> None:
        result = self.client_result
        if result is None:
            return
        index = max(0, min(len(result.windows) - 1, int(index)))
        if index == self.client_window_index and self.window_slider.value() == index:
            return
        self.client_window_index = index
        if self.window_slider.value() != index:
            self.window_slider.blockSignals(True)
            self.window_slider.setValue(index)
            self.window_slider.blockSignals(False)
        self.evolution.mark(index)
        self._show_window()
        self._follow_window_time()

    def _show_window(self) -> None:
        window, result = self.client_window(), self.client_result
        if window is None:
            return
        count = len(result.windows)
        self.window_label.setText(window_text(window, result.static))
        self.window_label.setToolTip(window_tip(window, self.client_window_index, count, result.static))
        self.window_previous.setEnabled(self.client_window_index > 0)
        self.window_next.setEnabled(self.client_window_index < count - 1)
        self._fill_entries(window)
        self._show_entry(pictures=not self.window_slider.isSliderDown())

    def _pictures_now(self) -> None:
        """The slider is released: the pictures of the window it shows, now."""
        if self._picture_timer.isActive():
            self._picture_timer.stop()
            self._show_pictures()

    # -- which solution ------------------------------------------------------------------------------------------
    def _fill_entries(self, window: ClientWindow) -> None:
        """The selector of this window's solutions: built again only when the window has other entries."""
        labels = tuple(window.labels())
        if labels != self._entry_labels or self.entry_control is None:
            if self.entry_control is not None:
                self.entry_layout.removeWidget(self.entry_control)
                self.entry_control.hide()  # gone at once: Qt deletes it on the next turn of the event loop
                self.entry_control.deleteLater()
            control = SegmentedControl(self.client_view)
            control.setObjectName("sputterEntries")
            for entry in window.entries:
                control.addItem(entry_segment(entry), entry.label)
            control.activated.connect(lambda index, control=control: self.select_entry(control.itemData(index)))
            self.entry_layout.addWidget(control)
            self.entry_control, self._entry_labels = control, labels
        control = self.entry_control
        for index, entry in enumerate(window.entries):
            control.button(index).setText(entry_segment(entry))
            control.setItemToolTip(index, entry_tip(entry))
        control.setVisible(bool(labels))
        self.entry_caption.setVisible(bool(labels))
        self.entry_hint.setVisible(bool(labels))
        self.entry_hint.set_full_text(tr(ENTRY_HINT) if self.client_result.static else
                                      solution_hint(window, self.client_choices))
        chosen = control.findData(window.chosen_label(self.client_choices)) if labels else -1
        if chosen >= 0:
            control.blockSignals(True)
            control.setCurrentIndex(chosen)
            control.blockSignals(False)

    def select_entry(self, label: str) -> None:
        """Show solution ``label`` of the window shown and keep the choice with the result."""
        window, result = self.client_window(), self.client_result
        if window is None or label not in window.labels():
            return
        if label == window.chosen_label(self.client_choices):
            return
        self.client_choices = self.service.client.with_choice(window, label, self.client_choices)
        try:
            self.service.client.save_choices(result, self.client_choices)
        except OSError as exc:  # the choice still holds while the result is shown
            self._notify(text(CHOICE_NOT_SAVED, reason=str(exc)), error=True)
        self._fill_entries(window)
        self._show_entry()
        self._draw_evolution()
        self.refresh_windows_table()
        self._refresh_report_context()
        self.show_process_tab()

    def _back_to_default(self) -> None:
        window = self.client_window()
        if window is not None:
            self.select_entry(window.default_label())

    def _show_report_note(self):
        """One note beside the values: what a time analysed on demand rests on, or the original report's poor grade
        of this window (the Report tab sums up the report as a whole)."""
        window = self.client_window()
        note = ""
        if window is not None and window.on_demand:
            entry = window.chosen(self.client_choices)
            if window.nominal_nm is not None:
                note = tr("Nominal deposit uses mean frame time, which can differ from the requested time.")
            source = {"best": "Nearest anchor uses a candidate.", "refined": "Nearest anchor uses a window fit.",
                      "seq": "Nearest anchor uses a joint fit."}.get(window.nearest_source)
            if source:
                note = (note + " " + tr(source)).strip()
            if entry is not None and not self.client_result.porous:
                base, height = entry.value("base_nm"), entry.value("H_nm")
                if base is not None and base > 0 and height is not None and math.isfinite(height):
                    note = (note + " " + tr("H includes the continuous layer.")).strip()
                    if height >= base and self.client_result.shows("base_nm"):
                        note += " " + text("Model relief H − t_b ≈ {value} nm.", value=shown_number(height - base))
            if entry is not None and entry.label == "refined":
                note = (note + " " + tr(REPEAT_FITS)).strip()
        elif window is not None and not window.on_demand and self._report_grades.get(window.time_s) == "poor":
            if window.chosen_label(self.client_choices) != window.default_label():
                note = tr("Original report: poor fit in this window. Your selection was not reassessed.")
            else:
                note = tr("Original report: poor fit in this window. Check the pattern before quoting sizes.")
        self.window_report_note.setText(note)
        self.window_report_note.setVisible(bool(note))

    def _show_entry(self, pictures: bool = True) -> None:
        """The images (or the real-space picture), the tiles and the fit deviation of the solution shown; the pictures
        a moment later when ``pictures`` is False (the slider is being dragged)."""
        window, result = self.client_window(), self.client_result
        entry = window.chosen(self.client_choices) if window is not None else None
        porous = result is not None and result.porous
        self.default_button.setVisible(entry is not None and entry.label != window.default_label())
        joined = not porous and entry is not None and _joined(entry, *self._space_series())
        for key, caption, unit, tip in TILES:
            value = entry.value(key) if entry is not None else None
            # Missing here but present in other solutions: undetermined for this one, said as such (a quantity no
            # solution has is one the model does not have, and its tile stays hidden).
            undetermined = value is None and entry is not None and result.has_value(key)
            digits = TILE_DIGITS.get(key, 3)
            self.tile_values[key].setText(tr(NOT_DETERMINED) if undetermined else shown_number(value, digits))
            if not porous:
                self.tile_captions[key].set_full_text(tr(CONNECTED_TILES[key][0] if joined and key in CONNECTED_TILES
                                                         else caption))
                tip = CONNECTED_TILES[key][1] if joined and key in CONNECTED_TILES else tip
            words = [tr(RELATIVE_RADIUS_TIP if porous and key == "R_nm" else tip)]
            found = range_text(entry.range(key) if entry is not None else None, digits)
            if undetermined:
                words.append(tr(NOT_DETERMINED_TIP))
            elif found:
                words.append(f"{found} {unit}".rstrip())
            elif value is not None:
                words.append(tr(NO_RANGE_TIP))
            self.tiles[key].setToolTip("\n".join(words))
            self.tiles[key].setVisible((value is not None or undetermined) and result.shows(key)
                                       and not (joined and key in CONNECTED_HIDDEN))
        deviation = entry.fit_deviation if entry is not None else None
        self._show_report_note()
        self.deviation_value.setText(shown_number(deviation))
        self.deviation_caption.setVisible(deviation is not None)
        self.deviation_value.setVisible(deviation is not None)
        if pictures:
            self._show_pictures()
        else:
            self._picture_timer.start()

    def _show_pictures(self) -> None:
        """The picture shown (patterns, real space or the model's terms) of the solution shown; the patterns only while
        they are in view (else they are drawn when they come back: ``_show_image_kind``)."""
        self._picture_timer.stop()
        self._draw_space()
        self._draw_components()
        if self.pattern_host.currentIndex() != 0:
            self._patterns_stale = True
            return
        self._draw_patterns()

    def _draw_patterns(self) -> None:
        self._patterns_stale = False
        window, result = self.client_window(), self.client_result
        entry = window.chosen(self.client_choices) if window is not None else None
        if entry is None:
            reason = message_text(window.error) if window is not None and window.error else ""
            static = result is not None and result.static
            self.patterns.show_message(text(SAMPLE_ERROR if static else WINDOW_ERROR, reason=reason))
            return
        try:
            patterns = self._patterns(window)
        except (OSError, ValueError) as exc:
            self.patterns.show_message(message_text(exc))
            return
        self.patterns.show(patterns, entry.label, entry_name(entry.label))

    def _line_shown(self, profile) -> None:
        """The measured and the model count rate along the line drawn on the images (``pattern_line``), or no plot
        without a line: against q_y for a line along q_y, against the exit angle for one along it."""
        plot = self.line_plot
        self.line_clear.setVisible(profile is not None)
        self.line_hint.setVisible(profile is None)
        if profile is None:
            plot.clear_curves()
            plot.setVisible(False)
            return
        along_q = profile["axis"] == "q"
        if plot.log_x_check.isChecked() != along_q:
            plot.log_x_check.setChecked(along_q)
        plot.set_labels(X_LABEL if along_q else tr(Y_LABEL), tr(COLOUR_LABEL))
        curves, markers = [(tr(MEASURED_TITLE), profile["x"], profile["measured"])], [True]
        if profile["model"] is not None:
            curves.append((text(MODEL_TITLE, name=profile.get("name", "")), profile["x"], profile["model"]))
            markers.append(False)
        plot.set_curves(curves, markers=markers)
        plot.setVisible(True)

    def _show_image_kind(self, _index: int = 0) -> None:
        """The patterns, the solution in real space or the model's terms, as the switch says."""
        page = {"space": 1, "components": 2}.get(self.image_switch.currentData(), 0)
        self.pattern_host.setCurrentIndex(page)
        if page == 0 and self._patterns_stale:
            self._draw_patterns()
        elif page == 1:
            self._draw_space()
        elif page == 2:
            self._draw_components()

    def _draw_components(self) -> None:
        """The model of the chosen solution split into its physical terms, and their shares over the scan (drawn only
        while that picture is shown)."""
        if self.pattern_host.currentIndex() != 2:
            return
        window, result = self.client_window(), self.client_result
        entry = window.chosen(self.client_choices) if window is not None else None
        if entry is None:
            reason = message_text(window.error) if window is not None and window.error else ""
            static = result is not None and result.static
            self.components.show_message(text(SAMPLE_ERROR if static else WINDOW_ERROR, reason=reason))
            return
        try:
            patterns = self._patterns(window)
        except (OSError, ValueError) as exc:
            self.components.show_message(message_text(exc))
            return
        names = {key: tr(COMPONENT_NAMES.get(key, name)) for key, name in result.components}
        self.components.show(patterns, entry.label, entry.components, names, result.component_series(self.client_choices),
                             self.client_window_index, axis_label(result))

    def _draw_space(self) -> None:
        """The chosen solution of the window shown, in real space (drawn only while that picture is shown)."""
        if self.pattern_host.currentIndex() != 1:
            return
        window, result = self.client_window(), self.client_result
        entry = window.chosen(self.client_choices) if window is not None else None
        if entry is None:
            reason = message_text(window.error) if window is not None and window.error else ""
            static = result is not None and result.static
            self.real_space.show_message(text(SAMPLE_ERROR if static else WINDOW_ERROR, reason=reason))
            return
        substrate = getattr(window, "substrate", "") or result.substrate
        series, index = self._space_series()
        self.real_space.show(entry.values, result.metal, substrate, entry_name(entry.label), series, index)

    def _space_series(self) -> tuple:
        """(values of the chosen solution of every window of the shown window's series, its place): the windows of a
        scan in time order; the samples of a series on the same substrate by nominal thickness. (None, 0) without a
        window. The real-space picture draws them as one growing film."""
        window, result = self.client_window(), self.client_result
        if window is None or result is None:
            return None, 0
        windows = list(result.windows)
        if result.static:
            substrate = window.substrate or result.substrate
            same = [(position, item) for position, item in enumerate(windows)
                    if (item.substrate or result.substrate) == substrate]
            same.sort(key=lambda pair: (pair[1].nominal_nm is None, pair[1].nominal_nm or 0.0, pair[0]))
            windows = [item for _, item in same]
        index = next((place for place, item in enumerate(windows) if item is window), None)
        if index is None:
            return None, 0
        return [_space_values(item.chosen(self.client_choices)) for item in windows], index

    def _patterns(self, window: ClientWindow):
        """The images of a window (the last few are kept: going back and forth does not read them again)."""
        cached = self._pattern_cache.get(window.key)
        if cached is None:
            cached = self.service.client.patterns(self.client_result, window)
            while len(self._pattern_cache) >= PATTERN_CACHE:
                self._pattern_cache.pop(next(iter(self._pattern_cache)))
            self._pattern_cache[window.key] = cached
        return cached

    def _draw_evolution(self) -> None:
        shown = self.client_window_index if self.client_window() is not None else None
        self.evolution.draw(self.client_result, self.client_choices, shown)

    # -- theme and language ---------------------------------------------------------------------------------------
    def redraw_client_plots(self) -> None:
        self.patterns.redraw()
        self.real_space.redraw()
        self.components.redraw()
        self.evolution.redraw()

    def refresh_client_panel_language(self) -> None:
        self.entry_hint.set_full_text(tr(ENTRY_HINT))
        self._show_result_kind()
        if self.client_result is None:
            self._show_client_empty()
            return
        self._entry_labels = ()  # the names of the entries are composed again
        self._show_result_name()
        self._show_window()
        self.redraw_client_plots()  # every title and axis title again, not only the model's


__all__ = ["ClientPanelMixin", "TILE_DIGITS"]
