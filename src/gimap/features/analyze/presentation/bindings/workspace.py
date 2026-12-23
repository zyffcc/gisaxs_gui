"""The Analyze workspace around the analysis: steps, the current file, progress and overlays.

Every action answers on the page itself: opening a file shows its name and a busy bar at once,
then the image; each step says what it found; the mask and the source of each curve can be
drawn on the image; exports say where they went, with a button to open the folder.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PyQt5.QtCore import QEvent, QObject, QSignalBlocker, Qt, QTimer, QUrl
from PyQt5.QtGui import QDesktopServices, QKeySequence
from PyQt5.QtWidgets import QFileDialog, QMenu, QShortcut, QSizePolicy

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS
from src.gimap.shared.methods_text import calibration_in_use
from src.gimap.shared.numbers import applied_angle, format_number

from ...application import GISAXS, TRANSMISSION, FrameAnalysis, export_stem, source_labels
from ...application.frame_preprocessing import floating
from ..geometry_summary import PLACEHOLDER, incidence_angle_text, unchecked_fields
from ..mask_texts import user_mask_line, user_mask_state
from ..options_model import DEFAULT_GAP_GUARD_PX
from ..texts import flat_detector_summary, message_text, tilt_summary
from .display import PLOT_SIDES, VIEW_DETECTOR, cut_lines

PLOT_UPPER = ("Save Upper Plot: {title}…", "Save Upper Plot…")
PLOT_LOWER = ("Save Lower Plot: {title}…", "Save Lower Plot…")
"""The Plots menu of Export: each item names the plot by its title (``_name_plot_actions``)."""
MASK_COLOR = "#ef4444"
BAD_PIXEL_COLOR = "#f59e0b"
FILLED_COLOR = "#22d3ee"
"""Pixels filled from the mirror side (cyan)."""
"""Hot and dead pixels found in the frame (amber, circled so single pixels stay visible)."""


SPECULAR_STEP = "Cut crosses the specular reflection"
ABOVE_ANY_STEP = "Cut at the brightest row: not a Yoneda band"
"""The brightest diffuse row lies above the critical angle of any material (domain ``YonedaEstimate.too_high``): the
cut is where the automatic placement put it, and αi or the beam centre is likely off (Results says so)."""
CUT_SOURCES = {"yoneda": "Yoneda cut", "manual": "Cut set by hand", "horizon": "Cut above the horizon",
               "series": "Series cut (held for every frame)"}
"""The Cuts step's detail: where the horizontal GISAXS cut is (``markers["horizontal_source"]``; ``series``: a frame
of a series run or opened from a map row, cut where the series is — ``use_cases.held_cut``)."""


def show_card(label, text: str) -> None:
    """An info card says ``text``; with nothing to say it is hidden (no empty frame on the step)."""
    label.setText(text)
    label.parentWidget().setVisible(bool(text))


def _pixels(count: int, total: int) -> str:
    return f"{count:,} px ({100.0 * count / max(total, 1):.2g} %)".replace(",", " ")


IMAGE_KEEPS = 400
"""Width (px) of the image panel below which its toolbar takes a third line: kept while the curves have room."""
RIGHT_SHARE = 0.4
"""The least share of the curves and results while the image keeps ``IMAGE_KEEPS``."""
IMAGE_SHARE = 0.58
"""The image's share of the room the steps leave, when the curves keep ``RIGHT_SHARE``: the largest panel."""


FLOAT_SCATTER = "· floating-point frame: negative values are kept as data; error bars from the pixel scatter"
FLOAT_KEPT = "· floating-point frame: negative values are kept as data"
"""The Mask step on a frame of floating-point values; the error bars are said only when the pixel scatter gives them."""
GUARD_COMBINED = "· gap guard: {px} px on each frame before they were combined, not again"
GUARD_OFF = "· gap guard off (0 px, kept between sessions): pixels next to module gaps are used"
GUARD_OTHER = "· gap guard {px} px (kept between sessions; usually {default} px)"
"""The gap guard, said when it is not the usual one (it is kept between sessions) or the frame is combined."""
CENTRE_MOVED = "Centre moved this session: x {x0} → {x1}, y {y0} → {y1} px"
CENTRE_MOVED_X = "Centre x {x0} → {x1} px (this session)"
BESIDE_NOT_USED = "{name} beside the frame not used (a profile is picked in Instrument profile)"
RUN_MOVE_TO_CHECK_PX = 1.0
"""A beam centre a run moved by more than this (px, either axis) marks the Geometry step to check; a smaller move
(a cut's symmetry axis refined to a fraction of a pixel) is said beside the geometry, not marked."""
CENTRE_MOVED_Y = "Centre y {y0} → {y1} px (this session)"
"""The beam centre in use is not the profile's (moved by hand, by Refine x by Symmetry or by Run Automatic Analysis):
every frame of this shape is reduced with it until Save to Profile or Back to Profile Centre."""
GAPS_FILLED_BY = "· frames taken with the detector moved fill the gaps: Analyze ▸ Combine Detector Positions…"
GAPS_SAID = 0.01
"""Detector gaps above this share of the pixels name the frames that can fill them."""


def calibrated_distance(analysis, geometry) -> str:
    """The distance in use (mm), with the 1σ of the calibration it was fitted by while the frame's distance,
    wavelength, beam centre and tilt are still the calibrated ones (``calibration_in_use``, as the Methods text)."""
    plain = f"{geometry.distance_m * 1e3:.1f}"
    profile = analysis.resolution.profile if getattr(analysis, "resolution", None) is not None else None
    found = getattr(profile, "geometry_calibration", None)
    if not found or not is_dataclass(geometry) or not is_dataclass(getattr(profile, "geometry", None)):
        return plain
    used = calibration_in_use({"geometry": asdict(geometry), "instrument_profile": {
        "geometry": asdict(profile.geometry), "geometry_calibration": found}})
    sigma = (used or {}).get("distance_sigma_mm")
    return format_number(geometry.distance_m * 1e3, sigma) if sigma else plain

class EvenSplit(QObject):
    """Steps | image | curves and results: of what the steps leave the image takes ``IMAGE_SHARE`` (it is the
    largest panel), at least ``keep`` px, as long as the right panel keeps ``RIGHT_SHARE`` of the room and its least
    width (a 1600 px window: about 310 | 725 | 525). Until the person moves a handle: their split stays, and further room
    is shared by the splitter's stretch factors. A side panel hidden (Panels ▾) leaves the image the room."""

    def __init__(self, splitter, keep: int = IMAGE_KEEPS):
        super().__init__(splitter)
        self._splitter, self._keep, self.by_hand = splitter, int(keep), False
        splitter.splitterMoved.connect(self._moved)  # only a drag by the person (``setSizes`` does not emit it)
        splitter.installEventFilter(self)

    def _moved(self, *_args) -> None:
        self.by_hand = True

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() in (QEvent.Resize, QEvent.Show) and not self.by_hand:
            QTimer.singleShot(0, self.balance)  # once the splitter has laid out its new width
        return False

    def balance(self) -> None:
        splitter = self._splitter
        try:
            sizes = splitter.sizes()
        except RuntimeError:  # the page is gone
            return
        if self.by_hand or len(sizes) != 3 or sizes[1] + sizes[2] <= 0 or splitter.widget(2).isHidden():
            return
        shared = sizes[1] + sizes[2]
        right_least = max(splitter.widget(2).minimumSizeHint().width(), int(RIGHT_SHARE * shared))
        image = max(min(self._keep, shared - right_least), min(int(IMAGE_SHARE * shared), shared - right_least),
                    shared // 2)
        if image != sizes[1]:
            splitter.setSizes([sizes[0], image, shared - image])


def fit_stack_to_page(stack) -> None:
    """Size a ``QStackedWidget`` from the page it shows: by default it is as tall as its tallest page, which
    leaves a short page floating in empty space and squeezes the widgets above it."""
    current = stack.currentWidget()
    for index in range(stack.count()):
        page = stack.widget(index)
        if page is current:
            page.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        else:  # left out of the stack's size hint
            page.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
    stack.updateGeometry()


class WorkspaceMixin:
    """Needs the widgets of ``AnalyzePageView`` and ``self.view_model`` / ``self.tasks``."""

    _find_geometry: Optional[Callable[[], None]] = None
    _run_pipeline: Optional[Callable[[], None]] = None

    def _connect_workspace(self) -> None:
        from ..model_free_panel import ModelFreePanel
        from .results_state import ResultsPrompt

        self.results_prompt = ResultsPrompt(self)
        self.model_free_panel = ModelFreePanel(self)  # numbers without a model: SAXS in transmission, GISAXS cuts
        self.add_result_panel(self.model_free_panel)
        self._overlay = None  # "mask", "sources" or None
        self._only_source: Optional[tuple[str, int]] = None
        self._plot_keys: dict[str, list[str]] = {"top": [], "bottom": []}
        self.step_rail.stepChosen.connect(self._step_chosen)
        self.right_tabs.activated.connect(self._right_tab_chosen)
        # ‹ ›, Page Up / Page Down: the previous / next frame of the series (``bindings/file_list.py``).
        self.previous_file_button.clicked.connect(lambda: self._step_frame(-1))
        self.next_file_button.clicked.connect(lambda: self._step_frame(+1))
        for keys, delta in (("PgUp", -1), ("PgDown", +1)):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(lambda delta=delta: self._step_frame(delta))
        batch = QShortcut(QKeySequence("Ctrl+Shift+E"), self)
        batch.setContext(Qt.WidgetWithChildrenShortcut)
        batch.activated.connect(lambda: self.batch_export_dialog())
        self.options_button.toggled.connect(lambda on: on and self.show_step("mask"))
        self.export_curves_button.clicked.connect(self.export_current)  # Export Curves (Ctrl+E), as in the command bar
        self._connect_export_target()  # where it writes, under the button, and Change… (``export_target.py``)
        self.export_nxcansas_check.toggled.connect(self._nxcansas_toggled)
        self.export_image_button.clicked.connect(self.save_image)
        self.export_map_button.clicked.connect(self.save_map_data)
        self.save_map_action.triggered.connect(self.save_map_data)
        plots = QMenu(self.export_plots_button)
        plots.addAction(self.save_upper_plot_action)
        plots.addAction(self.save_lower_plot_action)
        plots.addSeparator()
        plots.addAction(self.save_figure_action)
        plots.aboutToShow.connect(self._name_plot_actions)
        self.export_plots_button.setMenu(plots)
        self.export_all_button.clicked.connect(lambda: self.batch_export_dialog())
        self.export_fit_button.clicked.connect(self.fit_current)
        self.export_series_button.clicked.connect(self.send_series_dialog)
        self.symmetry_button.clicked.connect(self.refine_center_x)
        self.halves_combo.activated.connect(self._halves_chosen)
        self.show_mask_button.toggled.connect(self._mask_toggled)
        self.sources_button.toggled.connect(self._sources_toggled)
        self.top_plot.curveClicked.connect(lambda index: self._curve_clicked("top", index))
        self.bottom_plot.curveClicked.connect(lambda index: self._curve_clicked("bottom", index))
        self.tasks.busy_changed.connect(self._busy_changed)
        self._connect_calibration_files()  # Load .poni… and Keep Calibration (``distance_review.py``)
        self.export_poni_button.clicked.connect(lambda _checked=False: self.export_poni())
        self.banner_poni_button.clicked.connect(lambda _checked=False: self.load_poni())
        self.banner_anyway_button.clicked.connect(lambda _checked=False: self.use_profile_anyway())
        self.find_geometry_button.clicked.connect(self._find_geometry_clicked)
        self.banner_find_button.clicked.connect(self._find_geometry_clicked)
        self.run_pipeline_button.clicked.connect(self._run_pipeline_clicked)
        has_finder = self._find_geometry is not None
        self.find_geometry_button.setVisible(has_finder)
        self.banner_find_button.setVisible(has_finder)
        self.run_pipeline_button.setVisible(self._run_pipeline is not None)
        # The region editor (Cuts) as tall as the page it shows: a one-line note leaves its height to the list.
        self.region_editor.currentChanged.connect(lambda _index: fit_stack_to_page(self.region_editor))
        fit_stack_to_page(self.region_editor)
        self.even_split = EvenSplit(self.splitter)
        self.show_steps_action.toggled.connect(lambda shown: self._show_panel(self.process_panel, shown))
        self.show_curves_action.toggled.connect(lambda shown: self._show_panel(self.splitter.widget(2), shown))
        self._geometry_run = False
        self.show_step("data")
        self.show_right("curves")
        self._sync_halves()
        self._refresh_workspace(None)

    # -- steps -----------------------------------------------------------------------


    def _name_plot_actions(self) -> None:
        """Each plot named by what it shows now (its title), so the menu says which curve goes into the file."""
        for action, plot, (named, plain) in ((self.save_upper_plot_action, self.top_plot, PLOT_UPPER),
                                             (self.save_lower_plot_action, self.bottom_plot, PLOT_LOWER)):
            title = plot.title_label.text().strip()
            action.setText(trf(named, title=title) if title else tr(plain))
    def show_step(self, key: str) -> None:
        if key not in self.step_pages:
            return
        self.step_rail.set_current(key)
        self.step_stack.setCurrentWidget(self.step_pages[key])

    def _right_tab_chosen(self, index: int) -> None:
        key = self.right_tabs.itemData(index)
        if key == "results" and self.view_model.state.mode == TRANSMISSION:
            self._show_transmission_curves()
        else:
            self.show_right(key)

    def _step_chosen(self, key: str) -> None:
        """A step chosen by the user also brings up what it is about on the right."""
        self.show_step(key)
        if key == "results":
            if self.view_model.state.mode == TRANSMISSION:
                self._show_transmission_curves()
            else:
                self.show_right("results")
        elif key in ("geometry", "mask", "cuts"):
            self.show_right("curves")

    def _show_panel(self, panel, shown: bool) -> None:
        """Panels ▾: hide a side panel (the image takes its room) or show it again where it was."""
        panel.setVisible(bool(shown))
        if shown:
            QTimer.singleShot(0, self.even_split.balance)

    def show_right(self, key: str) -> None:
        page = self.right_pages.get(key)
        if page is None:
            return
        self.right_stack.setCurrentWidget(page)
        index = self.right_tabs.findData(key)
        if index >= 0 and self.right_tabs.currentIndex() != index:
            self.right_tabs.setCurrentIndex(index)

    def current_right(self) -> Optional[str]:
        current = self.right_stack.currentWidget()
        return next((key for key, page in self.right_pages.items() if page is current), None)

    def add_result_panel(self, widget) -> None:
        """A panel another component fills with results (the automatic analysis, the AI)."""
        self.results_panel_host.insertWidget(self.results_panel_host.count() - 1, widget)
        self.results_prompt.watch(widget)

    def current_step(self) -> Optional[str]:
        return self.step_rail.current()

    def set_step_state(self, key: str, state: str, detail: str = "") -> None:
        self.step_rail.set_state(key, state, detail)

    def add_step_panel(self, key: str, widget) -> None:
        """Put a panel another component provides (analysis results, a report) into a step."""
        host = {"results": self.results_host, "export": self.export_extra_host}[key]
        host.addWidget(widget)
        if key == "results":
            self.results_empty.hide()

    def set_mode_choice(self, mode: str) -> None:
        """Preselect GISAXS / GIWAXS (a task chosen on the Start page) before any file is open."""
        index = self.mode_combo.findData(mode)
        if index >= 0:
            with QSignalBlocker(self.mode_combo):
                self.mode_combo.setCurrentIndex(index)
            self.view_model.set_mode(mode)

    # -- files (the file shown and its frames: ``bindings/data_step.py``, ``bindings/file_list.py``) ------

    def _busy_changed(self, busy: bool) -> None:
        if busy:
            self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(
            bool(busy) or bool(getattr(self, "_batch", None)) or bool(getattr(self, "_automatic_busy", False))
        )

    # -- what each step found ----------------------------------------------------------

    def _intro(self, key: str, template: str = "", **values) -> None:
        """The sentence under the step's title, in the interface language: ``template`` is the English (a key
        of the table), ``values`` fill it after the translation (numbers, names: never translated). Only what the
        step rail and the cards do not say already (the empty Data step, whose results the Results step shows):
        without a template the line is hidden."""
        text = (trf(template, **values) if values else tr(template)) if template else ""
        self.step_intro[key].setText(text)
        self.step_intro[key].setVisible(bool(text))

    def _refresh_workspace(self, analysis: Optional[FrameAnalysis]) -> None:
        self.canvas_save_button.setEnabled(analysis is not None)
        self.results_prompt.refresh()
        if analysis is None:
            self._data_empty()
            for key in ("geometry", "mask", "cuts", "results", "export"):
                self.set_step_state(key, "pending")
            self.set_step_state("data", "pending")
            for key in ("geometry", "mask", "cuts", "export"):  # (Results: ``results_state.py``)
                self._intro(key)
            show_card(self.mask_summary_label, "")  # nothing is left out of no frame
            self._check_beam_stop(None)
            self._check_edge_shadow(None)
            self._check_standard_frame(None)
            self._show_automatic_choice(None)  # no frame: Automatic has picked nothing
            self.corrections_spread_label.hide()
            self.background_scale_label.hide()
            self.background_ratio_label.hide()
            self._show_scale_used(None, None)  # no frame, no ratio: the scale entered, editable
            self.cuts_info_label.setText("")
            self.cuts_yoneda_label.hide()  # no frame: no bands
            self.position_note(None)  # (nor the centre of another detector position)
            return
        self._show_step_states(analysis)
        self._refresh_overlay()

    def _show_step_states(self, analysis: FrameAnalysis) -> None:
        """What the Data, Geometry, Mask and Cuts steps found for ``analysis`` (also after a language switch)."""
        self._show_data_info(analysis, self.file_list.count())
        self._check_standard_frame(analysis)  # a standard named in the file name against the geometry: first, so
        self._show_geometry_state(analysis)  # the step does not keep what the check found for the frame before
        self._show_automatic_choice(analysis)
        self._offer_mask_beside(analysis)
        self._check_beam_stop(analysis)  # with no user mask, a dark area at the beam (stop_check.py)
        self._check_edge_shadow(analysis)  # in transmission, a dark region at the detector's edge (shadow_check.py)
        self._show_mask_state(analysis)
        self._show_cut_state(analysis)
        self._show_export_target()  # where Export writes; “saved” only for the analysis it saved

    def _show_geometry_state(self, analysis: FrameAnalysis) -> None:
        geometry = analysis.geometry
        self._intro("geometry")  # the step rail, the card and (without a geometry) the banner say it
        if geometry is None:
            self.position_note(None)
            held = analysis.resolution.held_profile if analysis.resolution is not None else None
            self.set_step_state("geometry", "warn", trf("Confirm “{name}” for this folder", name=held) if held
                                else tr("No geometry yet"))
            return
        pending = getattr(self, "pending_calibration", None)
        if pending and pending():
            self.position_note(None)
            self.set_step_state("geometry", "warn", tr("Previous geometry · Run again"))
            return
        detail = f"{calibrated_distance(analysis, geometry)} mm · λ {geometry.wavelength_angstrom:.4g} Å"
        if analysis.kind != TRANSMISSION:  # SAXS has no incidence angle
            detail += f" · αi {incidence_angle_text(analysis)}°"
        if geometry.sample_roll_deg:  # a roll in use is said where it is set (the Geometry step's field)
            detail += f" · ψ {applied_angle(geometry.sample_roll_deg, analysis.sample_roll_measurement)}°"
        source = self.view_model.settings_geometry_source(analysis)
        if source:
            detail = f"{Path(source['path']).name} · {detail}"
        flat = getattr(analysis, "flat_detector", None)  # a .poni tilt the flat geometry leaves out, when it matters
        detail = " · ".join((detail, *tilt_summary(geometry, tr), *flat_detector_summary(flat, tr)))
        distance, wave = self._header_conflicts(analysis)  # less a distance the person kept (``distance_review``)
        # What can make the numbers wrong stays said here until it is settled (no question box).
        profile = analysis.resolution.profile if analysis.resolution is not None else None
        unverified = profile is not None and UNVERIFIED_RINGS in (profile.source or "")
        carried = self.incidence_step_note()
        position = self.position_note(analysis)  # (the centre of another detector position: says where this one's is)
        notes = [tr("Check wavelength" if wave else "Check distance")] if wave or distance else []
        notes += [position] if position else []
        notes += [tr("Unverified calibration")] if unverified else []
        standard = self._standard_step_note()  # (a standard's rings off its lines with this geometry: to check)
        notes += [standard] if standard else []
        placeholder = unchecked_fields(analysis).get("placeholder")  # (a wrong q until replaced: to check)
        notes += [tr(PLACEHOLDER[placeholder])] if placeholder else []
        moved = self._centre_moved_note()
        far = moved and self.view_model.state.center_by_run and self._centre_move_px() > RUN_MOVE_TO_CHECK_PX
        notes += [moved] if far else []  # (a run moved it by more than a pixel: have a look)
        notes += [tr(carried)] if carried else []
        notes += [tr("αi missing · 0° used")] if getattr(analysis, "incidence_preview", False) else []
        said = moved and not far  # one the person set, or a run's fraction of a pixel: said, nothing to check
        unused = analysis.resolution.unused_beside if analysis.resolution is not None else None
        beside = [trf(BESIDE_NOT_USED, name=unused)] if unused else []  # (a profile picked by hand comes first)
        detail = " · ".join((*notes, *([moved] if said else []), detail, *beside))
        review = bool(notes) or (flat is not None and flat.needs_attention)
        self.set_step_state("geometry", "warn" if review else "ok", detail)

    def _centre_move_px(self) -> float:
        """How far this session's beam centre is from the profile's, in pixels along the axis that moved most."""
        state = self.view_model.center_state()
        before, after = state.get("profile_center"), state.get("center")
        if not state.get("overridden") or before is None or after is None:
            return 0.0
        return max(abs(float(after[axis]) - float(before[axis])) for axis in (0, 1))

    def _centre_moved_note(self) -> str:
        """``CENTRE_MOVED`` when this session's beam centre is not the profile's by more than 0.05 px, else ""."""
        state = self.view_model.center_state()
        before, after = state.get("profile_center"), state.get("center")
        if not state.get("overridden") or before is None or after is None:
            return ""
        moved = [abs(after[axis] - before[axis]) > 0.05 for axis in (0, 1)]  # (NaN: not said; only what moved)
        if not any(moved):
            return ""
        template = CENTRE_MOVED if all(moved) else CENTRE_MOVED_X if moved[0] else CENTRE_MOVED_Y
        return trf(template, x0=f"{before[0]:.1f}", x1=f"{after[0]:.1f}", y0=f"{before[1]:.1f}", y1=f"{after[1]:.1f}")

    def _show_mask_state(self, analysis: FrameAnalysis) -> None:
        valid = np.asarray(analysis.valid, dtype=bool)
        total = valid.size
        raw = np.asarray(analysis.raw_valid if analysis.raw_valid is not None else analysis.valid, dtype=bool)
        bad = analysis.bad_pixels
        flagged = bad.mask & raw if bad is not None else np.zeros_like(raw)
        drawn = analysis.drawn_mask & raw if analysis.drawn_mask is not None else np.zeros_like(raw)
        extra = int((raw & ~valid & ~flagged & ~drawn).sum())
        lines = [tr("Left out: {pixels}").format(pixels=_pixels(total - int(valid.sum()), total))]
        lines.append(tr("· detector gaps and flagged pixels: {pixels}").format(pixels=_pixels(int((~raw).sum()), total)))
        if int((~raw).sum()) > GAPS_SAID * total and not (analysis.metadata or {}).get("combined_positions"):
            lines.append(tr(GAPS_FILLED_BY))
        corrections = analysis.corrections
        if bad is not None:
            found = bad.hot_count + bad.dead_count
            lines.append(
                tr("· found in the frame: {hot} hot and {dead} dead pixels").format(hot=bad.hot_count, dead=bad.dead_count)
                if found else tr("· no hot or dead pixels found in the frame")
            )
            if bad.line_count:
                lines.append(tr("· defective detector rows or columns: {count} pixels").format(count=bad.line_count))
        coverage = analysis.user_mask_coverage
        if coverage is not None:
            lines.append(user_mask_line(coverage))  # a mask that adds nothing says so in words
        if analysis.filled_pixels is not None:
            lines.append(tr("· filled from the mirror side: {pixels} (now used)").format(
                pixels=_pixels(int(analysis.filled_pixels.sum()), total)
            ))
        if analysis.metadata and floating(analysis.metadata):
            scatter = getattr(analysis, "error_model_used", None) in (None, "scatter")  # (not a σ frame's errors)
            lines.append(tr(FLOAT_SCATTER if scatter else FLOAT_KEPT))
        combined = (analysis.metadata or {}).get("combined_positions") or {}
        guard = None if corrections is None else corrections.gap_guard_px
        if combined:
            if "gap_guard_px" in combined:
                lines.append(trf(GUARD_COMBINED, px=combined["gap_guard_px"]))
        elif guard == 0:
            lines.append(tr(GUARD_OFF))
        elif guard is not None and guard != DEFAULT_GAP_GUARD_PX:
            lines.append(trf(GUARD_OTHER, px=guard, default=DEFAULT_GAP_GUARD_PX))
        if extra:
            parts = []
            if corrections is not None and corrections.gap_guard_px and not combined:
                parts.append(tr("gap guard {px} px").format(px=corrections.gap_guard_px))
            if corrections is not None and (corrections.minimum is not None or corrections.maximum is not None):
                parts.append(tr("intensity range"))
            if corrections is not None and corrections.dark_path:
                parts.append(tr("dark frame"))
            if corrections is not None and corrections.background_path:
                parts.append(tr("background"))
            if corrections is not None and corrections.flat_field_path:
                parts.append(tr("flat field"))
            lines.append(f"· {tr(' and ').join(parts) or tr('corrections')}: {_pixels(extra, total)}")
        show_card(self.mask_summary_label, "\n".join(lines))
        share = 100.0 * (total - int(valid.sum())) / max(total, 1)
        said = []  # the step says first whether the intensities are scaled, not only its closed sections
        use = getattr(analysis, "normalisation", None)
        if use is not None:
            said.append(trf("intensity × {factor}", factor=f"{use.factor:.3g}"))
        if corrections is not None and getattr(corrections, "lorentz", False):
            said.append(tr("Lorentz factor"))
        said.append(tr("{share} % of the pixels left out").format(share=f"{share:.2g}"))
        if guard == 0 and not combined:
            said.append(tr("gap guard off"))
        uncorrected = self._show_correction_spread(analysis)  # solid angle and polarisation left off (GIWAXS)
        if uncorrected:
            said.append(uncorrected)
        if coverage is not None:
            said.append(user_mask_state(coverage))
        beside = self._mask_beside_step(coverage)  # a mask file beside the frame and no user mask (mask_files.py)
        stop = self._stop_step_note()  # a dark area at the beam and no user mask (stop_check.py)
        self._show_stop_line()
        shadow = self._shadow_step_note()  # a dark region at the detector's edge not masked (shadow_check.py)
        self._show_shadow_line()
        background = self._show_background_scale(analysis)  # Scale 1 left while the dose ratio differs
        first = [note for note in (beside, stop, shadow, background) if note]
        self.set_step_state("mask", "warn" if first else "ok", " · ".join(first + said))
        self._intro("mask")

    def _show_cut_state(self, analysis: FrameAnalysis) -> None:
        reduction = analysis.reduction
        gisaxs = analysis.kind == GISAXS
        self.gisaxs_cuts.setVisible(gisaxs)
        self.fit_rows_button.setVisible(bool(gisaxs and reduction and not analysis.geometry.sample_roll_deg))
        self.giwaxs_section.setVisible(not gisaxs)
        self._intro("cuts")  # what the cuts give and how to move them: the tooltips of the card and the region list
        if reduction is None:  # the Geometry step and the banner say why
            self.set_step_state("cuts", "pending")
            return
        markers = reduction.markers
        if gisaxs:
            source = markers.get("horizontal_source")
            self.cuts_info_label.setText("\n".join(cut_lines(analysis)))
            self._show_yoneda_bands(analysis)  # a film and its substrate: two bands, and Cut at the other
            yoneda = markers.get("yoneda")
            if self._show_specular_cut(analysis):  # the reflected beam lies in the horizontal cut
                self.set_step_state("cuts", "warn", tr(SPECULAR_STEP))
            elif source == "yoneda" and getattr(yoneda, "too_high", False):
                self.set_step_state("cuts", "warn", tr(ABOVE_ANY_STEP))
            else:
                self.set_step_state("cuts", "ok", tr(CUT_SOURCES.get(source, "Cut {source}")).format(source=source))
        elif analysis.kind == TRANSMISSION:
            self.set_step_state("cuts", "ok" if reduction.curves else "pending", tr("Full ring") if reduction.curves else "")
        else:
            regions = len(self.view_model.state.giwaxs.regions)
            self.set_step_state(
                "cuts", "ok", tr("Ring, bands and {n} region(s)").format(n=regions) if regions else tr("Ring and bands")
            )

    def _nxcansas_toggled(self, checked: bool) -> None:
        """Export Curves…, the curves of a plot and the export while watching also write NXcanSAS (remembered)."""
        self.view_model.export_nxcansas = bool(checked)
        self._remember()

    # -- halves of the horizontal cut --------------------------------------------------

    def _halves_chosen(self, _index: int) -> None:
        self.view_model.set_fit_side(self.halves_combo.currentData())
        self._sync_fit_side()
        self._sync_halves()

    def _sync_halves(self) -> None:
        with QSignalBlocker(self.halves_combo):
            self.halves_combo.setCurrentIndex(max(0, self.halves_combo.findData(self.view_model.fit_side)))
        self._show_halves_on_plot()

    def _show_halves_on_plot(self) -> None:
        """A GISAXS frame: the upper plot shows the halves chosen for Fitting (its own control stays free)."""
        if self.view_model.is_gisaxs(self.view_model.state.analysis):
            self.top_plot.set_side(PLOT_SIDES.get(self.view_model.fit_side, "both"))

    # -- overlays on the image ----------------------------------------------------------

    def _mask_toggled(self, on: bool) -> None:
        if on:
            with QSignalBlocker(self.sources_button):
                self.sources_button.setChecked(False)
            self._overlay = "mask"
        elif self._overlay == "mask":
            self._overlay = None
        self._overlay_on_detector(on, "Masked pixels are drawn on the detector image")

    def _sources_toggled(self, on: bool) -> None:
        self._only_source = None
        if on:
            with QSignalBlocker(self.show_mask_button):
                self.show_mask_button.setChecked(False)
            self._overlay = "sources"
        elif self._overlay == "sources":
            self._overlay = None
        self._overlay_on_detector(on, "Sources are drawn on the detector image")

    def _overlay_on_detector(self, on: bool, message: str) -> None:
        """Overlays are drawn in detector pixels: turning one on over the q map or the cake shows the detector."""
        if on and self.view_combo.currentIndex() != VIEW_DETECTOR and self.view_model.state.analysis is not None:
            self.set_view(VIEW_DETECTOR)  # redraws the image, and the overlay with it
            self._status(tr(message))
            return
        self._refresh_overlay()

    def _curve_clicked(self, plot: str, index: int) -> None:
        """Clicking a curve shows where (only) it comes from, on the detector image."""
        keys = self._plot_keys.get(plot, [])
        if not 0 <= index < len(keys):
            return
        self._only_source = (plot, index)
        with QSignalBlocker(self.show_mask_button):
            self.show_mask_button.setChecked(False)
        with QSignalBlocker(self.sources_button):
            self.sources_button.setChecked(True)
        self._overlay = "sources"
        if self.view_combo.currentIndex() != VIEW_DETECTOR:
            self._status(tr("Switch to Detector to see where this curve comes from"))
        self._refresh_overlay()

    def _refresh_overlay(self) -> None:
        view = self.detector_view
        analysis = self.view_model.state.analysis
        view.hide_markers()
        if analysis is None or self._overlay is None or self.view_combo.currentIndex() != 0:
            view.hide_labels()
            return
        if self._overlay == "mask":
            labels = (~np.asarray(analysis.valid, dtype=bool)).astype(np.uint8)
            bad = analysis.bad_pixels
            if bad is not None and bad.mask.any():
                labels[bad.mask] = 2
                rows, columns = np.nonzero(bad.mask)
                view.show_markers(list(zip(columns + 0.5, rows + 0.5)), symbol="o", color=BAD_PIXEL_COLOR, size=14)
            if analysis.filled_pixels is not None:
                labels[analysis.filled_pixels] = 3
            view.show_labels(labels, [MASK_COLOR, BAD_PIXEL_COLOR, FILLED_COLOR], alpha=150)
            return
        entries = []
        for plot_name, plot in (("top", self.top_plot), ("bottom", self.bottom_plot)):
            for index, (key, color) in enumerate(zip(self._plot_keys.get(plot_name, []), plot.curve_colors())):
                if self._only_source is None or self._only_source == (plot_name, index):
                    entries.append((key, color))
        if not entries:
            view.hide_labels()
            return
        keys = [key for key, _color in entries]
        self.tasks.submit(
            "sources",
            lambda: self.view_model.source_masks(analysis, keys),
            on_done=lambda masks: self._show_sources(analysis, entries, masks),
            on_error=lambda message, _details: self._status(
                trf("Could not draw the sources: {error}", error=message), "error"),
        )

    def _show_sources(self, analysis: FrameAnalysis, entries, masks: dict) -> None:
        if analysis is not self.view_model.state.analysis or self._overlay != "sources":
            return
        shown = [(masks[key], color) for key, color in entries if key in masks]
        if not shown:
            self.detector_view.hide_labels()
            return
        # The widest region first, so sectors stay visible on top of the full ring.
        shown.sort(key=lambda item: -int(item[0].sum()))
        self.detector_view.show_labels(source_labels([mask for mask, _ in shown]), [color for _, color in shown])

    # -- export extras ----------------------------------------------------------------------

    def save_map_data(self) -> None:
        analysis = self.view_model.state.analysis
        if analysis is None or analysis.reduction is None or analysis.reduction.reciprocal_space_map is None:
            self._status(tr("The q map needs a frame with a geometry."), "warning")
            return
        folder = self.export_target() or Path(self._last_folder or ".")
        path, _ = QFileDialog.getSaveFileName(
            self, tr("Save q-Map Data"), str(folder / f"{export_stem(analysis)}_qmap.csv"), "CSV table (*.csv)"
        )
        if not path:
            return
        try:
            written = self.view_model.export_q_map(Path(path))
        except (ValueError, OSError) as exc:
            self._status(trf("Could not save the q map: {error}", error=message_text(exc)), "error")
            return
        self.notify_written(trf("Saved the q map to {name}", name=written.name), written.parent)

    def notify_written(self, text: str, folder: Optional[Path], *, level: str = "ok", keep: bool = False,
                       detail: str = "") -> None:
        """Status line and a toast with a button that opens the folder (``text`` in the interface language; ``keep``:
        the toast stays until it is closed; ``detail``: more lines for the toast alone, such as the files' names)."""
        self._status(text, level)
        action = None
        if folder is not None:
            action = (tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))))
        shown = text + "\n" + detail if detail else text
        show_toast(self, shown, level=level, action=action, timeout_ms=0 if keep else None)

    # -- extensions from the composition root -----------------------------------------------

    def set_automatic_analysis(
        self, *, run: Callable[[], None], find_geometry: Callable[[], None], stop: Optional[Callable[[], None]] = None,
    ) -> None:
        """Another component runs the automatic analysis; the workspace shows its buttons and progress."""
        self._run_pipeline, self._find_geometry, self._stop_pipeline = run, find_geometry, stop
        self.run_pipeline_button.show()
        self.find_geometry_button.show()
        self.banner_find_button.show()
        self.results_prompt.refresh()

    def _needs_frame(self) -> bool:
        """``True`` (and the status line says so) when no frame is open, or the one chosen could not be read:
        an automatic analysis has nothing to work on, and its empty outcome would stay on the first frame
        opened afterwards (or be named as another file's on the very frame it was run for)."""
        failed = getattr(self, "_failed", None)
        if self.view_model.current_path is None:
            self._status(tr("Open a frame first."), "warning")
        elif failed is not None and self.view_model.state.analysis is None:
            self._failed = (failed[0], failed[1], None)  # why it is not shown, said again in the status line
            self._say_failure()
        else:
            return False
        return True

    def _find_geometry_clicked(self) -> None:
        if self._find_geometry is not None and not self._needs_frame():
            self.show_step("geometry")
            self._geometry_run = True  # its progress is the status line's: the tab the person chose stays
            self._geometry_before_find = getattr(self.view_model.state.analysis, "geometry", None)
            self._find_geometry()

    def _run_pipeline_clicked(self) -> None:
        self.run_automatic()

    def run_automatic(self) -> bool:
        """Run Automatic Analysis as its button does (the Analyze menu): ``False`` when it cannot start now (none
        is set, one runs, or no frame is open — the status line then says so)."""
        if self._run_pipeline is None or not self.run_pipeline_button.isEnabled() or self._needs_frame():
            return False
        analysis = self.view_model.state.analysis
        saxs = self.view_model.state.mode == TRANSMISSION or (analysis is not None and analysis.kind == TRANSMISSION)
        # SAXS chosen, or Auto took the frame for one (the status line says so): the run follows it (geometry, the
        # beam stop, the numbers without a model) and asks for no αi
        if not saxs and not self.commit_pending_incidence():
            return False
        self._geometry_run = False
        self._run_pipeline()
        return True


__all__ = ["EvenSplit", "IMAGE_KEEPS", "MASK_COLOR", "WorkspaceMixin", "fit_stack_to_page", "show_card"]
