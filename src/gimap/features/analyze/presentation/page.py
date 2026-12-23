"""Analyze workspace: open or drop frames and get reduced curves without clicks."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

from PyQt5.QtCore import QSignalBlocker, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QFileDialog, QShortcut, QWidget

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.task_runner import TaskRunner

from ..application import GISAXS, FrameAnalysis
from .bindings.batch_export import BatchExportMixin
from .bindings.batch_watch import BatchWatchMixin
from .bindings.beam_center import BeamCenterMixin
from .bindings.data_step import NOTHING_FOUND, DataStepMixin
from .bindings.display import VIEW_CAKE, DisplayMixin, cake_title
from .bindings.file_list import FileListMixin
from .bindings.frame_import import FrameImportMixin
from .bindings.frame_checks import FrameChecksMixin
from .bindings.incidence import IncidenceMixin
from .bindings.incidence_names import IncidenceNamesMixin
from .bindings.sample_roll import SampleRollMixin
from .bindings.indexing import IndexingMixin
from .bindings.lattice import LatticeMixin
from .bindings.known_peak import KnownPeakMixin
from .bindings.options import OptionsMixin
from .bindings.marks import MarksMixin
from .bindings.masks import MaskToolsMixin
from .bindings.profile_actions import ProfileActionsMixin
from .bindings.project import ProjectMixin
from .bindings.region_pick import RegionPickMixin
from .bindings.regions import RegionsMixin
from .bindings.results_state import RUN_LISTED, ResultsStateMixin
from .bindings.series import SeriesMixin
from .bindings.series_stages import SeriesStagesMixin
from .bindings.batch_run import BatchRunMixin
from .bindings.session_memory import SessionMemoryMixin
from .bindings.standard_check import StandardCheckMixin
from .bindings.undo import UndoMixin
from .bindings.workspace import WorkspaceMixin, show_card
from .source_texts import FORMATS, OPEN_FILTER
from .view_model import AnalyzeViewModel
from .views.analyze_page_view import FIT_SIDE_ITEMS, NO_DATA_TEXT, NO_FRAME_TEXT, AnalyzePageView

HALVES_SENT = ("Send to Fitting sends the horizontal cut as: {half}. The upper plot and the Cuts step show the same "
               "halves.")
WATCH_INTERVAL_MS = 2000
SAMPLE_KEPT = ("Cleared. Kept for the next frames: {kept}. Change it under Mask & corrections if the next sample "
               "differs.")
ANGLE_FORGOTTEN = ("αi = {angle}° is cleared with the data: the next frames take αi from their header or profile, "
                   "or enter it again.")
STATUS_LEVELS = ("info", "ok", "warning", "error")
FIT_TIP_GIWAXS = ("Send the I(q) curve (q in Å⁻¹) to Fitting for particle models. "
                  "For GIWAXS peaks use Run Automatic Analysis, or Batch Export for ring regions.")
"""The tooltip of Send to Fitting on a GIWAXS frame (it has no halves to choose)."""


class AnalyzePage(
    ProjectMixin,
    FrameChecksMixin,
    IncidenceMixin,
    IncidenceNamesMixin,
    SampleRollMixin,
    ResultsStateMixin,
    WorkspaceMixin,
    DataStepMixin,
    FileListMixin,
    FrameImportMixin,
    RegionsMixin,
    RegionPickMixin,
    MaskToolsMixin,
    SeriesMixin,
    SeriesStagesMixin,
    ProfileActionsMixin,
    StandardCheckMixin,
    KnownPeakMixin,
    BatchWatchMixin,
    BatchExportMixin,
    BatchRunMixin,
    SessionMemoryMixin,
    UndoMixin,
    MarksMixin,
    BeamCenterMixin,
    OptionsMixin,
    IndexingMixin,
    LatticeMixin,
    DisplayMixin,
    QWidget,
    AnalyzePageView,
):
    """Open → geometry → reduction → curves, with every step visible and adjustable."""

    incidencePending = pyqtSignal(str)
    fileChanging = pyqtSignal()
    analysisRequested = pyqtSignal()
    analysisShown = pyqtSignal(object)
    geometryReviewed = pyqtSignal()
    """A geometry question was settled without a new frame (Keep Calibration): what reads the status reads it again."""
    frameImportStarted = pyqtSignal()
    analysisFailed = pyqtSignal(str)
    filesCleared = pyqtSignal()
    """Emitted at the end of ``clear_files`` (the list is empty, nothing is shown)."""
    fileRemoved = pyqtSignal(object)
    """``Path`` of a file taken off the list (``remove_file``), e.g. for its report to be forgotten."""

    def __init__(
        self,
        view_model: AnalyzeViewModel,
        *,
        task_runner: Optional[TaskRunner] = None,
        calibrate: Optional[Callable[[Optional[Path]], None]] = None,
        send_to_fitting: Optional[Callable[[Path, str], None]] = None,
        send_series_to_fitting: Optional[Callable[[Path], None]] = None,
        assistant: Optional[Callable[[], None]] = None,
        find_geometry: Optional[Callable[[], None]] = None,
        run_pipeline: Optional[Callable[[], None]] = None,
        check_standard: Optional[Callable] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.view_model = view_model
        self.tasks = task_runner or TaskRunner(self)
        self._calibrate = calibrate
        self._send_to_fitting = send_to_fitting
        self._send_series_to_fitting = send_series_to_fitting
        self._assistant = assistant
        self._find_geometry = find_geometry
        self._run_pipeline = run_pipeline
        self._check_standard = check_standard  # (path, data, valid, geometry) → record or None (standard_check.py)
        self._automation = None
        self._batch_then = None
        self._started_at = 0.0
        self._batch: list = []
        self._batch_total = 0
        self._batch_failures: list[str] = []
        self._batch_destination: Optional[Path] = None
        self._batch_series = None
        self._batch_series_state: dict = {}
        self._batch_dialog = None
        self._batch_pending = False
        self._batch_after_angle = None
        self._scale_sources = {}
        self._lower_profile = "azimuthal"
        """What Fit Peaks in a Window… was given last (``WindowSetup``): its next opening and Batch Export use it."""
        self._peak_window_dialog = None
        self.instrument_resolution = None
        """A calibrant's ring widths (``InstrumentResolution``) that Fit Peaks in a Window removes in this session (kept
        for later sessions to offer, ``SessionMemoryMixin``)."""
        self.instrument_resolution_new = False
        """Given while Fit Peaks in a Window was closed: it replaces a value typed there before."""
        self._watch_timer = QTimer(self)
        self._watch_timer.setInterval(WATCH_INTERVAL_MS)
        self._watch_timer.timeout.connect(self._watch_tick)  # looks on its own thread (``bindings/batch_watch.py``)
        self.setup_ui(self)
        self._setup_indexing()  # the Phases window and the reflection overlay (``bindings/indexing.py``)
        self._setup_lattice()  # GISAXS: the Lattice window and its reflections (``bindings/lattice.py``)
        self.setAcceptDrops(True)
        self.calibrate_button.setEnabled(calibrate is not None)
        self.banner_calibrate_button.setEnabled(calibrate is not None)
        self.fit_button.setEnabled(False)
        self.fit_series_action.setEnabled(send_series_to_fitting is not None)
        self.assistant_button.setVisible(assistant is not None)
        self.assistant_button.setEnabled(False)
        self._last_folder = ""
        self._shown_status: Optional[tuple] = None
        """``(analysis, seconds, text)`` the status line said when the analysis was shown (``refresh_language``)."""
        self._refresh_profiles()
        self._apply_preferences()
        self._update_frame_controls(None)
        self._sync_fit_side()
        self._connect()
        self._connect_center()
        self._connect_options()
        self._connect_workspace()
        self._connect_series()
        self._connect_stages()
        self._connect_batch_run()
        self._connect_regions()
        self._connect_undo()
        self._connect_marks()
        self._connect_region_pick()
        self._connect_masks()
        self._connect_incidence()
        self._connect_sample_roll()
        self._connect_file_list()
        self._connect_frame_import()

    # -- wiring ------------------------------------------------------------------------

    def _connect(self) -> None:
        self.detector_view.levels.lockChanged.connect(self._record_scale_choice)
        self.filesCleared.connect(self._scale_sources.clear)
        self.filesCleared.connect(self.detector_view.levels.clear_limits)
        self.open_files_button.clicked.connect(self.open_files)
        self.open_folder_action.triggered.connect(self.open_folder)
        self.clear_button.clicked.connect(self.clear_files)
        self.file_list.currentRowChanged.connect(self._file_selected)
        self.frame_spin.valueChanged.connect(self._frame_changed)
        self.profile_combo.activated.connect(self._profile_chosen)
        self.mode_combo.activated.connect(self._mode_chosen)
        self.incidence_spin.valueChanged.connect(self._incidence_changed)
        self.auto_cuts_button.clicked.connect(self._auto_cuts)
        self.export_results_action.triggered.connect(self.export_current)
        self.fit_button.clicked.connect(self.fit_current)
        self.assistant_button.clicked.connect(self._start_assistant)
        self.fit_side_group.triggered.connect(self._fit_side_chosen)
        self.batch_button.triggered.connect(lambda: self.batch_export_dialog())
        self.stop_pipeline_button.clicked.connect(self._stop_clicked)
        for button in (self.batch_export_button, self.data_batch_button):
            button.clicked.connect(lambda _checked=False: self.batch_export_dialog())
        # (the Series tab's: the frames of its Options ▸ Frames when they are not every frame)
        self.series_batch_button.clicked.connect(
            lambda _checked=False: self.batch_export_dialog(frames=self._series_batch_range(), as_map=True))
        self.series_orientation_button.clicked.connect(  # the same, with the orientation of the I(χ) ring chosen
            lambda _checked=False: self.orientation_batch_dialog(frames=self._series_batch_range()))
        self.save_settings_action.triggered.connect(lambda: self.save_settings())
        self.load_settings_action.triggered.connect(lambda: self.load_settings())
        self.fit_series_action.triggered.connect(self.send_series_dialog)
        self.save_image_action.triggered.connect(self.save_image)
        self.save_upper_plot_action.triggered.connect(lambda: self.save_plot(self.top_plot, "upper"))
        self.save_lower_plot_action.triggered.connect(lambda: self.save_plot(self.bottom_plot, "lower"))
        self.save_figure_action.triggered.connect(self.save_image_and_plots)
        self.watch_button.clicked.connect(self._watch_clicked)
        self.auto_export_check.toggled.connect(lambda _checked: self._remember())
        self.calibrate_button.clicked.connect(self._open_calibration)
        self.geometry_standard_label.linkActivated.connect(self._calibrate_from_standard_line)
        self.banner_calibrate_button.clicked.connect(self._open_calibration)
        self.use_fitting_button.clicked.connect(self._use_fitting_geometry)
        self.enter_geometry_button.clicked.connect(self._enter_geometry)
        self.edit_geometry_button.clicked.connect(self._enter_geometry)
        # ``activated`` fires only for user choices, never while Qt tears the combo down.
        self.view_combo.activated.connect(self._view_chosen)
        self.detector_view.horizontalBandChanged.connect(self._horizontal_band_moved)
        self.detector_view.verticalBandChanged.connect(self._vertical_band_moved)
        self.detector_view.positionClicked.connect(self._position_clicked)
        self.top_plot.windowChanged.connect(self._chi_window_moved)
        self.lower_choice.activated.connect(self._lower_profile_chosen)
        self.canvas_save_figure_action.triggered.connect(self.save_image)
        self.canvas_save_data_action.triggered.connect(self.save_view_data)
        for plot, suffix in ((self.top_plot, "upper"), (self.bottom_plot, "lower")):
            plot.saveFigureRequested.connect(lambda plot=plot, suffix=suffix: self.save_plot(plot, suffix))
            plot.saveDataRequested.connect(lambda name=suffix: self.save_plot_data(name))
        self.fit_peaks_button.clicked.connect(self.peak_window_dialog)
        self.detector_view.set_readout(self._readout)
        # Ctrl+O / Ctrl+Shift+O are File-menu shortcuts of the main window.
        for keys, slot in (
            ("Ctrl+E", self.export_current),
            ("F5", self.repeat_analysis),
            ("Esc", lambda: self.detector_view.set_pick_mode(False)),
        ):
            shortcut = QShortcut(QKeySequence(keys), self)
            shortcut.setContext(Qt.WidgetWithChildrenShortcut)
            shortcut.activated.connect(slot)

    # -- files ---------------------------------------------------------------------------

    @property
    def last_folder(self) -> str:
        """The folder data were opened from last, for a dialog to start in ("" when unknown): the folder of
        Open… / Open Folder… (kept between sessions), else that of the newest item of Recent."""
        if self._last_folder:
            return str(self._last_folder)
        for path in self.recent_paths():
            return str(path if path.is_dir() else path.parent)
        return ""

    def open_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr("Open detector frames"), self._last_folder, OPEN_FILTER
        )
        self.open_selected_files(paths)

    def open_selected_files(self, paths) -> None:
        if paths:
            self._remember(last_folder=str(Path(paths[0]).parent))
            self.import_paths(paths)

    def open_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, tr("Open a folder of detector frames"), self._last_folder
        )
        if folder:
            self._remember(last_folder=folder)
            self.import_paths([folder])

    def add_paths(self, paths, *, show_listed: bool = True, preserve_order: bool = False) -> list[Path]:
        """List the frames of ``paths`` and show the first new one; returns the new ones only (folder
        watching and Batch Export rely on that). When nothing is new, a frame among them that is listed
        already is shown (the one on screen stays when it is one of them) instead of a warning;
        ``show_listed=False`` leaves the frame and the step on screen as they are. While the automatic
        analysis works, new frames are only listed: it keeps the frame it works on."""
        added = self.view_model.add_paths(paths, preserve_order=preserve_order)
        self._rows_regrouped()  # listed files that are one source now (a master arrived, a first module)
        if not added:
            listed = self.view_model.already_listed
            self._rows_listed_again(listed)  # (a source may have grown or been completed since it was listed)
            if listed and show_listed:
                if self.file_list.currentRow() not in listed and self._frame_kept():
                    return added  # the automatic analysis works on the frame shown
                self.show_step("data")
                if self.file_list.currentRow() not in listed:
                    self.file_list.setCurrentRow(listed[0])
                self._status(tr("Already open — showing it"), "info")
            elif not listed:
                self._status(trf(NOTHING_FOUND, formats=FORMATS), "warning")
            return added
        self._append_list_items(added)  # a Series map of the earlier list says so (``_series_list_grew``)
        if self._automatic_busy:  # listed, shown once the automatic analysis has ended
            self.refresh_batch_entry()
            self.remember_recent(paths)
            self._status(tr(RUN_LISTED).format(n=len(added)), "warning")
            return added
        first_new = len(self.view_model.state.files) - len(added)
        self.show_step("data")
        self.file_list.setCurrentRow(first_new)
        self.refresh_batch_entry()
        self.remember_recent(paths)
        self._say_found_below(paths, added)  # a scan folder whose frames are one level down
        return added

    def show_paths(self, paths) -> bool:
        """Open ``paths`` (``add_paths``); ``True`` when one of their frames is listed and now shown, new or not
        (listed only while the automatic analysis keeps its frame: Analyze's status line says so)."""
        added = self.add_paths(paths)
        return bool(added) or bool(self.view_model.already_listed)

    def clear_files(self, *, keep_sample: bool = False) -> None:
        """No frames any more (Analyze ▸ Clear, and before a project opens): every view as before the first
        file. An automatic analysis still working stops and its results are dropped with its files.
        ``keep_sample`` (Open ▸ Replace): the αi typed (and Keep entered αi), ψ and the film's critical angle stay, as
        the question said; Replace and reset and Clear forget them."""
        self.cancel_frame_import(silent=True)
        self._close_geometry_editors()
        self._cancel_center_refinement()
        self._center_analysis_pending = False
        self._drop_run()
        self._end_sum_job()
        self.tasks.cancel("analyze")
        self._shown_status = None  # nor the frame it names (``refresh_language``)
        self.view_model.clear_files()
        with QSignalBlocker(self.file_list):
            self.file_list.clear()
        self._failed = None
        self._mode_warnings().clear()  # (the next data set's disagreement is pointed out again)
        self.reset_beam_stop_level()
        self.clear_series_pins()
        self._stop_series_qmaps()
        self.series_orientation_button.hide()  # (shown with the next map of GIWAXS frames)
        self._empty_views(NO_FRAME_TEXT)
        show_card(self.summary_label, "")  # the Data step says what to open
        self.file_chip.setText(tr(NO_DATA_TEXT))
        self.file_chip.setToolTip("")
        self.file_meta.setText("")
        self._refresh_workspace(None)
        self._update_frame_controls(None)
        self._update_center_control()  # no frame: "Beam centre", disabled
        self._cancel_roll_measurement()
        typed = None
        if not keep_sample:
            self.forget_sample_angles()  # (the roll and the film's αc of the sample cleared)
            typed = self.view_model.state.incidence_deg  # (said: the same αi would otherwise get the header's)
            self.forget_typed_incidence()  # the next data set, often another sample, gets its own αi
        self._sync_sample_roll_widgets()
        self._forget_incidence()  # nor the αi of the frame before (a value typed and kept stays in the field)
        self.reset_intensity_corrections()  # (sample and source settings: off, as before the first file)
        self.indexing.last_pole = None  # (the pole figure of the frame before: not this sample's)
        if self._indexing_panel is not None:
            self._indexing_panel.forget_frame_results()
        if self.view_model.state.corrections.background_path:
            self._clear_background()  # (a bare substrate or an empty cell at one αi and distance: the sample's)
        kept = self.forget_sample_normalisation()
        said = [trf(SAMPLE_KEPT, kept="; ".join(kept))] if kept else []
        if typed is not None:
            said.append(trf(ANGLE_FORGOTTEN, angle=f"{float(typed):g}"))
        if said:
            show_toast(self.window(), " ".join(said), level="info", timeout_ms=15000)
        self.fit_button.setEnabled(False)  # nothing to send to Fitting
        self._sync_fit_side()  # (nor a GIWAXS I(q) to say anything about)
        self._reset_series()
        if not self.batch_running():  # the panel of a batch or map that ended: it was about the files cleared
            self.batch_panel.hide()
        self._clear_results()
        self.refresh_batch_entry()
        self._status("")  # idle: nothing to say
        self.filesCleared.emit()

    def dragEnterEvent(self, event) -> None:
        if not event.mimeData().hasUrls():
            return
        urls = event.mimeData().urls()
        if urls and all(url.toLocalFile().lower().endswith(".gimap") for url in urls):
            event.ignore()  # a project: the main window opens it
            return
        event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            self.import_paths(paths)
            event.acceptProposedAction()

    def _file_selected(self, row: int) -> None:
        # Every way to show another file ends here (the list, PgUp/PgDown, folder watching, opening files).
        if self._import_applying or (row != self.view_model.state.current_index and self._frame_kept()):
            return
        if self.view_model.select(row):
            path = self.view_model.current_path
            indices = self.view_model.selected_frame_indices(path) if path is not None else ()
            if len(indices):
                self.view_model.set_frame(indices[0])
            if path is not None:
                self._file_loading(path)
            self.run_analysis()

    def _frame_changed(self, value: int) -> None:
        if not self._frame_is_available(int(value) - 1):
            return
        if int(value) - 1 != self.view_model.state.frame_index and self._frame_kept():
            return
        self.view_model.set_frame(int(value) - 1)
        self.run_analysis()

    # -- analysis ------------------------------------------------------------------------
    def run_analysis(self, *, after_shown=None) -> None:
        if self._import_applying or self._analysis_waits():  # (one at a time while watching: ``watch_pace.py``)
            return
        self._cancel_roll_measurement()
        self._mask_inputs_changed()
        self._invalidate_geometry_editors()
        self._cancel_center_refinement()
        self._observe_setup()
        request = self.view_model.request()
        if request is None:
            return
        self._center_analysis_pending = True
        self._update_center_control()
        self._started_at = time.perf_counter()
        if self._failed:
            self._failed = None
            self._show_imported()
        self._status(trf("Analysing {name} …", name=self.source_name(request.path)))
        def shown(analysis):
            self._analysis_done(analysis)
            if after_shown is not None and self.view_model.state.analysis is analysis:
                after_shown(analysis)

        self.analysisRequested.emit()
        self._submit_screen_analysis(request, shown)

    def show_analysis(self, analysis: FrameAnalysis) -> None:
        if self._drop_carried_incidence(analysis) or self.follow_source_polarization(analysis):
            return
        self._cancel_center_refinement()
        self._center_analysis_pending = False
        previous = self.view_model.state.analysis
        self.view_model.accept(analysis)
        if self._failed:
            self._failed = None
            self._show_imported()
        show_card(self.summary_label, self.view_model.geometry_summary(tr))
        self._update_frame_controls(analysis)
        self._update_incidence(analysis)
        self._sync_sample_roll_widgets()
        same_frame_shape = previous is not None and previous.shape == analysis.shape
        self.banner.setVisible(analysis.reduction is None)
        messages = self._frame_messages(analysis)
        if analysis.reduction is None:
            self.banner_label.setText(" ".join(messages))
            self._offer_previous_geometry()
        has_map = analysis.reduction is not None and analysis.reduction.reciprocal_space_map is not None
        giwaxs = analysis.reduction is not None and analysis.kind != GISAXS
        with QSignalBlocker(self.view_combo):
            self.view_combo.setEnabled(has_map)
            self.view_combo.button(2).setEnabled(giwaxs)  # the cake is a GIWAXS view
            if not has_map or (self.view_combo.currentIndex() == 2 and not giwaxs):
                self.view_combo.setCurrentIndex(0)
        self._show_image(keep_view=same_frame_shape)
        if previous is not None and previous.kind == analysis.kind and self._is_live_center_analysis(analysis):
            self._redraw_curves(analysis)
        else:
            self._show_curves(analysis)
        if analysis.kind == GISAXS and (previous is None or previous.kind != GISAXS):
            self._show_halves_on_plot()  # a GISAXS frame starts with the halves chosen for Fitting
        self._sync_fit_side()  # (Send to Fitting's tooltip: a GISAXS cut or a GIWAXS I(q))
        self._update_center_control()
        self._sync_options(analysis.kind)
        self.fit_button.setEnabled(
            self._send_to_fitting is not None and analysis.reduction is not None
        )
        self.assistant_button.setEnabled(self._assistant is not None)
        self._refresh_workspace(analysis)
        self.model_free_panel.follow(analysis)
        self._refresh_series_curves(analysis)
        elapsed = time.perf_counter() - self._started_at
        self._status(*self._analysis_status(analysis, elapsed))
        self._check_mode(analysis)  # the notice offering Auto, once per file and mode
        self._shown_status = (analysis, elapsed, self.status_text())
        self._follow_results(analysis)
        self.analysisShown.emit(analysis)
        self.refresh_batch_entry()
        if analysis.reduction is not None:
            self._offer_last_setup()
        self._batch_when_ready(analysis)

    def peak_window_dialog(self):
        """Fit Peaks in a Window… for the frame shown (the Curves tab, the Analyze menu)."""
        from .peak_window_dialog import open_peak_window

        return open_peak_window(self)

    def use_instrument_resolution(self, resolution) -> None:
        """Fit Peaks in a Window takes Instrument FWHM from ``resolution`` (a calibrant's ring widths; ``None``: no
        longer) for frames of its set-up; an open dialog follows at once."""
        from src.gimap.app.presentation.components import show_toast

        from .peak_window_resolution import RESOLUTION_TAKEN

        if resolution is not None:
            self.remember_resolution(resolution)  # offered again in later sessions, for frames of its set-up
        elif self.instrument_resolution is not None:
            self.forget_resolution(self.instrument_resolution)  # Clear: not offered again
        self.instrument_resolution = resolution
        self.instrument_resolution_new = False
        if self._peak_window_dialog is not None:
            self._peak_window_dialog.resolution_changed()
        elif resolution is not None:  # the dialog opened later replaces a value typed before with it
            self.instrument_resolution_new = True
        if resolution is not None:
            show_toast(self.window(), trf(RESOLUTION_TAKEN, name=resolution.source),
                       action=(tr("Fit Peaks in a Window"), self.peak_window_dialog))

    def _analysis_failed(self, message: str, details: str) -> None:
        """The frame asked for could not be analysed (``FrameChecksMixin._analysis_failed`` says why). An open
        Batch Export dialog that waits for the frame on screen to be read again stops waiting: it names the cut of
        the frame still shown, and Export can go."""
        super()._analysis_failed(message, details)
        if self._batch_dialog is not None:
            self._batch_dialog.frame_shown(reading=False)

    def _analysis_status(self, analysis: FrameAnalysis, elapsed: float) -> tuple[str, str]:
        """``(text, level)`` of the status line for ``analysis`` on screen: a mode that disagrees with the frame,
        what the frame says, or its curves and the time they took."""
        messages = self._frame_messages(analysis)
        mismatch = self._mode_mismatch(analysis)
        if mismatch is not None:
            return " · ".join([mismatch, *messages]), "warning"
        if analysis.reduction is None:  # the banner says what the frame lacks and what to do; the line, its source
            source = messages[:len(messages) - len(analysis.messages)]
            return (" · ".join(source), "warning") if source else ("", "info") if messages else (tr("No geometry."), "warning")
        if messages:
            return " · ".join(messages), "warning"
        curves = sum(not curve.is_empty for curve in analysis.reduction.curves)
        name = self.source_name(analysis.path)
        if analysis.summed_frames:
            name += f" ({trf('sum of {n} frames', n=analysis.frame_total)})"
        return trf("{name}: {curves} curves in {seconds} s", name=name, curves=curves, seconds=f"{elapsed:.1f}"), "ok"

    def refresh_language(self) -> None:
        """After a switch of the interface language (``i18n.language_changed``, once the fixed texts are
        translated): the texts composed at run time for what is shown, again in the new language — the step
        details and intros, the Data card and the command-bar meta, the geometry summary, the plot titles and
        legends (each plot keeps its zoom), the names in the region and mask lists, the beam-centre button, the
        αi, Send to Fitting and file-position tooltips, the no-geometry banner, the Results step, the Series tab (its curves,
        sentence, titles and stages), the Cake view's title, the Batch Export entry (“Batch Export 40 Frames…”), the
        Undo / Redo tooltips, the Instrument list's automatic entry, the panel of a batch (running or ended), why a frame could not be analysed, the
        command bar's short or full button texts, and the status line when it still says what the analysis found.
        Nothing is reduced again; a run or a batch goes on as it was."""
        analysis = self.view_model.state.analysis
        self.results_prompt.refresh()
        self.model_free_panel.refresh_language()
        self.command_bar.retranslate()  # the short or full button texts of the state the bar is in
        self._sync_reduction_errors()
        self._update_center_control()
        self._sync_sample_roll_widgets()
        self._show_incidence_state()  # the αi field's tooltip names a value set by hand
        if analysis is not None:  # the reason a control of grazing incidence is greyed out, in the new language
            self._sync_grazing_controls(analysis.kind in ("gisaxs", "giwaxs"))
        self.incidence_spin.updateGeometry()  # “αi from profile” is as wide as the new language writes it
        self._sync_fit_side()  # Send to Fitting's tooltip names the half chosen
        self._show_box_hint()  # where the q box lies
        self._refresh_mask_list()  # the drawn masks are described in words
        self._file_list_language()  # the rows (“· 12 frames”), “3 / 40” and its tooltip
        self.refresh_batch_entry()  # “Batch Export 40 Frames…” (its first-time note is said once only)
        self._refresh_undo_buttons()  # “Undo: mode (Ctrl+Z)”
        self._refresh_profiles()  # the Instrument list's “Automatic (match detector)”
        self._batch_language()
        if analysis is None:
            if self._failed is not None:
                self._say_failure()
            self._series_language(None)  # a map built before a frame that could not be read is still there
            self._stages_language()
            return  # nothing else composed on screen: the fixed texts are the walker's
        show_card(self.summary_label, self.view_model.geometry_summary(tr))
        if analysis.reduction is None:  # the no-geometry banner says what the frame lacks
            self.banner_label.setText(" ".join(self._frame_messages(analysis)))
        self._show_step_states(analysis)
        self._redraw_curves(analysis)
        self._region_texts()
        self._results_language()
        self._series_language(analysis)
        self._stages_language()
        cached = getattr(self, "_cake", None)
        if self.view_combo.currentIndex() == VIEW_CAKE and cached is not None and cached[0] is analysis:
            self.detector_view.title_label.setText(cake_title(analysis))
        self._sync_lattice()  # the Lattice legend and tips
        shown = self._shown_status
        if shown is not None and shown[0] is analysis and self.status_text() == shown[2]:
            self._status(*self._analysis_status(analysis, shown[1]))
            self._shown_status = (analysis, shown[1], self.status_text())
        if self._failed is not None:  # a setting that could not be applied to the frame shown
            self._say_failure()

    def automation(self):
        """The page's automation surface (created once), for another component to operate it."""
        if self._automation is None:
            from .automation import AnalyzeAutomation

            self._automation = AnalyzeAutomation(self)
        return self._automation

    def _start_assistant(self) -> None:
        if self._assistant is not None:
            self._assistant()

    def _sync_fit_side(self) -> None:
        """The halves menu of Send to Fitting, and its tooltip: what is sent — on a GIWAXS frame, also what Fitting
        fits it with and where its peaks are fitted instead."""
        side = self.view_model.fit_side
        analysis = self.view_model.state.analysis
        halves = analysis is None or analysis.kind == GISAXS  # a GIWAXS or transmission frame sends I(q): no halves
        for key, action in self.fit_side_actions.items():
            action.setChecked(key == side)
            action.setEnabled(halves)
        if analysis is not None and analysis.reduction is not None and analysis.kind != GISAXS:
            self.fit_button.setToolTip(tr(FIT_TIP_GIWAXS))
            return
        half = dict(FIT_SIDE_ITEMS).get(side, "")
        shown = tr(half)  # the menu's words; lower-case inside the English sentence
        self.fit_button.setToolTip(trf(
            "Open the curve in Fitting (q in Å⁻¹). GISAXS: the horizontal cut, {half}; GIWAXS: I(q). "
            "The arrow chooses the half.", half=shown if shown != half else half[:1].lower() + half[1:]))

    def _fit_side_chosen(self, action) -> None:
        self.view_model.set_fit_side(action.data())
        self._sync_fit_side()
        self._sync_halves()  # the Cuts step and the upper plot show the same halves
        self._status(trf(HALVES_SENT, half=tr(dict(FIT_SIDE_ITEMS)[action.data()])), "ok")

    def dispose(self) -> None:
        """Stop background work and release the pyqtgraph views (call before deletion)."""
        self._end_sum_job()
        self._cancel_detector_range()
        self._dispose_frame_import()
        self._close_geometry_editors()
        self._cancel_center_refinement()
        self._stop_series_qmaps()
        self.model_free_panel.dispose()
        self.save_last_setup()
        self._watch_timer.stop()
        if getattr(self, "_folder_notices", None) is not None:
            self._notice_timer.stop()
            self._notice_folder(None)
        self.view_model.stop_watch()
        self._watch_pace_close()
        for task in ("analyze", "save-raw-sum", "batch", "series", "cake", "mask_preview", "sample-roll"):
            self.tasks.cancel(task)
        self._stop_check_ended()
        self._shadow_check_ended()
        self._standard_check_ended()
        self.shape_layer.cancel_drawing()
        self.shutdown_batch()
        self._reset_series_fit()
        self._dispose_undo()
        self._dispose_file_list()
        self._dispose_indexing()
        self._dispose_lattice()
        for view in (self.detector_view, self.top_plot, self.bottom_plot, self.series_map_view,
                     self.series_profile_plot, self.series_trace_plot, self.series_fit_plot, self.series_fit_trend_plot):
            view.dispose()

    # -- status ------------------------------------------------------------------------

    def _status(self, text: str, level: str = "info") -> None:
        """Status line instead of pop-ups; the colour comes from the ``level`` QSS property."""
        self.status_label.setText(text)
        self.status_label.setProperty("level", level if level in STATUS_LEVELS else "info")
        style = self.status_label.style()
        style.unpolish(self.status_label)
        style.polish(self.status_label)

    def status_level(self) -> str:
        return str(self.status_label.property("level") or "info")

    def status_text(self) -> str:
        return self.status_label.text()


__all__ = ["AnalyzePage"]
