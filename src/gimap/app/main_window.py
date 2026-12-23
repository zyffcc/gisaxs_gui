"""Composition of the main window: feature pages, sidebar and page switching.

``ApplicationWindowView`` creates the shell widgets and the classic Fitting
controls; this module builds the remaining feature pages into the
page stack and owns navigation between them.  Workspaces are addressed by the
keys of ``NAVIGATION_ITEMS`` ("analyze", "fitting", ...).  What one workspace hands to another
(Send to Fitting, Send to Compare, the Start page's series entry) is in ``handover.py``.
"""

from __future__ import annotations

import inspect
import logging
import time
from pathlib import Path

from PyQt5.QtCore import QCoreApplication, QEventLoop
from PyQt5.QtWidgets import QVBoxLayout

from . import startup_progress
from .handover import SERIES_TASKS, HandoverMixin
from .lazy_pages import LazyPagesMixin
from .series_frames import SeriesFrames
from .presentation.components import dismiss_toasts, install_safe_wheel_behavior, show_toast
from .presentation.components.toast import set_toast_inset
from .presentation.i18n import DEFAULT_LANGUAGE, apply_to, current_language, language_changed, tr
from .presentation.navigation import NAVIGATION_ITEMS, NavigationSidebar
from .presentation.page_scroll import scroll_pages
from .presentation.task_runner import TaskRunner
from src.gimap.features.fitting.presentation import FittingWorkspace
from src.gimap.shared.detector_io import DETECTOR_SUFFIXES
from src.gimap.shared.detector_io.radiation import HC_KEV_ANGSTROM

logger = logging.getLogger(__name__)
SIDEBAR_COLLAPSED_KEY = "shell.sidebar_collapsed"
START_CURVES = (".dat", ".csv")
TASK_MODES = {"giwaxs": "GIWAXS", "gisaxs": "GISAXS", "transmission": "SAXS"}


def _automatic_outcome(report: dict) -> tuple[str, str]:
    """(state, one line) of an automatic analysis, for the Results step of Analyze."""
    from src.gimap.features.assistant.presentation import automatic_outcome

    return automatic_outcome(report)


def _accepts(function, name: str) -> bool:
    """Whether ``function`` takes the keyword ``name`` (a contract another package adds in its own time)."""
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):  # a builtin without a signature
        return False
    return any(parameter.kind == parameter.VAR_KEYWORD or (
        parameter.name == name and parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY))
        for parameter in parameters)


def _ordered_with_geometry(report: dict):
    """The ordered structure a run named (``powder.structure``), with the geometry its rings were measured in: a
    spacing measured at another distance or centre is not the frame's once the geometry has changed."""
    found = (report.get("powder") or {}).get("structure")
    if not found:
        return found
    geometry = report.get("geometry") or {}
    keys = ("distance_mm", "wavelength_A", "beam_center_px", "rotations_deg")
    return {**found, "geometry": {key: geometry.get(key) for key in keys}}


class MainWindowComponents(LazyPagesMixin, HandoverMixin):
    """Builds and owns the feature pages and the navigation sidebar (Compare, Sputter and 2D Prediction on first
    use: ``lazy_pages.py``)."""

    def __init__(self, ui):
        self.ui = ui
        self.preferences = ui.app_context.preferences
        self.task_runner = TaskRunner(ui.centralwidget)
        self._assistant = None
        # A small window scrolls the page instead of cutting it (before the pages: moving them later re-polishes).
        self.page_scroll = scroll_pages(ui.mainWindowWidget)
        startup_progress.report("Building Analyze…")
        self.analyze_page = self._create_analyze_page()
        self._prepare_lazy_pages()
        startup_progress.report("Building Fitting…")
        from src.gimap.features.fitting.bootstrap import create_fitting_view_model

        self.fitting_view_model = create_fitting_view_model(ui.app_context)
        self.fitting_workspace = FittingWorkspace(
            ui,
            preferences=ui.app_context.preferences,
            view_model=self.fitting_view_model,
            frames=SeriesFrames(lambda: getattr(self.analyze_page, "view_model", None)),  # frames cut as in Analyze
        )
        self.home_page = self._create_home_page()
        startup_progress.report("Building the automatic analysis…")
        self.guided = self._create_guided_analysis()
        self.pages = {
            "home": self.home_page,
            "analyze": ui.analyzePage,
            "fitting": ui.gisaxsFittingPage,
            "predict": self._lazy_placeholders["predict"],
            "compare": self._lazy_placeholders["compare"],
            "sputter": self._lazy_placeholders["sputter"],
        }
        for page in (self.analyze_page, self.home_page, ui.gisaxsFittingPage):
            install_safe_wheel_behavior(page)  # the wheel scrolls the page over an input (αi …); Alt edits it
        importing = getattr(self.analyze_page, "frameImportStarted", None)
        if importing is not None:
            importing.connect(self._frame_import_started)
        self.sidebar = NavigationSidebar(
            NAVIGATION_ITEMS,
            ui.centralwidget,
            collapsed=bool(self.preferences.get(SIDEBAR_COLLAPSED_KEY, False)),
        )
        ui.horizontalLayout.insertWidget(0, self.sidebar)
        # Notices lie under the page, not over the sidebar, and keep off the progress bar and Cancel of its status line.
        set_toast_inset(ui, self.sidebar.width, band=self._status_band)
        self.sidebar.pageRequested.connect(self._page_requested)
        self.sidebar.collapsedChanged.connect(self._remember_sidebar)
        ui.mainWindowWidget.currentChanged.connect(self._sync_sidebar)
        # After a switch of the interface language the pages compose their run-time texts again (once here;
        # a weak connection, and shutdown() ends it).
        language_changed().connect(self.refresh_language)
        # A new user starts with a question, not a toolbar; the expert pages stay one click away.
        self.show_page("home")

    # -- pages ------------------------------------------------------------

    def _create_analyze_page(self):
        from src.gimap.features.analyze.bootstrap import create_analyze_view_model
        from src.gimap.features.analyze.presentation.page import AnalyzePage
        from src.gimap.features.calibration.bootstrap import create_standard_frame_check

        page = AnalyzePage(
            create_analyze_view_model(self.ui.app_context),
            task_runner=self.task_runner,
            calibrate=self._calibrate_for_analyze,
            send_to_fitting=self._send_curve_to_fitting,
            send_series_to_fitting=self._send_series_to_fitting,
            assistant=self.ask_ai,
            check_standard=create_standard_frame_check(),
        )
        page_index = self._replace_page_host("analyzePageHost", page)
        self.ui.analyzePage = page
        self.ui.analyzePageIndex = page_index
        return page

    def _create_home_page(self):
        from .presentation.home_page import HomePage

        page = HomePage()
        self.ui.mainWindowWidget.addWidget(page)
        page.openRequested.connect(self.open_start_files)
        page.folderRequested.connect(lambda: self._open_and_guide(self.analyze_page.open_folder))
        page.convertRequested.connect(
            lambda: getattr(self.ui, "menus", None) and self.ui.menus.open_format_converter(include_current=False)
        )
        page.batchRequested.connect(lambda: self._open_and_guide(self.analyze_page.batch_from_folder))
        page.projectRequested.connect(lambda: getattr(self.ui, "menus", None) and self.ui.menus.open_project())
        # The same list as File ▸ Open Recent (projects first), once the menus exist.
        page.set_recent_provider(
            lambda: self.ui.menus.recent_paths() if getattr(self.ui, "menus", None) else self.analyze_page.recent_paths()
        )
        page.recentRequested.connect(self._recent_requested)
        page.filesDropped.connect(self.open_dropped)
        page.taskRequested.connect(self._task_requested)
        page.askRequested.connect(lambda text: self.assistant().start(notes=text))
        return page

    def _recent_requested(self, path: str) -> None:
        menus = getattr(self.ui, "menus", None)
        if menus is not None:
            menus.open_recent(path)
            return
        if self.analyze_page.import_paths([path]):
            self._page_requested("analyze")

    def _create_guided_analysis(self):
        """The automatic analysis (no AI) lives in the Analyze workspace: Results step and tab."""
        from src.gimap.features.assistant.bootstrap import create_guided_analysis
        from src.gimap.features.calibration.bootstrap import create_headless_calibration
        from src.gimap.features.fitting.bootstrap import create_curve_fit

        page = self.analyze_page
        guided = create_guided_analysis(
            self.ui.app_context, automation=page.automation, calibrator=create_headless_calibration(),
            fitter=create_curve_fit(), parent=page,
        )
        if hasattr(guided, "inputs"):
            page.layout().insertWidget(1, guided.inputs)
            page.pending_calibration = guided.pending_calibration
            page.transmission_details = getattr(guided, "has_transmission_report", None)
            guided.preparingRun.connect(page.commit_pending_incidence)
            page.incidencePending.connect(guided.set_angle_pending)
            page.geometryReviewed.connect(guided.geometry_reviewed)
            page.fileChanging.connect(guided.file_changing)
            guided.inputsChanged.connect(page.results_prompt.inputs_changed)
            guided.invalidated.connect(page.forget_results)
            guided.outcomeTranslated.connect(lambda state, text: page.set_step_state("results", state, text))
            guided.keep_angle.clicked.connect(page.incidence_lock_check.setChecked)
            page.incidence_lock_check.toggled.connect(guided.show_angle_kept)  # (and back: one choice, two boxes)
            guided.angle_kept = page.incidence_lock_check.isChecked
            review = guided.angle_review  # Review αi: the comparison under the bar, one click for either angle
            review.use_frame.clicked.connect(page.use_frame_incidence)
            review.keep_nominal.clicked.connect(lambda: page.incidence_lock_check.setChecked(True))
            review.edit.clicked.connect(lambda: page.show_step("geometry"))
            review.edit.clicked.connect(lambda: page.incidence_spin.setFocus())
            review.edit.clicked.connect(lambda: page.incidence_spin.selectAll())
        page.add_step_panel("results", guided.controls)
        page.add_result_panel(guided.progress_panel)
        page.add_result_panel(guided.results)
        page.set_automatic_analysis(run=guided.run, find_geometry=guided.find_geometry, stop=guided.stop)
        if hasattr(guided, "report_scope"):  # Export Curves can write the report of the frame on screen too
            page.set_automatic_report(guided.report_scope, guided.write_report_into)
            guided.reportScopeChanged.connect(page.refresh_report_option)
        page.set_model_fitter(create_curve_fit())  # batch fits of GISAXS cuts use Fitting's Predict parameters
        guided.stopping.connect(page.automatic_stopping)
        guided.started.connect(page.automatic_started)
        guided.progressed.connect(page.automatic_progress)
        guided.saved.connect(page.automatic_saved)
        guided.failed.connect(page.automatic_failed)
        guided.refineRequested.connect(self._send_to_fitting)
        guided.solutionRequested.connect(self._show_fit_solution)
        if hasattr(guided, "resolutionOffered"):  # a calibrant's ring widths for Fit Peaks in a Window
            guided.resolutionOffered.connect(page.use_instrument_resolution)
        guided.finished.connect(self._automatic_finished)
        forget = getattr(page, "forget_results", None)
        if forget is not None:  # Discard in the progress card: the Results step forgets them too
            guided.progress_panel.discardRequested.connect(lambda: forget())
        # The Results of the automatic analysis follow the frame shown (by file path) ...
        page.analysisShown.connect(lambda analysis: self._frame_shown(guided, analysis))
        # ... and Analyze ▸ Clear: Analyze forgets its results, so the automatic analysis forgets its reports.
        cleared = getattr(page, "filesCleared", None)  # the Analyze page's signal (contract)
        if cleared is not None:
            cleared.connect(lambda: self._files_cleared(guided))
        removed, forget_file = getattr(page, "fileRemoved", None), getattr(guided, "file_removed", None)
        if removed is not None and forget_file is not None:  # one file taken off the list: its reports go too
            removed.connect(lambda path: forget_file(str(path)))
        return guided

    def _automatic_finished(self, report: dict) -> None:
        """The outcome on Analyze's Results step, for the file the run started on and the frames it analysed
        (``report["frames"]``): other frames of that series are not called done."""
        self.analyze_page.automatic_finished(*_automatic_outcome(report),
                                             show_results=report.get("procedure") != "geometry" or any(
                                                 item.get("candidates") for item in report.get("needs_attention", [])),
                                             path=report.get("frame"), frames=report.get("frames"),
                                             ordered=_ordered_with_geometry(report))

    @staticmethod
    def _frame_shown(guided, analysis) -> None:
        frame_shown = getattr(guided, "frame_shown", None)  # the automatic analysis's hook (contract)
        path = getattr(analysis, "path", None)
        if frame_shown is None or path is None:
            return
        index = getattr(analysis, "frame_index", None)
        if index is not None and _accepts(frame_shown, "frame"):
            # Which frames of the file (1-based first, number summed): results of other frames of a series
            # are told apart even when Analyze's status cannot say.
            frame_shown(str(path), frame=int(index) + 1, summed=int(getattr(analysis, "frame_total", 1) or 1))
        else:
            frame_shown(str(path))

    @staticmethod
    def _files_cleared(guided) -> None:
        files_cleared = getattr(guided, "files_cleared", None)  # the automatic analysis's hook (contract)
        if files_cleared is not None:
            files_cleared()

    def ask_ai(self) -> None:
        """Process with AI on the frame in Analyze (Analyze's Ask AI, Tools ▸ Process with AI…): it starts with
        the notes already typed in the Results step (this session only)."""
        self.assistant().start(notes=self._results_notes())

    def _results_notes(self) -> str:
        guided = getattr(self, "guided", None)
        notes = getattr(guided, "notes_edit", None)
        return notes.toPlainText() if notes is not None else ""

    def _open_and_guide(self, open_dialog) -> None:
        """Import start navigates immediately; synchronous legacy entry points keep their old fallback."""
        before = len(self.analyze_page.view_model.state.files)
        accepted = open_dialog()
        if accepted or len(self.analyze_page.view_model.state.files) != before:
            self._page_requested("analyze")

    def _frame_import_started(self) -> None:
        self._page_requested("analyze")
        if getattr(self, "_series_import_requested", False):
            self.analyze_page.show_right("series")

    def open_start_files(self) -> None:
        page = self.analyze_page
        paths = self.home_page.choose_data(page.last_folder, (*DETECTOR_SUFFIXES, *START_CURVES))
        if paths and self._start_curve_selection(paths) is None:
            self._open_and_guide(lambda: page.open_selected_files(paths))

    def _start_curve_selection(self, paths):
        """Handle the selection here even on cancellation, so it never falls through to Analyze."""
        curves = [p for p in paths if Path(p).suffix.lower() in START_CURVES and Path(p).is_file()]
        if not curves:
            return None
        if len(curves) != len(paths):
            show_toast(self.ui, tr("Open 1D curves separately from other files."), level="warning")
            return False
        return self._import_cuts(curves)

    def open_dropped(self, paths) -> bool:
        """Request a background frame import; True means accepted, without waiting for pixels to decode."""
        paths = [str(Path(path)) for path in paths]
        projects = [path for path in paths if path.lower().endswith(".gimap")]
        menus = getattr(self.ui, "menus", None)
        if projects and menus is not None:
            return bool(menus.open_project(projects[0]))
        if (menus is not None and self.current_page_key() == "home" and paths
                and all(Path(p).suffix.lower() in {".png", ".jpeg", ".jpg", ".bmp"} and Path(p).is_file()
                        for p in paths)):
            if len(paths) > 1:
                show_toast(self.ui, tr("Drop one image at a time for SEM particle analysis."), level="warning")
                return False
            return menus.open_sem_photo(paths[0])
        if self.current_page_key() == "home":
            opened = self._start_curve_selection(paths)
            if opened is not None:
                return opened
        setup = any(path.lower().endswith(".json") for path in paths)
        if setup and any(path.lower().endswith(".poni") for path in paths):
            show_toast(self.ui, tr("Choose either an Analyze settings file or a .poni file, then check Geometry."),
                       level="warning")
            return False
        sources = [path for path in paths if Path(path).suffix.lower() in DETECTOR_SUFFIXES
                   or Path(path).suffix.lower() == ".json" or Path(path).is_dir()]
        sources += [path for path in paths if Path(path).suffix.lower() == ".poni"] if sources else []  # their calibration
        accepted = bool(sources) and bool(self.analyze_page.import_paths(sources))
        if accepted:
            self._page_requested("analyze")
        elif self.current_page_key() != "analyze":  # Analyze says so in its own status line
            show_toast(self.ui, tr("Nothing opened: drop detector frames (CBF, NeXus/HDF5, TIFF, EDF), "
                                   "a folder of them or a project (.gimap)"), level="warning")
        return accepted

    def _import_cuts(self, paths=None) -> bool:
        if self.fitting_workspace.series_page.running:
            show_toast(self.ui, tr("Stop the batch fit before importing curves."), level="warning")
            return False
        return self.fitting_workspace.import_curves(paths, on_accept=lambda: self._page_requested("fitting"))

    def _task_requested(self, key: str) -> None:
        page = self.analyze_page
        if key in TASK_MODES:
            self._page_requested("analyze")
            choose_mode = getattr(page, "choose_mode", None)  # Analyze's contract: re-runs a shown frame
            if choose_mode is not None:
                choose_mode(key)
            else:
                page.set_mode_choice(key)
            show_toast(
                self.ui,
                tr("Analyze mode: {mode} — choose Auto in the bar above to let GIMaP decide").format(
                    mode=TASK_MODES[key]),
                level="info",
            )
            if not page.view_model.state.files:
                self._open_and_guide(page.open_files)
        elif key == "cuts":
            self._import_cuts()
        elif key in SERIES_TASKS:
            self._series_import_requested = True
            try:
                self._open_series(key)
            finally:
                self._series_import_requested = False
        elif key == "calibrate":
            menus = getattr(self.ui, "menus", None)
            if menus is not None:
                menus.open_geometry_calibration()

    def assistant(self):
        """“Process with AI” for the frame in Analyze (created on first use)."""
        if self._assistant is None:
            from src.gimap.features.assistant.bootstrap import create_assistant_controller
            from src.gimap.features.calibration.bootstrap import create_headless_calibration
            from src.gimap.features.fitting.bootstrap import create_curve_fit

            self._assistant = create_assistant_controller(
                self.ui,
                self.ui.app_context,
                automation=self.analyze_page.automation,
                show_analyze=lambda: self._page_requested("analyze"),
                calibrator=create_headless_calibration(),
                fitter=create_curve_fit(),
            )
        return self._assistant

    def _calibrate_for_analyze(self, path, *, frame: int = 0, sum_frames: int = 1) -> None:
        """Open Geometry Calibration on the frame shown in Analyze (blocking): frame ``frame`` (0-based) of
        ``path``, or the sum of ``sum_frames`` frames from it on."""
        from src.gimap.features.calibration.presentation.dialog import GeometryCalibrationDialog

        dialog = GeometryCalibrationDialog(self.ui)
        tools = getattr(getattr(self.ui, "menus", None), "tools", None)
        if tools is not None:  # where Tools ▸ Geometry Calibration was left, inside the screen
            tools.place("calibration", dialog)
        try:
            analysis = getattr(getattr(self.analyze_page, "view_model", None), "state", None)
            geometry = getattr(getattr(analysis, "analysis", None), "geometry", None)
            wavelength = getattr(geometry, "wavelength_angstrom", None)
            if wavelength and hasattr(dialog, "offer_energy"):  # used when the frame states none, said to be checked
                dialog.offer_energy(HC_KEV_ANGSTROM / float(wavelength))
            if path is not None:
                dialog.load_image(str(path), frame=int(frame), sum_frames=max(1, int(sum_frames)))
            dialog.exec_()
        finally:
            # One window per calibration (also when the frame could not be loaded): deleted now, or when a
            # thread it still waits for ends (never before exec_() returned: under its own event loop).
            dialog.dispose_when_idle()

    def _replace_page_host(self, host_name: str, page) -> int:
        stack = self.ui.mainWindowWidget
        host = getattr(self.ui, host_name, None)
        host_index = stack.indexOf(host) if host is not None else -1
        if host_index < 0:
            return stack.addWidget(page)
        stack.insertWidget(host_index, page)
        stack.removeWidget(host)
        host.setParent(None)
        host.deleteLater()
        delattr(self.ui, host_name)
        return host_index

    # -- navigation -------------------------------------------------------

    def show_page(self, key: str) -> None:
        page = self.page_widget(key)
        if current_language() != DEFAULT_LANGUAGE:
            apply_to(page, current_language())  # widgets built since the language was applied
        if self.ui.mainWindowWidget.currentWidget() is not page:
            # A plain confirmation of the page left ("Saved …") would lie over this page's buttons; warnings,
            # errors and notices with a button stay. Whoever says something about the new page navigates first.
            dismiss_toasts(self.ui)
        self.ui.mainWindowWidget.setCurrentWidget(page)
        self.sidebar.set_active(key)

    def current_page_key(self) -> str | None:
        current = self.ui.mainWindowWidget.currentWidget()
        for key, page in self.pages.items():
            if page is current:
                return key
        return None

    def _page_requested(self, key: str) -> None:
        runtime = getattr(self.ui, "runtime", None)
        if runtime is not None:
            runtime.navigate(key)
        else:
            self.show_page(key)

    def _status_band(self) -> list:
        """What lies along the bottom of the window, under the notices: the page shown."""
        return [self.ui.mainWindowWidget.currentWidget()]

    def _sync_sidebar(self, _index: int) -> None:
        key = self.current_page_key()
        if key is not None:
            self.sidebar.set_active(key)

    def set_sidebar_collapsed(self, collapsed: bool) -> None:
        self.sidebar.set_collapsed(collapsed)

    def _remember_sidebar(self, collapsed: bool) -> None:
        self.preferences.set(SIDEBAR_COLLAPSED_KEY, bool(collapsed))

    # -- lifecycle --------------------------------------------------------

    def running_jobs(self) -> list[str]:
        """The names (in the interface language) of the jobs still running, for the question on quit."""
        fitting = self.fitting_workspace
        # The Series tab's map runs as a batch that writes nothing: it is not a Batch Export.
        batch = tr("Series map") if self._batch_kind() == "series_map" else tr("Batch Export")
        checks = (
            (batch, lambda: self.analyze_page.batch_running()),
            (tr("Automatic analysis"), lambda: self.guided.running()),
            (tr("AI analysis"), lambda: self._assistant is not None and self._assistant.running()),
            (tr("Fitting"), lambda: fitting.fit_page.fit_running()),
            (tr("In-situ series"), lambda: bool(getattr(fitting.series_page, "running", False))),
            (tr("2D Prediction"), lambda: self.built_page("predict").running()),
            (tr("SEM Particle Analysis"), lambda: self.ui.menus.sem_running()),
            (tr("Sputter analysis"), lambda: self.built_page("sputter").running()),
        )
        jobs = []
        for name, busy in checks:
            try:
                if busy():
                    jobs.append(name)
            except (AttributeError, RuntimeError):  # a page that is not built or already gone
                continue
        return jobs

    @staticmethod
    def jobs_text(jobs) -> str:
        """The names of ``jobs`` as one phrase in the interface language (``、`` between Chinese names)."""
        return ("、" if current_language() == "zh" else ", ").join(str(job) for job in jobs)

    def _batch_kind(self) -> str:
        """``series_map`` or ``export``: what Analyze's batch is (``AnalyzePage.batch_kind``, the contract)."""
        kind = getattr(self.analyze_page, "batch_kind", None)
        if kind is not None:
            return str(kind())
        # An Analyze page without the public accessor yet: the flag it sets itself.
        return "series_map" if getattr(self.analyze_page, "_batch_map_only", False) else "export"

    def refresh_language(self, _language: str = "") -> None:
        """After a switch of the interface language (``language_changed()``, which comes after the widget walker
        and only on a real switch): every page that has ``refresh_language`` composes the texts it made with
        ``tr`` / ``trf`` again, for what it shows now. One page that fails does not keep the others English."""
        error = None
        for page in self._language_pages():
            refresh = getattr(page, "refresh_language", None)
            if refresh is None:
                continue
            try:
                refresh()
            except RuntimeError:  # a page whose widgets are already gone (the window is closing)
                continue
            except Exception as exc:  # the others are refreshed first, then the error is reported
                error = error or exc
        if error is not None:
            raise error

    def _language_pages(self) -> list:
        """The pages, once each, that may hold run-time texts: Fitting's pages as well as its workspace, and the
        tool windows open now (Tools ▸ Geometry Calibration, Format Converter, XRR)."""
        workspace = self.fitting_workspace
        tools = getattr(getattr(self.ui, "menus", None), "tools", None)
        candidates = (self.home_page, self.analyze_page, getattr(self, "guided", None), self.built_page("compare"),
                      self.built_page("sputter"), self.built_page("predict"), workspace,
                      getattr(workspace, "fit_page", None), getattr(workspace, "series_page", None), self._assistant,
                      *(tools.windows() if tools is not None else ()))
        pages, seen = [], set()
        for page in candidates:
            if page is not None and id(page) not in seen:
                seen.add(id(page))
                pages.append(page)
        return pages

    def save_state(self) -> None:
        self.preferences.save()

    def shutdown(self) -> None:
        """Stop every job (the quit question promised it), wait for background work and release
        pyqtgraph views before the window goes."""
        menus = getattr(self.ui, "menus", None)
        if menus is not None:
            menus.shutdown_sem()
        try:
            language_changed().disconnect(self.refresh_language)
        except TypeError:  # not connected
            pass
        if self._assistant is not None:
            self._assistant.shutdown()
        self._stop_automatic_analysis()
        # 2D Prediction: its record is finished and its processes are ended; a Single fit and an In-situ series: stop,
        # wait (2 s at most) for their threads, release the plots; Sputter: the analysis package's whole process tree
        # is ended.
        for page in (self.built_page("predict"), self.fitting_workspace.fit_page, self.fitting_workspace.series_page,
                     self.built_page("sputter")):
            try:
                page.dispose()
            except (AttributeError, RuntimeError):  # not built (``None``), or its widgets are already gone
                continue
        self.analyze_page.dispose()
        self.task_runner.shutdown()

    def _stop_automatic_analysis(self, timeout_s: float = 2.0) -> None:
        """End the automatic analysis before its next step and give the step in progress up to
        ``timeout_s`` to finish, so it does not drive Analyze once its views are released."""
        guided = getattr(self, "guided", None)
        stop, running = getattr(guided, "stop", None), getattr(guided, "running", None)
        if stop is None:
            return
        stop()
        deadline = time.monotonic() + timeout_s
        while running is not None and running() and time.monotonic() < deadline:
            # The step may be waiting for the GUI thread; clicks and keys are not handled while the window goes.
            QCoreApplication.processEvents(QEventLoop.ExcludeUserInputEvents)
            time.sleep(0.01)


__all__ = ["FittingWorkspace", "MainWindowComponents", "NavigationSidebar"]
