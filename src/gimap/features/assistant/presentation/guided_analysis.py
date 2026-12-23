"""The automatic analysis (no AI) inside the Analyze workspace.

``GuidedAnalysis`` runs GIMaP's standard procedure (``StandardPipeline`` — the same tools the AI
uses) on the frame shown in Analyze, in a worker thread. It owns two widgets that the workspace
hosts: ``controls`` for the Results step (beamtime notes, Run, the questions only a person can
answer: ``AnswerForm``) and ``results`` for the Results tab (``GuidedResultsPanel``). ``find_geometry()``
runs only the calibration part. Signals tell the workspace when a run starts, progresses and ends;
``refresh_language()`` composes what it shows again after a switch of the interface language.

The results belong to one file and, in a series, to the frames the run analysed: ``frame_shown(path)``
puts away the results of another file (they come back with it) and turns off what acts on the frame
while Analyze shows other frames of the series, so a report is never saved or sent to Fitting next to
another frame. ``files_cleared()`` (Clear, a project opened) forgets every report and earlier answer
(``GuidedFramesMixin``); a run acts only on the file it started on (``pin_frame``), so a step still in
progress never touches the next one.
"""

from __future__ import annotations

import dataclasses
import json
import re
import threading
from pathlib import Path
from typing import Callable, Optional

from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from src.gimap.app.presentation.components import AdvancedSection

from ..application import (
    GOALS,
    PERMISSION_AUTO,
    AnalysisGoals,
    PipelineOptions,
    RunResults,
    StandardPipeline,
    ToolCall,
    ToolCatalog,
    series_changes,
    step_text,
)
from src.gimap.app.presentation.i18n import tr, trf

from ..application.ring_export import ring_table_csv
from ..application.gisaxs_choice import chosen
from ..application.peak_status import comparison_problem
from ..application.peak_export import peak_table_csv
from ..application.powder_procedure import powder_resolution
from .gui_bridge import GuiBridge
from .gui_workbench import GuiWorkbench
from .guided_folders import GuidedFoldersMixin
from .guided_frames import GuidedFramesMixin, frame_key, remember_fit_before
from .guided_inputs import GuidedInputsMixin
from .guided_progress import GuidedProgressPanel
from .guided_questions import AnswerForm
from .guided_report import attach_record, report_markdown, report_page
from .guided_results import GuidedResultsPanel, automatic_outcome
from .guided_words import words
from .peak_copy import export_folder, preview_copy
from .guided_text import (
    GEOMETRY_MESSAGE,
    IDLE_TEXT,
    NO_FRAME_TEXT,
    NOTES_LABEL,
    NOTES_TIP,
    OPTIONAL_OPTIONS,
    RUN_MESSAGE,
    START_MESSAGE,
    ask_save_path,
    changes_summary,
    detected_technique,
    label,
    live_summary,
    notes_found,
    run_status,
    save_failed_toast,
    saved_toast,
)

KEPT_STOPPED = "Given before the run was stopped: running again uses it."
"""The particle shape or substrate answered before a stop that came before the fit: its field stays to change it."""
RESTORED = "The stopped run was discarded: the results from before it are shown again."
GEOMETRY_KEPT = ("Find Calibration Automatically kept the geometry these results were made with: they are shown "
                 "again.")
"""A geometry-only run that left Analyze's inputs as the full run before it had them: that run's results stand."""
KEPT_REPORTS = 24
"""Reports kept per file for this session (a file shown again gets its results back)."""
_TOOL_NAME = re.compile(r"[a-z][a-z0-9_]*")


class _Worker(QObject):
    progressed = pyqtSignal(str)
    stepped = pyqtSignal(object)
    fitting = pyqtSignal(object)
    """How far the fit of a GISAXS cut is (``CurveFitter``'s ``report``), from the run's thread."""
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def run(self, job: Callable[[], dict]) -> None:
        try:
            self.finished.emit(job())
        except Exception as exc:  # shown on the page, never raised into Qt
            self.failed.emit(str(exc) or type(exc).__name__)


class GuidedAnalysis(GuidedInputsMixin, GuidedFoldersMixin, GuidedFramesMixin, QObject):
    preparingRun = pyqtSignal()
    inputsChanged = pyqtSignal(str)
    invalidated = pyqtSignal()
    outcomeTranslated = pyqtSignal(str, str)
    started = pyqtSignal(str)
    progressed = pyqtSignal(str)
    finished = pyqtSignal(object)
    """The report (a dict); ``report["ok"]`` says whether there are results."""
    failed = pyqtSignal(str)
    refineRequested = pyqtSignal()
    """GISAXS: open the prepared curve in Fitting (the page's Send to Fitting)."""
    solutionRequested = pyqtSignal(dict)
    """GISAXS: open the prepared curve in Fitting with this solution (a ``native_v5`` candidate) drawn."""
    resolutionOffered = pyqtSignal(object)
    """Powder rings: their widths as the instrument's resolution (``shared/instrument_resolution``) for Analyze."""
    stopping = pyqtSignal()
    """Stop was asked for: the run ends before its next step."""
    reportScopeChanged = pyqtSignal()
    """Whose results are shown changed (``report_scope``): a run ended, results were forgotten, another frame shown."""
    saved = pyqtSignal(str)
    """A file was saved from the Results (path): Analyze's status line says it too."""

    def __init__(
        self,
        automation: Callable[[], object],
        *,
        explorer=None,
        calibrator=None,
        fitter=None,
        save_text: Optional[Callable[[str, str], str]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._automation = automation
        self._explorer = explorer
        self._calibrator = calibrator
        self._fitter = fitter
        self._save_text = save_text
        self._bridge = GuiBridge(self)
        self._thread: Optional[threading.Thread] = None
        self._worker: Optional[_Worker] = None
        self._stop_event: Optional[threading.Event] = None
        self.report: Optional[dict] = None
        self.start_report: Optional[dict] = None
        self._replaced: Optional[dict] = None
        """The results a new run expired as it began: its χ²ᵣ is said beside the next one's on the same frame."""
        self._before_run: Optional[tuple] = None
        """(report, start report, inputs) of the complete, current results a run replaced: Discard after Stop shows
        them again while Analyze's inputs are still theirs."""
        self.results_record: Optional[RunResults] = None
        self._saying: Callable[[], str] = lambda: tr(IDLE_TEXT) if IDLE_TEXT else ""
        """What the line under Run says, composed again after a switch of the interface language (``_say``)."""
        self._before_notice: Optional[Callable[[], str]] = None
        """What the line said before “Open a frame first.”: said again when a frame is shown (``_no_frame``)."""
        self._reports: dict[str, tuple[dict, Optional[dict]]] = {}
        """(report, start-of-series report) per file (``frame_key``), the newest last."""
        self._shown_path: Optional[str] = None
        """The file Analyze shows (``frame_shown``); None until it says."""
        self._pending_path: Optional[str] = None
        """A file shown while a run was active: looked at when the run ends."""
        self._frames_given: Optional[tuple[str, int, int]] = None  # (file, first, summed) said by frame_shown
        self._frames_elsewhere = False  # the status says the results are for other frames of the series
        self._clear_after_run = False  # Analyze was cleared during a run: all is forgotten when it ends
        self._step_arguments: dict[str, dict] = {}
        self._step_failed: set[str] = set()  # tools whose last call ended in an error
        self._build_inputs(parent)
        self.controls = self._build_controls(parent)
        self.progress_panel = GuidedProgressPanel(parent)
        # A narrow Results tab wraps the title ("Automatic analysis — done") instead of pushing the tab wider
        # than its view, which clipped every line of the results on the right.
        self.progress_panel.title_label.setWordWrap(True)
        self.progress_panel.stopRequested.connect(self.stop)
        self.progress_panel.saveRequested.connect(self.save_report)
        self.progress_panel.discardRequested.connect(self.discard)
        self.results = GuidedResultsPanel(automation, parent)
        self.results.compareRequested.connect(self.compare_start)
        self.results.saveRequested.connect(self.save_report)
        self.results.savePeaksRequested.connect(self.save_peak_table)
        self.results.copyPeaksRequested.connect(lambda: preview_copy(self))
        self.results.refineRequested.connect(lambda: self._for_this_frame() and self.refineRequested.emit())
        self.results.solutionRequested.connect(lambda row: self._for_this_frame() and self.solutionRequested.emit(row))
        self.results.resolutionRequested.connect(self._offer_resolution)
        self.results.morePeaksRequested.connect(self._fit_more_peaks)

    peak_cap: Optional[int] = None
    """Candidate peaks to fit, when Fit More Peaks asked for more than the default (kept for the next runs)."""

    def _fit_more_peaks(self, cap: int) -> None:
        if self._busy():
            return
        self.peak_cap = int(cap)
        self.run()

    def _offer_resolution(self) -> None:
        resolution = powder_resolution(self.report or {})
        if resolution is not None:
            self.resolutionOffered.emit(resolution)

    # -- the controls in the Results step --------------------------------------------------

    def _build_controls(self, parent: Optional[QWidget]) -> QWidget:
        box = QWidget(parent)
        box.setObjectName("guidedControls")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        notes = AdvancedSection(NOTES_LABEL, NOTES_TIP, box)  # closed: the run asks for what it cannot find
        notes.setObjectName("guidedNotesSection")
        layout.addWidget(notes)
        self.notes_edit = QPlainTextEdit(box)
        self.notes_edit.setObjectName("guidedNotes")
        self.notes_edit.setPlaceholderText("e.g. GIWAXS, alpha_i = 0.2 deg, 12.4 keV, calibration in D:\\beamtime\\calib")
        self.notes_edit.setToolTip(NOTES_TIP)
        self.notes_edit.setFixedHeight(74)
        notes.add_widget(self.notes_edit)
        self.notes_found = label("", box, role="muted")
        self.notes_found.setObjectName("guidedNotesFound")
        notes.add_widget(self.notes_found)
        self.notes_edit.textChanged.connect(  # notes restored with a session are seen
            lambda: notes.set_expanded(True) if self.notes_edit.toPlainText().strip() else None)
        self.run_button = QPushButton("Run Automatic Analysis", box)
        self.run_button.setObjectName("guidedRunButton")
        self.run_button.setToolTip("The standard procedure without AI: geometry, mask, cuts and results, each step "
                                   "with what it found")
        self.run_button.setProperty("gimapRole", "primary")
        layout.addWidget(self.run_button, 0, Qt.AlignLeft)
        self.status_label = label(IDLE_TEXT, box, role="muted")  # the progress and outcome of a run; idle: nothing
        self.status_label.setObjectName("guidedStatus")
        self.status_label.setVisible(bool(IDLE_TEXT))
        layout.addWidget(self.status_label)
        self.questions = AnswerForm(self._frame_folder, box)
        self.again_button, self.answers_label = self.questions.again_button, self.questions.answers_label
        layout.addWidget(self.questions)
        layout.addStretch(1)  # spare height below the controls, not between them
        self.notes_edit.textChanged.connect(self._notes_edited)
        self.notes_edit.textChanged.connect(self._input_changed)
        self.questions.edited.connect(self._input_changed)
        self.run_button.clicked.connect(self.run)
        self.questions.runRequested.connect(self.run)
        return box

    @property
    def question_fields(self) -> dict:
        """The answer field of every question shown (``AnswerForm.fields``)."""
        return self.questions.fields

    @property
    def _answers(self) -> dict:
        """Answers of earlier rounds, kept for this session (``AnswerForm.answers``)."""
        return self.questions.answers

    @_answers.setter
    def _answers(self, answers: dict) -> None:
        self.questions.answers = answers

    def _read_notes(self) -> None:
        report = self.report or {}
        wavelength = None
        if report.get("ok") and self._for_this_frame() and not self._busy():
            wavelength = (report.get("geometry") or {}).get("wavelength_A")
        self.notes_found.setText(notes_found(self.notes_edit.toPlainText(), wavelength))

    # -- running -------------------------------------------------------------------------

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _busy(self) -> bool:
        """A run was started and its end is not handled yet: the worker thread may already be gone while
        its result still waits in the event queue (``_done`` clears this on the GUI thread)."""
        return self._thread is not None

    def options(self) -> PipelineOptions:
        self.questions.remember()
        # follow_detection: Auto still undecided (no geometry yet) → the technique it detects once the run applied one.
        values: dict = {"notes": self.notes_edit.toPlainText(), "follow_detection": True,
                        "confirm_external_calibration": True}
        for option, text in self._answers.items():
            if option in ("calibration", "standard", "particle_shape", "substrate"):
                values[option] = text or None
            else:
                try:
                    values[option] = float(text.replace(",", "."))
                except ValueError:
                    continue
        if self.peak_cap:
            values["max_peaks"] = self.peak_cap
        technique = detected_technique(self._status(), bool(values.get("calibration")))
        if technique is not None:  # Analyze on Auto: the technique it detected, without switching its mode
            values["technique"] = technique
        return PipelineOptions(**values)

    def _status(self) -> dict:
        """What Analyze shows (``AnalyzeAutomation.status``); empty when there is no Analyze to ask."""
        try:
            status = self._automation().status()
        except Exception:  # no page (tests, a window being closed): nothing is known
            return {}
        return status if isinstance(status, dict) else {}

    def _no_frame(self) -> bool:
        """Analyze has no frame open: say so under Run instead of starting a run that can only report that
        (an empty status means there is no Analyze to ask, as in a script: the run then says it itself).
        The line returns to what it said before when a frame is shown (``frame_shown``)."""
        status = self._status()
        if not status or status.get("path"):
            return False
        before = self._before_notice or self._saying
        self._say(lambda: tr(NO_FRAME_TEXT))
        self._before_notice = before
        return True

    def run(self) -> None:
        status = self._status()
        if self._busy() or self._no_frame() or self._invalid_energy():
            return
        if "transmission" not in (status.get("mode"), status.get("measurement")):  # SAXS (chosen, or Auto's) has no αi
            self.preparingRun.emit()
            if self._angle_pending:
                return
        self.start_report = None
        self._launch(self.options(), self._finished, RUN_MESSAGE)

    def find_geometry(self) -> None:
        """Only the geometry: look for a calibration near the data, fit and check it, save the profile."""
        if self._busy() or self._no_frame() or self._invalid_energy():
            return
        options = dataclasses.replace(self.options(), stop_after_geometry=True)
        self._launch(options, self._finished, GEOMETRY_MESSAGE)

    def compare_start(self) -> None:
        """The start of the series (as many frames as the end shows: of a short series its first frame alone,
        never a sum that reaches into the end) with the same settings, then Analyze back at the end."""
        if self._busy() or self.report is None or self._invalid_energy():
            return
        end = self.report.get("frames") or {}
        count = int(end.get("summed") or 1)
        options = dataclasses.replace(self.options(), frame=1, sum_frames=count)
        restore = {"frame": -1, "sum": count}
        self._launch(options, self._compared, START_MESSAGE, restore=restore)

    def _launch(self, options: PipelineOptions, on_finished, message: str, *, restore: Optional[dict] = None) -> None:
        self._angle_answered()
        carried = self._carried_decision()  # an αi of another folder, not confirmed: the report says so
        goals = AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_AUTO, instructions=options.notes)
        self.results_record = RunResults()
        # pin_frame: only the run's file is acted on; a Clear ends a wait for a re-analysis it dropped (never done).
        workbench = GuiWorkbench(self._automation(), self._bridge, pin_frame=True, cancelled=lambda: self._clear_after_run)
        stop = self._stop_event = threading.Event()
        # Stop reaches into the long steps too (calibration, the fit of a GISAXS cut), not only between them.
        worker = _Worker()
        catalog = ToolCatalog(workbench, goals, self.results_record, explorer=self._explorer,
                              calibrator=self._calibrator, fitter=self._fitter,
                              cancelled=lambda: stop.is_set() or self._clear_after_run, fit_progress=worker.fitting.emit)
        worker.fitting.connect(self.progress_panel.fit_progress)
        worker.stepped.connect(self._stepped)
        worker.progressed.connect(self._progress)
        worker.stepped.connect(self.progress_panel.step)
        worker.finished.connect(on_finished)
        worker.failed.connect(self._failed)
        pipeline = StandardPipeline(
            catalog, options, worker.progressed.emit, stop=self._stop_event, events=worker.stepped.emit,
        )
        automation = self._automation()

        def job() -> dict:
            report = pipeline.run()
            if carried is not None and options.incidence_deg is not None:
                report.setdefault("decisions", []).append(carried)
            attach_record(report, automation)  # here, not on the GUI thread: it hashes the input files
            if restore is not None:
                catalog.execute(ToolCall("restore", "set_frame", restore))
            return report

        key = frame_key(self.report.get("frame")) if self.report is not None else None
        kept = self._snapshots.get(key) if key is not None else None
        self._before_run = (self.report, self.start_report, kept) if (
            restore is None and kept is not None and self.report.get("ok") and not self.report.get("stopped")
            and not self._expired) else None
        if restore is None and self.report is not None:
            self._expire()
            self._refresh_inputs()
        self.inputs.setEnabled(False)
        self.questions.setEnabled(False)
        self.notes_edit.setEnabled(False)
        self._worker = worker
        self._step_arguments, self._step_failed = {}, set()
        self._frames_elsewhere = False
        self.run_button.setEnabled(False)
        self.again_button.setEnabled(False)
        text = self._say(lambda: tr(message))
        self.progress_panel.start(message, geometry_only=options.stop_after_geometry,  # translates it itself
                                  saxs="transmission" in (options.technique, self._status().get("mode")))
        self.started.emit(text)
        self._thread = threading.Thread(target=worker.run, args=(job,), name="gimap-guided", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """End the run: before its next step, or within a long one that asks for it (calibration, a GISAXS fit);
        results so far are kept."""
        if not self.running() or self._stop_event is None or self._stop_event.is_set():
            return
        self._stop_event.set()
        self.progress_panel.stopping()
        self._say(lambda: tr("Stopping after the current step …"))
        self.stopping.emit()

    def discard(self) -> None:
        """Forget the results of a stopped run: the results it replaced come back while Analyze's inputs are still
        theirs, else the Results tab is empty again."""
        before, self._before_run = self._before_run, None
        if before is not None and self.report is not None and self._bring_back(before):
            return
        if self.report is not None:
            self._reports.pop(frame_key(self.report.get("frame")), None)
        self.report = self._replaced = None
        self._frames_elsewhere = False
        self.results.hide()
        self.progress_panel.dismiss()
        self._say(lambda: tr("The results of the stopped run were discarded."))
        self._sync_actions()

    def _bring_back(self, before: tuple, said: str = RESTORED) -> bool:
        """Show ``before`` (``_before_run``) again, as a file analysed before comes back (``_restore``), when it is of
        the last run's frame and the inputs are still its own (a stopped or geometry-only run may have changed them),
        and say ``said``; ``False`` otherwise."""
        report, start, inputs = before
        key = frame_key(report.get("frame"))
        if key is None or key != frame_key(self.report.get("frame")) or inputs != self._snapshot():
            return False
        self._replaced, self._expired = None, False
        self._reports[key] = (report, start)
        self._snapshots[key] = inputs
        self._restore(report, start)
        self._say(lambda: tr(said))
        self._sync_actions()
        return True

    def _stepped(self, event: dict) -> None:
        tool = str(event.get("tool") or "")
        if event.get("state") == "start":
            self._step_arguments[tool] = dict(event.get("arguments") or {})
            self._step_failed.discard(tool)
        elif event.get("error"):
            self._step_failed.add(tool)

    def _progress(self, text: str) -> None:
        self.progressed.emit(self._say(lambda: self._readable(text)))

    def _readable(self, text: str) -> str:
        """``"fit_horizontal_cut: …"`` (the pipeline's line, also used by the command line) in words."""
        name, sep, summary = str(text).partition(": ")
        if not sep or not _TOOL_NAME.fullmatch(name):
            return words(text)  # a line of its own ("Refining unit cells"), in the window's language
        arguments = self._step_arguments.get(name)
        step = step_text(name, arguments, tr)
        summary = live_summary(name, arguments, summary, failed=name in self._step_failed)
        return f"{step} — {summary}" if summary else step

    def _done(self) -> None:
        self._thread = None
        self.inputs.setEnabled(True)
        self.questions.setEnabled(True)
        self.notes_edit.setEnabled(True)
        self.run_button.setEnabled(True)
        self.again_button.setEnabled(True)

    def _after_run(self) -> None:
        """The file shown during the run is looked at now (or all is forgotten: Analyze was cleared meanwhile;
        a file shown after the Clear, such as a project's, is then the one shown, without another frame_shown)."""
        pending, self._pending_path = self._pending_path, None
        if self._clear_after_run:
            given = self._frames_given
            self._forget_all()
            self._shown_path = pending
            self._frames_given = given if given is not None and given[0] == pending else None
            return
        if pending is not None and pending != self._shown_path:
            self.frame_shown(pending)
        else:
            self._follow_frames()

    def _failed(self, message: str) -> None:
        self._done()
        self.progress_panel.finish(None, failed=message)
        self._say(lambda: trf("The analysis stopped: {message}", message=message))
        self.failed.emit(message)
        self._after_run()

    def _show_results(self, shown: dict) -> None:
        """The Results tab and the Results step of Analyze for ``shown``: the report, or how it reads once a choice
        made after the run answers one of its points (``angle_kept_view``)."""
        self.results.show_report(shown, self.start_report)
        self.outcomeTranslated.emit(*automatic_outcome(shown))

    def _status_text(self, report: dict) -> str:
        """The line under Run: what the run found and where to look (questions only when there are fields below)."""
        return run_status(report, sum(option not in OPTIONAL_OPTIONS for option in self.question_fields))

    def fit_substrate(self) -> Optional[dict]:
        """The substrate the GISAXS fit of the run on the frame shown was made on, as the fit recorded it (material
        or δ and β, and a top layer: Send to Fitting gives it to Model); ``None`` without such a run, or while other
        frames are shown."""
        if self.report is None or self._other_frames() is not None:
            return None
        fit = (self.report.get("gisaxs") or {}).get("fit") or {}
        substrate = fit.get("substrate")
        return dict(substrate) if isinstance(substrate, dict) and substrate.get("material") else None

    def fit_shape(self) -> Optional[dict]:
        """The particle shape the GISAXS fit of the run on the frame shown was given (Particle shape (GISAXS):
        ``sphere`` or ``vertical_cylinder``) and whether the solution it reports has S(q) (its population has a D):
        ``{"family": …, "structure": …}``; ``None`` without a shape, or while other frames are shown."""
        if self.report is None or self._other_frames() is not None:
            return None
        fit = (self.report.get("gisaxs") or {}).get("fit") or {}
        shape = fit.get("shape")
        if not shape:
            return None
        _, best = chosen(fit)
        population = next((c for c in (best or {}).get("components") or () if c.get("type") == shape), {})
        return {"family": str(shape), "structure": population.get("D") is not None}

    def _keep(self, report: dict, start_report: Optional[dict]) -> None:
        key = frame_key(report.get("frame"))
        if key is None:
            return
        self._reports.pop(key, None)
        self._reports[key] = (report, start_report)
        self._snapshots[key] = self._snapshot()
        while len(self._reports) > KEPT_REPORTS:
            oldest = next(iter(self._reports))
            self._reports.pop(oldest)
            self._snapshots.pop(oldest, None)

    def _finished(self, report: dict) -> None:
        self._done()
        before = self._before_run
        try:
            self._expired = False
            if not report.get("stopped"):
                self._before_run = None  # (only Discard after Stop brings it back)
            remember_fit_before(report, self.report or self._replaced)  # (expired as the run began)
            self._replaced = None
            self.report = report
            self._keep(report, self.start_report)
            if self._shown_path is None:
                self._shown_path = frame_key(report.get("frame"))
            if report.get("ok") and self._answer("calibration"):
                self._choice_applied(self._answer("calibration"))
            attention = report.get("needs_attention") or []
            if any(item.get("option") == "calibration" for item in attention):
                self._suggest_saved()
            self._show_questions(attention, report)
            self.progress_panel.finish(report, failed=str(report.get("failed") or ""))  # the frame changed: an error
            self._say(lambda: self._status_text(report))
            self._frames_elsewhere = False
            self.results.show_report(report, self.start_report)
            self._sync_actions()
            if (report.get("procedure") == "geometry" and report.get("ok") and before is not None
                    and before[0].get("procedure") != "geometry"):  # (its peaks and phases still hold)
                self._bring_back(before, GEOMETRY_KEPT)
        finally:  # Analyze always hears how a run it was told about ended (it re-enables its buttons then)
            self.finished.emit(self.report if self.report is not None else report)  # (the results brought back)
            self._after_run()

    def _compared(self, report: dict) -> None:
        self._done()
        self.start_report = report
        try:
            if self.report is not None:
                self._keep(self.report, self.start_report)
                self.results.show_report(self.report, self.start_report)
                self._sync_actions()
            changes = series_changes(report, self.report or {})
            if not report.get("ok"):
                self._say(lambda: tr("The start of the series could not be analysed."))
            else:
                self._say(lambda: comparison_problem(report, self.report or {}, tr)
                          or trf("Start versus end: {summary}.", summary=changes_summary(changes)))
        finally:  # as in _finished; without the end's report (discarded meanwhile) the run counts as failed
            if self.report is not None:
                self.finished.emit(self.report)
            else:
                self.failed.emit(tr("The start of the series could not be analysed."))
            self._after_run()

    def _show_questions(self, attention: list, report: Optional[dict] = None) -> None:
        """One field per value only a person knows (``AnswerForm``); answers of earlier rounds are kept, the shape
        a GISAXS fit was given keeps its field, a GISAXS fit without a substrate offers one, and a GISAXS cut whose maxima
        named an ordered structure (no fit) offers the particle shape."""
        gisaxs = (report or {}).get("gisaxs") or {}
        fit = gisaxs.get("fit") or {}
        if (report or {}).get("stopped") and not fit:  # stopped before the fit: the shape and substrate given stay
            attention = list(attention) + [
                {"item": option.replace("_", " "), "option": option, "hint": "", "why": KEPT_STOPPED}
                for option in ("particle_shape", "substrate") if self._answers.get(option)
                and not any(item.get("option") == option for item in attention)]
        self.questions.show_questions(attention, str(fit.get("shape") or ""), fit.get("substrate_level"),
                                      ordered=bool(gisaxs.get("structure")) and not fit)
        # Keep the choice and the action together, above the optional notes when a run is waiting.
        layout = self.controls.layout()
        first = any(item.get("candidates") or item.get("option") == "energy_kev" for item in attention)
        if first != (layout.indexOf(self.questions) == 0):
            layout.removeWidget(self.questions)
            layout.insertWidget(0 if first else layout.count() - 1, self.questions)

    # -- the interface language ----------------------------------------------------------------

    def _say(self, compose: Callable[[], str]) -> str:
        """Show ``compose()`` under Run; it is composed again after a switch of the interface language."""
        self._before_notice = None  # what is said now is the line, no longer a notice over another one
        self._saying = compose
        text = compose()
        self.status_label.setText(text)
        self.status_label.setVisible(bool(text))
        return text

    def refresh_language(self) -> None:
        """After a switch of the interface language: the line under Run, what the notes give, the questions
        (what is typed stays), the progress panel and the Results tab (the rows selected stay)."""
        said = self._saying()
        self.status_label.setText(said)
        self.status_label.setVisible(bool(said))
        self._read_notes()
        self.questions.refresh_language()
        self._refresh_inputs()
        self.progress_panel.refresh_language()
        if self.report is not None and not self.results.isHidden():
            self.results.refresh_language()
            if self._for_this_frame() and not self._busy():  # (as shown: a choice may have answered a point)
                self.outcomeTranslated.emit(*automatic_outcome(self.results.report or self.report))

    # -- the report --------------------------------------------------------------------------

    def report_markdown(self) -> str:
        return report_markdown(self.report or {}, self.start_report)

    def report_page(self) -> str:
        """The report as one web page with its pictures: the q map and I(q) with its peaks (GIWAXS) or the fit (GISAXS)."""
        return report_page(self.report or {}, self.start_report, self._automation)

    def save_peak_table(self) -> None:
        if not self._save_text or not self.report or not self.report.get("peaks") or not self._for_this_frame():
            return
        path, _ = ask_save_path(self.controls, "Save Peak Table", self.report.get("frame"), "peaks.csv",
                                tr("CSV (*.csv)"), export_folder(self, self.report))
        if not path:
            return
        try:
            self._save_text(path, peak_table_csv(self.report))
        except OSError as exc:
            save_failed_toast(self.controls, path, exc.strerror or str(exc))
            return
        saved_toast(self.controls, path)
        self.saved.emit(str(path))

    def write_report_into(self, folder) -> list[str]:
        """Export Curves with the report: the same web page as Save Report… (``<frame stem>_report.html``) and, with
        analysed rings, their orientation table (``<frame stem>_ring_orientation.csv``) written into ``folder``; none
        when there is no report of this frame. ``OSError`` when they cannot be written."""
        if self.report is None or self._save_text is None or not self._for_this_frame():
            return []
        stem = Path(str(self.report.get("frame") or "frame")).stem or "frame"
        path = Path(str(folder)) / f"{stem}_report.html"
        written = [self._save_text(str(path), self.report_page()) or str(path)]
        table = ring_table_csv(self.report)
        if table:
            path = Path(str(folder)) / f"{stem}_ring_orientation.csv"
            written.append(self._save_text(str(path), table) or str(path))
        return written

    def save_report(self) -> Optional[str]:
        """Save HTML with figures, Markdown or a JSON record of the completed automatic analysis."""
        if self.report is None or self._save_text is None or not self._for_this_frame():
            return None
        filters = f"{tr('Web page with pictures')} (*.html);;{tr('Markdown text')} (*.md)"
        if self.report.get("reproduction"):
            filters += f";;{tr('Replayable report')} (*.json)"
        path, chosen = ask_save_path(
            self.controls, "Save Report", self.report.get("frame"), "report.html",
            filters, export_folder(self, self.report),
        )
        if not path:
            return None
        suffix = path.lower()
        if not suffix.endswith((".json", ".html", ".md")):
            suffix = chosen.rstrip(")")
        if suffix.endswith(".json") and self.report.get("reproduction"):
            content = json.dumps(self.report, indent=1, ensure_ascii=False, default=str)
        else:
            content = self.report_markdown() if suffix.endswith(".md") else self.report_page()
        try:
            written = self._save_text(path, content)
        except OSError as exc:
            save_failed_toast(self.controls, path, exc.strerror or str(exc))
            return None
        saved_toast(self.controls, written or path)
        self.saved.emit(str(written or path))
        return written


__all__ = ["GuidedAnalysis"]
