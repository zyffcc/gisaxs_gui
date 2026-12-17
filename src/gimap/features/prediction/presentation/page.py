"""The 2D Prediction page: a spray run analysed while it is measured, or afterwards.

The layout is in ``views/spray_page_view.py``, finding and following a run in ``run_flow.py``, the options in
``options.py`` and what is shown of a state in ``panels.py`` and ``course.py``. This module joins them: the chips that
say what was found, the banner that says what is missing, and the status line.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PyQt5.QtCore import Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QFileDialog, QWidget

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.task_runner import TaskRunner
from src.gimap.app.presentation.theme import set_state, style_widget, theme_manager

from ..application.analysis import Step
from ..application.models import RunSettings
from ..application.use_cases import SprayService
from .course import CourseMixin
from .options import OptionsMixin
from .panels import PanelsMixin
from .run_flow import RunFlowMixin
from .texts import joined, message_text
from .views.spray_page_view import SprayPageView

STYLE = Path(__file__).with_name("spray.qss")
THREADS = 6
"""Background tasks at the same time: the three lanes, the folder's watch and one more to spare."""
MARKS = {"ok": "✓", "warn": "!", "error": "✕", "busy": "…", "pending": "–"}
"""What a chip begins with, so that its state is not told by its colour alone."""


class SprayPage(RunFlowMixin, OptionsMixin, PanelsMixin, CourseMixin, QWidget, SprayPageView):
    semComparisonRequested = pyqtSignal(object)
    """The sphere sizes of the state shown (``application/summary.radius_distribution``)."""
    calibrationRequested = pyqtSignal()
    _lane_says = pyqtSignal(object, str, str)
    _example_says = pyqtSignal(float, float)

    def __init__(self, service: SprayService, *, preferences=None, task_runner: TaskRunner | None = None,
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setup_ui(self)
        style_widget(self, STYLE)
        self.service, self.preferences = service, preferences
        self.tasks = task_runner or TaskRunner(self, max_threads=THREADS)
        self.settings = RunSettings()
        self._disposed = False
        self._last_folder = ""
        self._status_text: Callable[[], str] | None = None
        """Makes the last message again in another interface language."""
        self._making_example = False
        self._network: tuple = ()
        """(substrate, photon energy, network or ``None``, why there is none): looked up when one of the first two
        changes."""
        self._init_flow()
        self._init_options()
        self._init_panels()
        self._init_course()
        self.open_button.clicked.connect(lambda: self.choose_folder())
        self.empty_state.actionRequested.connect(self.choose_folder)
        self.example_button.clicked.connect(self.open_example)
        self._example_says.connect(self._example_progress)
        self.stop_button.clicked.connect(self.stop)
        self.again_button.clicked.connect(self.again)
        self.mode_button.clicked.connect(self.toggle_processing_mode)
        self.banner.details_button.setText("Geometry Calibration…")
        self.banner.detailsRequested.connect(self.calibrationRequested)
        self.save_table_action.triggered.connect(lambda: self.save_table())
        self.save_course_action.triggered.connect(lambda: self.save_course())
        self.save_pattern_action.triggered.connect(lambda: self.save_pattern())
        self.record_copy_action.triggered.connect(self.save_record_copy)
        self.open_record_action.triggered.connect(self.open_record)
        self.setAcceptDrops(True)
        theme_manager().changed.connect(self._restyle)
        self.results_cleared()
        self.refresh_run()

    # -- choosing a run ----------------------------------------------------------------------------------------

    def choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, tr("Choose Run Folder"), self._last_folder)
        if folder:
            self._last_folder = folder
            self.remember_options()
            self.open_folder(folder)

    def open_example(self) -> None:
        """Make the example run (once) and analyse it."""
        if self._making_example:
            return
        self._making_example = True
        self.refresh_run()

        def made(folder: str) -> None:
            self._making_example = False
            if not self._disposed:
                self.choose_substrate("si")
                self.open_folder(folder)

        def failed(message: str, _trace: str) -> None:
            self._making_example = False
            self.say(lambda: trf("The example run could not be made: {reason}", reason=message), "error")
            self.refresh_run()

        self.tasks.submit("example", lambda: self.service.example_run(
            lambda done, total, _text: self._example_says.emit(done, total)), on_done=made, on_error=failed)

    def _example_progress(self, done: float, total: float) -> None:
        if self._making_example:
            self.status_progress.setRange(0, int(total))
            self.status_progress.setValue(int(done))

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._dropped(event) is not None:
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt API
        folder = self._dropped(event)
        if folder is not None:
            event.acceptProposedAction()
            self.open_folder(str(folder))

    @staticmethod
    def _dropped(event) -> Path | None:
        """The folder dropped, or that of the first file dropped."""
        for url in event.mimeData().urls() if event.mimeData().hasUrls() else ():
            path = Path(url.toLocalFile())
            if path.is_dir():
                return path
            if path.is_file():
                return path.parent
        return None

    # -- what is known of the run ----------------------------------------------------------------------------------

    def step_done(self, step: Step) -> None:
        """A step of the analysis was taken in."""
        if step.what in ("frame", "estimate"):
            self.results_changed(None)
        elif step.what == "fit":
            self._fitting = None
            self.results_changed(step.number)
        elif step.what == "rank":
            self.show_advice()

    def refresh_run(self) -> None:
        """The command bar, the chips, the banner and the status line."""
        chosen = bool(self.folder)
        path = Path(self.folder) if chosen else None
        self.folder_label.setText(f"{path.parent.name}/{path.name}" if chosen and path.parent.name else (
            path.name if chosen else ""))
        self.folder_label.setToolTip(str(path) if chosen else "")
        self.body.setCurrentWidget(self.dashboard if chosen else self.empty_page)
        self.chip_row.setVisible(chosen)
        self.example_button.setEnabled(not self._making_example)
        self.stop_button.setVisible(self.analysing)
        self.again_button.setVisible(chosen and not self.analysing and not self.finding)
        results = bool(self.analysis is not None and self.analysis.run.results)
        keeper = self.analysis.keeper if self.analysis is not None else None
        has_record = keeper is not None and (keeper.folder is not None or bool(keeper.problem))
        self.save_button.setEnabled(results or has_record)
        for action in (self.save_table_action, self.save_course_action, self.save_pattern_action):
            action.setEnabled(results)
        self.record_copy_action.setEnabled(keeper is not None and keeper.can_copy and self.analysis.stopped)
        self.open_record_action.setEnabled(keeper is not None and keeper.folder is not None)
        if chosen:
            self._show_chips()
        self._show_banner()
        self.refresh_options()
        self.refresh_status()

    def _chip(self, key: str, state: str, text: str, tip: str = "") -> None:
        chip = self.chips[key]
        chip.setText(f"{MARKS[state]} {text}")
        chip.setToolTip(tip)
        set_state(chip, "state", state)

    def _show_chips(self) -> None:
        found, analysis = self.overview, self.analysis
        run = analysis.run if analysis is not None else None
        self.mode_button.setVisible(bool(found and (self._as_finished or (found.live and found.ready))))
        if self._as_finished:
            self.mode_button.setText(tr("Resume Auto"))
            self.mode_button.setToolTip(tr("Restart with automatic live detection and watch for new frames."))
        else:
            self.mode_button.setText(tr("Run as Finished"))
            self.mode_button.setToolTip(tr("Restart without watching for new frames. Sample up to 300 sample frames."))
        if found is None:
            self.chips["substrate"].setEnabled(False)
            for key in self.chips:
                self._chip(key, "busy", tr("Looking …"))
            return
        count = len(run.files) if run is not None else len(found.frames)
        if count:
            live = run.live if run is not None else found.live
            skipped = run.progress.skipped if run is not None else 0
            if skipped or self._as_finished:
                mode = tr("Live") if live else tr("Finished run")
                info = trf("{mode} · {n} frames · {skipped} skipped", mode=mode, n=count, skipped=skipped)
            else:
                info = trf("{n} frames, more may come", n=count) if live else trf("{n} frames", n=count)
            self._chip("frames", "warn" if skipped else "ok", info, found.detector)
        else:
            self._chip("frames", "busy", tr("Waiting for frames"))
        if found.geometry is not None:
            self._chip("geometry", "ok", trf("Geometry: {name}, {energy} keV", name=found.geometry.profile,
                                             energy=f"{found.geometry.energy_kev:.4g}"))
        else:
            self._chip("geometry", "error" if found.problem else "pending", tr("No geometry yet"))
        pulses = len(run.pulses.times if run is not None else found.pulses.times)
        timing = found.pulse_timing(count)
        if timing == "waiting":
            self._chip("pulses", "busy", tr("Waiting for a frame after the pulse"), found.pulse_file)
        elif timing:
            self._timing_warning(found, timing)
        elif pulses:
            self._chip("pulses", "ok", trf("{n} pulses", n=pulses), found.pulse_file)
        else:
            self._chip("pulses", "pending", tr("No spray log"), tr(
                "A CSV file with “spray”, “pulse” or “event” in its name and a column of times (time, utc, …), in the "
                "run's folder or the folder above"))
        self._substrate_chip(run)
        self._network_chip()

    def _timing_warning(self, found, timing: str) -> None:
        if timing == "unresolved_second":
            reason = tr("First pulse and frame in the same second")
        elif timing == "no_pre_pulse_frame":
            reason = tr("No frame ended before the first pulse.")
            if found.first_frame_end is not None:
                seconds = found.first_frame_end - found.pulses.times[0]
                reason = trf("First frame ended {seconds} s after the first pulse.", seconds=f"{seconds:.3f}")
        elif timing == "no_post_pulse_frame":
            reason = tr("No frame ended after the first pulse.")
        else:
            reason = tr("Cannot match frame times to pulses.")
        check = tr("Check the frame and spray log clocks. Manually selecting bare frames does not correct times.")
        self._chip("pulses", "warn", tr("Check timing") + " · " + reason, f"{found.pulse_file}\n{check}")

    def _substrate_chip(self, run) -> None:
        bare = run.bare if run is not None else None
        self.chips["substrate"].setEnabled(bool(bare and bare.angles()))
        if bare is None:
            self._chip("substrate", "busy" if self.analysing else "pending", tr("Bare substrate: not read yet"))
        elif bare.angles():
            angles = joined(f"{angle:.3g}° ({bare.count(angle)})" for angle in bare.angles())
            counts = trf("{bare} bare · {sample} sample frames", bare=run.bare_frame_count,
                         sample=len(run.files) - run.bare_frame_count)
            if run.settings.bare_frames:
                counts = tr("Manual") + " · " + counts
            partial = sum(bare.count(angle) for angle in bare.angles()) != run.bare_frame_count
            warning = partial or run.overview.pulse_timing(len(run.files))
            tip = (trf("Bare substrate at {n} angles", n=len(bare.angles()))
                   + " · " + trf("Frames of the bare substrate: {angles}", angles=angles))
            self._chip("substrate", "warn" if warning else "ok", counts + " · " + tr("View frames…"), tip)
            if self.bare_dialog is not None and self.bare_dialog.isVisible():
                self.bare_dialog.update_run(run, self.record_copy_action.isEnabled())
        else:
            skipped = self.analysis is not None and self.analysis.network is not None
            text = tr("No reference frame: network estimate skipped") if skipped else tr("Bare substrate: modelled")
            self._chip("substrate", "warn", text, tr(
                "There are no frames of the bare substrate, so its scattering is part of the fit. That is less "
                "reliable, and the network cannot be asked."))

    def _network_chip(self) -> None:
        substrate, geometry = self.settings.substrate, self.overview.geometry
        energy = geometry.energy_kev if geometry is not None else None
        if self._network[:2] != (substrate, energy):
            self._network = (substrate, energy, *self.service.network(substrate, geometry))
        network, problem = self._network[2:]
        if network is not None:
            self._chip("network", "ok", trf("Network: {name}", name=network.name), trf(
                "For {angles} at {energy} keV", angles=joined(f"{angle:g}°" for angle in network.angles),
                energy=f"{network.energy_kev:.4g}"))
        else:
            self._chip("network", "warn" if problem else "pending", tr("No network: fits only"),
                       message_text(problem) if problem else tr(
                           "Without a trained network for this substrate there is no quick estimate; the fits work, "
                           "but the first one takes longer."))

    def _show_banner(self) -> None:
        overview, analysis = self.overview, self.analysis
        problem = ""
        if analysis is not None and analysis.problem:
            problem = analysis.problem
        elif analysis is not None and analysis.run.analysis_status == "stopped":
            run = analysis.run
            progress = run.progress
            if run.bare is None:
                detail = tr("Stopped before the substrate was ready.")
            else:
                detail = trf("Sample frames {done}/{total} · Remaining {left} · Skipped {skipped} · Unreadable {failed} · Fits {fits}",
                             done=progress.analysed, total=progress.frames - run.bare_frame_count, left=progress.waiting,
                             skipped=progress.skipped, failed=progress.failed,
                             fits=sum(result.fit is not None for result in run.results))
            if "fits" in run.interrupted_lanes:
                detail += " · " + tr("Fit interrupted")
            if "angles" in run.interrupted_lanes:
                detail += " · " + tr("Angle ranking interrupted")
            self.banner.set_level("warning")
            self.banner.set_message(tr("Analysis stopped"), detail + "\n" + tr("Analyse Again starts from the first frame."))
            self.banner.details_button.hide()
            self.banner.show()
            return
        elif overview is not None and overview.problem:
            problem = overview.problem
        self.banner.setVisible(bool(problem))
        if problem:
            self.banner.set_level("warning")
            self.banner.set_message(tr("This run cannot be analysed yet"), message_text(problem))
            calibrate = overview is not None and overview.geometry is None and overview.shape is not None
            self.banner.details_button.setText(tr("Geometry Calibration…"))
            self.banner.details_button.setVisible(calibrate)

    # -- the status line ---------------------------------------------------------------------------------------------

    def say(self, text: Callable[[], str], level: str = "info") -> None:
        """A message: in the status line until the next one, a problem as a notice too."""
        self._status_text = text
        self.status_label.setText(text())
        if level in ("warning", "error"):
            show_toast(self.window(), text, level=level)

    def refresh_status(self) -> None:
        """What is going on, else the last message."""
        text, done, total = self._activity()
        if text:
            self._status_text = None
            self.status_label.setText(text)
        elif self._status_text is None:
            self.status_label.setText("")
        self.status_progress.setVisible(total is not None)
        if total is not None and not self._making_example:
            self.status_progress.setRange(0, total)
            self.status_progress.setValue(done)

    def _activity(self) -> tuple[str, int, int | None]:
        """(what is going on, steps done, of how many); (…, 0, 0): not known how many, (…, 0, None): no bar."""
        if self._making_example:
            return tr("Making the example run …"), 0, 0
        if self.finding:
            return tr("Looking through the folder …"), 0, 0
        analysis = self.analysis
        if analysis is None or analysis.stopped or analysis.problem:
            return "", 0, None
        run, progress = analysis.run, analysis.run.progress
        doing = [message_text(text) for lane, text in self._doing.items() if text and lane == "fits"]
        if run.bare is None:
            if "frames" in analysis.busy and not analysis.warming:
                return trf("Reading the first frames … {file}", file=self._doing.get("frames", "")), 0, 0
            if run.waits_for_pulse:
                return tr("Waiting for the first pulse in the spray log: it says which frames show the bare film (or "
                          "give their number under Options)"), 0, None
            return tr("Waiting for the first frames …"), 0, None
        if progress.waiting and not run.live:
            return (trf("Frame {n} of {total}", n=progress.analysed + 1, total=progress.analysed + progress.waiting),
                    progress.analysed, progress.analysed + progress.waiting)
        if "fits" in analysis.busy:
            state = self._fitting + 1 if self._fitting is not None else "?"
            text = trf("Fitting state {n}: {what}", n=state, what=doing[-1] if doing else "…")
            left = run.fits_left()
            if left:  # a finished run: how many fits still come, so the wait has an end
                text += " · " + trf("{n} more to fit", n=left)
            return (text if not run.live else f"{self._following(progress)} · {text}"), 0, 0
        if run.live:
            return self._following(progress), 0, None
        return (tr("Ranking the incidence angles …"), 0, 0) if analysis.busy else ("", 0, None)

    @staticmethod
    def _following(progress) -> str:
        if progress.skipped:
            return trf("Following the run: {n} frames, {analysed} analysed, {skipped} passed over", n=progress.frames,
                       analysed=progress.analysed, skipped=progress.skipped)
        return trf("Following the run: {n} frames, {analysed} analysed", n=progress.frames, analysed=progress.analysed)

    # -- files ---------------------------------------------------------------------------------------------------------

    def open_path(self, path) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def open_record(self) -> None:
        keeper = self.analysis.keeper if self.analysis is not None else None
        if keeper is not None and keeper.folder is not None:
            self.open_path(keeper.folder)

    def save_table(self, path: str = "") -> None:
        if self.analysis is None:
            return
        path = path or self._save_name(tr("Table of the Values"), "values.csv", "CSV (*.csv)")
        if path:
            run = self.analysis.run
            self._saved(path, lambda: self.service.export_table(run, path))

    def _save_name(self, title: str, name: str, kinds: str) -> str:
        """Ask for a file; the name begins with the run's, and the folder is the record's when there is one."""
        keeper = self.analysis.keeper if self.analysis is not None else None
        parent = keeper.folder if keeper is not None and keeper.folder is not None else Path(self._last_folder)
        path, _kind = QFileDialog.getSaveFileName(self, title, str(parent / f"{Path(self.folder).name}_{name}"), kinds)
        return path

    def _saved(self, path: str, write: Callable[[], object], *, state: int | None = None) -> None:
        try:
            write()
        except OSError as error:
            self.say(lambda reason=str(error): trf("Could not save: {reason}", reason=reason), "error")
            return
        def message():
            if state is not None:
                return trf("Saved state {n} · {name}", n=state, name=Path(path).name)
            return trf("Saved {name}", name=Path(path).name)

        show_toast(self.window(), message, level="ok",
                   action=("Open Folder", lambda: self.open_path(Path(path).parent)))

    # -- language, theme, closing ----------------------------------------------------------------------------------------

    def refresh_language(self) -> None:
        if self.frames_dialog is not None and self.frames_dialog.isVisible():
            self._fill_frame_list()
        self.values_table.refresh_language()
        self.draw_course()
        self.refresh_run()
        self.show_state()
        if self._status_text is not None:
            self.status_label.setText(self._status_text())

    def _restyle(self, *_args) -> None:
        try:
            self.values_table.viewport().update()
            self.draw_course()
        except RuntimeError:  # the page is gone
            pass

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.key() in (Qt.Key_Left, Qt.Key_Right) and self.analysis is not None:
            self.step_state(-1 if event.key() == Qt.Key_Left else 1)
        else:
            super().keyPressEvent(event)

    def dispose(self) -> None:
        """End the analysis (its record is finished) and the processes, before the page is deleted."""
        if self._disposed:
            return
        self._disposed = True
        if self.bare_dialog is not None:
            self.bare_dialog.close()
        self._end()
        self.service.shutdown()
        self.tasks.shutdown()
        try:
            theme_manager().changed.disconnect(self._restyle)
        except (TypeError, RuntimeError):
            pass
        self.pattern_view.dispose()
        self.course_plot.dispose()


__all__ = ["SprayPage"]
