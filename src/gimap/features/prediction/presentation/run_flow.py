"""Finding a run, analysing it and watching its folder (the page's behaviour without its panels).

A chosen folder is looked through in the background; when it can be analysed, the analysis starts by itself. What is
missing is said in a banner and looked for again every few seconds, so calibrating the detector or copying a file is
enough to go on. The steps of the analysis (``application/analysis.py``) run in the background, one per lane; Stop or
a newer analysis ignores the steps of the one before. The folder stays watched: new frames of a live run are analysed,
new frames of a run taken as finished start its analysis again.
"""

from __future__ import annotations

import time
from pathlib import Path

from PyQt5.QtCore import QTimer

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr, trf

from ..application.analysis import LANES, Analysis, Step
from ..application.frame_watch import FrameWatch
from ..application.models import Overview
from .texts import message_text

LOOK_MS, LOOK_AGAIN_MS = 200, 3000
"""How often the folder of a live run is looked at, and that of a finished run or one that cannot be analysed yet."""
PULSES_S = 2.0
"""How often the spray log of a run is read again."""


class RunFlowMixin:
    """Needs the page's widgets and methods, ``service``, ``settings``, ``tasks`` and its signal ``_lane_says``
    (analysis, lane, text)."""

    def _init_flow(self) -> None:
        self.folder = ""
        self.overview: Overview | None = None
        self.analysis: Analysis | None = None
        self._number = 0
        """Counts the analyses: the keys of their background tasks."""
        self._watch: FrameWatch | None = None
        self._looking = False
        self._pulses_read = 0.0
        self._told_record = ""
        self._doing: dict[str, str] = {}
        """What a lane says it is doing (the progress of a fit)."""
        self._look_timer = QTimer(self)
        self._look_timer.timeout.connect(self._look)
        self._lane_says.connect(self._heard)

    # -- finding a run -----------------------------------------------------------------------------------------

    def open_folder(self, folder: str) -> None:
        """Look through a folder and analyse it as soon as it can be."""
        self._end()
        self.folder, self.overview, self.analysis = str(folder), None, None
        self.results_cleared()
        self.refresh_run()
        self._find()

    def _find(self) -> None:
        folder = self.folder
        self.tasks.submit("overview", lambda: self.service.overview(folder),
                          on_done=lambda found: self._found(folder, found),
                          on_error=lambda message, _trace: self._found(folder, Overview(folder, (), problem=message)))

    def _found(self, folder: str, overview: Overview) -> None:
        if folder != self.folder or self._disposed:
            return
        self.overview = overview
        if overview.ready:
            self.start()
        else:  # no frame yet, or something is missing: look again
            self._look_timer.start(LOOK_AGAIN_MS)
            self.refresh_run()

    @property
    def finding(self) -> bool:
        return bool(self.folder) and self.overview is None

    # -- analysing it --------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Analyse the run (again) with the settings as they are."""
        if self.overview is None or not self.overview.ready:
            return
        self._end()
        self._told_record = ""
        self._number += 1
        self.analysis = self.service.analyse(self.overview, self.settings)
        self.results_cleared()
        self._watch, self._pulses_read = FrameWatch(self.overview.frames), 0.0
        self._look_timer.start(LOOK_MS if self.overview.live else LOOK_AGAIN_MS)
        self._pump()

    def again(self) -> None:
        """Look through the folder again and analyse the run from its first frame."""
        if self.folder:
            self.open_folder(self.folder)

    def settings_changed(self) -> None:
        """Analyse the run again with the settings as they are now."""
        if self.analysis is not None:
            self.start()
        else:
            self.refresh_run()

    def stop(self) -> None:
        """End the analysis and the watch of the folder (Stop); the results stay."""
        self._end()
        self._tell_record()
        self.refresh_run()

    def _end(self) -> None:
        self._look_timer.stop()
        self._watch = None
        self._doing.clear()
        analysis = self.analysis
        if analysis is not None and not analysis.stopped:
            working = analysis.busy
            analysis.stop()
            if working & {"fits", "angles"}:
                self.service.stop()

    @property
    def analysing(self) -> bool:
        return self.analysis is not None and not self.analysis.stopped and not self.analysis.problem

    def running(self) -> bool:
        """An analysis is at work or waits for new frames (the quit question asks)."""
        return self.analysing and (bool(self.analysis.busy) or self.analysis.run.live)

    def _pump(self) -> None:
        """Start the next step of every lane that has one."""
        analysis = self.analysis
        if analysis is None or analysis.stopped or self._disposed:
            return
        for lane in LANES:
            step = analysis.next_step(lane)
            if step is not None:
                self._run(analysis, step)
        for message in analysis.take_messages():
            self.say(lambda text=message: message_text(text), "warning")
        if analysis.keeper is not None and analysis.keeper.problem != self._told_record:
            self._told_record = analysis.keeper.problem
            self._record_problem()
        if analysis.finished:  # the folder stays watched
            analysis.stop()
            self._tell_record()
            states, fits = len(analysis.run.results), sum(one.fit is not None for one in analysis.run.results)
            self.say(lambda: trf("Analysed: {states} states, {fits} of them fitted", states=states, fits=fits))
        self.refresh_run()

    def _run(self, analysis: Analysis, step: Step) -> None:
        def report(_done: float, _total: float, text: str) -> None:
            self._lane_says.emit(analysis, step.lane, text)

        def finish(take, outcome) -> None:
            take(outcome)  # (a stopped analysis ignores it)
            if self._disposed or analysis is not self.analysis:
                return
            self._doing.pop(step.lane, None)
            self.step_done(step)
            self._pump()

        if step.what == "fit":
            self._fitting = step.number
        # a key for every lane of every analysis: no step is superseded by another
        self.tasks.submit(f"{step.lane} {self._number}", lambda: step.work(report),
                          on_done=lambda value: finish(step.done, value),
                          on_error=lambda message, _trace: finish(step.failed, message))

    def _heard(self, analysis, lane: str, text: str) -> None:
        if analysis is self.analysis and lane in analysis.busy:
            self._doing[lane] = text
            self.refresh_status()

    # -- watching the folder ---------------------------------------------------------------------------------------

    def _look(self) -> None:
        """Look at the folder: for new frames and pulses, or whether it can be analysed by now."""
        if self._disposed or not self.folder or self._looking:
            return
        watch, analysis = self._watch, self.analysis
        if watch is None:
            self._find()
            return
        folder, known, overview = self.folder, watch.known, analysis.run.overview
        read_pulses = time.monotonic() - self._pulses_read >= PULSES_S
        if read_pulses:
            self._pulses_read = time.monotonic()

        def look():
            return self.service.look(folder, known), self.service.pulses(overview) if read_pulses else overview

        def looked(found) -> None:
            self._looking = False
            if watch is self._watch:
                self._seen(*found)

        def failed(message: str, _trace: str) -> None:  # a network drive that is away for a moment: look again
            self._looking = False
            self.say(lambda: trf("The folder cannot be read: {reason}", reason=message_text(message)), "warning")

        self._looking = True
        self.tasks.submit("look", look, on_done=looked, on_error=failed)

    def _seen(self, entries, newer: Overview) -> None:
        analysis, run = self.analysis, self.analysis.run
        new = self._watch.take(entries)
        changed, first_pulse = newer is not run.overview, bool(newer.pulses.times) and not run.pulses.times
        if changed:
            analysis.take_pulses(newer)
            self.overview = run.overview
        if first_pulse and not run.settings.bare_frames and (analysis.problem or run.bare is not None):
            self.say(lambda: tr("The spray log now says which frames show the bare substrate: analysing again."))
            self.again()
        elif new and not run.live:
            self.say(lambda: tr("New frames: following the run."))
            self.again()
        elif new or changed:
            run.add_files(new)
            self._pump()

    # -- the record --------------------------------------------------------------------------------------------------

    def _record_problem(self) -> None:
        reason = self._told_record
        if reason:
            show_toast(self.window(), lambda: trf("The record cannot be written: {reason}", reason=reason),
                       level="warning", timeout_ms=0, action=("Choose a Folder…", self.choose_record_folder))

    def _tell_record(self) -> None:
        """Where the record of the analysis that just ended is."""
        keeper = self.analysis.keeper if self.analysis is not None else None
        if keeper is None or keeper.folder is None or keeper.problem:
            return
        folder = keeper.folder
        show_toast(self.window(), lambda: trf("Analysis recorded in {folder}", folder=Path(folder).name), level="ok",
                   action=("Open Folder", lambda: self.open_path(folder)))


__all__ = ["LOOK_AGAIN_MS", "LOOK_MS", "RunFlowMixin"]
