"""Which file and frames the automatic analysis's results belong to (a mixin of ``GuidedAnalysis``).

The results belong to one file and, in a series, to the frames the run analysed: ``frame_shown(path)`` puts
away the results of another file (they come back with it) and turns off what acts on the frame while Analyze
shows other frames of the series, so a report is never saved or sent to Fitting next to another frame.
The answers stay with the folder (``GuidedFoldersMixin``): another file of it keeps them, another folder keeps αi
(marked as carried over) and offers its calibration only preselected. ``files_cleared()`` (Clear, a project opened)
forgets every report and earlier answer; ``file_removed(path)`` the reports of one file taken off the list.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

from src.gimap.app.presentation.i18n import tr, trf

from .guided_text import ANGLE_KEPT_NOTE, IDLE_TEXT, OTHER_FRAMES_TEXT, other_frames


def frame_key(path) -> Optional[str]:
    """A file's identity for the results: its absolute path (frames of one file share it)."""
    return os.path.normcase(os.path.abspath(str(path))) if path else None


def remember_fit_before(report: dict, previous: Optional[dict]) -> None:
    """A run on the frame of the run before it, both with a GISAXS fit (a run again with a substrate or a shape given,
    for instance): the fit record of ``report`` keeps the reported solution of the one before as ``before`` (its χ²ᵣ,
    model, substrate and shape), so that the Results can say both χ²ᵣ side by side."""
    fit = ((report or {}).get("gisaxs") or {}).get("fit")
    earlier = ((previous or {}).get("gisaxs") or {}).get("fit")
    if not fit or not earlier or fit is earlier or frame_key(report.get("frame")) != frame_key(previous.get("frame")):
        return
    from ..application import chosen_solution

    _index, best = chosen_solution(earlier)
    chi2 = best.get("chi2") if best is not None else None
    if not isinstance(chi2, (int, float)) or isinstance(chi2, bool) or not math.isfinite(chi2):
        return
    fit["before"] = {"chi2": best.get("chi2"), "model": best.get("model"),
                     "substrate": (earlier.get("substrate") or {}).get("material"), "shape": earlier.get("shape")}


class GuidedFramesMixin:
    """``frame_shown`` / ``files_cleared`` and what follows from them; needs the ``GuidedAnalysis`` state."""

    def file_changing(self) -> None:
        """Hide the previous file's inputs and results until a new frame is actually available (the answers stay
        until ``frame_shown`` says which folder the next frame is in)."""
        if self._busy():
            return
        if self.report is not None:
            self._put_away(self.report)
        self.questions.clear()
        self._shown_path = self._frames_given = None
        self._expired = False
        self.inputs.hide()
        self.inputsChanged.emit("")
        self._sync_actions()

    def frame_shown(self, path: str, frame: Optional[int] = None, summed: Optional[int] = None) -> None:
        """Analyze shows ``path`` (``analysisShown``); ``frame`` (1-based) and ``summed``: which frames of a
        series, when the caller knows (else Analyze's status says).

        Nothing changes during a run (the file is looked at when its result is handled). Results of another
        file are put away and come back with it. Other frames of the results' series keep them on screen,
        but Refine, Show in Fitting, Compare and Save Report are off until the run's frames are shown again.
        """
        key = frame_key(path)
        if key is None:
            return
        refresh = getattr(self.results, "refresh_incidence", None)
        if refresh is not None:  # the Results geometry says the αi in use (the command bar's), also after a change
            refresh()
        review = getattr(self, "angle_review", None)
        if review is not None and review.isVisible():  # Review αi open: its comparison follows the frame's new αi
            self._refresh_angle_review()
        before = getattr(self, "_before_notice", None)
        if before is not None:  # “Open a frame first.” was said (``GuidedAnalysis._no_frame``): here is one
            self._say(before)
        self._frames_given = (key, int(frame), int(summed or 1)) if frame is not None else None
        if self._busy():
            self._pending_path = key
            return
        if key == self._shown_path:
            self._follow_frames()  # the same file: perhaps other frames of it
            return
        self._enter_folder(key)
        self._expired = False
        self._shown_path = key
        shown = self.report
        if shown is not None and frame_key(shown.get("frame")) == key:
            self._follow_frames()
            return
        stored = self._reports.get(key)
        if stored is not None:
            self._restore(*stored)
        elif shown is not None:
            self._put_away(shown)
        self._follow_frames()

    def files_cleared(self) -> None:
        """Analyze ▸ Clear or a project opened: every report and earlier answer is forgotten (an answer would
        override a project's own αi and energy unseen); a run in progress is stopped and forgotten at its end."""
        if self._busy():
            self._clear_after_run, self._pending_path = True, None  # only a file shown after the Clear counts
            self.stop()
            return
        self._forget_all()

    def file_removed(self, path) -> None:
        """Analyze removed ``path`` from its list: its results are forgotten (they cannot come back with it)."""
        key = frame_key(path)
        if key is None or self._busy():  # the list is locked during a run, so no run is about this file
            return
        getattr(self, "_snapshots", {}).pop(key, None)
        self._reports.pop(key, None)
        if self.report is not None and frame_key(self.report.get("frame")) == key:
            self.report = self.start_report = None
            self.results.hide()
            self.questions.hide()
            self.progress_panel.dismiss()
            self._say(lambda: tr(IDLE_TEXT))
            self._frames_elsewhere = False
        if self._shown_path == key:
            if hasattr(self, "inputs"):
                self.questions.clear()
                self.inputs.hide()
            self._shown_path = None
        self._sync_actions()

    def _forget_all(self) -> None:
        self._clear_after_run = False
        self._snapshots.clear()
        self._forget_folders()
        self._expired = False
        self.inputs.hide()
        self._reports.clear()
        self.report = self.start_report = None
        self._shown_path = self._pending_path = None
        self._frames_given = None
        self._frames_elsewhere = False
        self.questions.forget()
        self.results.hide()
        self.progress_panel.dismiss()
        self._say(lambda: tr(IDLE_TEXT))
        self._sync_actions()

    def _restore(self, report: dict, start_report: Optional[dict]) -> None:
        """The results of a file analysed before, as they were."""
        self.report, self.start_report = report, start_report
        self.progress_panel.dismiss()
        self._show_questions(report.get("needs_attention") or [], report)  # (answer fields, αi's too, as after a run)
        shown = self._as_shown(report)  # a point answered since stays answered, and the line under Run says so
        self.results.show_report(shown, start_report)
        self._say((lambda: tr(ANGLE_KEPT_NOTE)) if shown is not report else (lambda: self._status_text(report)))
        self._frames_elsewhere = False

    def _put_away(self, report: dict) -> None:
        """Hide the results of another file (kept: they come back with their file). A report of no file (a run
        that found no frame open) is nobody's: the line under Run is the idle one again, never “Results are for ;”."""
        self.report = self.start_report = None
        self.results.hide()
        self.questions.hide()
        self.progress_panel.dismiss()
        name = Path(str(report.get("frame") or "")).name
        if name:
            self._say(lambda: trf("Results are for {name}; run again for this frame", name=name))
        else:
            self._say(lambda: tr(IDLE_TEXT))
        self._frames_elsewhere = False

    def _frames_on_screen(self, key: Optional[str]) -> Optional[tuple[int, int]]:
        """(first frame, frames summed) Analyze shows of the file ``key``; ``None`` when unknown."""
        status = self._status()
        if key is not None and frame_key(status.get("path")) == key and status.get("frame") is not None:
            return int(status["frame"]), int(status.get("summed_frames") or 1)
        given = self._frames_given
        if given is not None and given[0] == key:
            return given[1], given[2]
        return None

    def _other_frames(self) -> Optional[tuple[int, int]]:
        """(first, last) frame of the series the report is for, while Analyze shows other frames of it."""
        if self.report is None or int((self.report.get("frames") or {}).get("total") or 1) <= 1:
            return None
        return other_frames(self.report, self._frames_on_screen(frame_key(self.report.get("frame"))))

    def _follow_frames(self) -> None:
        """The actions follow the frames shown; the status says when they are other frames of the series."""
        self._review_inputs()
        other = self._other_frames()
        if other is not None:
            self._say(lambda: trf(OTHER_FRAMES_TEXT, a=other[0], b=other[1]))
            self._frames_elsewhere = True
        elif self._frames_elsewhere:
            self._frames_elsewhere = False
            report = self.report
            if report is not None:
                self._say(lambda: self._status_text(report))
        self._sync_actions()

    def _for_this_frame(self) -> bool:
        """Whether the report is the one of the file Analyze shows (unknown: yes) and of its frames (series)."""
        report = self.report
        if report is None or (self._shown_path is not None and frame_key(report.get("frame")) != self._shown_path):
            return False
        return self._other_frames() is None

    def _sync_actions(self) -> None:
        current = self._for_this_frame()
        self.results.set_actions_enabled(current)
        self.progress_panel.save_button.setEnabled(current)
        changed = getattr(self, "reportScopeChanged", None)  # Analyze's Export step offers the report only for this frame
        if changed is not None:
            changed.emit()

    def report_scope(self) -> tuple[str, str]:
        """Whose results the Results tab holds, for Export Curves: ``("this_frame", name)`` — the report of the file
        and frames Analyze shows; ``("other_frame", name)`` — of another file (``name``: its name, "" when it is put
        away) or of other frames of this series; ``("none", "")`` — no results."""
        report = self.report
        if report is not None:
            name = Path(str(report.get("frame") or "")).name
            return ("this_frame" if self._for_this_frame() else "other_frame"), name
        return ("other_frame", "") if self._reports else ("none", "")

    def _frame_folder(self) -> str:
        """The folder of the frame Analyze shows (else of the results' frame): where a calibration file dialog starts."""
        path = self._status().get("path") or (self.report or {}).get("frame") or self._shown_path
        return str(Path(str(path)).parent) if path else ""


__all__ = ["GuidedFramesMixin", "frame_key"]
