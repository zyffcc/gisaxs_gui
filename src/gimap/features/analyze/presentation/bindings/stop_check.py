"""With no user mask, the Mask step says when a dark area at the beam (the beam stop?) is not masked.

The tracer of Find beam stop runs at its suggested threshold in a task of its own, once per folder, frame size, kind
of frame, geometry and corrections (a series in one folder is checked once; frames of another folder are checked
again, though their set-up is the same), never in a batch or series worker. When it
finds a dark area at the beam that covers no more than a beam stop does (``beam_stop.LARGE_SHARE``), the Mask step is
to check and a line in it offers Preview beam stop, which traces it as Find beam stop does: nothing is masked until
the person applies the edit. A user mask of any kind ends the check. At grazing incidence the shadow is looked for
above the sample horizon, which αi places: while αi is missing (0° used, which the Geometry step says), nothing is
said.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.task_runner import TaskRunner

from ...domain.models import GISAXS, GIWAXS

UNMASKED_STOP = "A dark area at the beam ({share} % of the detector) is not masked: the beam stop?"
UNMASKED_STOP_STEP = "Beam stop not masked?"
"""The same in the step rail, which a narrow rail cuts: short."""
PREVIEW_STOP = "Preview beam stop"


class StopCheckMixin:
    """Needs ``view_model``, ``mask_stop_label``, ``mask_tool``, ``show_step``, ``_find_beam_stop`` and
    ``_show_mask_state``."""

    _stop_runner: Optional[TaskRunner] = None
    _stop_key = None
    """What the last check was of: (folder, frame shape, kind, geometry, corrections)."""
    _stop_found = None
    """The dark area it found (``BeamStop``), or ``None``."""

    def _check_beam_stop(self, analysis) -> None:
        """Start the check for ``analysis`` unless it ran for the same set-up; show its line."""
        if analysis is None:
            self.mask_stop_label.hide()  # no frame, as while the next loads: what was found stays for it
            return
        corrections = analysis.corrections
        no_horizon = getattr(analysis, "incidence_preview", False) and analysis.kind in (GISAXS, GIWAXS)
        if (analysis.geometry is None or corrections is None or no_horizon
                or corrections.mask_path or corrections.mask_shapes):  # nothing to trace, or the person masks
            self._stop_key = self._stop_found = None
            if self._stop_runner is not None:
                self._stop_runner.cancel("beam_stop_check")
            self._show_stop_line()
            return
        folder = None if analysis.path is None else Path(analysis.path).parent
        key = (folder, tuple(analysis.shape), analysis.kind, analysis.geometry, corrections)
        if key == self._stop_key:
            self._show_stop_line()
            return
        self._stop_key, self._stop_found = key, None
        self._show_stop_line()
        if self._stop_runner is None:  # its own thread: the check is no work of the page's (``tasks.is_busy``)
            self._stop_runner = TaskRunner(self, max_threads=1)

        def done(result) -> None:
            _level, stop = result
            if self._stop_key != key:
                return
            self._stop_found = stop if stop.polygon and not stop.reason and not stop.large else None
            current = self.view_model.state.analysis
            if current is not None and current.corrections == corrections:
                self._show_mask_state(current)

        self._stop_runner.submit("beam_stop_check", lambda: self.view_model.find_beam_stop(analysis, corrections),
                                 on_done=done, on_error=lambda _message, _details: None)

    def _stop_step_note(self) -> str:
        """For the step rail: the dark area found and not masked, else ``""``."""
        return tr(UNMASKED_STOP_STEP) if self._stop_found is not None else ""

    def _show_stop_line(self) -> None:
        label = self.mask_stop_label
        stop = self._stop_found
        if stop is None:
            label.hide()
            return
        link = '<a href="preview">{}</a>'.format(tr(PREVIEW_STOP))
        label.setText(" · ".join((trf(UNMASKED_STOP, share=f"{100 * stop.share:.2g}"), link)))
        label.show()

    def _preview_stop(self, _link: str = "") -> None:
        """Find beam stop on the frame shown: the traced shadow as a preview, applied only by the person."""
        index = self.mask_tool.findData("beam_stop")
        if index >= 0:
            self.mask_tool.setCurrentIndex(index)
        self.show_step("mask")
        self._find_beam_stop()

    def _stop_check_ended(self) -> None:
        """Before the page is deleted: no check delivers after this, and none is left running."""
        self._stop_key = self._stop_found = None
        if self._stop_runner is not None:
            self._stop_runner.cancel("beam_stop_check")
            self._stop_runner.shutdown()
            self._stop_runner = None


__all__ = ["PREVIEW_STOP", "StopCheckMixin", "UNMASKED_STOP", "UNMASKED_STOP_STEP"]
