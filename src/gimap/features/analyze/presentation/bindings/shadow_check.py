"""In transmission, the Mask step says when a large dark region at the detector's edge, away from the beam, is not
masked: the shadow of a flight tube, a window frame or a cover (``domain/edge_shadow.py``).

The check runs in a task of its own, once per folder, frame size, geometry and corrections (masks included: once
the person masks the region, the next check finds it masked and the line goes), never in a batch or series worker.
The Mask step is then to check and a line in it offers Preview shadow, which shows the region as a polygon edit:
nothing is masked until the person applies it, since the dark sector of an oriented sample can look alike.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.task_runner import TaskRunner

from ...domain.mask_edits import EDGE_SHADOW_TRACED, MaskShape
from ...domain.models import TRANSMISSION

UNMASKED_SHADOW = ("A dark region at the edge of the detector ({share} % of it, beginning at q = {q} Å⁻¹) is not "
                   "masked: a shadow of the flight tube or a window? Left in, it pulls I(q) down above that q.")
UNMASKED_SHADOW_PX = ("A dark region at the edge of the detector ({share} % of it, {inner} px or more from the beam) "
                      "is not masked: a shadow of the flight tube or a window? Left in, it pulls I(q) down at high q.")
UNMASKED_SHADOW_STEP = "Shadow at the edge?"
"""The same in the step rail, which a narrow rail cuts: short."""
PREVIEW_SHADOW = "Preview shadow"
SHADOW_PREVIEWED = ("Shadow: the dark region at the edge of the detector, traced in the frame, with a margin of a few "
                    "pixels. Check the red area, then press Apply mask edit; if it is part of the sample's pattern, "
                    "Cancel.")


class ShadowCheckMixin:
    """Needs ``view_model``, ``mask_shadow_label``, ``show_step``, ``_preview_edit``, ``_status`` and
    ``_show_mask_state``."""

    _shadow_runner: Optional[TaskRunner] = None
    _shadow_key = None
    """What the last check was of: (folder, frame shape, geometry, corrections)."""
    _shadow_found = None
    """The region found and not masked (``EdgeShadow``), or ``None``."""

    def _check_edge_shadow(self, analysis) -> None:
        """Start the check for ``analysis`` unless it ran for the same set-up; show its line."""
        if analysis is None:  # no frame, as while the next loads: what was found stays for the same set-up (a late
            self.mask_shadow_label.hide()  # result is kept only under its key, and shown only with a frame)
            return
        corrections = analysis.corrections
        if analysis.geometry is None or corrections is None or analysis.kind != TRANSMISSION:
            self._shadow_key = self._shadow_found = None
            if self._shadow_runner is not None:
                self._shadow_runner.cancel("edge_shadow_check")
            self._show_shadow_line()
            return
        folder = None if analysis.path is None else Path(analysis.path).parent
        key = (folder, tuple(analysis.shape), analysis.geometry, corrections)
        if key == self._shadow_key:
            self._show_shadow_line()
            return
        self._shadow_key, self._shadow_found = key, None
        self._show_shadow_line()
        if self._shadow_runner is None:  # its own thread: the check is no work of the page's (``tasks.is_busy``)
            self._shadow_runner = TaskRunner(self, max_threads=1)

        def done(shadow) -> None:
            if self._shadow_key != key:
                return
            self._shadow_found = shadow if shadow.polygons else None
            current = self.view_model.state.analysis
            if current is not None and current.corrections == corrections:
                self._show_mask_state(current)

        self._shadow_runner.submit("edge_shadow_check", lambda: self.view_model.find_edge_shadow(analysis, corrections),
                                   on_done=done, on_error=lambda _message, _details: None)

    def _shadow_step_note(self) -> str:
        """For the step rail: the region found and not masked, else ``""``."""
        return tr(UNMASKED_SHADOW_STEP) if self._shadow_found is not None else ""

    def _show_shadow_line(self) -> None:
        label = self.mask_shadow_label
        shadow = self._shadow_found
        if shadow is None:
            label.hide()
            return
        link = '<a href="preview">{}</a>'.format(tr(PREVIEW_SHADOW))
        share = f"{100 * shadow.share:.2g}"
        text = (trf(UNMASKED_SHADOW, share=share, q=f"{shadow.inner_q:.3g}") if shadow.inner_q is not None else
                trf(UNMASKED_SHADOW_PX, share=share, inner=f"{shadow.inner_px:.0f}"))
        label.setText(" · ".join((text, link)))
        label.show()

    def _preview_shadow(self, _link: str = "") -> None:
        """The largest region found, as a polygon edit to check: applied only by the person."""
        shadow = self._shadow_found
        if shadow is None:
            return
        self.show_step("mask")
        self._preview_edit(MaskShape("polygon", shadow.polygons[0], mode="exclude", origin=EDGE_SHADOW_TRACED))
        self._status(tr(SHADOW_PREVIEWED))

    def _shadow_check_ended(self) -> None:
        """Before the page is deleted: no check delivers after this, and none is left running."""
        self._shadow_key = self._shadow_found = None
        if self._shadow_runner is not None:
            self._shadow_runner.cancel("edge_shadow_check")
            self._shadow_runner.shutdown()
            self._shadow_runner = None


__all__ = ["PREVIEW_SHADOW", "SHADOW_PREVIEWED", "ShadowCheckMixin", "UNMASKED_SHADOW", "UNMASKED_SHADOW_PX",
           "UNMASKED_SHADOW_STEP"]
