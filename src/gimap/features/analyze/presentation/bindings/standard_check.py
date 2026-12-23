"""A frame whose file name names a calibration standard: the Geometry step says whether the geometry fits its rings.

A geometry made on the image puts the standard's rings within about 0.1 % of its lines; a .poni, profile or
calibration of another set-up (most often another distance) moves them all by nearly one factor and every q and d
with them, which nothing else on the page shows. The check (the Calibration feature's, injected as ``check_standard``)
runs in a task of its own, once per file, frame size and geometry. When the rings sit off the lines the Geometry step
is to check and a line under it says by how much, the distance the rings ask for, and offers Calibrate…; when they sit
on them the line says so. Frames of no standard, and pages without the check, show nothing.
"""

from __future__ import annotations

from typing import Optional

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.task_runner import TaskRunner
from src.gimap.app.presentation.theme import set_role

STANDARD_ON = "{standard} (named in the file name): {count} rings within {largest} % of its lines with this geometry."
STANDARD_OFF = ("{standard} (named in the file name): if this is an image of it, its {count} rings lie {offset} % "
                "from its lines with this geometry, so the geometry was not made on this image. Its distance "
                "{distance} mm would be about {matching} mm for these rings.")
CALIBRATE_LINK = "Calibrate on this image…"
STANDARD_STEP = "Geometry off the standard's rings"
"""The same in the step rail, which a narrow rail cuts: short."""


class StandardCheckMixin:
    """Needs ``view_model``, ``geometry_standard_label``, ``_open_calibration`` and ``_show_geometry_state``; the
    page's ``_check_standard`` callable (``None``: no check)."""

    _check_standard = None
    _standard_runner: Optional[TaskRunner] = None
    _standard_key = None
    """What the last check was of: (file, first frame, frames summed, frame shape, geometry, pixels used)."""
    _standard_found: Optional[dict] = None

    def _check_standard_frame(self, analysis) -> None:
        """Start the check for ``analysis`` unless it ran for the same file and geometry; show its line."""
        check = self._check_standard
        if analysis is None:
            self.geometry_standard_label.hide()  # no frame, as while the next loads: what was found stays for it
            return
        if check is None or analysis.geometry is None or analysis.path is None:
            self._standard_key = self._standard_found = None
            if self._standard_runner is not None:
                self._standard_runner.cancel("standard_check")
            self._show_standard_line()
            return
        valid = analysis.valid
        used = int(valid.sum()) if valid is not None else None  # a mask edit changes the profile of the rings
        key = (str(analysis.path), analysis.frame_index, getattr(analysis, "frame_total", 1), tuple(analysis.shape),
               analysis.geometry, used)
        if key == self._standard_key:
            self._show_standard_line()
            return
        self._standard_key, self._standard_found = key, None
        self._show_standard_line()
        if self._standard_runner is None:  # its own thread: no work of the page's (``tasks.is_busy``)
            self._standard_runner = TaskRunner(self, max_threads=1)
        data, valid, geometry, path = analysis.data, analysis.valid, analysis.geometry, analysis.path

        def done(found) -> None:  # what ``check`` returned (TaskRunner delivers the result itself)
            if self._standard_key != key:
                return
            self._standard_found = found if found and found.get("ok") is not None else None
            self._show_standard_line()
            current = self.view_model.state.analysis
            if current is not None and current.geometry == geometry:
                self._show_geometry_state(current)
                numbers = getattr(self, "model_free_panel", None)
                if numbers is not None and numbers.report is not None:  # its rows that move with the distance
                    numbers.refresh_language()

        self._standard_runner.submit("standard_check", lambda: check(path, data, valid, geometry),
                                     on_done=done, on_error=lambda _message, _details: None)

    def _standard_step_note(self) -> str:
        """For the step rail: the geometry puts a named standard's rings off its lines, else ``""``."""
        found = self._standard_found
        return tr(STANDARD_STEP) if found is not None and found.get("ok") is False else ""

    def _show_standard_line(self) -> None:
        label = self.geometry_standard_label
        found = self._standard_found
        if found is None:
            label.hide()
            return
        if found["ok"]:
            label.setText(trf(STANDARD_ON, standard=tr(found["standard"]), count=found["count"],
                              largest=f"{100 * found['largest']:.2f}"))
            set_role(label, "hint")
        else:
            distance = self._standard_key[4].distance_m * 1e3 if self._standard_key else 0.0
            text = trf(STANDARD_OFF, standard=tr(found["standard"]), count=found["count"],
                       offset=f"{100 * found['offset']:+.2f}", distance=f"{distance:.1f}",
                       matching=f"{found.get('matching_distance_mm', distance):.1f}")
            label.setText(" · ".join((text, '<a href="calibrate">{}</a>'.format(tr(CALIBRATE_LINK)))))
            set_role(label, "warning")
        label.show()

    def _calibrate_from_standard_line(self, _link: str = "") -> None:
        self._open_calibration()

    def _standard_check_ended(self) -> None:
        """Before the page is deleted: no check delivers after this, and none is left running."""
        self._standard_key = self._standard_found = None
        if self._standard_runner is not None:
            self._standard_runner.cancel("standard_check")
            self._standard_runner.shutdown()
            self._standard_runner = None


__all__ = ["CALIBRATE_LINK", "STANDARD_OFF", "STANDARD_ON", "STANDARD_STEP", "StandardCheckMixin"]
