"""Export Curves with the automatic analysis's report: the Export step's check box “Include the automatic analysis
report” (on by default) is shown while the Results hold a report. For the frame on screen it is on offer, and Export
Curves then writes the same web page as Results ▸ Save Report… into the folder of the curves; the toast counts it and
names it. For results of another file, or of other frames of this series, it is off and the line under it says why;
without results it is hidden.

The automatic analysis is another feature: the composition root gives the page what it needs
(``set_automatic_report``) and calls ``refresh_report_option`` when whose results are shown changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from src.gimap.app.presentation.i18n import language_changed, tr, trf

from ..texts import message_text

REPORT_OTHER = "The automatic analysis results are for {name}: run it for this frame to include its report."
REPORT_OTHER_FRAMES = ("The automatic analysis results are for other frames of this file: run it for the frames shown "
                       "to include its report.")
REPORT_ELSEWHERE = "The automatic analysis results are for another frame: run it for this frame to include its report."
REPORT_WRITTEN = "With the automatic analysis report: {name}"
REPORT_FAILED = "The automatic analysis report was not written: {error}"


class ExportReportMixin:
    """Needs ``export_report_check``, ``export_report_note``, ``view_model`` and ``_status``."""

    _report_scope: Optional[Callable[[], tuple[str, str]]] = None
    _write_report: Optional[Callable[[Path], list[str]]] = None

    def set_automatic_report(self, scope: Callable[[], tuple[str, str]], write: Callable[[Path], Optional[str]]) -> None:
        """``scope()``: ``("this_frame" | "other_frame" | "none", name)`` of the results shown; ``write(folder)``: writes
        the report into ``folder`` and returns its path (``OSError`` when it cannot)."""
        if self._report_scope is None:
            language_changed().connect(self.refresh_report_option)  # the line under the box is composed here
        self._report_scope, self._write_report = scope, write
        self.refresh_report_option()

    def _report_state(self) -> tuple[str, str]:
        return self._report_scope() if self._report_scope is not None else ("none", "")

    def refresh_report_option(self) -> None:
        scope, name = self._report_state()
        check, note = self.export_report_check, self.export_report_note
        check.setVisible(scope != "none")
        check.setEnabled(scope == "this_frame")
        current = Path(str(self.view_model.current_path or "")).name
        if scope != "other_frame":
            text = ""
        elif not name:
            text = tr(REPORT_ELSEWHERE)
        else:
            text = tr(REPORT_OTHER_FRAMES) if name == current else trf(REPORT_OTHER, name=name)
        note.setText(text)
        note.setVisible(bool(text))

    def _export_report(self, folder: Path) -> tuple[list[Path], str]:
        """After Export Curves into ``folder``: ``(the report and ring table written, the line the toast adds)``;
        nothing when the box is off or there is no report of this frame."""
        if (self._write_report is None or self._report_state()[0] != "this_frame"
                or not self.export_report_check.isChecked()):
            return [], ""
        try:
            written = [Path(path) for path in self._write_report(Path(folder)) or () if path]
        except OSError as exc:
            self._status(trf(REPORT_FAILED, error=message_text(exc.strerror or str(exc))), "warning")
            return [], trf(REPORT_FAILED, error=message_text(exc.strerror or str(exc)))
        if not written:
            return [], ""
        return written, trf(REPORT_WRITTEN, name=", ".join(path.name for path in written))


__all__ = ["ExportReportMixin", "REPORT_ELSEWHERE", "REPORT_FAILED", "REPORT_OTHER", "REPORT_OTHER_FRAMES",
           "REPORT_WRITTEN"]
