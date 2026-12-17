"""Export of the Analyze result shown, for a paper or a talk (a mixin of ``SputterPage``).

**Export…** (in the main screen's top bar beside *Open Result…*, and in Details beside *Open Report* / *Open
Folder*) asks for a folder and writes ``<scan>_export`` into it with the analysis package (``iampred.export``, in
the background): the evolution and the measured / model patterns as PDF, SVG and PNG at 300 dpi, the solution shown in
each window as a CSV with units in the column names — the user's own choice where they chose another solution —,
every solution of every window, a methods text with the numbers of the run, and a README. When it is done a toast
says where, with *Open Folder*; an older package that cannot export says so.
"""

from __future__ import annotations

from pathlib import Path

from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import tr

from .client_flow import Failure, _guarded
from .static_export import STATIC_EXPORT_TIP
from .texts import message_text, text

EXPORT_KEY = "sputter_export"
EXPORT_BUTTON = "Export…"
EXPORT_TIP = ("Export all time windows. Extra times are in on_demand.csv. Scan figures as PDF, SVG and PNG (300 dpi), "
              "scan solutions as CSV and a methods text.")
EXPORT_TITLE = "Export All Time Windows"
EXPORTING = "Exporting {scan}…"
WITH_EXTRAS = "All time windows · extra times in on_demand.csv · {count} files saved to {folder}"
EXPORTED = "All time windows · {count} files saved to {folder}"
WITH_INCOMPLETE = ("All time windows · {count} files saved to {folder} · {incomplete} extra times stopped before "
                   "refinement: marked incomplete in on_demand.csv")
EXPORT_TEMPLATES = (EXPORT_BUTTON, EXPORT_TIP, EXPORT_TITLE, EXPORTING, EXPORTED, WITH_EXTRAS, WITH_INCOMPLETE)
"""The texts of the export that need Chinese."""
LAST_FOLDER = "export_folder"


class ExportMixin:
    """Needs ``client_result``, ``client_choices``, ``service``, ``tasks``, ``_stored`` / ``_store``, ``_notify``,
    ``export_button`` and ``details_export_button``."""

    def _init_export(self) -> None:
        self._exporting = False
        for button in self._export_buttons():
            button.setToolTip(tr(EXPORT_TIP))
            button.clicked.connect(self.export_result)
        self.sync_export_buttons()

    def _export_buttons(self) -> list:
        return [button for button in (getattr(self, "export_button", None), getattr(self, "details_export_button", None))
                if button is not None]

    def sync_export_buttons(self) -> None:
        """Export is there for an Analyze result with windows, and not while one is written; for a series of static
        samples it writes the report of the sample list's series (``static_export.py``)."""
        result = getattr(self, "client_result", None)
        shown = result is not None and bool(result.windows) and not getattr(self, "_exporting", False) and not self._at_time_busy
        static = result is not None and result.static
        self._at_time_sync()
        for button in self._export_buttons():
            button.setEnabled(shown)
            button.setText(tr("Export All…") if result is not None and not static else tr(EXPORT_BUTTON))
            button.setToolTip(tr(STATIC_EXPORT_TIP if static else EXPORT_TIP))

    def export_result(self, folder=None) -> None:
        """Export the result shown into ``<folder>/<scan>_export`` (``folder`` None: asked); a series of static samples:
        the report of the list's series."""
        result, client = self.client_result, self.service.client
        folder = None if isinstance(folder, bool) else folder  # clicked() passes its checked state
        if result is not None and result.static and hasattr(self, "export_static_report"):
            self.export_static_report(folder)
            return
        if result is None or client is None or self._exporting or self._at_time_busy:
            return
        if folder is None:
            start = str(self._stored().get(LAST_FOLDER) or Path(result.folder).parent)
            folder = QFileDialog.getExistingDirectory(self, tr(EXPORT_TITLE), start)
            if not folder:
                return
        stored = self._stored()
        stored[LAST_FOLDER] = str(folder)
        self._store(stored)
        choices = dict(getattr(self, "client_choices", {}) or {})
        # a time analysed on demand whose refinement was stopped: only its interpolation is exported
        incomplete = sum(1 for w in result.windows if w.on_demand and w.entries and w.entry("refined") is None)
        self._exporting = True
        self.sync_export_buttons()
        show_toast(self, text(EXPORTING, scan=result.scan or Path(result.folder).name), level="info")
        self.tasks.submit(EXPORT_KEY, lambda: _guarded(lambda: client.export(result, Path(folder), choices)),
                          on_done=lambda files: self._exported(files, incomplete),
                          on_error=lambda message, details: self._export_failed(message, details))

    def _exported(self, files, incomplete: int = 0) -> None:
        if isinstance(files, Failure):
            self._export_failed(files.message, files.details)
            return
        self._exporting = False
        self.sync_export_buttons()
        folder = Path(files[0]).parent if files else None
        if folder is None:
            return
        extras = any(Path(f).name == "on_demand.csv" for f in files)
        message = (WITH_INCOMPLETE if extras and incomplete else WITH_EXTRAS if extras else EXPORTED)
        show_toast(self, text(message, count=len(files), folder=str(folder), incomplete=incomplete),
                   level="warning" if extras and incomplete else "success",
                   action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))))

    def _export_failed(self, message: str, details: str = "") -> None:
        self._exporting = False
        self.sync_export_buttons()
        if details and hasattr(self, "client_log"):
            self.client_log.appendPlainText(details)
        self._notify(message_text(message), error=True)


__all__ = ["EXPORT_KEY", "EXPORT_TEMPLATES", "ExportMixin"]
