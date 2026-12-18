"""Choose a record and run its replay on a worker, with cancellation and a comparison notice."""

import re
from pathlib import Path
from string import Formatter
from threading import Event

from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QDialog, QFileDialog, QVBoxLayout

from .app_dialogs import JSON_FILTER, ask_open_json, warn
from .components import JobStatus, show_toast
from .i18n import language_changed, tr, trf
from .i18n.zh_automatic_replay import AUTOMATIC_REPLAY_ERRORS
from .i18n.zh_reproduction import REPLAY_ERROR_TEMPLATES
from .task_runner import TaskRunner
from .question_box import ACCEPT, REJECT, ask_choice


def reproduction_error_text(message):
    for template in (*REPLAY_ERROR_TEMPLATES, *AUTOMATIC_REPLAY_ERRORS):
        parts = [re.escape(literal) + (f"(?P<{field}>.+?)" if field else "")
                 for literal, field, _, _ in Formatter().parse(template)]
        match = re.fullmatch("".join(parts), message, flags=re.DOTALL)
        if match:
            values = match.groupdict()
            if "error" in values:
                values["error"] = tr(values["error"])
            text = trf(template, **values)
            if template == "Missing referenced file: {path}":
                text += "\n" + tr("Place a copy with its original filename beside the record and try again.")
            return text
    return tr(message)


_error_text = reproduction_error_text


class ReproductionProgress(QDialog):
    def __init__(self, parent, record, *, title="Reproduce from Record", operation="Reproducing {name}"):
        super().__init__(parent)
        self._title, self._operation = title, operation
        self.record_name = Path(record).name
        self.cancelled = Event()
        self.result = None
        self.error = ""
        self.runner = TaskRunner(self)
        layout = QVBoxLayout(self)
        self.status = JobStatus(self)
        self.status.set_actions_visible(pause=False, details=False)
        self.status.message_label.setTextFormat(Qt.PlainText)
        layout.addWidget(self.status)
        self.setMinimumWidth(380)
        self.status.cancelRequested.connect(self.reject)
        language_changed().connect(self.refresh_language)
        self.refresh_language()

    def refresh_language(self):
        self.setWindowTitle(tr(self._title))
        message = (tr("Stopping after the current step…") if self.cancelled.is_set()
                   else trf(self._operation, name=self.record_name))
        self.status.set_state("running", message)
        self.status.cancel_button.setEnabled(not self.cancelled.is_set())

    def reject(self):
        # Escape, Cancel and the title-bar close button all wait for the worker to stop.
        if self.runner.is_busy():
            self.cancelled.set()
            self.refresh_language()
        else:
            super().reject()

    def finished_run(self, result):
        self.result = result
        self.accept()

    def failed_run(self, message, _traceback):
        self.error = message
        super().reject()

    def run(self) -> None:
        """Show the dialog until the task ends, then wait for its worker thread to return. Qt would otherwise wait
        for it while deleting the dialog with its parent, holding the interpreter lock the worker still needs to
        finish: both would wait for ever."""
        self.exec_()
        self.runner.shutdown()


def _runtime_note(result):
    recorded = result.get("recorded_runtime") or {}
    current = result.get("runtime") or {}
    changes = []
    for key, name in (("scipy", "SciPy"), ("numpy", "NumPy"), ("python", "Python"),
                      ("system", ""), ("machine", "")):
        before, after = recorded.get(key), current.get(key)
        if before and after and before != after:
            changes.append(f"{name} {before} → {after}".strip())
    return trf("Recorded → current environment: {changes}", changes=", ".join(changes)) if changes else ""


def offer_record(parent, reproduce, path=None):
    if path is not None:
        answer = ask_choice(parent, tr("Reproduce from Record"),
                            trf("Reproduce {name} in a separate folder?", name=Path(path).name),
                            ((tr("Choose Folder…"), ACCEPT), (tr("Cancel"), REJECT)), default=0, escape=1,
                            informative=tr("The current curves and model will stay open."))
        if answer != 0:
            return
    return choose_record(parent, reproduce, path)


def choose_record(parent, reproduce, record=None):
    if record is None:
        record = ask_open_json(parent, tr("Reproduce from Record"), file_filter=tr(JSON_FILTER))
    if not record:
        return
    folder = QFileDialog.getExistingDirectory(
        parent, tr("Choose a Folder for Reproduced Results"), str(Path(record).parent))
    if not folder:
        return
    dialog = ReproductionProgress(parent, record)
    dialog.runner.submit("reproduce", lambda: reproduce(record, folder, should_cancel=dialog.cancelled.is_set),
                         on_done=dialog.finished_run, on_error=dialog.failed_run)
    dialog.run()
    dialog.deleteLater()
    if dialog.result is None:
        if dialog.cancelled.is_set():
            show_toast(parent, tr("Reproduction cancelled."))
        else:
            warn(parent, tr("Reproduce from Record"), _error_text(dialog.error))
        return
    result = dialog.result
    identical = result["status"] == "identical"
    text = ("The reproduced values are bitwise identical." if identical
            else "The reproduced values differ. See comparison.json for details.")
    note = _runtime_note(result)
    message = tr(text) + ("\n" + note if note else "")
    show_toast(parent, message, level="ok" if identical else "warning",
               timeout_ms=10000 if note else None,
               action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(result["output_dir"])))))
