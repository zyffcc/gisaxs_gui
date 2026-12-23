"""The Methods paragraph just copied, to read before pasting it (Copy Methods Text ▸ the toast's Show), and to save
as a text file (Save As…)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QFileDialog, QLabel, QPlainTextEdit, QVBoxLayout, QWidget

from src.gimap.app.presentation.components.toast import show_toast
from src.gimap.app.presentation.i18n import tr, trf

TITLE = "Methods Text"
SAVED_TOO = "Copied to the clipboard. Export Curves also saves it beside the curves as {name}."
COPIED_ONLY = "Copied to the clipboard; Save As… writes it as a text file."
SAVE_TITLE = "Save the Methods text"
SAVED = "Saved as {name}."
NOT_SAVED = "Could not save {name}: {error}"


class MethodsTextWindow(QDialog):
    """Read-only, selectable: the paragraph as copied; Save As… writes it (UTF-8) where the person chooses, starting
    from ``folder`` (made for the dialog when it is not there yet) with ``file_name``. ``exported``: Export Curves
    writes this paragraph as ``file_name`` too (the frame's paragraph; not those of a fit or a panel)."""

    def __init__(self, parent: QWidget, text: str, file_name: str, folder: Optional[Path] = None,
                 exported: bool = False):
        super().__init__(parent)
        self.setObjectName("analyzeMethodsTextWindow")
        self.setWindowTitle(tr(TITLE))
        self.resize(640, 360)
        self._file_name, self._folder = file_name, Path(folder) if folder else Path.home()
        layout = QVBoxLayout(self)
        self.text = QPlainTextEdit(text, self)
        self.text.setReadOnly(True)
        layout.addWidget(self.text, 1)
        self.note = QLabel(trf(SAVED_TOO, name=file_name) if exported else tr(COPIED_ONLY), self)
        self.note.setProperty("gimapRole", "muted")
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        buttons.button(QDialogButtonBox.Close).setText(tr("Close"))
        self.save_button = buttons.addButton(tr("Save As…"), QDialogButtonBox.ActionRole)
        self.save_button.clicked.connect(self.save_as)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

    def save_as(self) -> None:
        made = None  # the export folder, made for the dialog to start in; removed again if nothing is saved there
        if not self._folder.exists():
            try:
                self._folder.mkdir(parents=True)
                made = self._folder
            except OSError:
                pass
        path, _ = QFileDialog.getSaveFileName(self, tr(SAVE_TITLE), str(self._folder / self._file_name),
                                              tr("Text files (*.txt)"))
        if made is not None and (not path or Path(path).parent.resolve() != made.resolve()):
            try:
                made.rmdir()
            except OSError:  # something else was put there meanwhile
                pass
        if not path:
            return
        try:
            Path(path).write_text(self.text.toPlainText() + "\n", encoding="utf-8")
        except OSError as exc:
            self.note.setText(trf(NOT_SAVED, name=Path(path).name, error=str(exc)))
            return
        self._folder = folder = Path(path).parent
        self.note.setText(trf(SAVED, name=Path(path).name))
        show_toast(self, trf(SAVED, name=Path(path).name), level="ok",
                   action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))))


__all__ = ["COPIED_ONLY", "MethodsTextWindow", "SAVED_TOO", "TITLE"]
