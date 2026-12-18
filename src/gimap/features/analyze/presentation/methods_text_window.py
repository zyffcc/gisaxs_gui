"""The Methods paragraph just copied, to read before pasting it (Export ▸ Copy Methods Text ▸ the toast's Show)."""

from __future__ import annotations

from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QVBoxLayout, QWidget

from src.gimap.app.presentation.i18n import tr, trf

TITLE = "Methods Text"
SAVED_TOO = "Copied to the clipboard. Export Curves also saves it beside the curves as {name}."


class MethodsTextWindow(QDialog):
    """Read-only, selectable: the paragraph as copied, and where Export Curves saves it."""

    def __init__(self, parent: QWidget, text: str, file_name: str):
        super().__init__(parent)
        self.setObjectName("analyzeMethodsTextWindow")
        self.setWindowTitle(tr(TITLE))
        self.resize(640, 360)
        layout = QVBoxLayout(self)
        self.text = QPlainTextEdit(text, self)
        self.text.setReadOnly(True)
        layout.addWidget(self.text, 1)
        note = QLabel(trf(SAVED_TOO, name=file_name), self)
        note.setProperty("gimapRole", "muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        buttons.button(QDialogButtonBox.Close).setText(tr("Close"))
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)


__all__ = ["MethodsTextWindow", "SAVED_TOO", "TITLE"]
