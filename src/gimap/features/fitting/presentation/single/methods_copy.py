"""Results ▸ Copy Methods Text: the Methods and Results paragraphs of the last Refine or Search to the clipboard
(``application.fit_methods``).

The button copies them in the program's language; its menu copies them in English or in Chinese. Without a fit of the
curve on screen it says what to do first. The toast's Show opens the text copied, to read before pasting it; Save
Curve and Parameters… writes the same text beside the table as ``<name>_methods.txt``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLabel, QPlainTextEdit, QVBoxLayout, QWidget

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import current_language, tr, translate

from ...application.fit_methods import NO_RESULT, fit_methods_text

COPIED = {"en": "Methods text copied in English", "zh": "Methods text copied in Chinese"}
TITLE = "Methods Text"
SAVED_TOO = "Copied to the clipboard. Save Curve and Parameters… also writes it beside the table as <name>_methods.txt."
METHODS_SUFFIX = "_methods.txt"


def _in_chinese(text: str) -> str:
    return translate(text, "zh") or text


class FitMethodsWindow(QDialog):
    """Read-only, selectable: the paragraphs as copied."""

    def __init__(self, parent: QWidget, text: str, note: str = SAVED_TOO):
        super().__init__(parent)
        self.setObjectName("fitMethodsTextWindow")
        self.setWindowTitle(tr(TITLE))
        self.resize(680, 420)
        layout = QVBoxLayout(self)
        self.text = QPlainTextEdit(text, self)
        self.text.setReadOnly(True)
        layout.addWidget(self.text, 1)
        label = QLabel(tr(note), self)
        label.setProperty("gimapRole", "muted")
        label.setWordWrap(True)
        layout.addWidget(label)
        buttons = QDialogButtonBox(QDialogButtonBox.Close, self)
        buttons.button(QDialogButtonBox.Close).setText(tr("Close"))
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)


class FitMethodsCopyMixin:
    """Needs ``methods_button``, ``methods_english``, ``methods_chinese``, ``session``, ``_data`` and ``_status``;
    reads the χ² profile of ``uncertainty.py`` when it belongs to the fit on screen."""

    def setup_methods_copy(self) -> None:
        self.methods_button.clicked.connect(lambda: self.copy_methods_text())
        self.methods_english.triggered.connect(lambda: self.copy_methods_text("en"))
        self.methods_chinese.triggered.connect(lambda: self.copy_methods_text("zh"))

    def _methods_profile(self, result):
        profile, context = getattr(self, "_profile_result", None), getattr(self, "_profile_context", None)
        return profile if profile is not None and context is not None and context[1] is result else None

    def methods_text(self, language: Optional[str] = None) -> str:
        """The paragraphs of the fit on screen in ``language`` (``en``, ``zh``; ``None``: the program's); ``""``
        without a current fit."""
        session = self.session
        result = session.result if session.result is not None and session.result_is_current() else None
        data = self._data()
        if result is None or data is None or not data.q.size:
            return ""
        language = language or current_language()
        return fit_methods_text(result.model, data, result, curve=session.curve, side=session.side,
                                excluded=session.excluded, profile=self._methods_profile(result),
                                translate=_in_chinese if language == "zh" else str)

    def copy_methods_text(self, language: Optional[str] = None) -> None:
        language = language or current_language()
        text = self.methods_text(language)
        if not text:
            self._status(tr(NO_RESULT), "warning")
            return
        QApplication.clipboard().setText(text)
        show_toast(self.window(), tr(COPIED["zh" if language == "zh" else "en"]), level="ok",
                   action=(tr("Show"), lambda: self.show_methods_text(text)))

    def show_methods_text(self, text: str) -> FitMethodsWindow:
        window = getattr(self, "_methods_window", None)
        if window is not None:
            window.close()
            window.deleteLater()
        window = self._methods_window = FitMethodsWindow(self.window(), text)
        window.show()
        return window

    def write_methods_beside(self, table_path) -> Optional[Path]:
        """``<name>_methods.txt`` beside a saved table, in the program's language; None without a current fit."""
        text = self.methods_text()
        if not text:
            return None
        path = Path(table_path)
        target = path.with_name(path.stem + METHODS_SUFFIX)
        target.write_text(text + "\n", encoding="utf-8")
        return target


__all__ = ["COPIED", "FitMethodsCopyMixin", "FitMethodsWindow", "METHODS_SUFFIX", "SAVED_TOO"]
