"""Results ▸ Copy Methods Text: the Methods and Results paragraphs of the last Refine or Search to the clipboard
(``application.fit_methods``), or, before any Refine, of the solution of Predict parameters in Model
(``application.predict_methods``).

The button copies them in the program's language; its menu copies them in English or in Chinese. Without a fit of the
curve on screen it says what to do first. The toast's Show opens the text copied, to read before pasting it; Save
Curve and Parameters… writes the same text beside the table as ``<name>_methods.txt``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFileDialog, QLabel, QPlainTextEdit,
                             QVBoxLayout, QWidget)

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import current_language, tr, trf, translate

from ...application.fit_methods import NO_RESULT, fit_methods_text
from ...application.predict_methods import predict_methods_text

COPIED = {"en": "Methods text copied in English", "zh": "Methods text copied in Chinese"}
TITLE = "Methods Text"
SAVED_TOO = "Copied to the clipboard. Save Curve and Parameters… also writes it beside the table as <name>_methods.txt."
METHODS_SUFFIX = "_methods.txt"
SAVE_TITLE = "Save the Methods text"
SAVED = "Saved as {name}."
NOT_SAVED = "Could not save {name}: {error}"


def _in_chinese(text: str) -> str:
    return translate(text, "zh") or text


class FitMethodsWindow(QDialog):
    """Read-only, selectable: the paragraphs as copied; Save As… writes them (UTF-8) where the person chooses,
    starting from ``folder`` with ``file_name`` (as Analyze's Methods window)."""

    def __init__(self, parent: QWidget, text: str, note: str = SAVED_TOO, file_name: str = "fit" + METHODS_SUFFIX,
                 folder: Optional[Path] = None):
        super().__init__(parent)
        self.setObjectName("fitMethodsTextWindow")
        self.setWindowTitle(tr(TITLE))
        self.resize(680, 420)
        self._file_name, self._folder = file_name, Path(folder) if folder else Path.home()
        layout = QVBoxLayout(self)
        self.text = QPlainTextEdit(text, self)
        self.text.setReadOnly(True)
        layout.addWidget(self.text, 1)
        self.note = QLabel(tr(note), self)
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
        path, _ = QFileDialog.getSaveFileName(self, tr(SAVE_TITLE), str(self._folder / self._file_name),
                                              tr("Text files (*.txt)"))
        if not path:
            return
        try:
            Path(path).write_text(self.text.toPlainText() + "\n", encoding="utf-8")
        except OSError as exc:
            self.note.setText(trf(NOT_SAVED, name=Path(path).name, error=str(exc)))
            return
        self._folder = Path(path).parent
        self.note.setText(trf(SAVED, name=Path(path).name))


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
        """The paragraphs of the fit on screen in ``language`` (``en``, ``zh``; ``None``: the program's): of the
        last Refine or Search, else of the solution of Predict parameters in Model; ``""`` without either."""
        session = self.session
        result = session.result if session.result is not None and session.result_is_current() else None
        language = language or current_language()
        said = _in_chinese if language == "zh" else str
        if result is None:
            return self._predict_methods_text(said)
        data = self._data()
        if data is None or not data.q.size:
            return ""
        return fit_methods_text(result.model, data, result, curve=session.curve, side=session.side,
                                excluded=session.excluded, profile=self._methods_profile(result), translate=said)

    def _predict_solution(self):
        """The solution of Predict parameters in Model, unchanged, searched on the points now fitted; else None."""
        session = self.session
        index = session.model_from
        if session.result is not None or index is None or not 0 <= index < len(session.solutions):
            return None
        solution = session.solutions[index]
        if (not str(solution.source).startswith("Predict parameters") or session.model != solution.model
                or not session.solutions_are_current()):
            return None
        return solution

    def _predict_methods_text(self, translate) -> str:
        solution = self._predict_solution()
        session = self.session
        try:
            data = session.data(predict=True) if solution is not None else None
        except ValueError:
            data = None
        if data is None or not data.q.size:
            return ""
        return predict_methods_text(solution, data, solutions=session.solutions, sigma_estimated=data.sigma is None,
                                    curve=session.curve, side=session.side, excluded=session.excluded,
                                    translate=translate)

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
        curve = self.session.curve
        folder = Path(curve.path).parent if curve is not None and curve.path else None
        stem = self._stem() if hasattr(self, "_stem") else "fit"
        window = self._methods_window = FitMethodsWindow(self.window(), text, file_name=f"{stem}_fit{METHODS_SUFFIX}",
                                                         folder=folder)
        window.show()
        return window

    def write_methods_beside(self, table_path) -> Optional[Path]:
        """``<name>_methods.txt`` beside a saved table: the paragraphs in English, then in Chinese (as Analyze's
        Export writes them: a paper is mostly in English, whatever the program's language); None without a current
        fit."""
        text = self.methods_text("en")
        if not text:
            return None
        text += "\n\n" + self.methods_text("zh")
        path = Path(table_path)
        target = path.with_name(path.stem + METHODS_SUFFIX)
        target.write_text(text + "\n", encoding="utf-8")
        return target


__all__ = ["COPIED", "FitMethodsCopyMixin", "FitMethodsWindow", "METHODS_SUFFIX", "SAVED_TOO"]
