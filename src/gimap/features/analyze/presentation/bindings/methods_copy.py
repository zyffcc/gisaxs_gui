"""Export ▸ Copy Methods Text: the Methods paragraph of the frame on screen to the clipboard (``shared/methods_text``).

The button copies it in the program's language; its menu copies it in English or in Chinese. The paragraph is made
from the frame's record, the one Export Curves writes as ``<stem>_analysis.json`` (and the paragraph beside it as
``<stem>_methods.txt``). The toast's Show opens the paragraph copied, to read before pasting it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PyQt5.QtWidgets import QApplication

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import current_language, tr, translate
from src.gimap.shared.methods_text import methods_text

from ...application.export_record import analysis_metadata, export_stem
from ..methods_text_window import MethodsTextWindow

COPIED = {"en": "Methods text copied in English", "zh": "Methods text copied in Chinese"}
NO_METHODS = "No methods text: this frame has no geometry yet."


def in_chinese(text: str) -> str:
    """``text`` in Chinese whatever the program's language (``zh_methods.py``)."""
    return translate(text, "zh") or text


class MethodsCopyMixin:
    """Needs ``view_model``, ``export_methods_button``, ``export_methods_english``, ``export_methods_chinese`` and
    ``_status``."""

    def _connect_methods_copy(self) -> None:
        self.export_methods_button.clicked.connect(lambda: self.copy_methods_text())
        self.export_methods_english.triggered.connect(lambda: self.copy_methods_text("en"))
        self.export_methods_chinese.triggered.connect(lambda: self.copy_methods_text("zh"))

    def methods_text_of_frame(self, language: Optional[str] = None) -> str:
        """The paragraph of the frame on screen in ``language`` (``en``, ``zh``; ``None``: the program's)."""
        analysis = self.view_model.state.analysis
        if analysis is None or analysis.reduction is None:
            return ""
        record = analysis_metadata(analysis, with_reproduction=False)
        language = language or current_language()
        return methods_text(record, in_chinese if language == "zh" else str)

    def copy_methods_text(self, language: Optional[str] = None) -> None:
        language = language or current_language()
        text = self.methods_text_of_frame(language)
        if not text:
            self._status(tr(NO_METHODS), "warning")
            return
        QApplication.clipboard().setText(text)
        name = f"{export_stem(self.view_model.state.analysis)}_methods.txt"
        show_toast(self.window(), tr(COPIED["zh" if language == "zh" else "en"]), level="ok",
                   action=(tr("Show"), lambda: self.show_methods_text(text, name, exported=True)))

    def show_methods_text(self, text: str, file_name: str, exported: bool = False) -> MethodsTextWindow:
        """The paragraph copied, read-only and selectable, in a window of its own; Save As… starts in the folder
        exported to last, else beside the data. ``exported``: Export Curves writes it as ``file_name`` too."""
        window = getattr(self, "_methods_window", None)
        if window is not None:
            window.close()
            window.deleteLater()
        analysis = self.view_model.state.analysis
        folder = self.view_model.last_export_folder() or (
            Path(str(analysis.path)).parent if analysis is not None else None)
        window = self._methods_window = MethodsTextWindow(self.window(), text, file_name, folder, exported)
        window.show()
        return window


__all__ = ["COPIED", "MethodsCopyMixin", "NO_METHODS", "in_chinese"]
