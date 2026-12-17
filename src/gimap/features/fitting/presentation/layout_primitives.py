"""Small widgets owned by the Fitting presentation."""

from __future__ import annotations

import math
import re

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QValidator

from src.gimap.app.presentation.components.spin_input import replace_placeholder_on_click

from src.gimap.app.presentation import SafeWheelDoubleSpinBox


class ScientificDoubleSpinBox(SafeWheelDoubleSpinBox):
    """High-precision spin box with compact general/scientific display."""

    def __init__(self, parent=None):
        super().__init__(parent)
        replace_placeholder_on_click(self, first_click=True)
        self._pending = None
        self.lineEdit().textEdited.connect(self._edited)

    def _edited(self, text):
        self._pending = text if not self.hasAcceptableInput() else None

    def _restore_text(self):
        if self._pending is not None:
            self.lineEdit().setText(self._pending)
        else:
            self.lineEdit().setText(self.prefix() + self.textFromValue(self.value()) + self.suffix())

    def commit_input(self):
        if self._pending is not None:
            self._restore_text()
            return False
        # A modal window can leave the line editor modified without active-window focus.
        if self.lineEdit().isModified():
            self.interpretText()
        return True

    def discard_edit(self):
        self._pending = None
        self._restore_text()
        self.lineEdit().setModified(False)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.discard_edit()
            self.selectAll()
            event.accept()
            return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and self._pending is not None:
            self.selectAll()
            event.accept()
            return
        super().keyPressEvent(event)

    def textFromValue(self, value: float) -> str:
        precision = 12 if self.hasFocus() else 6
        return f"{float(value):.{precision}g}"

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        self._restore_text()
        self.selectAll()

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        self._restore_text()

    def valueFromText(self, text: str) -> float:
        # Display always uses a dot. QLocale.toDouble can read 1.234 as 1234.
        cleaned = str(text).removeprefix(self.prefix()).removesuffix(self.suffix()).strip()
        if self.locale().decimalPoint() == ",":
            cleaned = cleaned.replace(",", ".")
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:[.][0-9]*)?|[.][0-9]+)(?:[eE][+-]?[0-9]+)?", cleaned):
            raise ValueError(text)
        value = float(cleaned)
        if not math.isfinite(value):
            raise ValueError(text)
        return value

    def fixup(self, text):
        return text

    def validate(self, text: str, position: int):
        cleaned = str(text).strip()
        if cleaned in {"", "+", "-", ".", "+.", "-."} or cleaned.lower().endswith(
            ("e", "e+", "e-")
        ):
            return QValidator.Intermediate, text, position
        try:
            value = self.valueFromText(cleaned)
        except ValueError:
            return QValidator.Intermediate, text, position
        state = (
            QValidator.Acceptable
            if self.minimum() <= value <= self.maximum()
            else QValidator.Intermediate
        )
        return state, text, position


__all__ = ["ScientificDoubleSpinBox"]
