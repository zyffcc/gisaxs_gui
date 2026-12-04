"""A label that ends in “…” where its text does not fit (the whole text is its tooltip, unless it has another)."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel, QSizePolicy


class ElidedLabel(QLabel):
    def __init__(self, text: str = "", parent=None):
        super().__init__("", parent)
        self._full, self._own_tip = text, False
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self._fit()

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._full = str(text)
        self._fit()

    def full_text(self) -> str:
        return self._full

    def setToolTip(self, text: str) -> None:  # noqa: N802 - Qt API
        self._own_tip = bool(text)
        super().setToolTip(text)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        room = max(0, self.contentsRect().width() - 2 * self.margin())
        shown = self.fontMetrics().elidedText(self._full, Qt.ElideRight, room)
        if shown != self.text():
            super().setText(shown)
        if not self._own_tip:
            super().setToolTip(self._full if shown != self._full else "")


__all__ = ["ElidedLabel"]
