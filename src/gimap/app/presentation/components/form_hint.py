"""A wrapping hint in the field column of a QFormLayout.

QFormLayout lays a row out by the height-for-width of its field at another width than the field gets when the form
is narrow, so a wrapping QLabel gets fewer lines than it needs and the next row covers its last line. ``FormHint``
takes no part in that estimate: its minimum height is its lines at its own width, kept as the width or the text
changes."""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QRect, Qt
from PyQt5.QtWidgets import QLabel


class FormHint(QLabel):
    """A word-wrapped label whose minimum height follows its lines at its width (for a field of a QFormLayout)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt API
        return False

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        super().setText(text)
        self._fit()

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().changeEvent(event)
        if event.type() in (QEvent.FontChange, QEvent.StyleChange):  # a role of the theme: another font or padding
            self._fit()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self._fit()

    def lines_height(self, width: int) -> int:
        """The height of the text wrapped at ``width`` (QLabel's own estimate never falls below a minimum set)."""
        if not self.text() or width <= 0:
            return 0
        margins = self.contentsMargins()
        inner = max(1, width - margins.left() - margins.right() - 2 * self.margin())
        text = self.fontMetrics().boundingRect(QRect(0, 0, inner, 1 << 20), int(Qt.TextWordWrap), self.text())
        return text.height() + margins.top() + margins.bottom() + 2 * self.margin()

    def _fit(self) -> None:
        height = self.lines_height(self.width())
        if height != self.minimumHeight():
            self.setMinimumHeight(height)


__all__ = ["FormHint"]
