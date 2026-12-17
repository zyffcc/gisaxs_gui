"""Replace the proposed output folder on entry, then allow ordinary cursor edits."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLineEdit


class DestinationInput(QLineEdit):
    _first_click = True

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self._first_click = True

    def keyPressEvent(self, event):
        self._first_click = False
        super().keyPressEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        if event.button() == Qt.LeftButton:
            if self._first_click and not self.hasSelectedText():
                self.selectAll()
            self._first_click = False

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.selectAll()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)
