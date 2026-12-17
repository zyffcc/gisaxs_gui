"""A pixel scale starts empty and never borrows a previous positive value on clear."""

from PyQt5.QtCore import QEvent, Qt, pyqtSignal
from PyQt5.QtGui import QValidator
from PyQt5.QtWidgets import QDoubleSpinBox


class PixelScaleInput(QDoubleSpinBox):
    invalidEntry = pyqtSignal()

    def __init__(self, parent, *, decimals=6):
        super().__init__(parent)
        self.setDecimals(decimals)
        self.setRange(0, 1e9)
        self.lineEdit().setPlaceholderText("Enter calibration")
        self.lineEdit().textEdited.connect(self._edited)
        self.lineEdit().installEventFilter(self)

    def eventFilter(self, editor, event):
        if event.type() == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton:
            editor.selectAll()
            return True
        return super().eventFilter(editor, event)

    def textFromValue(self, value):
        # A specialValueText is editable text and swallows digits on a single click.
        return super().textFromValue(value) if value else ""

    def validate(self, text, pos):
        # Keep a bad edit visible for correction. Dropping characters could turn -27 into 7.
        # Qt can read 1,5 as 15 in a dot-decimal locale. Reject ambiguous grouping.
        if self.locale().groupSeparator() in text:
            return QValidator.Intermediate, text, pos
        state, text, pos = super().validate(text, pos)
        if state == QValidator.Acceptable and "e" in text.lower():
            value, ok = self.locale().toDouble(text)
            if not ok or value != round(value, self.decimals()):
                state = QValidator.Intermediate
        return (QValidator.Intermediate if state == QValidator.Invalid else state), text, pos

    def fixup(self, text):
        # The default fixup removes group separators even after a rejected edit.
        return ""

    def _edited(self, text):
        if self.hasAcceptableInput():
            return
        # Invalidate the stored value now, before Qt can restore it on focus loss.
        editor = self.lineEdit()
        cursor = editor.cursorPosition()
        self.setValue(0)
        if text == self.locale().decimalPoint():
            editor.setText("0" + text)
        elif text:
            editor.setText(text)
            editor.setCursorPosition(cursor)
            self.invalidEntry.emit()
