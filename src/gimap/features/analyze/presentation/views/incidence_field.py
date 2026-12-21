"""Command-bar angle. Keep incomplete edits visible instead of restoring an old reference."""

from PyQt5.QtCore import QEvent, Qt
from PyQt5.QtGui import QValidator
from PyQt5.QtWidgets import QDoubleSpinBox, QWidget

from src.gimap.app.presentation.components.spin_input import replace_placeholder_on_click


class IncidenceField(QDoubleSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        replace_placeholder_on_click(self, first_click=True)

    def validate(self, text, pos):
        # The range is at most 10 degrees. Neither separator can be a thousands separator.
        point = self.locale().decimalPoint()
        normalized = text.replace(",", point).replace(".", point)
        number = normalized.strip().removeprefix(self.prefix().strip()).removesuffix(self.suffix().strip()).strip()
        if not number or text.strip() == self.specialValueText():  # deleted: not given (the special value)
            return QValidator.Acceptable, text, pos
        if (number.count(point) > 1 or number.endswith(point) or number.startswith("-")
                or any(not c.isdecimal() and c != point for c in number)):
            return QValidator.Intermediate, text, pos
        state, _, _ = super().validate(self.prefix() + number + self.suffix(), pos)  # (a space deleted: still read)
        # Replacing the separator in the editor would reset its modified flag.
        return (QValidator.Intermediate if state == QValidator.Invalid else state), text, pos

    def valueFromText(self, text):
        point = self.locale().decimalPoint()
        number = text.strip().removeprefix(self.prefix().strip()).removesuffix(self.suffix().strip()).strip()
        if not number or text.strip() == self.specialValueText():
            return self.minimum()
        return super().valueFromText(self.prefix() + number.replace(",", point).replace(".", point) + self.suffix())

    def incomplete(self):
        return self.lineEdit().isModified() and not self.hasAcceptableInput()

    def focusOutEvent(self, event):
        if self.incomplete():
            # QAbstractSpinBox would discard the draft before a clicked command can inspect it.
            QWidget.focusOutEvent(self, event)
            return
        super().focusOutEvent(event)

    def event(self, event):
        # The Analyze page also owns Esc for cancelling a beam-centre pick.
        if event.type() == QEvent.ShortcutOverride and event.key() == Qt.Key_Escape and self.lineEdit().isModified():
            event.accept()
            return True
        return super().event(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.lineEdit().isModified():
            self.setValue(self.value())
            self.lineEdit().setModified(False)
            self.editingFinished.emit()
            self.selectAll()
            event.accept()
            return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and self.incomplete():
            event.accept()
            return
        super().keyPressEvent(event)
