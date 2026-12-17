"""Selecting numeric fields and replacing spin box placeholders."""

from PyQt5.QtCore import QEvent, QObject, Qt
from PyQt5.QtWidgets import QAbstractSpinBox, QApplication, QDoubleSpinBox, QLineEdit


class NumberEdit(QLineEdit):
    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.selectAll()
            event.accept()
        else:
            super().mouseDoubleClickEvent(event)


class _PlaceholderSelection(QObject):
    def __init__(self, spin, first_click=False):
        super().__init__(spin)
        self._first_click = first_click
        self._replace = first_click
        if first_click:
            spin.installEventFilter(self)

    def eventFilter(self, editor, event):
        if editor is self.parent():
            if event.type() == QEvent.FocusOut:
                self._replace = True
            return False
        if self._first_click and event.type() == QEvent.KeyPress:
            self._replace = False
        if event.type() == QEvent.MouseButtonDblClick and event.button() == Qt.LeftButton:
            self.parent().selectAll()  # QAbstractSpinBox excludes the unit from the selection
            return True
        if event.type() == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            spin = self.parent()
            if self._replace and not editor.hasSelectedText():
                spin.selectAll()
            self._replace = False
            if spin.specialValueText() and editor.text() == spin.specialValueText():
                editor.selectAll()
        return False


def replace_placeholder_on_click(*fields: QDoubleSpinBox, first_click=False) -> None:
    """Optionally select the whole number when entering a field, keeping later cursor moves and drags."""
    for spin in fields:
        spin.lineEdit().installEventFilter(_PlaceholderSelection(spin, first_click))


class _TypingReplacesPlaceholder(QObject):
    """A key with text pressed in a spin box that shows its placeholder (``specialValueText``: "required",
    "optional", "auto" …) selects the placeholder first, so the typed text replaces it. Without this the text goes
    into the placeholder word, the spin box rejects it, and a click into the field seems to accept no input."""

    def eventFilter(self, target, event):
        if event.type() == QEvent.KeyPress and event.text() and event.text().isprintable():
            spin = target if isinstance(target, QAbstractSpinBox) else None
            if spin is None and isinstance(target, QLineEdit) and isinstance(target.parent(), QAbstractSpinBox):
                spin = target.parent()
            if spin is not None and spin.specialValueText() and not spin.isReadOnly():
                editor = spin.lineEdit()
                if editor is not None and editor.text() == spin.specialValueText():
                    editor.selectAll()
        return False

    def follow_focus(self, _old, new) -> None:
        """Filter the spin box that receives the focus (once each). Typing needs the focus, so the filter is in place
        before the first key; an application-wide filter would instead put every event of the program through
        Python."""
        spin = new if isinstance(new, QAbstractSpinBox) else None
        if spin is None and isinstance(new, QLineEdit) and isinstance(new.parent(), QAbstractSpinBox):
            spin = new.parent()
        if spin is None or spin.property("gimapTypesOverPlaceholder"):
            return
        spin.setProperty("gimapTypesOverPlaceholder", True)
        spin.installEventFilter(self)
        if spin.lineEdit() is not None:
            spin.lineEdit().installEventFilter(self)


def type_over_placeholders(app=None) -> None:
    """Let ``_TypingReplacesPlaceholder`` follow the focus of the application, once (the launcher, the headless
    session and the tests call it with the decimal point)."""
    app = app or QApplication.instance()
    if app is None or getattr(app, "_gimap_typing_over_placeholders", None) is not None:
        return
    helper = _TypingReplacesPlaceholder(app)
    app.focusChanged.connect(helper.follow_focus)
    app._gimap_typing_over_placeholders = helper
