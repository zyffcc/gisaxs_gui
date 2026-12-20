"""Reusable numeric inputs that do not steal ordinary page scrolling."""

from __future__ import annotations

from PyQt5.QtCore import QEvent, QLocale, QObject, Qt
from PyQt5.QtGui import QValidator
from PyQt5.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QSpinBox,
    QWidget,
)


WHEEL_INPUT_HINT = "Hold Alt/Option while scrolling to change this value."


def use_decimal_point() -> None:
    """Numbers in every field are read and shown with a decimal point and no group separator, whatever the system's
    region: as in the exported files and the manuals. Under a German or French region a spin box would otherwise show
    1,5 and a number field take "0.5" as unfinished. Call it once, after the QApplication and before any widget."""
    locale = QLocale.c()
    locale.setNumberOptions(QLocale.OmitGroupSeparator | QLocale.RejectGroupSeparator)
    QLocale.setDefault(locale)


def prepare_number_fields() -> None:
    """Every number field of the application reads a decimal point (``use_decimal_point``), and typing into a field
    that shows its placeholder word replaces it (``spin_input.type_over_placeholders``). Call it once, after the
    QApplication and before any widget."""
    from .spin_input import type_over_placeholders

    use_decimal_point()
    type_over_placeholders()


def _nearest_scroll_area(widget: QWidget) -> QAbstractScrollArea | None:
    parent = widget.parentWidget()
    while parent is not None:
        # A table sized to all its rows embeds editors but the surrounding page scrolls.
        if isinstance(parent, QAbstractScrollArea) and parent.verticalScrollBarPolicy() != Qt.ScrollBarAlwaysOff:
            return parent
        parent = parent.parentWidget()
    return None


def _scroll_ancestor(widget: QWidget, event) -> bool:
    scroll_area = _nearest_scroll_area(widget)
    if scroll_area is None:
        event.ignore()
        return True

    bar = scroll_area.verticalScrollBar()
    pixel_delta = event.pixelDelta().y()
    angle_delta = event.angleDelta().y()
    if pixel_delta:
        movement = pixel_delta
    elif angle_delta:
        movement = int((angle_delta / 120.0) * max(24, bar.singleStep() * 3))
    else:
        movement = 0
    bar.setValue(bar.value() - movement)
    event.accept()
    return True


def _wheel_may_edit(widget: QWidget, event) -> bool:
    return widget.hasFocus() and bool(event.modifiers() & Qt.AltModifier)


class SafeWheelInputFilter(QObject):
    """Require an explicit modifier before wheel events edit an input."""

    def eventFilter(self, watched, event):
        if event.type() != QEvent.Wheel:
            return False
        if not isinstance(watched, (QAbstractSpinBox, QComboBox)):
            return False
        if _wheel_may_edit(watched, event):
            return False
        return _scroll_ancestor(watched, event)


def install_safe_wheel_behavior(root: QWidget) -> SafeWheelInputFilter:
    """Protect all current spin boxes and combo boxes below ``root``.

    The returned filter is also retained on ``root``. Call this again for a
    dynamically inserted subtree; repeated installation on the same root is safe.
    """

    guard = getattr(root, "_gimap_safe_wheel_guard", None)
    if not isinstance(guard, SafeWheelInputFilter):
        guard = SafeWheelInputFilter(root)
        root._gimap_safe_wheel_guard = guard
    inputs = list(root.findChildren(QAbstractSpinBox))
    inputs.extend(root.findChildren(QComboBox))
    if isinstance(root, (QAbstractSpinBox, QComboBox)):
        inputs.append(root)
    for input_widget in inputs:
        input_widget.installEventFilter(guard)
        input_widget.setProperty("gimapSafeWheelInput", True)
        input_widget.setStatusTip(WHEEL_INPUT_HINT)
    return guard


class _SafeWheelMixin:
    def wheelEvent(self, event) -> None:
        if _wheel_may_edit(self, event):
            super().wheelEvent(event)
            return
        _scroll_ancestor(self, event)


class SafeWheelDoubleSpinBox(_SafeWheelMixin, QDoubleSpinBox):
    """Double spin box whose wheel editing requires Alt/Option and focus."""


class SafeWheelSpinBox(_SafeWheelMixin, QSpinBox):
    """Integer spin box whose wheel editing requires Alt/Option and focus."""


class OptionalDoubleSpinBox(QDoubleSpinBox):
    """A number that may be left out: its minimum shows the special-value text (“not given”), and a field emptied
    by the person is taken as that minimum, so deleting the number clears it (a plain spin box puts it back)."""

    def _left_out(self, text: str) -> bool:
        core = text.strip()
        if self.suffix().strip():
            core = core.removesuffix(self.suffix().strip()).strip()
        if self.prefix().strip():
            core = core.removeprefix(self.prefix().strip()).strip()
        return not core or text.strip() == self.specialValueText().strip()

    def validate(self, text, pos):
        if self._left_out(text):
            return QValidator.Acceptable, text, pos
        return super().validate(text, pos)

    def valueFromText(self, text):
        return self.minimum() if self._left_out(text) else super().valueFromText(text)


class SafeWheelComboBox(_SafeWheelMixin, QComboBox):
    """Combo box whose wheel selection requires Alt/Option and focus."""


__all__ = [
    "OptionalDoubleSpinBox",
    "prepare_number_fields",
    "use_decimal_point",
    "SafeWheelComboBox",
    "SafeWheelDoubleSpinBox",
    "SafeWheelInputFilter",
    "SafeWheelSpinBox",
    "install_safe_wheel_behavior",
]
