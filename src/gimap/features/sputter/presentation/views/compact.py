"""Keep groups of related controls together when the main screen needs another line."""

from PyQt5.QtCore import QSize, Qt
from PyQt5.QtWidgets import QBoxLayout, QGridLayout, QHBoxLayout, QStackedWidget, QVBoxLayout, QWidget


class ActiveStack(QStackedWidget):
    """Details can scroll at its own width without widening the main screen."""

    def minimumSizeHint(self):
        page = self.currentWidget()
        if page is None:
            return super().minimumSizeHint()
        return page.minimumSizeHint().expandedTo(page.minimumSize())


class WrappingRow(QBoxLayout):
    """Stack complete groups vertically if their minimum widths no longer fit."""

    def __init__(self, spacing=6):
        super().__init__(QBoxLayout.LeftToRight)
        self.setSpacing(spacing)

    def _widths(self):
        return [self.itemAt(i).minimumSize().width() for i in range(self.count()) if not self.itemAt(i).isEmpty()]

    def minimumSize(self):
        return QSize(max(self._widths(), default=0), super().minimumSize().height())

    def setGeometry(self, rect):
        widths = self._widths()
        needed = sum(widths) + self.spacing() * (len(widths) - 1)
        direction = QBoxLayout.TopToBottom if rect.width() < needed else QBoxLayout.LeftToRight
        if self.direction() != direction:
            self.setDirection(direction)
        super().setGeometry(rect)


class InputGrid(QGridLayout):
    """Keep the job actions by the Analyze button when the scan settings need their own line."""

    def __init__(self, bar, page, lines):
        super().__init__(bar)
        self.setContentsMargins(0, 0, 0, 0)
        self.setHorizontalSpacing(8)
        self.setVerticalSpacing(6)
        self.kind, self.fields, self.run = page.kind_switch, page.input_stack, page.analyze_button
        self.commands = QWidget(bar)
        lines.setContentsMargins(0, 0, 0, 0)
        self.commands.setLayout(lines)
        self.status = page.analyze_status
        self.setColumnStretch(1, 1)
        self._arrange(False)

    def _arrange(self, compact):
        self.compact = compact
        for widget in (self.kind, self.fields, self.run, self.commands, self.status):
            if self.indexOf(widget) >= 0:
                self.removeWidget(widget)
        self.addWidget(self.kind, 0, 0)
        self.addWidget(self.run, 0, 3)
        # The status spans columns 2-3 under the inputs' end and the Analyze button: column 2 takes what the status
        # needs beyond the button, else Qt splits it evenly and widens the button at the cost of the inputs.
        self.setColumnMinimumWidth(2, 0 if compact else max(
            0, self._width(self.status) - self._width(self.run) - self.horizontalSpacing()))
        if compact:
            self.addWidget(self.status, 0, 1, 1, 2, Qt.AlignCenter)
            self.addWidget(self.fields, 1, 0, 1, 4)
            self.addWidget(self.commands, 2, 0, 1, 4)
        else:
            self.addWidget(self.fields, 0, 1, 1, 2)
            self.addWidget(self.commands, 1, 0, 1, 2)
            self.addWidget(self.status, 1, 2, 1, 2, Qt.AlignTop | Qt.AlignRight)  # under the Analyze button

    @staticmethod
    def _width(widget):
        return max(widget.minimumWidth(), widget.minimumSizeHint().width())

    def _sizes(self):
        width = self._width
        ends = width(self.kind) + width(self.run) + 2 * self.horizontalSpacing()
        return ends, width(self.fields), width(self.commands), width(self.status)

    def minimumSize(self):
        ends, fields, commands, status = self._sizes()
        return QSize(max(ends + status, fields, commands), super().minimumSize().height())

    def setGeometry(self, rect):
        ends, fields, commands, status = self._sizes()
        compact = rect.width() < max(ends + fields, commands + status + self.horizontalSpacing())
        if self.compact != compact:
            self._arrange(compact)
        super().setGeometry(rect)


def selector_row(page):
    row = WrappingRow(12)
    time = QHBoxLayout()
    time.setSpacing(6)
    time.addWidget(page.window_previous)
    time.addWidget(page.window_slider, 1)
    time.addWidget(page.window_next)
    time.addSpacing(8)
    time.addWidget(page.window_label)
    row.addLayout(time, 1)
    identity = QHBoxLayout()
    names = QVBoxLayout()
    names.setSpacing(0)
    names.addWidget(page.result_source)
    names.addWidget(page.result_name)
    identity.addLayout(names, 1)
    identity.addWidget(page.image_switch)
    row.addLayout(identity, 2)
    return row
