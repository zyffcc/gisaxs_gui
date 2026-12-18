"""Static layout of the single-curve page of Fitting (behaviour in ``single/``).

A command bar — open a curve, undo, the curve, Fit, export — then two panels: the steps with
their controls (``fit_steps_view.py``) and the plot of the curve with the model, its terms and
the fitting range, over the residuals. A status line with a progress bar closes the page.
"""

from __future__ import annotations

from typing import Optional

from PyQt5.QtCore import QEvent, QObject, Qt
from PyQt5.QtWidgets import (
    QAction,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components import CurvePlot

from .fit_steps_view import FitStepsView
from .step_widgets import info_card, muted

RESIDUAL_HEIGHT = 130
STATUS_SHARE = 0.6
"""The status line takes at most this share of the page's width: the notices at the bottom right keep off its text."""


class StatusLabel(QLabel):
    """The status line: one line, shortened with “…” to fit, the whole text in its tooltip. ``text()`` is the whole
    text (what was set; the language walker looks it up, the notices keep off it)."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__("", parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._full = str(text)
        self._shorten()

    def text(self) -> str:  # noqa: D401 - Qt API
        return self._full

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._shorten()

    def _shorten(self) -> None:
        line = " ".join(self._full.split())
        shown = self.fontMetrics().elidedText(line, Qt.ElideRight, max(40, self.width() - 4))
        super().setText(shown)
        super().setToolTip(self._full if shown != self._full else "")


class _StatusWidth(QObject):
    """Keeps the status line within ``STATUS_SHARE`` of the page's width as the page is resized."""

    def __init__(self, page: QWidget, label: QLabel):
        super().__init__(page)
        self.label = label
        page.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Resize:
            self.label.setMaximumWidth(max(240, int(STATUS_SHARE * watched.width())))
        return False


def _separator(parent: QWidget) -> QFrame:
    line = QFrame(parent)
    line.setObjectName("toolbarSeparator")
    line.setFrameShape(QFrame.VLine)
    line.setFixedWidth(1)
    return line


class FitPageView(FitStepsView):
    """Command bar, then steps | plot, then the status line."""

    def setup_ui(self, page: QWidget) -> None:
        page.setObjectName("fitPage")
        root = QVBoxLayout(page)
        root.setContentsMargins(12, 10, 12, 6)
        root.setSpacing(8)
        root.addWidget(self._command_bar(page))
        self.splitter = QSplitter(Qt.Horizontal, page)
        self.splitter.setObjectName("fitSplitter")
        self.splitter.setHandleWidth(8)
        self.splitter.setChildrenCollapsible(False)
        self.steps_panel = self.setup_steps_panel(self.splitter)
        self.steps_panel.setMinimumWidth(340)
        self.splitter.addWidget(self.steps_panel)
        self.splitter.addWidget(self._plot_panel(self.splitter))
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([400, 900])
        root.addWidget(self.splitter, 1)
        root.addLayout(self._status_row(page))

    def _command_bar(self, page: QWidget) -> QFrame:
        bar = QFrame(page)
        bar.setObjectName("fitCommandBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(6)
        self.open_button = QToolButton(bar)
        self.open_button.setObjectName("fitOpenButton")
        self.open_button.setText("Open Curve…")
        self.open_button.setPopupMode(QToolButton.MenuButtonPopup)
        self.open_button.setToolTip("Open one or more curve files with q and intensity (optional σ); several open as a "
                                    "batch. Or send a cut from Analyze")
        open_menu = QMenu(self.open_button)
        self.import_curves_action = open_menu.addAction("Import Curves…")
        self.import_curves_action.setToolTip(
            "Batch fit selected TXT/DAT files or NXcanSAS .h5 files: preview q I sigma or shared-q columns q I1 I2 …")
        self.open_saved_fit_action = open_menu.addAction("Open Saved Fit…")
        self.load_model_action = QAction("Load Model…", page)
        self.load_model_action.setToolTip("A model saved from Fitting (JSON), for this curve")
        open_menu.addAction(self.load_model_action)
        open_menu.setToolTipsVisible(True)
        self.open_button.setMenu(open_menu)
        self.undo_button = QToolButton(bar)
        self.undo_button.setObjectName("fitUndoButton")
        self.undo_button.setText("Undo")
        self.undo_button.setAutoRaise(True)
        self.undo_button.setToolTip(
            "Undo the last change of the model, the fitting range or the left-out points, or the last fit (Ctrl+Z)")
        self.redo_button = QToolButton(bar)
        self.redo_button.setObjectName("fitRedoButton")
        self.redo_button.setText("Redo")
        self.redo_button.setAutoRaise(True)
        self.redo_button.setToolTip("Redo (Ctrl+Shift+Z)")
        self.curve_chip = QLabel("", bar)  # the curve's name; empty without one (the plot says how to open one)
        self.curve_chip.setObjectName("fitCurveChip")
        self.curve_chip.setTextFormat(Qt.PlainText)
        self.curve_chip.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.curve_chip.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.fit_button = QPushButton("Fit", bar)
        self.fit_button.setObjectName("fitRunButton")
        self.fit_button.setProperty("gimapPrimaryAction", True)
        self.fit_button.setToolTip("Run the method chosen in the Fit step (Ctrl+Return)")
        self.stop_button = QPushButton("Stop", bar)
        self.stop_button.setObjectName("fitStopButton")
        self.stop_button.setProperty("gimapDangerAction", True)
        self.stop_button.setToolTip("Stop the fit; the best values so far are kept")
        self.stop_button.hide()
        self.export_button = QToolButton(bar)
        self.export_button.setObjectName("fitExportButton")
        self.export_button.setText("Save")
        self.export_button.setToolTip("Save the data and fit, the plot, or the model")
        self.export_button.setPopupMode(QToolButton.InstantPopup)
        export_menu = QMenu(self.export_button)
        self.export_data_action = export_menu.addAction("Save Curve and Parameters…")
        self.export_plot_action = export_menu.addAction("Plot…")
        self.export_plot_action.setToolTip("The plot with the residuals: PNG, SVG or PDF, with error bars")
        self.save_model_action = export_menu.addAction("Model…")
        self.export_solutions_action = export_menu.addAction("Solutions…")
        self.export_solutions_action.setToolTip(
            "Export each solution's probability or BIC weight, χ²ᵣ, flags, least-squares values, posterior quantiles and fitted curves.")
        self.export_solutions_action.setEnabled(False)
        export_menu.setToolTipsVisible(True)
        self.export_button.setMenu(export_menu)
        for widget in (self.open_button, self.undo_button, self.redo_button):
            row.addWidget(widget)
        row.addWidget(_separator(bar))
        row.addWidget(self.curve_chip, 1)
        row.addWidget(self.fit_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.export_button)
        return bar

    def _plot_panel(self, parent: QWidget) -> QFrame:
        panel = QFrame(parent)
        panel.setObjectName("fitPlotPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.unit_panel, title = info_card(panel)
        self.unit_panel.setMaximumWidth(490)
        title.setText("Which unit does the file use for q?")
        title.setProperty("gimapInspectorTitle", True)
        box = self.unit_panel.layout()
        box.setContentsMargins(22, 20, 22, 20)
        box.setSpacing(12)
        self.raw_q_label = muted("", self.unit_panel)
        self.raw_q_label.setTextFormat(Qt.PlainText)
        box.addWidget(self.raw_q_label)
        box.addWidget(muted("Check the original export settings. Choosing the wrong unit changes sizes by a factor "
                            "of ten. The choice is kept for the files of this folder that state no unit; Change q "
                            "unit… asks again.", self.unit_panel))  # ``single/curve_unit``: remembered per folder
        choices = QHBoxLayout()
        self.use_angstrom = QPushButton("Use Å⁻¹ (1/Å)", self.unit_panel)
        self.use_nm = QPushButton("Use nm⁻¹ (1/nm)", self.unit_panel)
        for button in (self.use_angstrom, self.use_nm):
            button.setMinimumHeight(36)
            choices.addWidget(button)
        box.addLayout(choices)
        self.unit_cancel = QPushButton("Cancel", self.unit_panel)
        box.addWidget(self.unit_cancel, 0, Qt.AlignRight)
        layout.addWidget(self.unit_panel, 1, Qt.AlignCenter)
        self.unit_panel.hide()
        self.plot = CurvePlot("", panel, log_y=True, log_x=False)
        self.plot.setObjectName("fitCurvePlot")
        self.plot.set_labels("|q| (nm⁻¹)", "Intensity")
        self.plot.set_empty_text("Open a curve (q, I, σ) or drop a file here. σ is optional.\nFrom Analyze, choose Send to Fitting.")
        self.terms_check = QCheckBox("Components", self.plot)
        self.terms_check.setObjectName("fitShowTerms")
        self.terms_check.setToolTip("Show additive model contributions without changing the current view.")
        self.plot.header_layout.insertWidget(1, self.terms_check)
        self.component_options_button = QToolButton(self.plot)
        self.component_options_button.setObjectName("fitComponentOptions")
        self.component_options_button.setArrowType(Qt.DownArrow)
        self.component_options_button.setAutoRaise(True)
        self.component_options_button.setToolTip("Choose components and axis limits")
        self.component_options_button.setAccessibleName("Choose components and axis limits")
        self.component_options_button.setPopupMode(QToolButton.InstantPopup)
        self.component_menu = QMenu(self.component_options_button)
        self.component_separator = self.component_menu.addSeparator()
        self.component_range_action = self.component_menu.addAction("Include components in auto range")
        self.component_range_action.setCheckable(True)
        self.component_range_action.setToolTip(
            "Reset the view using the visible components as well as the data and total model.")
        self.component_options_button.setMenu(self.component_menu)
        self.plot.header_layout.insertWidget(2, self.component_options_button)
        self.plot.reset_button.setToolTip(
            "Reset to the data and total model; include visible components when selected in the component menu.")
        self.exclude_button = QToolButton(self.plot)
        self.exclude_button.setObjectName("fitExcludeButton")
        self.exclude_button.setText("Exclude")
        self.exclude_button.setCheckable(True)
        self.exclude_button.setToolTip(
            "Leave points out of the fit: click a point (again to take it back) or drag a box around several"
        )
        self.plot.header_layout.insertWidget(3, self.exclude_button)
        layout.addWidget(self.plot, 1)
        self.residual_plot = CurvePlot("", panel, log_y=False, log_x=None)
        self.residual_plot.setObjectName("fitResidualPlot")
        self.residual_plot.log_check.hide()
        self.residual_plot.setFixedHeight(RESIDUAL_HEIGHT)
        self.residual_plot.set_labels("|q| (nm⁻¹)", "Δ/σ")  # the formula is in the tooltip (the page sets it)
        self.residual_plot.set_empty_text("", bare=True)  # no curve: the plot above says what to open
        # No empty text of its own: the curve plot right above says how to open a curve.
        layout.addWidget(self.residual_plot)
        return panel

    def _status_row(self, page: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(8)
        self.status_label = StatusLabel(page)
        self.status_label.setObjectName("fitStatusLabel")
        self.status_progress = QProgressBar(page)
        self.status_progress.setObjectName("fitStatusProgress")
        self.status_progress.setRange(0, 100)
        self.status_progress.setMaximumWidth(220)
        self.status_progress.hide()
        row.addWidget(self.status_label, 1)
        row.addStretch(0)
        row.addWidget(self.status_progress)
        self._status_width = _StatusWidth(page, self.status_label)
        return row


__all__ = ["FitPageView", "RESIDUAL_HEIGHT", "STATUS_SHARE", "StatusLabel"]
