"""The Results step of the single-curve page (static layout; behaviour in ``single/results.py``,
``single/predict.py`` and ``single/result_actions.py``).

From the top: how good the fit is; what to do next (Refine these values, every curve of the folder);
what the fit did by itself (values at an edge it resolved); what is still to know; the values — select some to fix
or free them, or to change their range in Model — then the folds: other solutions or compositions, the constraints
and ranges used. Saving and the log at the end.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components import AdvancedSection, FlowLayout

from .step_widgets import fit_to_rows, info_card, muted, read_only_table

METHODS_TIP = ("Two paragraphs for a paper, from the last Refine or Search: how the curve was fitted (model, geometry, "
               "weighting, method, the values held) and what the fit gave, with 1σ errors, the values the curve does "
               "not determine and χ²ᵣ. No file names. Save Curve and Parameters… writes it beside the curve too.")

VALUES_TIP = "Select values, then Fix, Let It Fit or Range… (or right-click); Fit Again uses them."


def _label(parent: QWidget, name: str, role: str) -> QLabel:
    label = QLabel("", parent)
    label.setObjectName(name)
    label.setWordWrap(True)
    label.setProperty("gimapRole", role)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    label.hide()
    return label


def _stretching(table, column: int):
    header = table.horizontalHeader()
    header.setStretchLastSection(False)
    header.setSectionResizeMode(column, QHeaderView.Stretch)  # cut short; the tooltip has it whole
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    fit_to_rows(table)  # every row shown: only the step's page scrolls
    return table


def build_results_step(owner, page: QWidget, layout) -> None:
    owner.quality_card, owner.quality_label = info_card(page)
    owner.quality_card.setObjectName("fitQualityCard")
    layout.addWidget(owner.quality_card)
    owner.curve_notes_label = _label(page, "fitCurveNotes", "warning")  # what was assumed of the curve (curve_info.py)
    layout.addWidget(owner.curve_notes_label)
    next_row = FlowLayout()
    owner.poor_next_button = QPushButton("", page)  # after a poor fit: the next step the line above names
    owner.poor_next_button.setObjectName("fitPoorNext")
    owner.poor_next_button.setProperty("gimapPrimaryAction", True)
    owner.restore_fit_button = QPushButton("Restore fit and errors", page)
    owner.restore_fit_button.setObjectName("fitRestoreResult")
    owner.next_refine_button = QPushButton("Refine These Values", page)
    owner.next_refine_button.setObjectName("fitNextRefine")
    owner.next_refine_button.setProperty("gimapPrimaryAction", True)
    owner.next_refine_button.setToolTip("Refine the values now in Model with Fitting's own model (least squares)")
    owner.series_button = QPushButton("Fit Every Curve in This Folder…", page)
    owner.series_button.setObjectName("fitSeriesFromHere")
    owner.series_button.setToolTip("In-situ series: every curve of this folder, each fitted from this model")
    for button in (owner.poor_next_button, owner.restore_fit_button, owner.next_refine_button, owner.series_button):
        button.hide()
        next_row.addWidget(button)
    layout.addLayout(next_row)
    owner.fit_notes_button = QPushButton("Fit details…", page)
    owner.uncertainty_button = QPushButton("Uncertainty and Report…", page)
    owner.uncertainty_button.setObjectName("fitUncertainty")
    owner.uncertainty_button.setToolTip("The errors and correlation matrix of the last Refine or Search, the χ² "
                                        "profile of one value, and a fit report to save")
    owner.uncertainty_button.hide()
    details_row = FlowLayout()
    details_row.addWidget(owner.fit_notes_button)
    details_row.addWidget(owner.uncertainty_button)
    owner.compare_saved_fit_button = QPushButton("Compare with Saved Fit…", page)
    owner.compare_saved_fit_button.hide()
    details_row.addWidget(owner.compare_saved_fit_button)
    layout.addLayout(details_row)
    exports = FlowLayout()
    owner.export_data_step_button = QPushButton("Save Curve and Parameters…", page)
    owner.export_data_step_button.setObjectName("fitExportData")
    owner.export_data_step_button.setToolTip(
        "CSV: q, I, σ, the model, the residuals and each term; a JSON record of the model and the fit next to it")
    owner.export_plot_step_button = QPushButton("Save Plot…", page)
    owner.export_plot_step_button.setObjectName("fitExportPlot")
    owner.export_plot_step_button.setToolTip(
        "The plot as shown with the residuals under it: PNG (image), SVG or PDF (vector), with error bars")
    exports.addWidget(owner.export_data_step_button)
    exports.addWidget(owner.export_plot_step_button)
    owner.methods_button = QToolButton(page)  # in the program's language; its arrow: English or Chinese
    owner.methods_button.setText("Copy Methods Text")
    owner.methods_button.setObjectName("fitCopyMethods")
    owner.methods_button.setToolTip(METHODS_TIP)
    owner.methods_button.setPopupMode(QToolButton.MenuButtonPopup)
    menu = QMenu(owner.methods_button)
    owner.methods_english = menu.addAction("Copy in English")
    owner.methods_chinese = menu.addAction("Copy in Chinese")
    owner.methods_button.setMenu(menu)
    exports.addWidget(owner.methods_button)
    layout.addLayout(exports)
    owner.fit_notes_dialog = QDialog(page)
    owner.fit_notes_dialog.setWindowTitle("Fit details")
    owner.fit_notes_dialog.resize(600, 430)
    notes_layout = QVBoxLayout(owner.fit_notes_dialog)
    scroll = QScrollArea(owner.fit_notes_dialog)
    scroll.setWidgetResizable(True)
    content = QWidget(scroll)
    content_layout = QVBoxLayout(content)
    owner.actions_label = _label(content, "fitAutoActions", "muted")
    content_layout.addWidget(owner.actions_label)
    owner.warnings_label = _label(content, "fitWarnings", "muted")
    owner.warnings_label.show()
    content_layout.addWidget(owner.warnings_label)
    content_layout.addStretch(1)
    scroll.setWidget(content)
    notes_layout.addWidget(scroll)
    owner.fit_notes_button.clicked.connect(lambda: _bring_up(owner.fit_notes_dialog))

    owner.solution_hint = _label(page, "fitSolutionHint", "muted")
    layout.addWidget(owner.solution_hint)
    owner.solution_selector = QComboBox(page)
    owner.solution_selector.setObjectName("fitEquivalentSolution")
    owner.solution_selector.setToolTip("Choose a complete solution: all parameters and curves change together.")
    owner.solution_selector_table = read_only_table(("Solution", ""), page, "fitSolutionSelection")
    owner.solution_selector_table.setRowCount(1)
    owner.solution_selector_table.setCellWidget(0, 0, owner.solution_selector)
    owner.solution_selector_table.setSpan(0, 0, 1, 2)
    owner.solution_selector_table.horizontalHeader().hide()
    owner.solution_selector_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    fit_to_rows(owner.solution_selector_table)
    owner.solution_selector_table.hide()
    layout.addWidget(owner.solution_selector_table)

    owner.parameters_table = _stretching(read_only_table(("", "value", "±", "posterior median"), page, "fitParametersTable",
                                                         QAbstractItemView.ExtendedSelection), 0)
    owner.parameters_table.setToolTip(VALUES_TIP)
    layout.addWidget(owner.parameters_table)
    owner.globals_toggle = QToolButton(page)  # the background and resolution rows, folded (``fold_rows``)
    owner.globals_toggle.setObjectName("fitGlobalsToggle")
    owner.globals_toggle.setCheckable(True)
    owner.globals_toggle.setAutoRaise(True)
    owner.globals_toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    owner.globals_toggle.setArrowType(Qt.RightArrow)
    owner.globals_toggle.toggled.connect(
        lambda shown: owner.globals_toggle.setArrowType(Qt.DownArrow if shown else Qt.RightArrow))
    owner.globals_toggle.setToolTip("Background, beam tail, diffuse scattering and resolution: the terms of the "
                                    "curve that are not the particles")
    owner.globals_toggle.hide()
    layout.addWidget(owner.globals_toggle, 0, Qt.AlignLeft)
    tools = QHBoxLayout()
    tools.setSpacing(6)
    owner.fix_button = QPushButton("Fix", page)
    owner.fix_button.setObjectName("fitFixSelected")
    owner.fix_button.setToolTip("Keep the selected values as they are in the next fit")
    owner.free_button = QPushButton("Let It Fit", page)
    owner.free_button.setObjectName("fitFreeSelected")
    owner.free_button.setToolTip("Let the next fit change the selected values")
    owner.range_button = QPushButton("Range…", page)
    owner.range_button.setObjectName("fitRangeSelected")
    owner.range_button.setToolTip("Show the min–max range of the selected value in Model")
    for button in (owner.fix_button, owner.free_button, owner.range_button):
        tools.addWidget(button)
    tools.addStretch(1)
    layout.addLayout(tools)

    owner.alternatives = AdvancedSection("Other solutions", "", page)
    owner.alternatives.setObjectName("fitAlternatives")
    owner.solutions_title = QLabel("Solutions", owner.alternatives)
    owner.solutions_title.setProperty("gimapRole", "strong")
    owner.solutions_table = _stretching(read_only_table(("#", "model", "R (nm)", "D (nm)", "χ²", "p"), owner.alternatives,
                                                        "fitSolutionsTable"), 1)
    owner.use_solution_button = QPushButton("Use This Solution", owner.alternatives)
    owner.use_solution_button.setObjectName("fitUseSolution")
    owner.use_solution_button.setToolTip("Put the selected solution into Model (Undo brings the previous model back)")
    owner.export_solutions_button = QPushButton("Export Solutions…", owner.alternatives)
    owner.export_solutions_button.setObjectName("fitExportSolutions")
    owner.export_solutions_button.setToolTip(
        "Export each solution's probability or BIC weight, χ²ᵣ, flags, least-squares values, posterior quantiles and fitted curves.")
    solution_buttons = QHBoxLayout()
    solution_buttons.addWidget(owner.use_solution_button)
    solution_buttons.addWidget(owner.export_solutions_button)
    solution_buttons.addStretch(1)
    for widget in (owner.solutions_title, owner.solutions_table):
        owner.alternatives.add_widget(widget)
    owner.alternatives.add_layout(solution_buttons)
    owner.alternatives.hide()
    layout.addWidget(owner.alternatives)

    owner.save_model_button = QPushButton("Save Model…", page)
    owner.save_model_button.setObjectName("fitSaveModel")
    owner.save_model_button.setToolTip("The model (values, fit/fixed, ranges) as JSON, to load for another curve")
    layout.addWidget(owner.save_model_button, 0, Qt.AlignLeft)

    log = AdvancedSection("Run Log", "", page)
    log.setObjectName("fitLogSection")
    owner.log_view = QPlainTextEdit(log)
    owner.log_view.setObjectName("fitLog")
    owner.log_view.setReadOnly(True)
    owner.log_view.setMinimumHeight(140)
    log.add_widget(owner.log_view)
    layout.addWidget(log)


def _bring_up(dialog) -> None:
    """Show the window in front: a click on its button reopens it after Escape, and raises it when it is hidden behind
    the main window."""
    dialog.show()
    dialog.raise_()
    dialog.activateWindow()


__all__ = ["VALUES_TIP", "build_results_step"]
