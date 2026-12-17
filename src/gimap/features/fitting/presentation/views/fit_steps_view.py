"""The steps of fitting one curve and the controls of each (static layout; behaviour in ``single/``).

Curve → Model → Fit → Results, as in Analyze: each step page has a title, a line of where it stands only when
the step rail and the controls do not say it already (``step_intro[key]``, filled by the page, hidden while
empty), the controls used most, and the rest folded. How to use a control is its tooltip.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components import AdvancedSection, StepRail

from ..layout_primitives import ScientificDoubleSpinBox
from .fit_results_view import build_results_step
from .fit_step_view import METHODS, build_fit_step
from .step_widgets import fit_to_rows, info_card, muted, read_only_table

STEPS = (("curve", "Curve"), ("model", "Model"), ("fit", "Fit"), ("results", "Results"))
RANGE_TIP = "Only the points inside the fitting range are fitted. Type the limits, or drag the orange band on the plot."
ADD_PARTICLE_TIP = ("Add a particle family to the model. Not sure which? Fit ▸ Predict parameters finds the "
                    "particles from the curve.")


class FitStepsView:
    """Builds ``self.step_rail`` and ``self.step_stack`` with one page per step."""

    def setup_steps_panel(self, parent: QWidget) -> QFrame:
        panel = QFrame(parent)
        panel.setObjectName("fitProcessPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        self.step_rail = StepRail(STEPS, panel)
        self.step_rail.setObjectName("fitStepRail")
        layout.addWidget(self.step_rail)
        divider = QFrame(panel)
        divider.setFrameShape(QFrame.HLine)
        divider.setProperty("gimapDivider", True)
        layout.addWidget(divider)
        self.step_stack = QStackedWidget(panel)
        self.step_stack.setObjectName("fitStepStack")
        self.step_pages: dict[str, QWidget] = {}
        self.step_intro: dict[str, QLabel] = {}
        for key, title in STEPS:
            scroll = QScrollArea(self.step_stack)
            scroll.setObjectName(f"fitStep_{key}")
            scroll.setWidgetResizable(True)
            scroll.setFrameShape(QFrame.NoFrame)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            content = QWidget(scroll)
            page_layout = QVBoxLayout(content)
            page_layout.setContentsMargins(4, 2, 6, 4)
            page_layout.setSpacing(8)
            heading = QLabel(title, content)
            heading.setProperty("gimapInspectorTitle", True)
            intro = QLabel("", content)
            intro.setProperty("gimapInspectorIntro", True)
            intro.setWordWrap(True)
            intro.setTextInteractionFlags(Qt.TextSelectableByMouse)
            intro.hide()  # shown by the page when there is something the rail does not say (``show_line``)
            page_layout.addWidget(heading)
            page_layout.addWidget(intro)
            getattr(self, f"_{key}_step")(content, page_layout)
            page_layout.addStretch(1)
            scroll.setWidget(content)
            self.step_stack.addWidget(scroll)
            self.step_pages[key] = scroll
            self.step_intro[key] = intro
        self.unit_wait_page = QWidget(self.step_stack)
        self.step_stack.addWidget(self.unit_wait_page)
        layout.addWidget(self.step_stack, 1)
        self.step_rail.set_current("curve")
        return panel

    # -- 1 curve -----------------------------------------------------------------------

    def _curve_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        self.curve_card, self.curve_info = info_card(page)
        self.curve_card.setObjectName("fitCurveCard")
        self.curve_card.hide()  # shown once there is a curve: until then the plot says how to open one
        self.sigma_warning = QLabel("", self.curve_card)  # no σ in the file: said in the card, not folded away
        self.sigma_warning.setObjectName("fitSigmaWarning")
        self.sigma_warning.setWordWrap(True)
        self.sigma_warning.setProperty("gimapRole", "warning")
        self.sigma_warning.hide()
        self.curve_card.layout().addWidget(self.sigma_warning)
        layout.addWidget(self.curve_card)
        self.open_curve_step_button = QPushButton("Open Curve…", page)
        self.open_curve_step_button.setProperty("gimapPrimaryAction", True)
        self.open_curve_step_button.setObjectName("fitOpenCurveStep")
        self.open_curve_step_button.setToolTip(
            "A 1D curve: columns q, I and optionally σ (.dat, .txt). Analyze ▸ Send to Fitting opens its cut here."
        )
        self.open_folder_step_button = QPushButton("Fit a Folder of Curves…", page)
        self.open_folder_step_button.setObjectName("fitOpenFolderStep")
        self.open_folder_step_button.setToolTip(
            "In-situ series: every curve of a folder (a series, or many samples), each fitted with the model of this "
            "page — fit one curve here first, or let each curve be predicted")
        opening = QHBoxLayout()
        opening.setSpacing(6)
        opening.addWidget(self.open_curve_step_button)
        opening.addWidget(self.open_folder_step_button)
        opening.addStretch(1)
        layout.addLayout(opening)
        self.open_hint = muted("Drag one curve here, or use Import Curves… for several files. "
                               "A curve needs q and intensity. Uncertainty σ is optional.", page)
        layout.addWidget(self.open_hint)
        self.change_unit_button = QPushButton("Change q unit…", page)
        layout.addWidget(self.change_unit_button, 0, Qt.AlignLeft)

        self.side_label = QLabel("Halves of the cut", page)
        self.side_label.setProperty("gimapRole", "strong")
        self.side_combo = QComboBox(page)
        self.side_combo.setObjectName("fitSideCombo")
        self.side_combo.setToolTip(
            "A cut through the beam has q < 0 and q > 0: fit their mean, both on |q|, or one half"
        )
        layout.addWidget(self.side_label)
        layout.addWidget(self.side_combo)

        range_title = QLabel("Fitting range", page)
        range_title.setProperty("gimapRole", "strong")
        layout.addWidget(range_title)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.range_min_spin = ScientificDoubleSpinBox(page)
        self.range_min_spin.setObjectName("fitRangeMin")
        self.range_max_spin = ScientificDoubleSpinBox(page)
        self.range_max_spin.setObjectName("fitRangeMax")
        for spin in (self.range_min_spin, self.range_max_spin):
            spin.setRange(0.0, 1e6)
            spin.setDecimals(6)
            spin.setSuffix(" nm⁻¹")
            spin.setKeyboardTracking(False)
            spin.setToolTip(RANGE_TIP)
        row.addWidget(self.range_min_spin, 1)
        dash = QLabel("–", page)
        row.addWidget(dash)
        row.addWidget(self.range_max_spin, 1)
        layout.addLayout(row)
        self.whole_range_button = QPushButton("Whole Curve", page)
        self.whole_range_button.setObjectName("fitWholeRange")
        self.whole_range_button.setToolTip("Fit every point of the curve")
        layout.addWidget(self.whole_range_button, 0, Qt.AlignLeft)
        self.range_controls = (range_title, self.range_min_spin, dash, self.range_max_spin, self.whole_range_button)
        self.excluded_row = QWidget(page)
        excluded = QHBoxLayout(self.excluded_row)
        excluded.setContentsMargins(0, 0, 0, 0)
        self.excluded_label = QLabel("", self.excluded_row)
        self.excluded_label.setObjectName("fitExcludedLabel")
        self.include_all_button = QPushButton("Include All", self.excluded_row)
        self.include_all_button.setObjectName("fitIncludeAll")
        self.include_all_button.setToolTip("Take every left-out point back into the fit")
        excluded.addWidget(self.excluded_label, 1)
        excluded.addWidget(self.include_all_button)
        self.excluded_row.hide()
        layout.addWidget(self.excluded_row)

        more = AdvancedSection("File", "", page)
        self.unit_defaults = more
        more.setObjectName("fitCurveMore")
        unit_row = QHBoxLayout()
        unit_label = QLabel("q unit of files without one in their header", more)
        unit_label.setWordWrap(True)  # a narrow steps panel: the label wraps, the units stay readable
        unit_row.addWidget(unit_label, 1)
        self.unit_combo = QComboBox(more)
        self.unit_combo.setObjectName("fitFileUnit")
        self.unit_combo.addItem("Å⁻¹", "angstrom")
        self.unit_combo.addItem("nm⁻¹", "nm")
        self.unit_combo.setToolTip(
            "A file whose header states the unit of q is read in that unit, whatever is set here: Analyze's "
            "_fit_input.dat files state 1/A. This unit is for files that state none, here and in In-situ series.")
        unit_row.addWidget(self.unit_combo)
        more.add_layout(unit_row)
        layout.addWidget(more)

    # -- 2 model -----------------------------------------------------------------------

    def _model_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        row = QHBoxLayout()
        row.setSpacing(6)
        self.add_component_button = QToolButton(page)
        self.add_component_button.setObjectName("fitAddComponent")
        self.add_component_button.setText("Add Particle")  # the menu arrow is drawn by the button
        self.add_component_button.setPopupMode(QToolButton.InstantPopup)
        self.add_component_button.setToolTip(ADD_PARTICLE_TIP)  # (each “fit” box says what ticking it does)
        self.show_ranges_check = QCheckBox("Ranges", page)
        self.show_ranges_check.setObjectName("fitShowRanges")
        self.show_ranges_check.setToolTip(
            "Show the min–max range of every parameter: the fit keeps each value inside it, and "
            "“Search the ranges” searches across it"
        )
        row.addWidget(self.add_component_button)
        row.addStretch(1)
        row.addWidget(self.show_ranges_check)
        layout.addLayout(row)
        self.model_host = QVBoxLayout()
        self.model_host.setSpacing(8)
        layout.addLayout(self.model_host)

    # -- 3 fit and 4 results (``fit_step_view``, ``fit_results_view``) ------------------------------------

    def _fit_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        build_fit_step(self, page, layout)

    def _results_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        build_results_step(self, page, layout)


__all__ = ["ADD_PARTICLE_TIP", "FitStepsView", "METHODS", "RANGE_TIP", "STEPS", "fit_to_rows",
           "info_card", "muted", "read_only_table"]
