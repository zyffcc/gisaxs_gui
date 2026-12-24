"""Static layout of the In-situ series page of Fitting (behaviour in ``single/series_page.py``).

A command bar — the folder, Start, Pause, Stop, Save — then the steps Curves → Start → Results
on the left, and on the right the selected frame with its fit over the trend of a parameter
through the series. A status line with a progress bar closes the page.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QMenu,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components import AdvancedSection, CurvePlot, FlowLayout, StepRail

from .fit_steps_view import info_card, muted, read_only_table

SERIES_STEPS = (("curves", "Curves"), ("start", "Start"), ("results", "Results"))
TREND_EMPTY = "Shown after Start"
"""Shown over the trend plot while it has no points (which value: the drop-down above it)."""
FRAME_EMPTY = "No curves listed — choose a folder, or Send Series to Fitting in Analyze"
"""Shown over the frame plot while no curves are listed: the page's one call to action (the page says why a
listed frame cannot be drawn)."""
FOLDER_HINT = ("A folder of curves, e.g. the gimap_analysis/fit_input folder of Analyze's Batch Export or Send "
               "Series to Fitting, or a folder of detector frames (CBF, TIFF, EDF, NeXus): each frame is then cut "
               "as Analyze cuts it.")
"""The tooltip of Choose Folder…: which folders it takes."""
NO_FOLDER = ""
"""What the bar says with no folder: nothing (the frame plot says what to do, ``FRAME_EMPTY``)."""
RESULTS_TIP = ("Every frame: the quality of its fit and each value ± 1σ. Click a row to see that frame; the plot "
               "below follows a value through the series.")
RESULTS_WIDTH = 560
"""The steps panel is at least this wide while the Results step is shown (the table of every frame)."""


class WrappedLines(QStyledItemDelegate):
    """A long line of the list wraps within the room the item's padding leaves (``QListView::item`` in base.qss,
    6 px on each side): Qt lays the text out in the whole width and adds the padding after, so a wrapped line
    could be up to 12 px wider than the list and lose its end."""

    PADDING = 12

    def sizeHint(self, option, index):  # noqa: N802 - Qt API
        option = QStyleOptionViewItem(option)
        if option.rect.width() > self.PADDING:
            option.rect.setWidth(option.rect.width() - self.PADDING)
        return super().sizeHint(option, index)


class FitSeriesView:
    """Command bar, then steps | frame and trend, then the status line."""

    def setup_ui(self, page: QWidget) -> None:
        page.setObjectName("fitSeriesPage")
        root = QVBoxLayout(page)
        root.setContentsMargins(12, 10, 12, 6)
        root.setSpacing(8)
        root.addWidget(self._command_bar(page))
        self.splitter = QSplitter(Qt.Horizontal, page)
        self.splitter.setObjectName("fitSeriesSplitter")
        self.splitter.setHandleWidth(8)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self._steps_panel(self.splitter))
        self.splitter.addWidget(self._plots_panel(self.splitter))
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([400, 900])
        root.addWidget(self.splitter, 1)
        row = QHBoxLayout()
        self.status_label = QLabel("", page)
        self.status_label.setObjectName("fitSeriesStatus")
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status_progress = QProgressBar(page)
        self.status_progress.setObjectName("fitSeriesProgress")
        self.status_progress.setMaximumWidth(260)
        self.status_progress.hide()
        row.addWidget(self.status_label, 1)
        row.addWidget(self.status_progress)
        root.addLayout(row)

    def _command_bar(self, page: QWidget) -> QFrame:
        bar = QFrame(page)
        bar.setObjectName("fitCommandBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(6)
        self.folder_button = QPushButton("Choose Folder…", bar)
        self.folder_button.setObjectName("fitSeriesFolderButton")
        self.folder_button.setToolTip(FOLDER_HINT)
        self.import_button = QPushButton("Import Curves…", bar)
        self.import_button.setObjectName("fitSeriesImportButton")
        self.import_button.setToolTip("Choose curve files and their q, intensity and optional σ columns")
        self.folder_chip = QLabel(NO_FOLDER, bar)
        self.folder_chip.setObjectName("fitCurveChip")
        self.folder_chip.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.folder_chip.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.start_button = QPushButton("Start", bar)
        self.start_button.setObjectName("fitSeriesStart")
        self.start_button.setProperty("gimapPrimaryAction", True)
        self.start_button.setToolTip("Fit every listed curve with the model of Single analysis")
        self.pause_button = QPushButton("Pause", bar)
        self.pause_button.setObjectName("fitSeriesPause")
        self.pause_button.setCheckable(True)
        self.pause_button.setToolTip("Pause after the frame being fitted; press again to go on")
        self.pause_button.hide()
        self.stop_button = QPushButton("Stop", bar)
        self.stop_button.setObjectName("fitSeriesStop")
        self.stop_button.setProperty("gimapDangerAction", True)
        self.stop_button.setToolTip("Stop after the frame being fitted; the frames done are kept")
        self.stop_button.hide()
        self.save_button = QToolButton(bar)
        self.save_button.setObjectName("fitSeriesSave")
        self.save_button.setText("Save")
        self.save_button.setToolTip("Save the table of every frame (CSV + JSON record), the trend or the frame's plot")
        self.save_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.save_button)
        self.save_table_action = menu.addAction("Table of Every Frame…")
        self.save_table_action.setToolTip("CSV: every frame's parameters with their errors and fit quality, and a JSON record")
        self.save_report_action = menu.addAction("Series report…")
        self.save_methods_action = menu.addAction("Copy Methods Text")
        self.save_methods_action.setToolTip("The Methods and Results paragraphs of the series, for a paper, to the "
                                            "clipboard (also at the top of the series report)")
        self.save_nxcansas_action = menu.addAction("Fits as NXcanSAS…")
        self.save_nxcansas_action.setToolTip("For every fitted frame the points fitted and the model, one HDF5 file "
                                             "(SasView and other NXcanSAS programs open it)")
        self.save_store_action = menu.addAction("Results Database…")
        self.save_store_action.setToolTip("Every frame's fit into the series' results database (gimap_series.sqlite), "
                                          "beside the curves Analyze recorded")
        self.save_trend_action = menu.addAction("Trend Plot…")
        self.save_frame_action = menu.addAction("Selected Frame's Plot…")
        self.save_button.setMenu(menu)
        self.save_button.hide()  # shown once frames are fitted
        row.addWidget(self.folder_button)
        row.addWidget(self.import_button)
        row.addWidget(self.folder_chip, 1)
        row.addWidget(self.start_button)
        row.addWidget(self.pause_button)
        row.addWidget(self.stop_button)
        row.addWidget(self.save_button)
        return bar

    # -- steps ----------------------------------------------------------------------------

    def _steps_panel(self, parent: QWidget) -> QFrame:
        panel = QFrame(parent)
        panel.setObjectName("fitProcessPanel")
        panel.setMinimumWidth(340)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        self.step_rail = StepRail(SERIES_STEPS, panel)
        self.step_rail.setObjectName("fitSeriesRail")
        layout.addWidget(self.step_rail)
        divider = QFrame(panel)
        divider.setFrameShape(QFrame.HLine)
        divider.setProperty("gimapDivider", True)
        layout.addWidget(divider)
        self.step_stack = QStackedWidget(panel)
        self.step_pages: dict[str, QWidget] = {}
        self.step_intro: dict[str, QLabel] = {}
        for key, title in SERIES_STEPS:
            scroll = QScrollArea(self.step_stack)
            scroll.setObjectName(f"fitSeriesStep_{key}")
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
            intro.hide()  # what the rail and the controls do not say, when there is anything (``show_line``)
            page_layout.addWidget(heading)
            page_layout.addWidget(intro)
            getattr(self, f"_series_{key}_step")(content, page_layout)
            scroll.setWidget(content)
            self.step_stack.addWidget(scroll)
            self.step_pages[key] = scroll
            self.step_intro[key] = intro
        layout.addWidget(self.step_stack, 1)
        self.step_rail.set_current("curves")
        return panel

    def _series_curves_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        row = QHBoxLayout()
        row.addWidget(QLabel("Files", page))
        self.pattern_edit = QLineEdit("*_fit_input.dat", page)
        self.pattern_edit.setObjectName("fitSeriesPattern")
        self.pattern_edit.setToolTip("Which files of the folder are curves (* stands for any text), or detector frames "
                                     "(*.cbf, *.tif, *.edf, *.nxs …): each frame is then cut as Analyze cuts it")
        row.addWidget(self.pattern_edit, 1)
        layout.addLayout(row)
        # Detector frames: how they are cut (Analyze's set-up when they were listed) and taking it again.
        self.frames_card, self.frames_label = info_card(page)
        self.frames_card.setObjectName("fitSeriesFramesCard")
        self.frames_label.setObjectName("fitSeriesFramesSetup")
        self.frames_card.hide()
        layout.addWidget(self.frames_card)
        self.take_setup_button = QPushButton("Take Analyze's Set-up", page)
        self.take_setup_button.setObjectName("fitSeriesTakeSetup")
        self.take_setup_button.setToolTip(
            "Cut the frames with Analyze's set-up as it is now (geometry, masks and corrections, the cut, Sum N, the "
            "halves sent to Fitting). Set it up on one frame of the series in Analyze first.")
        self.take_setup_button.hide()
        layout.addWidget(self.take_setup_button, 0, Qt.AlignLeft)
        self.subfolders_check = QCheckBox("Also in subfolders", page)
        self.subfolders_check.setObjectName("fitSeriesSubfolders")
        self.watch_check = QCheckBox("Watch for new curves", page)
        self.watch_check.setObjectName("fitSeriesWatch")
        self.watch_check.setToolTip(
            "While the series runs, fit curves that appear in the folder (e.g. written by Analyze during a "
            "measurement). Can be switched while the series runs."
        )
        which = FlowLayout(spacing=14)  # side by side where there is room: the list of frames keeps the height
        which.addWidget(self.subfolders_check)
        which.addWidget(self.watch_check)
        layout.addLayout(which)
        frames = QHBoxLayout()
        self.first_spin = QSpinBox(page)
        self.last_spin = QSpinBox(page)
        self.every_spin = QSpinBox(page)
        for spin, name, tip in ((self.first_spin, "fitSeriesFirst", "First frame to fit"),
                                (self.last_spin, "fitSeriesLast", "Last frame to fit"),
                                (self.every_spin, "fitSeriesEvery", "Fit every n-th frame (a quick look at a long series)")):
            spin.setObjectName(name)
            spin.setRange(1, 1)  # the page sets the range once the curves are listed
            spin.setToolTip(tip)
            spin.setMinimumWidth(56)
            spin.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)  # not as wide as the largest number
        every = QLabel("Every", page)
        every.setToolTip(self.every_spin.toolTip())
        frames.addWidget(QLabel("Frames", page))
        frames.addWidget(self.first_spin, 1)
        frames.addWidget(QLabel("–", page))
        frames.addWidget(self.last_spin, 1)
        frames.addSpacing(6)
        frames.addWidget(every)
        frames.addWidget(self.every_spin, 1)
        layout.addLayout(frames)
        self.units_note = muted("", page)
        self.units_note.setObjectName("fitSeriesUnitsNote")
        self.units_note.hide()  # shown once curves are listed: the unit of q each is read in, and why
        layout.addWidget(self.units_note)
        halves = QHBoxLayout()
        self.side_label = QLabel("Halves of the cut", page)
        self.side_combo = QComboBox(page)  # filled by the page (``single/series_halves.py``)
        self.side_combo.setObjectName("fitSeriesHalves")
        self.side_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.side_combo.setMinimumContentsLength(12)
        halves.addWidget(self.side_label)
        halves.addWidget(self.side_combo, 1)
        layout.addLayout(halves)
        self.halves_note = muted("", page)
        self.halves_note.setObjectName("fitSeriesHalvesNote")
        self.halves_note.hide()  # shown when there is something to say: where the choice comes from
        layout.addWidget(self.halves_note)
        self.stages_label = muted("", page)
        self.stages_label.setObjectName("fitSeriesStages")
        layout.addWidget(self.stages_label)
        self.skip_odd_check = QCheckBox("Leave out the odd frames", page)
        self.skip_odd_check.setObjectName("fitSeriesSkipOdd")
        self.skip_odd_check.setChecked(True)
        self.skip_odd_check.setToolTip(
            "Frames that match neither the frames before nor after them (a detector glitch, a shutter) are not fitted")
        self.skip_odd_check.hide()  # shown once odd frames are found
        layout.addWidget(self.skip_odd_check)
        self.frame_list = QListWidget(page)
        self.frame_list.setObjectName("fitSeriesFrames")
        self.frame_list.setMinimumHeight(150)
        self.frame_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # a long line wraps: nothing is cut
        self.frame_list.setTextElideMode(Qt.ElideNone)
        self.frame_list.setWordWrap(True)
        self.frame_list.setItemDelegate(WrappedLines(self.frame_list))
        self.frame_list.setResizeMode(QListView.Adjust)
        self.frame_list.setToolTip("Select a frame to see it and its fit on the right.")  # (the first one is shown)
        layout.addWidget(self.frame_list, 1)

    def _series_start_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        self.model_card, self.model_summary = info_card(page)
        self.model_card.setObjectName("fitSeriesModelCard")
        layout.addWidget(self.model_card)
        self.setup_note = QLabel("", page)  # the model was never set up: said before Start
        self.setup_note.setObjectName("fitSeriesSetupNote")
        self.setup_note.setProperty("gimapRole", "warning")
        self.setup_note.setWordWrap(True)
        self.setup_note.hide()
        layout.addWidget(self.setup_note)
        self.edit_model_button = QPushButton("Edit in Single Analysis", page)
        self.edit_model_button.setObjectName("fitSeriesEditModel")
        self.edit_model_button.setToolTip(
            "The series uses the model, fitting range and left-out points of Single analysis: set them there on "
            "one representative curve"
        )
        layout.addWidget(self.edit_model_button, 0, Qt.AlignLeft)
        title = QLabel("Each frame starts from", page)
        title.setProperty("gimapRole", "strong")
        layout.addWidget(title)
        self.start_group = QButtonGroup(page)
        self.start_previous = QRadioButton("The previous frame's result", page)
        self.start_previous.setObjectName("fitSeriesStartPrevious")
        self.start_previous.setToolTip("Follows a changing sample smoothly; a frame that does not converge restarts from the model")
        self.start_same = QRadioButton("The model in Single analysis", page)
        self.start_same.setObjectName("fitSeriesStartSame")
        self.start_same.setToolTip("Every frame independent of the others")
        self.start_stages = QRadioButton("The previous result; the Single model at each new stage", page)
        self.start_stages.setObjectName("fitSeriesStartStages")
        self.start_stages.setToolTip(
            "Follows the sample within a stage, and starts afresh where the curves change course (Curves step)")
        self.start_chain = QRadioButton("Previous result, Predict at chain breaks", page)
        self.start_chain.setObjectName("fitSeriesStartChain")
        self.start_chain.setToolTip(
            "Retry with Predict after a failed or unconverged fit or at the start of a new stage. Also retry if χ²ᵣ is "
            "above 2 and exceeds 3× its value at either the previous frame in this pass or the last chain start. "
            "Keep the better fit.")
        for index, button in enumerate((self.start_previous, self.start_same, self.start_stages, self.start_chain)):
            self.start_group.addButton(button, index)
            layout.addWidget(button)
        self.start_previous.setChecked(True)
        self.backward_check = QCheckBox("Refine again in a backward pass", page)
        self.backward_check.setObjectName("fitSeriesBackward")
        self.backward_check.setToolTip(
            "Once every frame is done, from the last but one to the first, each frame is refined from the result of the "
            "frame after it; the better of its two fits is kept (its row says “backward”)")
        layout.addWidget(self.backward_check)
        method_title = QLabel("Method", page)
        method_title.setProperty("gimapRole", "strong")
        layout.addWidget(method_title)
        self.method_group = QButtonGroup(page)
        self.method_local = QRadioButton("Refine (fast)", page)
        self.method_local.setObjectName("fitSeriesRefine")
        self.method_local.setToolTip("Least squares from the start of each frame")
        self.method_global = QRadioButton("Search the ranges, then refine (slow)", page)
        self.method_global.setObjectName("fitSeriesSearch")
        self.method_global.setToolTip("For frames that change a lot from one to the next")
        self.method_predict = QRadioButton("Predict each frame", page)
        self.method_predict.setObjectName("fitSeriesPredictPosterior")
        self.method_predict.setToolTip("Predict solutions for each frame using the particles in Single analysis.")
        for index, button in enumerate((self.method_local, self.method_global, self.method_predict)):
            self.method_group.addButton(button, index)
            layout.addWidget(button)
        self.method_local.setChecked(True)
        self.follow_check = QCheckBox("Prefer the solution that continues the previous frame", page)
        self.follow_check.setObjectName("fitSeriesFollow")
        self.follow_check.setToolTip("Keep the nearest solution with at least 20% of the largest probability.")
        self.follow_check.setChecked(True)
        self.follow_check.setContentsMargins(22, 0, 0, 0)
        layout.addWidget(self.follow_check)
        self.smooth_check = QCheckBox("Smooth across frames (hidden Markov model)", page)
        self.smooth_check.setContentsMargins(22, 0, 0, 0)
        self.smooth_check.setToolTip("Use all frames to choose the most probable sequence of Predict solutions.")
        layout.addWidget(self.smooth_check)
        self.scale_row = QWidget(page)
        scale = QHBoxLayout(self.scale_row)
        scale.setContentsMargins(22, 0, 0, 0)
        scale.addWidget(QLabel("Log step per frame (s)", self.scale_row))
        self.smooth_scale = QDoubleSpinBox(self.scale_row)
        self.smooth_scale.setDecimals(3)
        self.smooth_scale.setRange(0.001, 1000.0)
        self.smooth_scale.setSingleStep(0.01)
        self.smooth_scale.setValue(0.1)
        self.smooth_scale.setToolTip("A log step of 0.1 allows about 10% change per frame in one coordinate.")
        scale.addWidget(self.smooth_scale)
        scale.addStretch(1)
        layout.addWidget(self.scale_row)
        layout.addStretch(1)

    def _series_results_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        self.results_card, self.results_summary = info_card(page)
        self.results_card.setObjectName("fitSeriesResultsCard")
        self.results_card.hide()  # shown once a series was started (the rail says “After Start” until then)
        layout.addWidget(self.results_card)
        self.result_actions = QWidget(page)
        actions = FlowLayout(self.result_actions, spacing=6)
        self.quick_table_button = QPushButton("Save Table…", self.result_actions)
        self.quick_trend_button = QPushButton("Save Trend…", self.result_actions)
        self.review_frame_button = QPushButton(self.result_actions)
        for button in (self.quick_table_button, self.quick_trend_button, self.review_frame_button):
            actions.addWidget(button)
        self.result_actions.hide()
        layout.addWidget(self.result_actions)
        self.results_table = read_only_table(("#", "χ²ᵣ", "parameter"), page, "fitSeriesTable",
                                             QAbstractItemView.ExtendedSelection)  # rows to copy; the current one is shown
        self.results_table.setProperty("gimapDataHeaders", True)  # parameter names with units
        self.results_table.setMinimumHeight(200)
        self.results_table.setToolTip(RESULTS_TIP)
        # Columns as wide as their text, set by the page when rows arrive: a header that sizes itself to the
        # contents measures every cell again at each new cell (minutes for a few hundred frames).
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(False)
        self.results_table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.results_table.setWordWrap(False)
        layout.addWidget(self.results_table, 1)
        self.selection_summary = muted("", page)
        self.selection_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.selection_summary.hide()
        layout.addWidget(self.selection_summary)
        log = AdvancedSection("Run Log", "", page)
        self.log_view = QPlainTextEdit(log)
        self.log_view.setObjectName("fitSeriesLog")
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(120)
        log.add_widget(self.log_view)
        layout.addWidget(log)

    # -- plots ------------------------------------------------------------------------------

    def _plots_panel(self, parent: QWidget) -> QFrame:
        panel = QFrame(parent)
        panel.setObjectName("fitPlotPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        self.frame_plot = CurvePlot("", panel, log_y=True, log_x=False)
        self.frame_plot.setObjectName("fitSeriesFramePlot")
        self.frame_plot.set_labels("|q| (nm⁻¹)", "Intensity")
        self.frame_plot.set_empty_text(FRAME_EMPTY)
        self.frame_plot.x_window.setMovable(False)  # the fitting range is shown here, set in Single analysis
        self.to_single_button = QPushButton("Open Frame in Single Analysis", self.frame_plot)
        self.to_single_button.setObjectName("fitSeriesToSingle")
        self.to_single_button.setToolTip(
            "Open the selected curve and its fitted model in Single analysis; that model is then the one the next "
            "Start begins from (Undo there brings the previous one back)")
        self.to_single_button.hide()
        self.frame_plot.layout().addWidget(self.to_single_button, 0, Qt.AlignLeft)
        self.frame_note = QLabel("", panel)  # what the frame is fitted on, or why it cannot be
        self.frame_note.setObjectName("fitSeriesFrameNote")
        self.frame_note.setProperty("gimapRole", "muted")
        self.frame_note.setWordWrap(True)  # a narrow plot: a second line, nothing cut
        self.frame_note.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.frame_note)
        self.trend_plot = CurvePlot("", panel, log_y=False, log_x=None)
        self.trend_plot.setObjectName("fitSeriesTrendPlot")
        self.trend_plot.set_labels("frame", "")
        self.trend_plot.set_empty_text(TREND_EMPTY)
        self.trend_plot.log_check.setText("Log scale")  # of a value or χ²ᵣ, not of an intensity
        self.trend_plot.log_check.setToolTip("Logarithmic axis of the value")
        self.trend_combo = QComboBox(self.trend_plot)
        self.trend_combo.setObjectName("fitSeriesTrendParameter")
        self.trend_combo.setToolTip("Which parameter to follow through the series")
        self.trend_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.trend_plot.header_layout.insertWidget(0, self.trend_combo)
        self.trend_axis_combo = QComboBox(self.trend_plot)
        self.trend_axis_combo.setObjectName("fitSeriesTrendAxis")
        self.trend_axis_combo.addItem("Frame", "frame")
        self.trend_axis_combo.addItem("Time", "time")  # in s, or min for a long run: the axis says which
        self.trend_axis_combo.setToolTip("Draw the trend against the frame, or against the time since the first fitted "
                                         "frame (when the curves say when their frames were measured)")
        self.trend_axis_combo.hide()  # shown once the curves carry a time
        self.trend_plot.header_layout.insertWidget(1, self.trend_axis_combo)
        self.least_squares_check = QCheckBox("Least squares", self.trend_plot)
        self.least_squares_check.setToolTip("Overlay the chosen Predict solution’s least-squares values as small open symbols.")
        self.least_squares_check.hide()
        self.trend_plot.header_layout.insertWidget(2, self.least_squares_check)
        # A splitter, not a box: a plot whose title has gone onto its own row (a narrow panel) asks a box for
        # the height it happens to have and then never gives it back — the trend ends as a strip under it.
        self.plot_splitter = QSplitter(Qt.Vertical, panel)
        self.plot_splitter.setObjectName("fitSeriesPlotSplitter")
        self.plot_splitter.setHandleWidth(8)
        self.plot_splitter.setChildrenCollapsible(False)
        self.plot_splitter.addWidget(self.frame_plot)
        self.plot_splitter.addWidget(self.trend_plot)
        self.plot_splitter.setStretchFactor(0, 3)
        self.plot_splitter.setStretchFactor(1, 2)
        self.plot_splitter.setSizes([360, 240])
        layout.addWidget(self.plot_splitter, 1)
        return panel


__all__ = ["FOLDER_HINT", "FRAME_EMPTY", "FitSeriesView", "NO_FOLDER", "RESULTS_TIP", "RESULTS_WIDTH", "SERIES_STEPS",
           "TREND_EMPTY"]
