"""Static layout of the Series tab: every frame's curve as one image, and two linked cuts of it.

The map (frames down, x across) is a detector view, so the colour scale, log and levels
are adjusted the same way as on the image. A horizontal band picks a frame (its curve is
drawn below), a vertical band a q window (its intensity against frame is drawn below);
both can be dragged. Behaviour lives in ``bindings/series.py``.

The tab stays narrow (about 380 px), so a map does not squeeze the image beside it: the controls take three
rows (the buttons wrap further), and the two plots under the map always stand one above the other, each
using the full panel width. The map's picture and the plots keep a least height; in a window too short
for them (a laptop screen) the tab scrolls instead of squeezing them to strips (``SeriesScroll``).

Every line above the map counts in such a window. What the map is (``series_title_label``) and the stages
stand above it; the how-to sentence takes one line while a map is shown (``HintLabel``); what is read or set
now and then is folded below the plots, where opening it moves neither the map nor the plots: the options of
a series run (``series_options``) and what changes between the stages. “Wide” gives the tab the room of the
image beside it; both curves grow across that width while keeping their vertical order.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components import AdvancedSection, CurvePlot, DetectorView, EmptyState, FlowLayout

from src.gimap.app.presentation.components.spin_input import NumberEdit

from ..frames_model import MAX_SUM
from .series_widgets import FrameSpin, HintLabel, SeriesScroll, ShrinkingCombo, SideBySide, Snug, StackedPlots
from .series_fit_view import SeriesFitView

TRACE_ITEMS = (
    ("Mean intensity", "intensity"),
    ("Peak position", "position"),
    ("Peak spacing d (Å)", "spacing"),
    ("Spacing change Δd/d₀ (%)", "strain"),
    ("Peak width (2.355 σ)", "fwhm"),
    ("Peak area", "area"),
    ("Peak height", "height"),
    ("Ratio of two peak areas (A / B)", "ratio"),
    ("Change along the series", "change"),
    ("χ² to the frame before (timeline)", "neighbour"),
    ("χ² to the reference frame (timeline)", "reference"),
)
CHANGE_EMPTY = "Change along the series: once the stages are found"
"""The trace plot as “Change along the series” before the stages are found."""
CHANGE_FEW = "Change along the series: needs a map of five frames or more"
"""… and with a map of fewer frames than stages are looked for in."""
VIEW_ITEMS = (("±", "both"), ("+", "positive"), ("−", "negative"), ("|x|", "folded"), ("mean", "mean"))
"""The halves of a signed cut the map stacks (``domain/series_map.VIEWS``), as ``CurvePlot`` writes them."""
VIEW_TIPS = (
    "Both halves, on the signed axis (as measured)",
    "Only the half with x > 0",
    "Only the half with x < 0, on |x|",
    "Both halves on |x|: every measured point of the two",
    "The mean of both halves on |x|; where one half has no points (a detector gap), the other half alone",
)
AXIS_ITEMS = (("Frame number", "frame"), ("Time (s)", "time"))
"""What the frame axis of the map and the traces count in."""
STAGES_RANGE_ITEMS = (("The whole x axis", "all"), ("The x range shown in the map", "shown"))
EACH_CUT_TEXT = "Find the cut again in every frame"
EACH_CUT_TIP = (
    "Off (the usual way): every frame of a Series map, a Batch Export and a watched folder is cut where the frame "
    "on screen is — the Yoneda rows of a GISAXS frame, the ring of I(χ) of a GIWAXS frame — so a row differs from "
    "the next by the sample, not by where it was cut. On: the cut is found in each frame anew."
)
CHANGE_TITLE = "Change along the series"
"""The trace plot's short title as “Change along the series”; the share of the change is in its y label."""
TRACE_LEGEND_OFFSET = (-10, -10)
PIN_TIP = ("Keep this frame's curve on the plot beside the frame picked, to compare up to 8 frames; click again to "
           "unpin. The arrow: pin every frame of a short map, unpin all, offset the curves")
OFFSET_TIP = ("Shift each curve above the one before: × 10 on a log intensity axis, by the largest span of a curve on a "
              "linear one; the names say by how much. Exported tables keep the measured values")
ORIENTATION_TIP = ("Hermans f and the relative crystallinity (rDoC) of the ring in every frame, with their errors: "
                   "Batch Export with Fitting ▸ Orientation of the I(χ) ring chosen. The ring: the purple band over I(q)")
TRACE_COMBO_CHARACTERS = 6
"""The least width of the trace combo, in characters, so the header remains usable in a narrow panel."""
SERIES_CONTROLS_WIDTH = 380
"""The Series controls need no more than this (px), so a map does not squeeze the image beside it."""
SERIES_MAP_HEIGHT = 170
"""The least height (px) of the map's picture (the image with its axes, under the toolbar): about 110 px of
image. In a window too short for it the tab scrolls instead of squeezing the map to a strip."""
SERIES_PLOTS_HEIGHT = (180, 200)
"""The legacy responsive-pair heights; Series uses the second value for each vertically stacked plot.
The picture and curves keep readable heights and scroll when the window is shorter."""
SERIES_EMPTY_TITLE = "One frame"
SERIES_EMPTY_TEXT = "Several frames needed: list more files, open a folder or a multi-frame NeXus file."
SERIES_WAITING_TITLE = "No map yet"
SERIES_WAITING_TEXT = (
    "The map shows the chosen curve of every frame as intensity against frame and q. A Batch Export fills it "
    "as it goes."
)
"""The card of the Series tab while several frames are listed and no map is built (``bindings/series.py``)."""
SERIES_EMPTY_ACTION = "Open Folder…"
SERIES_WAITING_ACTION = "Build Map"
"""What the card offers: the frames of a folder while one frame is listed, the map once several are."""
SECTION_MARGINS = (8, 3, 8, 3)
"""The folded sections of the tab are slim: every line above the fold counts."""


class SeriesView(SeriesFitView):
    """Adds the Series tab widgets to ``host`` (a vertical layout on ``parent``)."""

    def setup_series_panel(self, parent: QWidget, host: QVBoxLayout) -> None:
        # Two rows, so the panel stays narrow (``SERIES_CONTROLS_WIDTH``): what the map stacks, then what to do
        # with it (the buttons wrap onto a further line when the panel is narrower still).
        self.series_controls = QWidget(parent)
        self.series_controls.setObjectName("analyzeSeriesControls")
        rows = QVBoxLayout(self.series_controls)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(6)
        controls = QHBoxLayout()
        controls.setSpacing(6)
        actions = FlowLayout(spacing=6)
        rows.addLayout(controls)
        rows.addLayout(actions)
        caption = QLabel("Curve", parent)
        caption.setProperty("gimapRole", "muted")
        self.series_curve_combo = QComboBox(parent)
        self.series_curve_combo.setObjectName("analyzeSeriesCurve")
        self.series_curve_combo.setToolTip("Which curve of every frame the map stacks")
        # As wide as the row allows, at least 12 characters; the list shows the names whole (``bindings/series.py``).
        self.series_curve_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.series_curve_combo.setMinimumContentsLength(12)
        self.series_build_button = QPushButton("Build Map", parent)
        self.series_build_button.setObjectName("analyzeSeriesBuild")
        self.series_build_button.setProperty("gimapRole", "primary")
        self.series_build_button.setToolTip(
            "Reduce every listed frame (or group of summed frames) with the current settings and stack the curve"
        )
        self.series_export_button = QToolButton(parent)
        self.series_export_button.setObjectName("analyzeSeriesExport")
        self.series_export_button.setText("Export")
        self.series_export_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.series_export_button)
        self.series_export_csv_action = menu.addAction("Map as CSV Table…")
        self.series_export_figure_action = menu.addAction("Map as Figure…")
        self.series_export_stages_action = menu.addAction("Stages as Table…")
        self.series_export_stages_action.setToolTip(
            "CSV: every frame's stage, whether it is odd and why, and its place along the main changes; a JSON record next to it")
        menu.addSeparator()
        self.series_export_profile_action = menu.addAction("Selected Frame's Curve as Figure…")
        self.series_export_profile_data_action = menu.addAction("Selected Frame's Curve as Table…")
        self.series_export_qmaps_action = menu.addAction("Shown Frames as q Maps…")
        self.series_export_qmaps_action.setToolTip(
            "The q maps of the frames on the plot (pinned and picked) side by side, on one colour scale: the q-map "
            "limits on screen when Levels is not on Auto, else 1–99.7 % of every panel's intensities together")
        self.series_export_qmaps_action.setVisible(False)  # with frames pinned and a q map
        self.series_export_trace_action = menu.addAction("Trace as Figure…")
        self.series_export_trace_data_action = menu.addAction("Trace as Table…")
        self.series_export_trace_data_action.setToolTip("CSV: the value of the trace plot for every frame")
        self.series_export_map_trace_action = menu.addAction("Map and Trace as Figure…")
        self.series_export_map_trace_action.setToolTip(
            "One figure for a paper: the run along x (frame, time or a logged quantity that only rises or falls), the "
            "map's axis up, and the trace below on the same x; events as dashed lines, pauses of the run left blank")
        self.series_export_track_action = menu.addAction("Peak in the Window as Table…")
        menu.addSeparator()
        self.series_export_store_action = menu.addAction("Save Results Database…")
        self.series_export_store_action.setToolTip(
            "Every frame's curve, with its frame, file, time and the settings of the map, into a results database "
            "(gimap_series.sqlite): Compare reads it, and a watch can add to it")
        self.series_export_timeline_action = menu.addAction("Timeline as Table…")
        self.series_export_timeline_action.setToolTip(
            "CSV: every frame's χ² to the frame before and to the reference frame, the jumps, its stage and whether "
            "it is odd; a JSON record next to it")
        self.series_export_track_action.setToolTip(
            "CSV: frame, file, and the peak in the x window — centroid position, moment width (2.355 σ), area and height")
        self.series_export_button.setMenu(menu)
        self.series_export_button.setToolTip("Save the map, a frame's curve, a trace or the peak table (once a map is built)")
        self.series_export_button.hide()  # shown once there is a map to export
        self.series_step_spin = QSpinBox(parent)
        self.series_step_spin.setObjectName("analyzeSeriesStep")
        self.series_step_spin.setRange(1, 1000)
        self.series_step_spin.setPrefix("Keep 1 in ")
        self.series_step_spin.setSpecialValueText("Keep all")
        self.series_step_spin.setKeyboardTracking(False)
        self.series_step_spin.setToolTip(
            "Sample after summing. Keep 1 in 2 takes groups 1, 3, 5… Set 1 to keep all groups."
        )
        self.series_sum_spin = QSpinBox(parent)
        self.series_sum_spin.setObjectName("analyzeSeriesSum")
        self.series_sum_spin.setRange(1, MAX_SUM)
        self.series_sum_spin.setKeyboardTracking(False)
        self.series_sum_spin.setSpecialValueText("Sum 1 frame")
        self.series_sum_spin.setPrefix("Sum ")
        self.series_sum_spin.setSuffix(" frames")
        self.series_sum_spin.setToolTip(
            "Add consecutive frames before sampling. This also sets Sum in Data and Batch Export."
        )
        controls.addWidget(caption)
        controls.addWidget(self.series_curve_combo, 1)
        grouping = QHBoxLayout()
        grouping.setSpacing(6)
        grouping.addWidget(self.series_sum_spin, 1)
        grouping.addWidget(self.series_step_spin, 1)
        rows.insertLayout(1, grouping)
        self.series_sampling_note = HintLabel(parent)
        self.series_sampling_note.setProperty("gimapRole", "warning")
        self.series_sampling_note.hide()
        rows.insertWidget(2, self.series_sampling_note)
        self.series_batch_button = QPushButton("Batch Export…", parent)
        self.series_batch_button.setObjectName("analyzeSeriesBatch")
        self.series_batch_button.setToolTip(
            "Every frame's curves to a folder: a table per curve with every frame as a column, and per-frame files"
        )
        actions.addWidget(self.series_build_button)
        actions.addWidget(self.series_export_button)
        self.series_compare_button = QPushButton("Send to Compare", parent)
        self.series_compare_button.setObjectName("analyzeSeriesCompare")
        self.series_compare_button.setToolTip(
            "Add this series (every frame's curve) to Compare, to set it beside other samples or series")
        self.series_compare_button.hide()  # shown once there is a map
        actions.addWidget(self.series_compare_button)
        actions.addWidget(self.series_batch_button)
        self.series_orientation_button = QPushButton("Orientation…", parent)  # (a Batch Export with the ring's fit)
        self.series_orientation_button.setObjectName("analyzeSeriesOrientation")
        self.series_orientation_button.setToolTip(ORIENTATION_TIP)
        self.series_orientation_button.hide()  # shown on an I(q) or I(χ) map of GIWAXS frames
        actions.addWidget(self.series_orientation_button)
        self.series_wide_button = QToolButton(parent)
        self.series_wide_button.setObjectName("analyzeSeriesWide")
        self.series_wide_button.setText("Wide")
        self.series_wide_button.setCheckable(True)
        self.series_wide_button.setToolTip(
            "More room for this tab: the image beside it shrinks to its least width. The map and the plots below "
            "it fill the tab width and stay vertically stacked. Click again for the image.")
        self.series_wide_button.hide()  # shown once there is a map
        self.series_controls.hide()  # shown once several frames are listed
        host.addWidget(self.series_controls)
        self.series_info_label = HintLabel(parent)
        self.series_info_label.setObjectName("analyzeSeriesInfo")
        self.series_info_label.setProperty("gimapRole", "muted")
        # The halves of a signed cut the map stacks (shown for a signed cut only), beside the sentence.
        self.series_view_combo = QComboBox(parent)
        self.series_view_combo.setObjectName("analyzeSeriesHalves")
        for (text, key), tip in zip(VIEW_ITEMS, VIEW_TIPS):
            self.series_view_combo.addItem(text, key)
            self.series_view_combo.setItemData(self.series_view_combo.count() - 1, tip, Qt.ToolTipRole)
        self.series_view_combo.setToolTip(
            "The halves of the signed cut this map stacks: ± both as measured, + or − one half, |x| both on |x|, or "
            "their mean. The stages, the traces and the exports follow it.")
        self.series_view_combo.hide()
        # The incidence angle the map holds, when its frames were measured at several (``bindings/series_mixed.py``).
        self.series_angle_combo = QComboBox(parent)
        self.series_angle_combo.setObjectName("analyzeSeriesIncidence")
        self.series_angle_combo.setToolTip(
            "The incidence angle αi this map holds. Frames measured at other angles are cut at the same detector "
            "rows, which is another exit angle there: each angle has its own map, or choose all angles.")
        self.series_angle_combo.hide()
        info = QHBoxLayout()  # the sentence, and — beside its one line while a map is shown — αi, halves and “Wide”
        info.setSpacing(6)
        info.addWidget(self.series_info_label, 1)
        info.addWidget(self.series_angle_combo, 0, Qt.AlignTop)
        info.addWidget(self.series_view_combo, 0, Qt.AlignTop)
        info.addWidget(self.series_wide_button, 0, Qt.AlignTop)
        host.addLayout(info)
        # What the map shown is: its curve and halves, its frames, the cut of the series (``bindings/series_display.py``).
        self.series_title_label = QLabel("", parent)
        self.series_title_label.setObjectName("analyzeSeriesTitle")
        self.series_title_label.setWordWrap(True)
        self.series_title_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.series_title_label.hide()
        host.addWidget(self.series_title_label)
        self.series_stale_label = QLabel("", parent)  # the map was built with another curve or other settings
        self.series_stale_label.setObjectName("analyzeSeriesStale")
        self.series_stale_label.setProperty("gimapRole", "warning")
        self.series_stale_label.setWordWrap(True)
        self.series_stale_label.hide()
        host.addWidget(self.series_stale_label)
        self.series_exposure_label = QLabel("", parent)  # rows of different exposure times, not divided by them
        self.series_exposure_label.setObjectName("analyzeSeriesExposure")
        self.series_exposure_label.setProperty("gimapRole", "warning")
        self.series_exposure_label.setWordWrap(True)
        self.series_exposure_label.setTextFormat(Qt.RichText)
        self.series_exposure_label.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.series_exposure_label.hide()
        host.addWidget(self.series_exposure_label)
        self.series_scan_label = QLabel("", parent)  # frames at three or more αi: a link to plot against αi
        self.series_scan_label.setObjectName("analyzeSeriesAngleScan")
        self.series_scan_label.setProperty("gimapRole", "info")
        self.series_scan_label.setWordWrap(True)
        self.series_scan_label.setTextFormat(Qt.RichText)
        self.series_scan_label.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.series_scan_label.hide()
        host.addWidget(self.series_scan_label)
        self.series_preview_label = QLabel("", parent)  # a long run built as a preview: a link to every frame
        self.series_preview_label.setObjectName("analyzeSeriesPreview")
        self.series_preview_label.setProperty("gimapRole", "info")
        self.series_preview_label.setWordWrap(True)
        self.series_preview_label.setTextFormat(Qt.RichText)
        self.series_preview_label.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.series_preview_label.hide()
        host.addWidget(self.series_preview_label)
        self.series_range_label = QLabel("", parent)  # the frames in view, or the part of the list: links on
        self.series_range_label.setObjectName("analyzeSeriesRange")
        self.series_range_label.setProperty("gimapRole", "info")
        self.series_range_label.setWordWrap(True)
        self.series_range_label.setTextFormat(Qt.RichText)
        self.series_range_label.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.series_range_label.hide()
        host.addWidget(self.series_range_label)
        self._setup_stages(parent, host)
        self.series_empty = EmptyState(SERIES_EMPTY_TITLE, SERIES_EMPTY_TEXT, parent, action_text=SERIES_EMPTY_ACTION)
        host.addWidget(self.series_empty)
        self.series_selection = QWidget(parent)
        selection = QHBoxLayout(self.series_selection)
        selection.setContentsMargins(0, 0, 0, 0)
        self.series_frame_caption = QLabel(self.series_selection)  # “Map frame” [5] “· Image frame 1”
        selection.addWidget(self.series_frame_caption)
        self.series_frame_spin = FrameSpin(self.series_selection)
        self.series_frame_spin.setObjectName("analyzeSeriesFrame")
        self.series_frame_spin.setToolTip(
            "The frame picked on the map, by its number: type one and press Enter, or step with the arrows or Up/Down")
        selection.addWidget(self.series_frame_spin)
        self.series_selection_label = QLabel(self.series_selection)
        self.series_selection_label.setWordWrap(True)
        selection.addWidget(self.series_selection_label, 1)
        self.series_open_button = QPushButton("Open selection", self.series_selection)
        self.series_open_button.setObjectName("analyzeSeriesOpen")
        self.series_open_button.setToolTip("Show this frame in Analyze (its image and all its curves)")
        selection.addWidget(self.series_open_button)
        self.series_selection.hide()
        host.addWidget(self.series_selection)
        self.series_map_view = DetectorView(parent, single_click=True)
        self.series_map_view.setObjectName("analyzeSeriesMap")
        self.series_map_view.set_aspect_locked(False)
        # The picture keeps its height whatever the toolbar above it needs (two or three lines in a narrow
        # panel); a tab too short for it scrolls (``SeriesScroll``).
        self.series_map_view.graphics.setMinimumHeight(SERIES_MAP_HEIGHT)
        self.series_map_view.hide()
        # … and asks for no more than that as its least, however tall it last was (``Snug``).
        view = self.series_map_view
        host.addWidget(Snug(view, parent, lambda width: view.layout().minimumHeightForWidth(width)), 3)
        self.series_profile_plot = CurvePlot("", parent)
        self.series_profile_plot.setObjectName("analyzeSeriesProfile")
        self.series_pin_button = QToolButton(parent)
        self.series_pin_button.setObjectName("analyzeSeriesPin")
        self.series_pin_button.setText("Pin")
        self.series_pin_button.setCheckable(True)
        self.series_pin_button.setPopupMode(QToolButton.MenuButtonPopup)
        self.series_pin_button.setToolTip(PIN_TIP)
        pins = QMenu(self.series_pin_button)
        pins.setToolTipsVisible(True)  # (why an entry is greyed out)
        self.series_pin_all_action = pins.addAction("Pin Every Frame")
        self.series_unpin_action = pins.addAction("Unpin All")
        pins.addSeparator()
        self.series_offset_action = pins.addAction("Offset Curves")
        self.series_offset_action.setCheckable(True)
        self.series_offset_action.setToolTip(OFFSET_TIP)
        self.series_pin_button.setMenu(pins)
        header = self.series_profile_plot.header_layout
        header.insertWidget(max(0, header.indexOf(self.series_profile_plot.zoom_button)), self.series_pin_button)
        self.series_trace_plot = CurvePlot("", parent, log_y=False)
        self.series_trace_plot.setObjectName("analyzeSeriesTrace")
        self.series_trace_plot.log_check.setText("Log y")  # (a position, a width or a ratio: not always an intensity)
        self.series_trace_plot.set_empty_text(CHANGE_EMPTY)  # only that kind: ``bindings/series.py`` clears it else
        # Bottom right: the traces (the change of every stage) rise to the top right, under a legend there.
        self.series_trace_plot.legend.setOffset(TRACE_LEGEND_OFFSET)
        self.series_trace_plot.auto_legend = False
        # Whole when there is room, narrower when the plots would otherwise stand one above the other.
        self.series_trace_combo = ShrinkingCombo(parent, least_characters=TRACE_COMBO_CHARACTERS)
        self.series_trace_combo.setObjectName("analyzeSeriesTraceKind")
        for text, key in TRACE_ITEMS:
            self.series_trace_combo.addItem(text, key)
        popup = self.series_trace_combo.view()  # narrower than an item: its list still shows them whole
        popup.setMinimumWidth(popup.sizeHintForColumn(0) + 2 * popup.frameWidth() + 24)
        self.series_trace_combo.setToolTip(
            "In the x window of the vertical band, for every frame: the mean intensity, or the peak found there "
            "above a straight background — its centroid, its moment width (2.355 × the standard deviation inside "
            "the window: the FWHM of a Gaussian peak, larger for a wider window), its area (smaller than a fitted "
            "one: the window cuts the tails) and its height. "
            "These carry no uncertainty; a fitted position, FWHM and area with their errors: Fit Peak…. "
            "Ratio of two peak areas: the area in the cyan window over the one in the pink window B, with its error "
            "from the noise of each frame (frames at several incidence angles: which peak lies nearer the surface)."
        )
        self.series_trace_plot.header_layout.insertWidget(0, self.series_trace_combo)
        # The window buttons under the header, on a row that wraps: whole in a narrow panel and in any language.
        self.series_trace_buttons = QWidget(self.series_trace_plot)
        buttons = FlowLayout(self.series_trace_buttons, spacing=6)
        column = self.series_trace_plot.layout()
        below_header = next(index for index in range(column.count())
                            if column.itemAt(index).layout() is self.series_trace_plot.header_layout) + 1
        column.insertWidget(below_header, self.series_trace_buttons)
        self.series_peak_window_button = QPushButton("Window…", parent)
        self.series_peak_window_button.setToolTip("Set both edges of the window for all frames (the cyan band on the map)")
        self.series_peak_window_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)  # whole, in any language
        self.series_peak_window_button.hide()
        buttons.addWidget(self.series_peak_window_button)
        self.series_fit_peak_button = QPushButton("Fit Peak…", parent)
        self.series_fit_peak_button.setObjectName("analyzeSeriesFitPeak")
        self.series_fit_peak_button.setToolTip(
            "The peak in the cyan window fitted in every frame (Batch Export ▸ Fitting ▸ Peaks in a window): its "
            "position, d, Δd/d₀ and FWHM with their errors")
        self.series_fit_peak_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.series_fit_peak_button.hide()
        buttons.addWidget(self.series_fit_peak_button)
        self.series_window_b_button = QPushButton("Window B…", parent)
        self.series_window_b_button.setObjectName("analyzeSeriesWindowB")
        self.series_window_b_button.setToolTip("Set both edges of window B, the pink band on the map")
        self.series_window_b_button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.series_window_b_button.hide()
        buttons.addWidget(self.series_window_b_button)
        # Both curves use the full width, including after Wide or a window resize.
        self.series_plots = StackedPlots(self.series_profile_plot, self.series_trace_plot, parent,
                                       least_height=SERIES_PLOTS_HEIGHT)
        self.series_plots.hide()
        # Above the plots (in view with them): the default peak window, which may hold only the late frames' peak,
        # and the frames whose window holds no peak.
        self.series_trace_hint = HintLabel(parent)
        self.series_trace_hint.hide()
        host.addWidget(self.series_trace_hint)
        host.addWidget(Snug(self.series_plots, parent), 2)
        self.setup_series_fit_results(parent, host)
        self._setup_series_options(parent, host)
        host.addWidget(self.series_stages_details)
        self.series_stretch_index = host.count()
        host.addStretch(1)

    def _setup_series_options(self, parent: QWidget, host: QVBoxLayout) -> None:
        """Folded under the plots: which frames a map takes, where they are cut, what its axes count in."""
        section = AdvancedSection(
            "Options: frames, cut, axes",
            "Which frames Build Map takes and where they are cut; what the frame axis counts in; what the stages "
            "compare. The cut holds for a Batch Export and a watched folder too.",
            parent,
        )
        section.setObjectName("analyzeSeriesOptions")
        section.layout().setContentsMargins(*SECTION_MARGINS)
        self.series_options = section
        # Its title says the frames a map takes (longer with every digit): it never widens the panel under the pointer.
        section.toggle_button.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        frames = QHBoxLayout()
        frames.setSpacing(6)
        self.series_first_spin = QSpinBox(section)
        self.series_first_spin.setObjectName("analyzeSeriesFirst")
        self.series_first_spin.setRange(1, 10_000_000)
        self.series_first_spin.setToolTip("The first frame of the list a map takes (the frames before it are left out)")
        self.series_last_spin = QSpinBox(section)
        self.series_last_spin.setObjectName("analyzeSeriesLast")
        self.series_last_spin.setRange(0, 10_000_000)
        self.series_last_spin.setSpecialValueText("the last")
        self.series_last_spin.setToolTip("The last frame a map takes; at its least value: the last frame listed")
        for widget in (QLabel("Frames", section), self.series_first_spin, QLabel("to", section), self.series_last_spin):
            frames.addWidget(widget)
        frames.addStretch(1)
        section.add_layout(frames)
        self.series_each_cut_check = QCheckBox(EACH_CUT_TEXT, section)
        self.series_each_cut_check.setObjectName("analyzeSeriesEachCut")
        self.series_each_cut_check.setToolTip(EACH_CUT_TIP)
        section.add_widget(self.series_each_cut_check)
        self.series_axis_combo = QComboBox(section)
        self.series_axis_combo.setObjectName("analyzeSeriesAxis")
        for text, key in AXIS_ITEMS:
            self.series_axis_combo.addItem(text, key)
        self.series_axis_combo.setToolTip(
            "What the frame axis of the map and of the traces counts in: the number of the frame (in its file, "
            "or in the list), or the time since the first row when the frames carry one; for frames at three or "
            "more incidence angles also αi and the penetration depth Λ")
        self.series_stages_range_combo = QComboBox(section)
        self.series_stages_range_combo.setObjectName("analyzeSeriesStagesRange")
        for text, key in STAGES_RANGE_ITEMS:
            self.series_stages_range_combo.addItem(text, key)
        self.series_stages_range_combo.setToolTip(
            "What the stages and odd frames are found in: every x of the map, or only the x range the map shows "
            "(zoom the map: the stages follow)")
        self.series_reference_spin = QSpinBox(section)
        self.series_reference_spin.setObjectName("analyzeSeriesReference")
        self.series_reference_spin.setRange(1, 10_000_000)
        self.series_reference_spin.setToolTip(
            "The frame the timeline “χ² to the reference frame” compares every frame with (its number on the frame "
            "axis; the nearest frame of the map when it holds no frame of that number)")
        for caption, combo in (("Frame axis", self.series_axis_combo), ("Stages compare", self.series_stages_range_combo),
                               ("Reference frame", self.series_reference_spin)):
            row = QHBoxLayout()  # a row each: the tab stays as narrow as its controls
            row.setSpacing(6)
            if isinstance(combo, QComboBox):
                combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                combo.setMinimumContentsLength(12)
            row.addWidget(QLabel(caption, section))
            row.addWidget(combo, 1)
            section.add_layout(row)
            if combo is self.series_axis_combo:
                self.series_clock_label = QLabel("", section)
                self.series_clock_label.setWordWrap(True)
                self.series_clock_label.setProperty("gimapRole", "muted")
                self.series_clock_label.hide()
                section.add_widget(self.series_clock_label)
                self._setup_series_film(section)
        events = QHBoxLayout()  # events of the run (spray pulses …) marked on the map (``bindings/series_events.py``)
        events.setSpacing(6)
        self.series_events_label = QLabel("", section)
        self.series_events_label.setObjectName("analyzeSeriesEvents")
        self.series_events_label.setProperty("gimapRole", "muted")
        self.series_events_label.setWordWrap(True)
        self.series_events_button = QPushButton("Events File…", section)
        self.series_events_button.setObjectName("analyzeSeriesEventsFile")
        self.series_events_button.setToolTip(
            "Mark the events of the run (spray pulses, shutter openings) on the map: a CSV table with a time column "
            "(utc, time or timestamp; ISO times) and optionally a label column. A file that grows during the run is "
            "read again as the map is drawn.")
        self.series_events_clear_button = QPushButton("Clear", section)
        self.series_events_clear_button.setObjectName("analyzeSeriesEventsClear")
        self.series_events_clear_button.setToolTip("No events on the map")
        self.series_events_clear_button.hide()
        events.addWidget(QLabel("Events", section))
        events.addWidget(self.series_events_label, 1)
        events.addWidget(self.series_events_button)
        events.addWidget(self.series_events_clear_button)
        section.add_layout(events)
        self._setup_series_log(section)
        self.series_follow_check = QCheckBox("Show the picked frame's image", section)
        self.series_follow_check.setObjectName("analyzeSeriesFollow")
        self.series_follow_check.setToolTip(
            "Picking a row of the map also shows that frame in Analyze (its image and curves); a large frame takes "
            "a moment to read. Otherwise use the button above the map.")
        section.add_widget(self.series_follow_check)
        self.series_watch_follow_check = QCheckBox("Show the newest frame", section)
        self.series_watch_follow_check.setObjectName("analyzeSeriesWatchFollow")
        self.series_watch_follow_check.setChecked(True)
        self.series_watch_follow_check.setToolTip(
            "In the Series tab, the curve below the map follows the newest frame done; click a row of the "
            "map to look at another one")
        self.series_watch_follow_check.hide()
        section.add_widget(self.series_watch_follow_check)
        section.hide()  # shown once several frames are listed
        host.addWidget(section)

    def _setup_series_film(self, section) -> None:
        """The film the penetration depth is computed in, while the map is a scan of αi (``bindings/series_depth.py``)."""
        self.series_film_row = QWidget(section)
        film = QHBoxLayout(self.series_film_row)
        film.setContentsMargins(0, 0, 0, 0)
        film.setSpacing(6)
        self.series_film_label = QLabel("", self.series_film_row)
        self.series_film_label.setObjectName("analyzeSeriesFilm")
        self.series_film_label.setProperty("gimapRole", "muted")
        self.series_film_label.setWordWrap(True)
        self.series_film_button = QPushButton("Film…", self.series_film_row)
        self.series_film_button.setObjectName("analyzeSeriesFilmButton")
        self.series_film_button.setToolTip(
            "The film's δ and β — from a CIF, its composition and density, typed, or from its critical angle — for "
            "the penetration depth Λ of each incidence angle")
        film.addWidget(QLabel("Film", self.series_film_row))
        film.addWidget(self.series_film_label, 1)
        film.addWidget(self.series_film_button)
        self.series_film_row.hide()
        section.add_widget(self.series_film_row)

    def _setup_series_log(self, section) -> None:
        """A logged quantity of the run (a stage temperature …) as the frame axis (``bindings/series_log.py``)."""
        log = QHBoxLayout()
        log.setSpacing(6)
        self.series_log_label = QLabel("", section)
        self.series_log_label.setObjectName("analyzeSeriesLog")
        self.series_log_label.setProperty("gimapRole", "muted")
        self.series_log_label.setWordWrap(True)
        self.series_log_label.setTextFormat(Qt.RichText)  # (a scan file beside the frames: a link that takes it)
        self.series_log_button = QPushButton("Log File…", section)
        self.series_log_button.setObjectName("analyzeSeriesLogFile")
        self.series_log_button.setToolTip(
            "A quantity logged during the run — a stage temperature, a potential, an ion chamber or the ring current — "
            "as the frame axis, or as the monitor every frame is divided by: a beamline scan file (.fio, .spec) or a "
            "CSV table with a clock column (ISO times, seconds from the map's first row as time_s, or frame numbers "
            "as frame) and columns of numbers, the unit in brackets in the column name. Each frame takes the linear "
            "interpolation of the two samples around its time.")
        self.series_step_button = QPushButton("Time Step…", section)
        self.series_step_button.setObjectName("analyzeSeriesTimeStep")
        self.series_step_button.setToolTip(
            "Frames taken at a constant interval and without a clock of their own: the seconds from one frame to the "
            "next give each frame its time, as the frame axis in seconds or minutes")
        self.series_log_clear_button = QPushButton("Clear", section)
        self.series_log_clear_button.setObjectName("analyzeSeriesLogClear")
        self.series_log_clear_button.setToolTip("No logged quantity or time step: the frame axis counts frames or "
                                                "seconds again")
        self.series_log_clear_button.hide()
        log.addWidget(QLabel("Logged quantity", section))
        log.addStretch(1)
        log.addWidget(self.series_log_button)
        log.addWidget(self.series_step_button)
        log.addWidget(self.series_log_clear_button)
        section.add_layout(log)
        section.add_widget(self.series_log_label)  # (a line of its own: what was matched, and why not)
        self.series_log_offset_row = QWidget(section)
        offset = QHBoxLayout(self.series_log_offset_row)
        offset.setContentsMargins(0, 0, 0, 0)
        offset.setSpacing(6)
        self.series_log_offset_spin = QDoubleSpinBox(self.series_log_offset_row)
        self.series_log_offset_spin.setObjectName("analyzeSeriesLogOffset")
        self.series_log_offset_spin.setRange(-1.0e6, 1.0e6)
        self.series_log_offset_spin.setDecimals(1)
        self.series_log_offset_spin.setSuffix(" s")
        self.series_log_offset_spin.setKeyboardTracking(False)
        self.series_log_offset_spin.setToolTip(
            "The log's clock minus the detector's: when the log's clock runs 5 s ahead of the detector's, enter 5 s")
        offset.addWidget(QLabel("Log clock − detector clock", self.series_log_offset_row))
        offset.addWidget(self.series_log_offset_spin)
        offset.addStretch(1)
        self.series_log_offset_row.hide()
        section.add_widget(self.series_log_offset_row)
        self.series_monitor_row = QWidget(section)
        monitor = QHBoxLayout(self.series_monitor_row)
        monitor.setContentsMargins(0, 0, 0, 0)
        monitor.setSpacing(6)
        self.series_monitor_combo = ShrinkingCombo(self.series_monitor_row, least_characters=10)
        self.series_monitor_combo.setObjectName("analyzeSeriesMonitor")
        self.series_monitor_combo.setToolTip(
            "A monitor of the log that every frame is divided by, over its median: an ion chamber before the sample, "
            "or the ring current. A diode behind the sample also measures the sample's absorption and reflectivity: "
            "it is not a monitor.")
        monitor.addWidget(QLabel("Divide frames by", self.series_monitor_row))
        monitor.addWidget(self.series_monitor_combo, 1)
        self.series_monitor_row.hide()
        section.add_widget(self.series_monitor_row)
        self.series_monitor_label = QLabel("", section)
        self.series_monitor_label.setObjectName("analyzeSeriesMonitorText")
        self.series_monitor_label.setProperty("gimapRole", "muted")
        self.series_monitor_label.setWordWrap(True)
        self.series_monitor_label.hide()
        section.add_widget(self.series_monitor_label)

    def _setup_stages(self, parent: QWidget, host: QVBoxLayout) -> None:
        """Under the controls: how many stages, where they are; folded: what changes and the odd frames."""
        self.series_stages_row = QWidget(parent)
        self.series_stages_row.setObjectName("analyzeSeriesStages")
        row = QHBoxLayout(self.series_stages_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        caption = QLabel("Stages", parent)
        caption.setProperty("gimapRole", "muted")
        self.series_stages_combo = QComboBox(parent)
        self.series_stages_combo.setObjectName("analyzeSeriesStagesCount")
        self.series_stages_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)  # “Auto (4)” whole, in any language
        self.series_stages_combo.setToolTip(
            "How many stages the series is cut into. Auto: a stage is added while it explains at least 5 % of the "
            "change and more than noise would")
        self.series_stages_label = QLabel("", parent)
        self.series_stages_label.setObjectName("analyzeSeriesStagesText")
        self.series_stages_label.setWordWrap(True)
        self.series_stages_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        row.addWidget(caption)
        row.addWidget(self.series_stages_combo)
        row.addWidget(self.series_stages_label, 1)
        self.series_stages_row.hide()  # shown once a map has stages
        host.addWidget(self.series_stages_row)
        section = AdvancedSection(
            "What changes, and the odd frames",
            "Where the curves change course; a stage describes the series, it is not a phase by itself — what "
            "grows or falls between stages says whether the structure changed.",
            parent,
        )
        section.setObjectName("analyzeSeriesStagesDetails")
        section.layout().setContentsMargins(*SECTION_MARGINS)
        self.series_stages_details = section  # added under the plots: opening it moves neither map nor plots
        self.series_changes_label = QLabel("", section)  # as long as it is: the tab scrolls, nothing inside it does
        self.series_changes_label.setObjectName("analyzeSeriesChanges")
        self.series_changes_label.setWordWrap(True)
        self.series_changes_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.series_changes_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        section.add_widget(self.series_changes_label)
        self.series_skip_odd_check = QCheckBox("Leave the odd frames out of Batch Export", section)
        self.series_skip_odd_check.setObjectName("analyzeSeriesSkipOdd")
        self.series_skip_odd_check.setToolTip(
            "A Batch Export of this list then skips the frames marked odd here (the map keeps them)")
        section.add_widget(self.series_skip_odd_check)
        section.hide()


class PeakWindowView:
    def setup_peak_window(self, bounds, peak: bool = True):
        self.setWindowTitle("Peak window" if peak else "Window of the mean intensity")
        layout = QVBoxLayout(self)
        self.axis_note = QLabel(self)
        layout.addWidget(self.axis_note)
        note = QLabel("Use the same window for every frame. Include one peak and background on both sides. "
                      "The straight background joins the two edge averages. Edges on a peak can reduce its measured height."
                      if peak else "Use the same window for every frame: the trace is the mean intensity inside it.", self)
        note.setWordWrap(True)
        layout.addWidget(note)
        form = QFormLayout()
        # Six digits on screen (not 0.0003492643125355244); the dialog keeps the exact edges (``_edge``).
        self.low_edit, self.high_edit = [NumberEdit(f"{float(value):.6g}", self) for value in bounds]
        form.addRow("Lower edge", self.low_edit)
        form.addRow("Upper edge", self.high_edit)
        layout.addLayout(form)
        self.feedback = QLabel(self)
        self.feedback.setWordWrap(True)
        layout.addWidget(self.feedback)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        layout.addWidget(self.buttons)
        self.resize(400, self.sizeHint().height())


__all__ = [
    "PeakWindowView",
    "AXIS_ITEMS", "CHANGE_EMPTY", "CHANGE_FEW", "CHANGE_TITLE", "EACH_CUT_TEXT", "EACH_CUT_TIP", "HintLabel",
    "SERIES_CONTROLS_WIDTH", "SERIES_EMPTY_ACTION", "SERIES_EMPTY_TEXT", "SERIES_EMPTY_TITLE", "SERIES_MAP_HEIGHT",
    "SERIES_PLOTS_HEIGHT", "SERIES_WAITING_ACTION", "SERIES_WAITING_TEXT", "SERIES_WAITING_TITLE",
    "STAGES_RANGE_ITEMS", "SeriesScroll", "SeriesView", "ShrinkingCombo", "SideBySide", "Snug",
    "TRACE_COMBO_CHARACTERS", "TRACE_LEGEND_OFFSET", "VIEW_ITEMS", "VIEW_TIPS",
]
