"""The process steps of the Analyze workspace and the controls each step shows.

Data → Geometry → Mask & corrections → Cuts → Results → Export. Each step page has a
title, one sentence of what it found (``step_intro[key]``, filled by the page), the few
controls used most, and the rest under a collapsed "More" section. Behaviour lives in
``page.py`` and ``bindings/``; this module only builds widgets.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QAction,
    QActionGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListView,
    QListWidget,
    QMenu,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components import EmptyState, StepRail
from src.gimap.app.presentation.theme import set_role

from .mask_tools_view import add_mask_editor
from .step_options import add_distance_review, add_report_option

STEPS = (
    ("data", "Data"),
    ("geometry", "Geometry"),
    ("mask", "Mask & corrections"),
    ("cuts", "Cuts"),
    ("results", "Results"),
    ("export", "Export"),
)
FIT_SIDE_ITEMS = (
    ("both_abs", "Both halves on |qy| (two colours)"),
    ("mean", "Mean of both halves"),
    ("negative", "qy < 0 half"),
    ("positive", "qy > 0 half"),
)
PROFILE_TIP = "Instrument profile: the detector geometry used for q — distance, beam centre, wavelength, αi"
ROLL_HEADING = "Sample roll ψ (αi: in the bar above)"
CENTER_TIP = ("Drag the cyan cross on the image to move the centre; the change holds for every file of this detector "
              "until Back to Profile Centre (Save to Profile keeps it).")
MASK_TIP = ("Pixels without data — detector gaps, bad pixels, your masks — are left out of every curve before any cut; "
            "the corrections below apply to the whole frame.")
GISAXS_CUTS_TIP = ("The horizontal cut at the Yoneda band gives the in-plane structure, the vertical cut the out-of-plane "
                   "one. Make left and right symmetric before averaging the halves. Drag the orange band on the image to "
                   "move the horizontal cut (its edges change its height), or double-click a column to move the "
                   "vertical cut.")
"""Explanations that are the same every time, in the tooltips of what they are about (2026-11 small-text review):
the profile list, the beam-centre button, the Mask step's card and the GISAXS Cuts card."""
EXPORT_TIPS = (
    ("export_all_button", "Every listed frame with the current settings, to a folder you choose: a table per curve with "
                          "every frame a column, and per-frame files. Settings can be saved for the next data set."),
    ("export_curves_button", "One CSV per curve (q, I, σ, pixels), a cut region's under its name, and a JSON record of "
                             "the settings, to the folder named below it (gimap_analysis/ next to the data unless you "
                             "change it) — Ctrl+E."),
    ("export_image_button", "The detector image or q map as shown, with a colour bar (PNG, TIFF, SVG, PDF), to a file "
                            "you choose."),
    ("export_map_button", "The intensity on a regular q grid (qy–qz or q∥–qz) as a CSV table with its axes, to a file "
                          "you choose."),
    ("export_plots_button", "The upper and lower plots as figures one column wide, or with the image as one figure "
                            "two columns wide, to a file you choose."),
    ("export_fit_button", "The horizontal cut (GISAXS) or I(q) (GIWAXS) opened in Fitting."),
    ("export_series_button", "Every listed frame exported and opened in Fitting ▸ In-situ series."),
)
"""The Export step: one button per product, what it writes and where in its tooltip."""
METHODS_TIP = ("A paragraph for the Methods section of a paper, from this frame's record: the measurement, what was "
               "corrected and left out, how the curves were made, the uncertainties and the software. Only what the "
               "record holds is said; no file names. Export Curves writes it as <name>_methods.txt beside the curves.")
NXCANSAS_TIP = ("Export Curves, Save the Curves of the Plot and Export New Frames While Watching also write "
                "<frame>_nxcansas.h5: the curves against q (Q in 1/Å, I, σ, the wavelength, distance and αi, and the "
                "record) as NXcanSAS (HDF5), for SasView and other NeXus programs. I(χ) and 2θ curves stay CSV only.")


def muted(text: str, parent: QWidget) -> QLabel:
    label = QLabel(text, parent)
    label.setWordWrap(True)
    label.setProperty("gimapRole", "muted")
    return label


def info_card(parent: QWidget) -> tuple[QFrame, QLabel]:
    card = QFrame(parent)
    card.setProperty("gimapInfoCard", True)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(10, 8, 10, 8)
    label = QLabel("", card)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    layout.addWidget(label)
    return card, label


class AnalyzeStepsView:
    """Builds ``self.step_rail`` and ``self.step_stack`` with one page per step."""

    def setup_process_panel(self, parent: QWidget) -> QFrame:
        panel = QFrame(parent)
        panel.setObjectName("analyzeProcessPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        self.step_rail = StepRail(STEPS, panel)
        layout.addWidget(self.step_rail)
        divider = QFrame(panel)
        divider.setFrameShape(QFrame.HLine)
        divider.setProperty("gimapDivider", True)
        layout.addWidget(divider)
        layout.addWidget(self._frame_bar(panel))  # above every step: the frame shown of a multi-frame source
        self.step_stack = QStackedWidget(panel)
        self.step_stack.setObjectName("analyzeStepStack")
        self.step_pages: dict[str, QWidget] = {}
        self.step_titles: dict[str, QLabel] = {}
        self.step_intro: dict[str, QLabel] = {}
        self.build_option_sections(panel)
        for key, title in STEPS:
            scroll = QScrollArea(self.step_stack)
            scroll.setObjectName(f"analyzeStep_{key}")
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
            intro.hide()  # shown when the page has something to say there (``bindings/workspace.py`` ``_intro``)
            page_layout.addWidget(heading)
            page_layout.addWidget(intro)
            getattr(self, f"_{key}_step")(content, page_layout)
            scroll.setWidget(content)
            self.step_stack.addWidget(scroll)
            self.step_pages[key] = scroll
            self.step_titles[key] = heading
            self.step_intro[key] = intro
        layout.addWidget(self.step_stack, 1)
        self.step_rail.set_current("data")
        return panel

    # -- 1 data ------------------------------------------------------------------------

    def _frame_bar(self, panel: QWidget) -> QWidget:
        """“Frame [4] of 12”: which frame of a source with several frames is shown. It stays visible on every
        step (a mask or a cut is checked on other frames without going back to Data); hidden for one frame."""
        self.frame_bar = QWidget(panel)
        self.frame_bar.setObjectName("analyzeFrameBar")
        row = QHBoxLayout(self.frame_bar)
        row.setContentsMargins(4, 0, 6, 0)
        row.setSpacing(6)
        self.frame_label = muted("Frame", self.frame_bar)
        self.frame_label.setWordWrap(False)
        self.frame_spin = QSpinBox(self.frame_bar)
        self.frame_spin.setObjectName("analyzeFrameSpin")
        self.frame_spin.setMinimum(1)
        self.frame_spin.setKeyboardTracking(False)
        self.frame_spin.setMinimumWidth(72)
        self.frame_spin.setToolTip("The frame shown (Page Up / Page Down show the previous / next one)")
        self.frame_total_label = muted("", self.frame_bar)  # “of 12”
        self.frame_total_label.setObjectName("analyzeFrameTotal")
        self.frame_total_label.setWordWrap(False)
        row.addWidget(self.frame_label)
        row.addWidget(self.frame_spin)
        row.addWidget(self.frame_total_label)
        row.addStretch(1)
        self.frame_bar.hide()
        return self.frame_bar

    def _data_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        # A file name has no place to break: the sentence must never widen the step beyond its panel.
        intro = layout.itemAt(1).widget()
        intro.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        intro.setMinimumWidth(0)
        # What the file shown consists of (NeXus / HDF5): files, frames, orientation; then what is wrong with it.
        self.source_label = muted("", page)
        self.source_label.setObjectName("analyzeSourceInfo")
        self.source_warning_label = QLabel("", page)
        self.source_warning_label.setObjectName("analyzeSourceWarning")
        self.source_warning_label.setProperty("gimapRole", "warning")
        self.source_warning_label.setWordWrap(True)
        for label in (self.source_label, self.source_warning_label):
            label.setTextInteractionFlags(Qt.TextSelectableByMouse)
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            label.setMinimumWidth(0)
            label.hide()
            layout.addWidget(label)
        self._sum_tools(page, layout)
        self.pixel_maxima_button = QPushButton("Pixel maxima and rates…", page)
        self.pixel_maxima_button.hide()
        layout.addWidget(self.pixel_maxima_button)
        header = QHBoxLayout()
        header.setSpacing(4)
        self.files_title = QLabel("Frames", page)
        self.files_title.setProperty("gimapRole", "strong")
        self.watch_button = QToolButton(page)
        self.watch_button.setObjectName("analyzeWatchButton")
        self.watch_button.setText("Watch")
        self.watch_button.setCheckable(True)
        self.watch_button.setAutoRaise(True)
        self.watch_button.setToolTip(
            "Watch a folder: new frames are added and shown as soon as they are completely written"
        )
        self._setup_watch_menu(page)
        self.remove_frame_button = QToolButton(page)
        self.remove_frame_button.setObjectName("analyzeRemoveFrame")
        self.remove_frame_button.setText("Remove frame")
        self.remove_frame_button.setAutoRaise(True)
        self.remove_frame_button.setToolTip("Remove the selected frame from this list. The file stays on disk.")
        self.remove_frame_button.hide()
        self.clear_button = QToolButton(page)
        self.clear_button.setText("Clear")
        self.clear_button.setAutoRaise(True)
        self.clear_button.setToolTip(
            "Remove every file from the list and forget the sample's settings: the αi typed, ψ, the film's critical "
            "angle, the background frame and the normalisation (the next data set is often another sample). One "
            "file: select it and press Delete, or right-click it")
        layout.addWidget(self.files_title)
        header.addStretch(1)
        header.addWidget(self.watch_button)
        header.addWidget(self.remove_frame_button)
        header.addWidget(self.clear_button)
        layout.addLayout(header)
        self.file_list = QListWidget(page)
        self.file_list.setObjectName("analyzeFileList")
        self.file_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.file_list.setTextElideMode(Qt.ElideMiddle)
        self.file_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.file_list.setMinimumHeight(120)
        self.file_list.setContextMenuPolicy(Qt.CustomContextMenu)  # Remove from List, Show in Folder, Copy Path
        self.file_list.hide()  # canonical source selection; visible rows below are physical frames
        self.frame_list = QListView(page)
        self.frame_list.setObjectName("analyzeFrameList")
        self.frame_list.setUniformItemSizes(True)
        self.frame_list.setSelectionMode(QAbstractItemView.SingleSelection)
        self.frame_list.setTextElideMode(Qt.ElideRight)
        self.frame_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.frame_list.setMinimumHeight(120)
        self.frame_list.setContextMenuPolicy(Qt.CustomContextMenu)
        layout.addWidget(self.frame_list, 1)
        self.frames_imported_label = QLabel("", page)
        self.frames_imported_label.setProperty("gimapRole", "muted")
        self.frames_imported_label.setWordWrap(True)
        self.choose_frames_button = QPushButton(page)
        self.choose_frames_button.setText("Choose Frames…")
        self.choose_frames_button.setObjectName("analyzeChooseFrames")
        layout.addWidget(self.frames_imported_label)
        layout.addWidget(self.choose_frames_button)
        importing = QHBoxLayout()
        self.import_status_label = QLabel("", page)
        self.import_status_label.setWordWrap(True)
        self.import_status_label.hide()
        self.import_cancel_button = QToolButton(page)
        self.import_cancel_button.setText("Cancel Import")
        self.import_cancel_button.hide()
        importing.addWidget(self.import_status_label, 1)
        importing.addWidget(self.import_cancel_button)
        layout.addLayout(importing)
        self.data_batch_button = QPushButton("Batch Export…", page)
        self.data_batch_button.setObjectName("analyzeDataBatchButton")
        self.data_batch_button.setProperty("gimapRole", "accent")
        self.data_batch_button.setToolTip(
            "Set up one frame (geometry, mask, cuts), then export every listed frame the same way"
        )
        self.data_batch_button.hide()
        layout.addWidget(self.data_batch_button)
        card, self.data_info_label = info_card(page)
        self.data_info_label.setObjectName("analyzeDataInfo")
        card.hide()  # shown when it has something the step rail does not say (``bindings/data_step.py``)
        layout.addWidget(card)
        self.frames_section.set_expanded(False)
        layout.addWidget(self.frames_section)

    # -- 2 geometry --------------------------------------------------------------------

    def _geometry_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        add_distance_review(self, page, layout)  # a header distance the calibration disagrees with: Keep Calibration
        self.profile_combo = QComboBox(page)
        self.profile_combo.setObjectName("analyzeProfileCombo")
        self.profile_combo.setMinimumContentsLength(14)
        self.profile_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.profile_combo.setToolTip(PROFILE_TIP)
        layout.addWidget(muted("Instrument profile", page))
        layout.addWidget(self.profile_combo)
        layout.addWidget(muted(ROLL_HEADING, page))  # αi is the command bar's field: this one is ψ alone
        roll = QHBoxLayout()
        self.sample_roll_spin = QDoubleSpinBox(page)
        self.sample_roll_spin.setRange(-180, 180)
        self.sample_roll_spin.setDecimals(4)
        self.sample_roll_spin.setPrefix("ψ ")  # the value is named in the field, as αi is in the command bar
        self.sample_roll_spin.setSuffix(" °")
        self.sample_roll_spin.setSingleStep(0.05)
        self.sample_roll_spin.setKeyboardTracking(False)
        self.sample_roll_spin.setToolTip("Positive ψ tilts the surface normal toward lab right.")
        self.sample_roll_spin.setContextMenuPolicy(Qt.ActionsContextMenu)
        self.roll_reset_action = QAction("Use profile roll", self.sample_roll_spin)
        self.sample_roll_spin.addAction(self.roll_reset_action)
        self.measure_roll_button = QPushButton("Measure from frame", page)
        self.measure_roll_button.setToolTip("Measure sample roll and incidence angle from this frame.")
        roll.addWidget(self.sample_roll_spin)
        roll.addStretch(1)
        layout.addLayout(roll)
        layout.addWidget(self.measure_roll_button, 0, Qt.AlignLeft)  # beside ψ the two outgrow a narrow step panel
        self.incidence_lock_check = QCheckBox("Keep entered αi", page)
        self.incidence_lock_check.setToolTip("Keep the entered, header or profile angle even when the frame measurement disagrees.")
        layout.addWidget(self.incidence_lock_check)
        self.yoneda_angle_row = QWidget(page)
        yoneda = QVBoxLayout(self.yoneda_angle_row)
        yoneda.setContentsMargins(0, 0, 0, 0)
        yoneda.addWidget(muted("Yoneda critical angle", self.yoneda_angle_row))
        material = QHBoxLayout()
        self.yoneda_material_combo = QComboBox(self.yoneda_angle_row)
        self.yoneda_material_combo.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.yoneda_material_combo.addItem("Enter angle", None)
        self.yoneda_material_combo.setToolTip(
            "The material that makes the Yoneda band, for αi from the band. The film's refraction is set apart: Mask & "
            "corrections ▸ Corrections ▸ Refraction in the film.")
        material.addWidget(self.yoneda_material_combo)
        self.yoneda_angle_spin = QDoubleSpinBox(self.yoneda_angle_row)
        self.yoneda_angle_spin.setRange(0.0, 89.9999)
        self.yoneda_angle_spin.setDecimals(4)
        self.yoneda_angle_spin.setSingleStep(0.01)
        self.yoneda_angle_spin.setSuffix(" °")
        self.yoneda_angle_spin.setKeyboardTracking(False)
        self.yoneda_angle_spin.setSpecialValueText("From film")
        self.yoneda_angle_spin.setToolTip("Critical angle of the film or substrate producing the band. "
                                         "From film uses the refraction setting when available.")
        material.addWidget(self.yoneda_angle_spin, 1)
        self.yoneda_material_value = QLabel(self.yoneda_angle_row)
        self.yoneda_material_value.setWordWrap(True)
        material.addWidget(self.yoneda_material_value, 1)
        yoneda.addLayout(material)
        layout.addWidget(self.yoneda_angle_row)
        self.roll_estimate_label = QLabel(page)
        self.roll_estimate_label.setWordWrap(True)
        layout.addWidget(self.roll_estimate_label)
        self.incidence_estimate_label = QLabel(page)
        self.incidence_estimate_label.setWordWrap(True)
        layout.addWidget(self.incidence_estimate_label)
        card, self.summary_label = info_card(page)
        self.summary_label.setObjectName("analyzeGeometrySummary")
        card.hide()  # shown with a frame
        layout.addWidget(card)
        # A frame of a calibration standard: whether the geometry fits its rings (bindings/standard_check.py).
        self.geometry_standard_label = QLabel("", page)
        self.geometry_standard_label.setObjectName("analyzeGeometryStandard")
        self.geometry_standard_label.setWordWrap(True)
        self.geometry_standard_label.setTextFormat(Qt.RichText)
        self.geometry_standard_label.setProperty("gimapRole", "hint")
        self.geometry_standard_label.hide()
        layout.addWidget(self.geometry_standard_label)
        self.find_geometry_button = QPushButton("Find Calibration Automatically", page)
        self.find_geometry_button.setObjectName("analyzeFindGeometryButton")
        self.find_geometry_button.setProperty("gimapRole", "primary")
        self.find_geometry_button.setToolTip(
            "Look for calibration files and images of a standard near the data, fit the geometry "
            "and check it against the standard's lines"
        )
        self.find_geometry_button.hide()
        layout.addWidget(self.find_geometry_button)
        buttons = QHBoxLayout()
        self.edit_geometry_button = QPushButton("Geometry…", page)
        self.edit_geometry_button.setObjectName("analyzeEditGeometryButton")
        self.edit_geometry_button.setToolTip(
            "Edit the geometry of the profile in use (or save it under a new name), or delete it"
        )
        self.calibrate_button = QPushButton("Calibrate…", page)
        self.calibrate_button.setToolTip(
            "Find the beam centre and distance from a standard (AgBh …). No standard measured, but a peak of known "
            "spacing in this frame: Geometry… ▸ Distance from a known peak."
        )
        buttons.addWidget(self.edit_geometry_button)
        buttons.addWidget(self.calibrate_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        files = QHBoxLayout()
        self.load_poni_button = QPushButton("Load .poni…", page)
        self.load_poni_button.setObjectName("analyzeLoadPoniButton")
        self.load_poni_button.setToolTip("Use the geometry of a pyFAI .poni file (distance, beam, tilt, pixel size, "
                                         "wavelength) for this detector")
        self.export_poni_button = QPushButton("Export .poni…", page)
        self.export_poni_button.setObjectName("analyzeExportPoniButton")
        self.export_poni_button.setToolTip("Write the geometry in use as a pyFAI .poni file")
        files.addWidget(self.load_poni_button)
        files.addWidget(self.export_poni_button)
        files.addStretch(1)
        layout.addLayout(files)
        self.center_button = QToolButton(page)
        self.center_button.setObjectName("analyzeCenterButton")
        self.center_button.setPopupMode(QToolButton.InstantPopup)
        self.center_button.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.center_button.setText("Beam centre")
        self.center_button.setToolTip(CENTER_TIP)
        self.center_button.setEnabled(False)
        self.center_menu = QMenu(self.center_button)
        self.pick_center_action = QAction("Pick on Image", page)
        self.pick_center_action.setCheckable(True)
        self.pick_center_action.setToolTip("Click the direct-beam position on the detector image")
        self.enter_center_action = QAction("Enter Coordinates…", page)
        self.header_center_action = QAction("Use File Header Centre", page)
        self.symmetry_center_action = QAction("Refine x by Symmetry", page)
        self.symmetry_center_action.setToolTip(
            "GISAXS: automatically locate the symmetry axis of the horizontal cut (qy = 0), "
            "then refine centre x using the plotted mean intensity, with more weight near the centre (low q). "
            "Numerical tolerance 0.0001 px is not measured accuracy; centre y is kept. Click again to cancel."
        )
        self.reset_center_action = QAction("Back to Profile Centre", page)
        self.save_center_action = QAction("Save to Profile", page)
        for action in (
            self.pick_center_action,
            self.enter_center_action,
            self.header_center_action,
            self.symmetry_center_action,
        ):
            self.center_menu.addAction(action)
        self.center_menu.addSeparator()
        self.center_menu.addAction(self.reset_center_action)
        self.center_menu.addAction(self.save_center_action)
        self.center_button.setMenu(self.center_menu)
        layout.addWidget(self.center_button, 0, Qt.AlignLeft)
        # The centre of another detector position in use (Combine Detector Positions): where this frame's is.
        self.position_note_label = QLabel(page)
        self.position_note_label.setObjectName("analyzePositionNote")
        self.position_note_label.setWordWrap(True)
        set_role(self.position_note_label, "warning")
        self.position_note_label.hide()
        layout.addWidget(self.position_note_label)
        self.position_center_button = QPushButton("Use This Frame's Beam Centre", page)
        self.position_center_button.setObjectName("analyzePositionCenterButton")
        self.position_center_button.setToolTip("Set the beam centre of this frame's detector position; it then holds "
                                               "for every frame until it is changed again")
        self.position_center_button.hide()
        layout.addWidget(self.position_center_button, 0, Qt.AlignLeft)
        self.roll_button = QToolButton(page)
        self.roll_button.setText("Check rot3")
        self.roll_button.setPopupMode(QToolButton.InstantPopup)
        roll_menu = QMenu(self.roll_button)
        self.check_rod_action = roll_menu.addAction("Measure Specular Rod")
        self.check_band_action = roll_menu.addAction("Measure Horizon or Yoneda Band")
        self.roll_button.setMenu(roll_menu)
        layout.addWidget(self.roll_button, 0, Qt.AlignLeft)
        self.roll_result = QLabel(page)
        self.roll_result.setWordWrap(True)
        self.roll_result.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.roll_result)
        self.roll_button.hide()
        self.roll_result.hide()
        layout.addStretch(1)

    # -- 3 mask and corrections ----------------------------------------------------------

    def _mask_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        # What is left out first, the person's mask right after it; the intensity corrections stay together below.
        self.corrections_section.set_expanded(False)
        card, self.mask_summary_label = info_card(page)
        self.mask_summary_label.setObjectName("analyzeMaskSummary")
        self.mask_summary_label.setToolTip(MASK_TIP)
        card.hide()  # shown with a frame
        layout.addWidget(card)
        self.corrections_spread_label = QLabel("", page)  # solid angle and polarisation left off, and Turn on
        self.corrections_spread_label.setObjectName("analyzeCorrectionsSpread")
        self.corrections_spread_label.setWordWrap(True)
        self.corrections_spread_label.setTextFormat(Qt.RichText)
        self.corrections_spread_label.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.corrections_spread_label.hide()
        layout.addWidget(self.corrections_spread_label)
        self.background_scale_label = QLabel("", page)  # Scale 1 left while the dose ratio differs, and Use it
        self.background_scale_label.setObjectName("analyzeBackgroundScale")
        self.background_scale_label.setWordWrap(True)
        self.background_scale_label.setTextFormat(Qt.RichText)
        self.background_scale_label.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.background_scale_label.hide()
        layout.addWidget(self.background_scale_label)
        self.bad_pixels_check = QCheckBox("Leave out hot and dead pixels", page)
        self.bad_pixels_check.setObjectName("analyzeBadPixelsCheck")
        self.bad_pixels_check.setToolTip(
            "Single pixels far brighter than all their neighbours (stuck pixels, zingers, overflow codes) "
            "or reading zero among bright neighbours. Found in every frame; anything wider than one pixel "
            "(a peak, a streak, the beam-stop edge) is kept. Remembered between sessions."
        )
        layout.addWidget(self.bad_pixels_check)
        self.mirror_fill_check = QCheckBox("Fill gaps from the mirror side (GIWAXS)", page)
        self.mirror_fill_check.setObjectName("analyzeMirrorFillCheck")
        self.mirror_fill_check.setToolTip(
            "Assumes left–right symmetry of the sample. An unmeasured pixel takes the interpolated intensity "
            "at the opposite in-plane angle and the same exit angle. Every contributing pixel must be measured. "
            "The export records how many pixels were filled."
        )
        layout.addWidget(self.mirror_fill_check)
        add_mask_editor(self, page, layout)
        self.show_mask_button = QPushButton("Show Masked Pixels on the Image", page)
        self.show_mask_button.setObjectName("analyzeShowMaskButton")
        self.show_mask_button.setToolTip("Circle every pixel left out (gaps, hot and dead pixels, your masks) on the image")
        self.show_mask_button.setCheckable(True)
        layout.addWidget(self.show_mask_button, 0, Qt.AlignLeft)
        for section in (self.normalisation_section, self.corrections_section, self.intensity_section,
                        self.detector_errors_section):
            layout.addWidget(section)
        layout.addStretch(1)

    # -- 4 cuts ------------------------------------------------------------------------

    def _cuts_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        self.auto_cuts_button = QPushButton("Auto Cuts", page)
        self.auto_cuts_button.setToolTip("Return to the automatic cut positions")
        layout.addWidget(self.auto_cuts_button, 0, Qt.AlignLeft)
        self.gisaxs_cuts = QWidget(page)
        gisaxs = QVBoxLayout(self.gisaxs_cuts)
        gisaxs.setContentsMargins(0, 0, 0, 0)
        gisaxs.setSpacing(6)
        card, self.cuts_info_label = info_card(self.gisaxs_cuts)
        self.cuts_info_label.setObjectName("analyzeCutsInfo")
        self.cuts_info_label.setToolTip(GISAXS_CUTS_TIP)
        gisaxs.addWidget(card)
        self.cuts_specular_label = QLabel("", self.gisaxs_cuts)  # the reflected beam in the cut, and Mask it
        self.cuts_specular_label.setObjectName("analyzeCutsSpecular")
        self.cuts_specular_label.setProperty("gimapRole", "warning")
        self.cuts_specular_label.setWordWrap(True)
        self.cuts_specular_label.setTextFormat(Qt.RichText)
        self.cuts_specular_label.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.cuts_specular_label.hide()
        gisaxs.addWidget(self.cuts_specular_label)
        self.cuts_yoneda_label = QLabel("", self.gisaxs_cuts)  # two Yoneda bands, and Cut at the other
        self.cuts_yoneda_label.setObjectName("analyzeCutsYonedaBands")
        self.cuts_yoneda_label.setProperty("gimapRole", "muted")
        self.cuts_yoneda_label.setWordWrap(True)
        self.cuts_yoneda_label.setTextFormat(Qt.RichText)
        self.cuts_yoneda_label.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.cuts_yoneda_label.hide()
        gisaxs.addWidget(self.cuts_yoneda_label)
        self.fit_rows_button = QPushButton("Set horizontal cut rows…", self.gisaxs_cuts)
        self.fit_rows_button.setObjectName("analyzeFitRows")
        gisaxs.addWidget(self.fit_rows_button, 0, Qt.AlignLeft)
        self.symmetry_button = QPushButton("Make Left and Right Symmetric", self.gisaxs_cuts)
        self.symmetry_button.setObjectName("analyzeSymmetryButton")
        self.symmetry_button.setToolTip(
            "Automatically locate the symmetry axis of the horizontal cut (qy = 0), then refine "
            "centre x using the plotted mean intensity, with more weight near the centre (low q). "
            "Numerical tolerance 0.0001 px is not measured accuracy; centre y is kept. Click again to cancel."
        )
        gisaxs.addWidget(self.symmetry_button, 0, Qt.AlignLeft)
        gisaxs.addWidget(muted("Halves of the horizontal cut", self.gisaxs_cuts))
        self.halves_combo = QComboBox(self.gisaxs_cuts)
        self.halves_combo.setObjectName("analyzeHalvesCombo")
        self.halves_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)  # fits the panel
        self.halves_combo.setMinimumContentsLength(16)
        for key, title in FIT_SIDE_ITEMS:
            self.halves_combo.addItem(title, key)
        self.halves_combo.setToolTip("Which half of I(qy) the curve for Fitting uses (also in Send to Fitting ▾)")
        gisaxs.addWidget(self.halves_combo)
        gisaxs.addWidget(self.setup_gisaxs_cuts_panel(self.gisaxs_cuts))  # the person's cuts (``GisaxsCutsView``)
        layout.addWidget(self.gisaxs_cuts)
        layout.insertWidget(1, self.cut_notice)  # cuts made on another set-up: keep or remove (GISAXS and GIWAXS)
        layout.addWidget(self.setup_regions_panel(page))
        layout.addWidget(self.giwaxs_section)
        layout.addStretch(1)

    # -- 5 results ---------------------------------------------------------------------

    def _results_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        self.results_empty = EmptyState(
            "No results yet",
            "Run Automatic Analysis for peaks, orientation and sizes (GIWAXS), or the Yoneda cut, "
            "its halves, the spacing and a model fit (GISAXS).",
            page,
        )
        layout.addWidget(self.results_empty)
        self.results_host = QVBoxLayout()
        self.results_host.setSpacing(8)
        layout.addLayout(self.results_host, 0)  # panels at the top, the space left below them
        layout.addStretch(1)

    # -- 6 export ----------------------------------------------------------------------

    def _export_step(self, page: QWidget, layout: QVBoxLayout) -> None:
        self.export_target_label = QLabel("", page)  # where Export Curves (Ctrl+E) writes, with Change…
        self.export_target_label.setObjectName("analyzeExportTarget")
        self.export_target_label.setProperty("gimapRole", "muted")
        self.export_target_label.setWordWrap(True)  # a long folder wraps rather than widening the step
        self.export_curves_button = QPushButton("Export Curves", page)  # the command bar's Export Curves
        self.export_curves_button.setObjectName("analyzeExportCurvesButton")
        self.export_image_button = QPushButton("Save Image…", page)
        self.export_map_button = QPushButton("Save q-Map Data…", page)
        self.export_map_button.setObjectName("analyzeExportMapButton")
        self.export_plots_button = QPushButton("Save Plots…", page)
        self.export_all_button = QPushButton("Batch Export…", page)
        self.export_all_button.setObjectName("analyzeBatchExportButton")
        self.export_fit_button = QPushButton("Send to Fitting", page)
        self.export_series_button = QPushButton("Send Series to Fitting…", page)
        self.export_curves_button.setProperty("gimapRole", "primary")  # (the step's own action: this frame's files)
        self.export_nxcansas_check = QCheckBox("Also as NXcanSAS (.h5)", page)
        self.export_nxcansas_check.setObjectName("analyzeExportNxcansas")
        self.export_nxcansas_check.setToolTip(NXCANSAS_TIP)
        for name, tip in EXPORT_TIPS:  # the button names say what each writes; the tooltips say how and where
            button = getattr(self, name)
            button.setToolTip(tip)
            layout.addWidget(button, 0, Qt.AlignLeft)
            if name == "export_curves_button":
                layout.addWidget(self.export_target_label)
                layout.addWidget(self.export_nxcansas_check, 0, Qt.AlignLeft)
                add_report_option(self, page, layout)  # the automatic analysis's report, with the curves
                self._methods_button(layout)
        self.export_extra_host = QVBoxLayout()
        layout.addLayout(self.export_extra_host)
        layout.addStretch(1)


    def _methods_button(self, layout: QVBoxLayout) -> None:
        """Copy Methods Text, in the program's language; its arrow: in English or in Chinese (``methods_copy.py``)."""
        self.export_methods_button = QToolButton(self.export_curves_button.parentWidget())
        self.export_methods_button.setText("Copy Methods Text")
        self.export_methods_button.setObjectName("analyzeCopyMethodsButton")
        self.export_methods_button.setToolTip(METHODS_TIP)
        self.export_methods_button.setPopupMode(QToolButton.MenuButtonPopup)
        menu = QMenu(self.export_methods_button)
        self.export_methods_english = menu.addAction("Copy in English")
        self.export_methods_chinese = menu.addAction("Copy in Chinese")
        self.export_methods_button.setMenu(menu)
        layout.addWidget(self.export_methods_button, 0, Qt.AlignLeft)

    def _setup_watch_menu(self, page: QWidget) -> None:
        """The Watch button's arrow: the online mode of a watched folder (``bindings/watch_online.py``)."""
        self.watch_button.setPopupMode(QToolButton.MenuButtonPopup)
        menu = QMenu(self.watch_button)
        self.watch_pause_action = menu.addAction("Pause Watching")
        self.watch_pause_action.setCheckable(True)
        self.watch_pause_action.setToolTip("No looks at the folder until you resume; what is written meanwhile is "
                                           "listed then")
        self.watch_map_action = menu.addAction("Add New Frames to the Series Map")
        self.watch_map_action.setCheckable(True)
        self.watch_map_action.setChecked(True)
        self.watch_map_action.setToolTip("Reduce every complete new frame with this set-up and append its curve to the "
                                         "Series map, its traces and timeline (only curves are kept, not frames)")
        settle = menu.addMenu("Settle Time")
        self.watch_settle_group = QActionGroup(page)
        for seconds, text in ((0.0, "Two Looks (2 s)"), (5.0, "5 s"), (10.0, "10 s"), (30.0, "30 s")):
            action = settle.addAction(text)
            action.setCheckable(True)
            action.setData(seconds)
            action.setChecked(seconds == 0.0)
            self.watch_settle_group.addAction(action)
        settle.setToolTip("How long a new file must stay unchanged before it is read: a frame still being written is "
                          "never read half-written")
        self.watch_record_action = menu.addAction("Record Every Frame in the Results Database")
        self.watch_record_action.setCheckable(True)
        self.watch_record_action.setToolTip("Write the curve of every frame of the map into gimap_analysis/"
                                            "gimap_series.sqlite next to the data (Compare reads it)")
        menu.addSeparator()
        self.watch_log_action = menu.addAction("Skipped Files…")
        self.watch_log_action.setToolTip("Every file the watch could not take, when and why")
        self.watch_fitting_action = menu.addAction("Fit New Frames in Fitting…")
        self.watch_fitting_action.setToolTip("Export every new frame and open the exports in Fitting ▸ In-situ series, "
                                             "which fits each new frame from the result of the one before")
        self.watch_button.setMenu(menu)

__all__ = ["AnalyzeStepsView", "CENTER_TIP", "EXPORT_TIPS", "FIT_SIDE_ITEMS", "GISAXS_CUTS_TIP", "MASK_TIP", "NXCANSAS_TIP",
           "PROFILE_TIP", "STEPS"]
