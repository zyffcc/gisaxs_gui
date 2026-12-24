"""Layout of Fit Peaks in a Window: the curve and window, the peaks, the amorphous halo, the plot and the table."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView, QComboBox, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView,
    QLabel, QMenu, QPushButton, QScrollArea, QTableWidget, QToolButton, QVBoxLayout, QWidget,
)

from src.gimap.app.presentation.components import AdvancedSection, OptionalDoubleSpinBox
from src.gimap.app.presentation.components.curve_plot import CurvePlot
from src.gimap.app.presentation.i18n import DATA_VALUES

NARROW_TIP = "Set the window to the peaks ± 2.5 FWHM and fit again"

PEAK_COLUMNS = ("Peak", "q (Å⁻¹)", "d (Å)", "FWHM (Å⁻¹)", "Area (I·Å⁻¹)", "L (nm)", "Reflection", "Note")
REFLECTION_COLUMN = PEAK_COLUMNS.index("Reflection")
AREA_COLUMN = PEAK_COLUMNS.index("Area (I·Å⁻¹)")
"""Shown while the Phases window shows phases (``peak_window_reflections``)."""
PEAK_SHAPES = (("Pseudo-Voigt", "pseudo_voigt"), ("Gaussian", "gaussian"), ("Lorentzian", "lorentzian"))
HALO_CHOICES = (("None", "none"), ("Broad Gaussian", "gaussian"), ("Measured amorphous curve", "reference"))
RING_TIP = ("The selected peak fitted in sectors of χ: its spacing along the surface normal and in the plane (a strained "
            "film). For the full ring I(q) of a GIWAXS frame, after Fit")


def _form(parent):
    form = QFormLayout(parent)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    form.setRowWrapPolicy(QFormLayout.DontWrapRows)
    return form


def _q_spin(parent, value=0.0, *, decimals=4, maximum=100.0, optional=False):
    spin = (OptionalDoubleSpinBox if optional else QDoubleSpinBox)(parent)
    spin.setDecimals(decimals)
    spin.setRange(0.0, maximum)
    spin.setSingleStep(0.01)
    spin.setValue(value)
    spin.setKeyboardTracking(False)
    spin.setSuffix(" Å⁻¹")
    return spin


def _mm_spin(parent, decimals: int, maximum: float, step: float):
    spin = OptionalDoubleSpinBox(parent)  # (emptied: “not given”)
    spin.setDecimals(decimals)
    spin.setRange(0.0, maximum)
    spin.setSingleStep(step)
    spin.setKeyboardTracking(False)
    spin.setSuffix(" mm")
    spin.setSpecialValueText("not given")
    return spin


class PeakWindowView:
    def setup_window_view(self):
        self.setWindowTitle("Fit Peaks in a Window")
        self.resize(1080, 720)
        layout = QVBoxLayout(self)
        body = QHBoxLayout()
        layout.addLayout(body, 1)

        scroll = QScrollArea(self)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(360)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        panel = QWidget(scroll)
        left = QVBoxLayout(panel)
        left.setContentsMargins(0, 0, 5, 0)
        left.addWidget(self._window_group(panel))
        left.addWidget(self._peaks_group(panel))
        left.addWidget(self._halo_group(panel))
        left.addWidget(self._size_section(panel))
        left.addStretch(1)
        scroll.setWidget(panel)
        body.addWidget(scroll, 3)

        right = QVBoxLayout()
        body.addLayout(right, 5)
        self.fit_plot = CurvePlot("", self, log_y=False, sides=False)
        self.fit_plot.set_labels("q (Å⁻¹)", "I")
        self.fit_plot.set_empty_text("This frame has no I(q) curve to fit.")
        self.residual_plot = CurvePlot("Residual (data − fit) / σ", self, log_y=False, sides=False)
        self.residual_plot.log_check.hide()
        self.residual_plot.marks_button.hide()
        self.residual_plot.set_labels("q (Å⁻¹)", "(I − fit) / σ")
        self.residual_plot.set_empty_text("", bare=True)
        right.addWidget(self.fit_plot, 4)
        right.addWidget(self.residual_plot, 1)
        self.crystallinity_label = QLabel(self)
        self.crystallinity_label.setObjectName("peakWindowCrystallinity")
        self.crystallinity_label.setWordWrap(True)
        self.crystallinity_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.crystallinity_label.hide()
        right.addWidget(self.crystallinity_label)
        self.peak_table = QTableWidget(0, len(PEAK_COLUMNS), self)
        self.peak_table.setObjectName("peakWindowTable")
        self.peak_table.setHorizontalHeaderLabels(list(PEAK_COLUMNS))
        self.peak_table.verticalHeader().hide()
        self.peak_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.peak_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.peak_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.peak_table.horizontalHeader().setSectionResizeMode(len(PEAK_COLUMNS) - 1, QHeaderView.Stretch)
        header = self.peak_table.horizontalHeader()  # the stretched Note column no narrower than its heading
        width = header.fontMetrics().horizontalAdvance("Note") + 24
        header.setMinimumSectionSize(max(header.minimumSectionSize(), width))
        self.peak_table.setWordWrap(True)  # the Note column: its whole text, wrapped
        self.peak_table.setColumnHidden(REFLECTION_COLUMN, True)
        self.peak_table.setMinimumHeight(110)
        right.addWidget(self.peak_table, 2)
        self.details_label = QLabel(self)
        self.details_label.setWordWrap(True)
        self.details_label.setProperty("gimapRole", "muted")
        self.details_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        right.addWidget(self.details_label)

        footer = QHBoxLayout()
        self.feedback = QLabel(self)
        self.feedback.setWordWrap(True)
        self.feedback.setTextFormat(Qt.PlainText)
        self.feedback.setTextInteractionFlags(Qt.TextSelectableByMouse)
        footer.addWidget(self.feedback, 1)
        self.narrow_button = QPushButton("Narrow Window", self)  # (shown when the window decides a peak's width)
        self.narrow_button.setToolTip(NARROW_TIP)
        self.narrow_button.hide()
        footer.addWidget(self.narrow_button)
        self.buttons = QDialogButtonBox(self)
        self.fit_button = self.buttons.addButton("Fit", QDialogButtonBox.ActionRole)
        self.fit_button.setProperty("gimapRole", "primary")
        self.fit_button.setToolTip("Fit the peaks and the halo in the window (Ctrl+Return)")
        self.save_button = self.buttons.addButton("Save Table…", QDialogButtonBox.ActionRole)
        self.save_button.setToolTip("The peaks as a CSV table with its settings, and a JSON record beside it")
        self.save_button.setEnabled(False)
        self.methods_button = QToolButton(self)  # (its arrow: in English or in Chinese, as in Export)
        self.methods_button.setText("Copy Methods Text")
        self.methods_button.setPopupMode(QToolButton.MenuButtonPopup)
        methods_menu = QMenu(self.methods_button)
        self.methods_english = methods_menu.addAction("Copy in English")
        self.methods_chinese = methods_menu.addAction("Copy in Chinese")
        self.methods_button.setMenu(methods_menu)
        self.buttons.addButton(self.methods_button, QDialogButtonBox.ActionRole)
        self.methods_button.setToolTip("A paragraph for a paper's Methods: how the curve was made and how its peaks "
                                       "were fitted, in the program's language (the arrow: in English or Chinese)")
        self.methods_button.setEnabled(False)
        self.batch_button = self.buttons.addButton("Use in Batch Export", QDialogButtonBox.ActionRole)
        self.batch_button.setToolTip(
            "Batch Export ▸ Fitting fits these peaks in every frame, each frame starting from the one before")
        self.batch_button.setEnabled(False)
        self.ring_button = self.buttons.addButton("d Along the Ring…", QDialogButtonBox.ActionRole)
        self.ring_button.setToolTip(RING_TIP)
        self.ring_button.setEnabled(False)
        self.close_button = self.buttons.addButton(QDialogButtonBox.Close)
        for button in self.buttons.buttons():
            if isinstance(button, QPushButton):  # (Copy Methods Text is a tool button, never the default)
                button.setAutoDefault(False)
        footer.addWidget(self.buttons)
        layout.addLayout(footer)

    def _window_group(self, parent):
        group = QGroupBox("Curve and window", parent)
        form = _form(group)
        self.curve_combo = QComboBox(group)
        self.curve_combo.setToolTip("Which I(q) curve of this frame to fit")
        form.addRow("Curve", self.curve_combo)
        self.low_spin = _q_spin(group)
        self.high_spin = _q_spin(group)
        form.addRow("Window from", self.low_spin)
        form.addRow("to", self.high_spin)
        hint = QLabel("Drag the shaded band or its edges on the plot to set the window.", group)
        hint.setWordWrap(True)
        hint.setProperty("gimapRole", "muted")
        form.addRow(hint)
        return group

    def _peaks_group(self, parent):
        group = QGroupBox("Peaks", parent)
        form = _form(group)
        self.peaks_label = QLabel(group)
        self.peaks_label.setObjectName("peakWindowPeaks")
        self.peaks_label.setWordWrap(True)
        self.peaks_label.setProperty(DATA_VALUES, True)
        form.addRow(self.peaks_label)
        buttons = QHBoxLayout()
        self.find_button = QPushButton("Find Peaks", group)
        self.find_button.setToolTip("Start from the peaks the automatic search finds in the window")
        self.remove_peak_button = QPushButton("Remove Peak", group)
        self.remove_peak_button.setToolTip("Remove the peak selected in the table; none selected: the last one added")
        self.clear_peaks_button = QPushButton("Clear", group)
        self.clear_peaks_button.setToolTip("No peaks: add them by clicking the plot")
        buttons.addWidget(self.find_button)
        buttons.addWidget(self.remove_peak_button)
        buttons.addWidget(self.clear_peaks_button)
        buttons.addStretch(1)
        form.addRow(buttons)
        typed = QHBoxLayout()
        self.add_peak_spin = QDoubleSpinBox(group)
        self.add_peak_spin.setObjectName("peakWindowAddAt")
        self.add_peak_spin.setRange(-100.0, 100.0)
        self.add_peak_spin.setDecimals(4)
        self.add_peak_spin.setSingleStep(0.001)
        self.add_peak_spin.setSuffix(" Å⁻¹")
        self.add_peak_spin.setToolTip("Where to add a starting peak, on the plot's x axis: the q of a reflection the "
                                      "search did not start on (a shoulder, the second of a close pair)")
        self.add_peak_button = QPushButton("Add Peak", group)
        self.add_peak_button.setToolTip("Add a starting peak at the position typed beside it, as a click on the plot "
                                        "does")
        typed.addWidget(QLabel("At", group))
        typed.addWidget(self.add_peak_spin)
        typed.addWidget(self.add_peak_button)
        typed.addStretch(1)
        form.addRow(typed)
        hint = QLabel("Click the plot, or type a position and press Add Peak, to add a peak; drag its line to move "
                      "it; Remove Peak, or a right-click on the line, removes it.", group)
        hint.setWordWrap(True)
        hint.setProperty("gimapRole", "muted")
        form.addRow(hint)
        self.shape_combo = QComboBox(group)
        for text, key in PEAK_SHAPES:
            self.shape_combo.addItem(text, key)
        self.shape_combo.setToolTip("One shape for every peak; the pseudo-Voigt fits one Lorentzian fraction η for all")
        form.addRow("Peak shape", self.shape_combo)
        return group

    def _halo_group(self, parent):
        group = QGroupBox("Amorphous halo", parent)
        form = _form(group)
        self.halo_combo = QComboBox(group)
        for text, key in HALO_CHOICES:
            self.halo_combo.addItem(text, key)
        self.halo_combo.setToolTip(
            "A broad amorphous component under the peaks. With it, the fit gives the apparent crystallinity Xc.")
        form.addRow("Halo", self.halo_combo)
        self.halo_width_spin = _q_spin(group, 0.25, decimals=3, maximum=10.0)
        self.halo_width_spin.setToolTip("The halo is at least this wide (FWHM) and 3 × the widest peak")
        self.halo_width_label = QLabel("At least", group)
        form.addRow(self.halo_width_label, self.halo_width_spin)
        row = QHBoxLayout()
        self.amorphous_label = QLabel("No amorphous curve", group)
        self.amorphous_label.setWordWrap(True)
        self.amorphous_button = QToolButton(group)
        self.amorphous_button.setText("Amorphous Curve…")
        self.amorphous_button.setPopupMode(QToolButton.InstantPopup)
        self.amorphous_menu = QMenu(self.amorphous_button)
        self.amorphous_file_action = self.amorphous_menu.addAction("From a File…")
        self.amorphous_file_action.setToolTip("An I(q) table of the amorphous state (q in Å⁻¹ in the first column)")
        self.amorphous_frame_action = self.amorphous_menu.addAction("The Curve of This Frame")
        self.amorphous_frame_action.setToolTip(
            "The chosen curve of the frame shown in Analyze now (open the amorphous frame first, e.g. the melt or "
            "the first frame of a crystallisation)")
        self.amorphous_button.setMenu(self.amorphous_menu)
        row.addWidget(self.amorphous_label, 1)
        row.addWidget(self.amorphous_button)
        self.amorphous_row = QWidget(group)
        self.amorphous_row.setLayout(row)
        row.setContentsMargins(0, 0, 0, 0)
        form.addRow(self.amorphous_row)
        return group

    def _size_section(self, parent):
        section = AdvancedSection(
            "Crystallite size (Scherrer)",
            "L = 2πK / FWHM; without the instrument's width L is a lower bound; in GIWAXS give the footprint", parent)
        form = QFormLayout()
        self.shape_factor_spin = QDoubleSpinBox(section)
        self.shape_factor_spin.setRange(0.5, 2.0)
        self.shape_factor_spin.setDecimals(2)
        self.shape_factor_spin.setSingleStep(0.05)
        self.shape_factor_spin.setValue(0.9)
        self.shape_factor_spin.setToolTip("The Scherrer constant K (0.9 for crystallites of about equal sides)")
        form.addRow("K", self.shape_factor_spin)
        self.instrument_spin = _q_spin(section, 0.0, decimals=5, maximum=1.0, optional=True)
        self.instrument_spin.setSingleStep(0.001)
        self.instrument_spin.setSpecialValueText("not known")
        self.instrument_spin.setToolTip(
            "The FWHM a perfect crystal gives in this set-up, removed in quadrature. A .poni holds no width: open a "
            "frame of a calibrant of large crystallites (LaB₆, Si, CeO₂) taken in this set-up, Run Automatic "
            "Analysis, and press Use as Instrument Resolution under its peak table; or type it here")
        form.addRow("Instrument FWHM", self.instrument_spin)
        # Where Instrument FWHM came from when a calibrant's rings gave it (Use as Instrument Resolution), and Clear.
        resolution_row = QHBoxLayout()
        resolution_row.setContentsMargins(0, 0, 0, 0)
        self.resolution_label = QLabel(section)
        self.resolution_label.setObjectName("peakWindowResolution")
        self.resolution_label.setWordWrap(True)
        self.resolution_label.setProperty("gimapRole", "muted")
        resolution_row.addWidget(self.resolution_label, 1)
        self.resolution_clear = QPushButton("Clear", section)
        self.resolution_clear.setObjectName("peakWindowResolutionClear")
        self.resolution_clear.setToolTip("Stop taking Instrument FWHM from the calibrant's rings")
        resolution_row.addWidget(self.resolution_clear, 0, Qt.AlignTop)
        self.resolution_use = QPushButton("Use Them", section)  # a calibrant kept from an earlier session
        self.resolution_use.setObjectName("peakWindowResolutionUse")
        self.resolution_use.setToolTip("Take Instrument FWHM from these rings, for frames of this set-up")
        self.resolution_use.hide()
        resolution_row.addWidget(self.resolution_use, 0, Qt.AlignTop)
        self.resolution_row = QWidget(section)
        self.resolution_row.setLayout(resolution_row)
        self.resolution_row.hide()
        form.addRow(self.resolution_row)
        self.beam_height_spin = _mm_spin(section, 3, 5.0, 0.005)
        self.beam_height_spin.setToolTip(
            "The beam's height (FWHM) at the sample. In GIWAXS the beam lights height / sin αi of the sample, and a "
            "ring from every point of it lands elsewhere on the detector: each peak is fitted convolved with that "
            "footprint, so its FWHM is the crystallites' own")
        form.addRow("Beam height", self.beam_height_spin)
        self.sample_length_spin = _mm_spin(section, 1, 200.0, 1.0)
        self.sample_length_spin.setToolTip(
            "The sample's length along the beam: the footprint ends there (the sample centred on the beam). "
            "Either value alone is enough: the length alone when the beam lights the whole sample")
        form.addRow("Sample length", self.sample_length_spin)
        section.add_layout(form)
        self.footprint_label = QLabel(section)
        self.footprint_label.setWordWrap(True)
        self.footprint_label.setProperty("gimapRole", "muted")
        self.footprint_label.hide()
        section.add_widget(self.footprint_label)
        self.size_section = section
        return section
