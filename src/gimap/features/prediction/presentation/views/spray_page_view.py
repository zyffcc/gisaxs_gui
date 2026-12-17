"""Static layout of the 2D Prediction page (behaviour in ``presentation/page.py``).

A command bar (the run folder, the substrate, Stop and Save), what GIMaP found of the run as chips, and the options
that are rarely needed, folded. Below, the sample as it is now: its pattern beside the values, the course of one value
over the run beside the next incidence angle. Before a run is chosen, an empty state says what to do. A status line
closes the page.
"""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components import (
    CurvePlot,
    DetectorView,
    EmptyState,
    ErrorBanner,
    FlowLayout,
    SegmentedControl,
)
from src.gimap.app.presentation.components.table_copy import enable_table_copy

from ..elided_label import ElidedLabel
from ..values_table import ValuesTable

CHIPS = ("frames", "geometry", "pulses", "substrate", "network")
"""What GIMaP finds of a run, in the order of the chips."""
SUBSTRATES = (("Silicon", "si"), ("Cellulose film", "cnf"))
PICTURES = (("Measured", "measured"), ("Measured and model", "compare"), ("Residual", "residual"))
EMPTY_TITLE = "Follow a spray run"
EMPTY_TEXT = ("Choose the folder the frames of a spray run are written into, or a run that is finished. GIMaP finds "
              "the geometry, the incidence angles, the spray pulses and the frames of the bare substrate by itself. "
              "It then says for every new frame what the gold on the surface looks like, how sure that is, and which "
              "incidence angle would tell most next.")
PICTURE_TIPS = ("The frame's counts per pixel and second",
                "Left half: measured (both sides of the pattern added up); right half: the fitted model",
                "(Measured − model) in standard deviations: counting noise, 5 % model error and the noise of the "
                "substrate's frames")
BARE_TIP = ("How many of the first frames show the bare substrate. From the spray log: every frame that ended before "
            "its first pulse.")
BARE_AUTOMATIC = "From the spray log"
FILM_TIP = ("Thickness of the dry cellulose film, before the first pulse (measured, e.g. by ellipsometry or X-ray "
            "reflectivity). How the film's own scattering changes is computed from it.")
SHARE_TIP = ("The share of the dry film's volume that is cellulose: its density over that of cellulose "
             "(1.5 g/cm³). The rest is pores.")
FILM_UNKNOWN, SHARE_UNKNOWN = "Not known: 200 nm", "Not known: 70 %"
SUM_TIP = "Frames at the same angle are added up while together they cover at most this time."
CONTEXT_TIP = ("Frames at other incidence angles belong to the same state when they are at most this much older and "
               "no pulse came between.")
RECORD_TIP = ("Every state, fit, ranking and decision with versions, checksums and settings (run.jsonl), and the "
              "values as a table (states.csv)")
NETWORK_TIP = ("A trained network (.npz with its .json record beside it) is copied into GIMaP's user data folder and "
               "used for the runs on its substrate.")


def _card(parent: QWidget, name: str) -> tuple[QFrame, QVBoxLayout]:
    card = QFrame(parent)
    card.setObjectName(name)
    card.setProperty("sprayCard", True)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(10, 8, 10, 8)
    layout.setSpacing(6)
    return card, layout


def _heading(text: str, parent: QWidget) -> QLabel:
    label = QLabel(text, parent)
    label.setProperty("gimapRole", "strong")
    return label


def _muted(parent: QWidget, name: str, text: str = "") -> QLabel:
    label = QLabel(text, parent)
    label.setObjectName(name)
    label.setWordWrap(True)
    label.setProperty("gimapRole", "muted")
    return label


class SprayPageView:
    def setup_ui(self, page: QWidget) -> None:
        page.setObjectName("sprayPage")
        root = QVBoxLayout(page)
        root.setContentsMargins(12, 10, 12, 6)
        root.setSpacing(8)
        root.addWidget(self._command_bar(page))
        line = QHBoxLayout()
        line.addWidget(self._chip_row(page), 1)
        line.addWidget(self._options_toggle(page), 0, Qt.AlignRight | Qt.AlignTop)
        root.addLayout(line)
        self.banner = ErrorBanner("", "", page, dismissible=False)
        self.banner.setObjectName("sprayBanner")
        self.banner.hide()
        root.addWidget(self.banner)
        root.addWidget(self._options(page))
        self.body = QStackedWidget(page)
        self.body.setObjectName("sprayBody")
        self.empty_page = self._empty(page)
        self.dashboard = self._dashboard(page)
        self.body.addWidget(self.empty_page)
        self.body.addWidget(self.dashboard)
        root.addWidget(self.body, 1)
        root.addLayout(self._status_row(page))

    # -- top ---------------------------------------------------------------------------------------------------

    def _command_bar(self, page: QWidget) -> QFrame:
        bar = QFrame(page)
        bar.setObjectName("sprayCommandBar")
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(8)
        self.open_button = QPushButton("Choose Run Folder…", bar)
        self.open_button.setObjectName("sprayOpen")
        self.open_button.setProperty("gimapPrimaryAction", True)
        self.open_button.setToolTip("The folder the frames are written into, or a finished run; a folder can also be "
                                    "dropped on the page")
        self.folder_label = ElidedLabel("", bar)
        self.folder_label.setObjectName("sprayFolder")
        self.substrate_label = QLabel("Substrate", bar)
        self.substrate_control = SegmentedControl(bar)
        self.substrate_control.setObjectName("spraySubstrate")
        for text, key in SUBSTRATES:
            self.substrate_control.addItem(text, key)
        self.substrate_control.setItemToolTip(0, "A silicon wafer. Frames of the bare wafer make the analysis more "
                                                 "reliable; without them its scattering is modelled.")
        self.substrate_control.setItemToolTip(1, "A film of cellulose nanofibrils on silicon. Frames of the bare film "
                                                 "at every incidence angle are needed.")
        self.stop_button = QPushButton("Stop", bar)
        self.stop_button.setObjectName("sprayStop")
        self.stop_button.setToolTip("End the analysis; the results stay, and the record is finished")
        self.again_button = QPushButton("Analyse Again", bar)
        self.again_button.setObjectName("sprayAgain")
        self.again_button.setToolTip("Analyse the run from its first frame again (in a new record)")
        self.save_button = QToolButton(bar)
        self.save_button.setObjectName("spraySave")
        self.save_button.setText("Save")
        self.save_button.setToolTip("Save the values as a table or the plots; the record is written by itself")
        self.save_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self.save_button)
        self.save_table_action = menu.addAction("Table of the Values…")
        self.save_course_action = menu.addAction("Plot of the Course…")
        self.save_pattern_action = menu.addAction("Picture of the Pattern…")
        menu.addSeparator()
        self.record_copy_action = menu.addAction("Save a Copy of This Record…")
        self.open_record_action = menu.addAction("Open the Record's Folder")
        self.save_button.setMenu(menu)
        row.addWidget(self.open_button)
        row.addWidget(self.folder_label, 1)
        row.addWidget(self.substrate_label)
        row.addWidget(self.substrate_control)
        row.addWidget(self.stop_button)
        row.addWidget(self.again_button)
        row.addWidget(self.save_button)
        return bar

    def _chip_row(self, page: QWidget) -> QWidget:
        self.chip_row = QWidget(page)
        self.chip_row.setObjectName("sprayChips")
        layout = FlowLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.chip_row.setLayout(layout)
        self.chips: dict[str, QLabel | QPushButton] = {}
        for key in CHIPS:
            if key == "substrate":
                chip = QPushButton(self.chip_row)
                chip.setCursor(Qt.PointingHandCursor)
                chip.setEnabled(False)
            else:
                chip = QLabel("", self.chip_row)
            chip.setProperty("sprayChip", True)
            chip.setProperty("state", "pending")
            layout.addWidget(chip)
            self.chips[key] = chip
            if key == "frames":
                self.mode_button = QPushButton(self.chip_row)
                layout.addWidget(self.mode_button)
                self.mode_button.hide()
        self.chip_row.hide()
        return self.chip_row

    def _options_toggle(self, page: QWidget) -> QToolButton:
        self.options_button = QToolButton(page)
        self.options_button.setObjectName("sprayOptionsButton")
        self.options_button.setText("Options")
        self.options_button.setToolTip("How frames are combined, what is fitted and where the record goes")
        self.options_button.setCheckable(True)
        self.options_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.options_button.setArrowType(Qt.RightArrow)
        return self.options_button

    def _options(self, page: QWidget) -> QFrame:
        section = self.options_card = QFrame(page)
        section.setObjectName("sprayOptions")
        section.setProperty("sprayCard", True)
        section.hide()
        columns = QHBoxLayout(section)
        columns.setContentsMargins(12, 8, 12, 8)
        columns.setSpacing(28)
        left, right = QFormLayout(), QFormLayout()
        for form in (left, right):
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            form.setVerticalSpacing(8)
            form.setHorizontalSpacing(12)
        self.bare_spin = QSpinBox(section)
        self.bare_spin.setRange(0, 1000)
        self.bare_spin.setSpecialValueText(BARE_AUTOMATIC)
        self.bare_spin.setToolTip(BARE_TIP)
        left.addRow("First frames that show the bare substrate", self.bare_spin)
        self.film_spin, self.share_spin = QDoubleSpinBox(section), QDoubleSpinBox(section)
        for spin, name, largest, unit, unknown, tip in (
                (self.film_spin, "Dry film: thickness", 5000.0, " nm", FILM_UNKNOWN, FILM_TIP),
                (self.share_spin, "Dry film: cellulose", 100.0, " %", SHARE_UNKNOWN, SHARE_TIP)):
            spin.setDecimals(1)
            spin.setRange(0.0, largest)
            spin.setSuffix(unit)
            spin.setSpecialValueText(unknown)
            spin.setToolTip(tip)
            left.addRow(name, spin)
        self.film_rows = [w for spin in (self.film_spin, self.share_spin) for w in (left.labelForField(spin), spin)]
        self.sum_spin = QDoubleSpinBox(section)
        self.sum_spin.setRange(0.0, 600.0)
        self.sum_spin.setSuffix(" s")
        self.sum_spin.setToolTip(SUM_TIP)
        left.addRow("Add up frames over", self.sum_spin)
        self.context_spin = QDoubleSpinBox(section)
        self.context_spin.setRange(0.0, 600.0)
        self.context_spin.setSuffix(" s")
        self.context_spin.setToolTip(CONTEXT_TIP)
        left.addRow("Use frames at other angles for", self.context_spin)
        self.fit_check = QCheckBox("Fit the model to the states", section)
        self.fit_check.setToolTip("Off: only the network's estimates; single states can still be fitted")
        left.addRow(self.fit_check)
        self.mask_label, self.mask_button, self.mask_clear = self._path_row(section, "sprayMask", "Choose…", "Clear")
        right.addRow("Mask", self._row(section, self.mask_label, self.mask_button, self.mask_clear))
        self.record_check = QCheckBox("Write a record", section)
        self.record_check.setToolTip(RECORD_TIP)
        right.addRow(self.record_check)
        self.record_label, self.record_button, self.record_clear = self._path_row(
            section, "sprayRecord", "Choose…", "Default")
        right.addRow("Record folder", self._row(section, self.record_label, self.record_button, self.record_clear))
        self.network_button = QPushButton("Install a Network…", section)
        self.network_button.setObjectName("sprayInstallNetwork")
        self.network_button.setToolTip(NETWORK_TIP)
        right.addRow("Network", self._row(section, self.network_button))
        columns.addLayout(left, 1)
        columns.addLayout(right, 1)
        return section

    @staticmethod
    def _path_row(parent: QWidget, name: str, choose: str, clear: str) -> tuple[QLabel, QPushButton, QPushButton]:
        label = ElidedLabel("", parent)
        label.setObjectName(name)
        return label, QPushButton(choose, parent), QPushButton(clear, parent)

    @staticmethod
    def _row(parent: QWidget, *widgets: QWidget) -> QWidget:
        box = QWidget(parent)
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        for widget in widgets:
            row.addWidget(widget, 1 if isinstance(widget, QLabel) else 0)
        if not any(isinstance(widget, QLabel) for widget in widgets):
            row.addStretch(1)
        return box

    def _empty(self, page: QWidget) -> QWidget:
        holder = QWidget(page)
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        self.empty_state = EmptyState(EMPTY_TITLE, EMPTY_TEXT, holder, action_text="Choose Run Folder…")
        self.empty_state.setMaximumWidth(720)
        self.example_button = QPushButton("Try the Example Run", self.empty_state)
        self.example_button.setObjectName("sprayExample")
        self.example_button.setToolTip("A simulated run: gold spheres of 10 and 50 nm sprayed onto silicon (36 frames, "
                                       "44 MB, made on this computer)")
        inner = self.empty_state.layout()
        inner.insertWidget(inner.indexOf(self.empty_state.action_button) + 1, self.example_button)
        layout.addWidget(self.empty_state, 1, Qt.AlignHCenter)
        return holder

    # -- the state -----------------------------------------------------------------------------------------------

    def _dashboard(self, page: QWidget) -> QSplitter:
        rows = QSplitter(Qt.Vertical, page)
        rows.setObjectName("sprayRows")
        top, bottom = QSplitter(Qt.Horizontal, rows), QSplitter(Qt.Horizontal, rows)
        top.setObjectName("sprayTop")
        bottom.setObjectName("sprayBottom")
        for splitter in (rows, top, bottom):
            splitter.setHandleWidth(8)
            splitter.setChildrenCollapsible(False)
        top.addWidget(self._pattern_card(top))
        top.addWidget(self._values_card(top))
        bottom.addWidget(self._course_card(bottom))
        bottom.addWidget(self._angles_card(bottom))
        for splitter in (top, bottom):
            splitter.setStretchFactor(0, 1)
            splitter.setStretchFactor(1, 1)
            splitter.setSizes([640, 600])
        rows.addWidget(top)
        rows.addWidget(bottom)
        rows.setStretchFactor(0, 3)
        rows.setStretchFactor(1, 2)
        rows.setSizes([460, 260])
        self.rows_splitter, self.top_splitter, self.bottom_splitter = rows, top, bottom
        return rows

    def _pattern_card(self, parent: QWidget) -> QFrame:
        card, layout = _card(parent, "sprayPatternCard")
        row = QHBoxLayout()
        self.state_label = _heading("", card)
        self.state_label.setObjectName("sprayState")
        self.frame_label = ElidedLabel("", card)
        self.frame_label.setObjectName("sprayFrame")
        self.frame_label.setProperty("gimapRole", "muted")
        self.previous_button, self.next_button = QToolButton(card), QToolButton(card)
        self.previous_button.setArrowType(Qt.LeftArrow)
        self.previous_button.setToolTip("The state before")
        self.next_button.setArrowType(Qt.RightArrow)
        self.next_button.setToolTip("The next state")
        self.newest_check = QCheckBox("Follow the newest", card)
        self.newest_check.setToolTip("Always show the newest state; choosing another one turns this off")
        self.newest_check.setChecked(True)
        row.addWidget(self.state_label)
        self.frames_button = QPushButton(card)
        self.frames_button.setToolTip("Show the exposures in this image")
        self.frames_button.hide()
        row.addWidget(self.frames_button)
        row.addStretch(1)
        row.addWidget(self.newest_check)
        row.addWidget(self.previous_button)
        row.addWidget(self.next_button)
        layout.addLayout(row)
        layout.addWidget(self.frame_label)
        tools = QHBoxLayout()
        self.picture_control = SegmentedControl(card)
        self.picture_control.setObjectName("sprayPicture")
        for text, key in PICTURES:
            self.picture_control.addItem(text, key)
        for index, tip in enumerate(PICTURE_TIPS):
            self.picture_control.setItemToolTip(index, tip)
        self.angle_combo = QComboBox(card)
        self.angle_combo.setObjectName("sprayAngle")
        self.angle_combo.setToolTip("The incidence angle of the frame shown")
        tools.addWidget(self.picture_control)
        tools.addStretch(1)
        tools.addWidget(self.angle_combo)
        layout.addLayout(tools)
        self.pattern_view = DetectorView(card)
        self.pattern_view.setObjectName("sprayPattern")
        self.pattern_view.set_aspect_locked(False)
        layout.addWidget(self.pattern_view, 1)
        return card

    def _values_card(self, parent: QWidget) -> QFrame:
        card, layout = _card(parent, "sprayValuesCard")
        row = QHBoxLayout()
        row.addWidget(_heading("Values", card))
        self.source_label = _muted(card, "spraySource")
        self.source_label.setWordWrap(False)
        row.addWidget(self.source_label, 1)
        self.fit_button = QPushButton("Fit This State", card)
        self.fit_button.setObjectName("sprayFit")
        self.sem_button = QPushButton("SEM Comparison…", card)
        self.sem_button.setObjectName("spraySem")
        self.sem_button.setToolTip("Compare the sphere sizes of this state with a SEM image")
        row.addWidget(self.fit_button)
        row.addWidget(self.sem_button)
        layout.addLayout(row)
        self.warning_label = QLabel("", card)
        self.warning_label.setObjectName("sprayWarning")
        self.warning_label.setWordWrap(True)
        self.warning_label.setProperty("gimapRole", "warning")
        self.warning_label.hide()
        layout.addWidget(self.warning_label)
        self.values_table = ValuesTable(card)
        self.values_table.setObjectName("sprayValues")
        layout.addWidget(self.values_table, 1)
        self.values_note = _muted(card, "sprayValuesNote")
        layout.addWidget(self.values_note)
        return card

    def _course_card(self, parent: QWidget) -> QFrame:
        card, layout = _card(parent, "sprayCourseCard")
        self.course_plot = CurvePlot("", card, log_y=False, sides=False)
        self.course_plot.setObjectName("sprayCourse")
        self.course_plot.log_check.setText("Log")
        layout.addWidget(self.course_plot, 1)
        return card

    def _angles_card(self, parent: QWidget) -> QFrame:
        card, layout = _card(parent, "sprayAnglesCard")
        row = QHBoxLayout()
        row.addWidget(_heading("Next incidence angle", card))
        self.angles_source = _muted(card, "sprayAnglesSource")
        self.angles_source.setWordWrap(False)
        row.addWidget(self.angles_source, 1)
        layout.addLayout(row)
        self.angles_text = _muted(card, "sprayAnglesText")
        layout.addWidget(self.angles_text)
        self.angles_box = QWidget(card)
        self.angles_box.setObjectName("sprayAnglesBox")
        layout.addWidget(self.angles_box)
        self.decision_label = QLabel("", card)
        self.decision_label.setObjectName("sprayDecision")
        self.decision_label.setWordWrap(True)
        self.decision_label.hide()
        layout.addWidget(self.decision_label)
        layout.addStretch(1)
        return card

    def _status_row(self, page: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        self.status_label = ElidedLabel("", page)
        self.status_label.setObjectName("sprayStatus")
        self.status_progress = QProgressBar(page)
        self.status_progress.setObjectName("sprayProgress")
        self.status_progress.setMaximumWidth(220)
        self.status_progress.hide()
        row.addWidget(self.status_label, 1)
        row.addWidget(self.status_progress)
        return row


class ImageFramesDialog(QDialog):
    """Snapshot of the exposures at the angle displayed when the user requested the list."""

    def __init__(self, parent):
        super().__init__(parent)
        self.resize(800, 390)
        layout = QVBoxLayout(self)
        self.summary = QLabel(self)
        self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.summary)
        self.table = QTableWidget(self)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        enable_table_copy(self.table)
        layout.addWidget(self.table, 1)
        self.note = QLabel(self)
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Close, parent=self)
        self.buttons.rejected.connect(self.close)
        layout.addWidget(self.buttons)


__all__ = ["CHIPS", "EMPTY_TEXT", "EMPTY_TITLE", "ImageFramesDialog", "PICTURES", "SUBSTRATES", "SprayPageView"]
