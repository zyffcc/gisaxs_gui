"""Layout of Combine Detector Positions: the frame on screen, the frames taken with the detector moved, the shift of
the one selected and what its overlap says."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox, QDialogButtonBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QPushButton,
    QSizePolicy, QSpinBox, QVBoxLayout,
)

INTRO = ("Frames of this sample taken with the detector moved fill the gaps of the frame on screen. Each is shifted "
         "by whole pixels onto it and combined by its exposure; the result opens as a new frame.")


SHIFT_TIP = ("How far the detector was moved, in pixels: the moved frame shows at (i − Δrow, j − Δcol) what the frame "
             "on screen shows at (i, j). Found from the overlap, or typed")
GUARD_TIP = ("Pixels this close to a module gap or a bad pixel are left out of each frame before the frames are "
             "combined (edge pixels often read wrong). For this combination only: Corrections ▸ Gap guard stays as "
             "it is")
CHECK_TIP = ("Match: how alike the two frames are where both have data (1: identical; counting noise lowers it). "
             "Overlap: their intensity at the same dose, and whether the pattern differs beyond counting noise")


def _shift_box(parent):
    box = QDoubleSpinBox(parent)
    box.setRange(-10000.0, 10000.0)
    box.setDecimals(2)
    box.setSingleStep(1.0)
    box.setKeyboardTracking(False)
    return box


class DetectorPositionsView:
    def setup_positions_view(self):
        self.setWindowTitle("Combine Detector Positions")
        self.resize(640, 520)
        layout = QVBoxLayout(self)
        intro = QLabel(INTRO, self)
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self.reference_label = QLabel(self)
        self.reference_label.setWordWrap(True)
        layout.addWidget(self.reference_label)

        frames = QGroupBox("Frames at other detector positions", self)
        frames_layout = QHBoxLayout(frames)
        self.frames_list = QListWidget(frames)
        # The room left over (at least about three rows): the lines under a frame need theirs first.
        self.frames_list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.frames_list.setMinimumHeight(4 * self.fontMetrics().height() + 8)
        frames_layout.addWidget(self.frames_list, 1)
        buttons = QVBoxLayout()
        self.add_button = QPushButton("Add Frames…", frames)
        self.remove_button = QPushButton("Remove", frames)
        for button in (self.add_button, self.remove_button):
            button.setAutoDefault(False)
            buttons.addWidget(button)
        buttons.addStretch(1)
        frames_layout.addLayout(buttons)
        layout.addWidget(frames, 1)

        guard_row = QHBoxLayout()
        guard_caption = QLabel("Gap guard of the frames", self)
        guard_caption.setToolTip(GUARD_TIP)
        guard_row.addWidget(guard_caption, 0, Qt.AlignTop)
        self.guard_box = QSpinBox(self)
        self.guard_box.setRange(0, 20)
        self.guard_box.setSuffix(" px")
        self.guard_box.setKeyboardTracking(False)
        self.guard_box.setToolTip(GUARD_TIP)
        guard_row.addWidget(self.guard_box, 0, Qt.AlignTop)
        self.coverage_label = QLabel(self)
        self.coverage_label.setWordWrap(True)
        guard_row.addWidget(self.coverage_label, 1)
        layout.addLayout(guard_row)

        self.shift_group = QGroupBox("Shift of the selected frame", self)
        grid = QGridLayout(self.shift_group)
        grid.addWidget(QLabel("Δrow (px)", self.shift_group), 0, 0)
        self.rows_box = _shift_box(self.shift_group)
        self.rows_box.setToolTip(SHIFT_TIP)
        grid.addWidget(self.rows_box, 0, 1)
        grid.addWidget(QLabel("Δcol (px)", self.shift_group), 0, 2)
        self.cols_box = _shift_box(self.shift_group)
        self.cols_box.setToolTip(SHIFT_TIP)
        grid.addWidget(self.cols_box, 0, 3)
        self.find_button = QPushButton("Find from Overlap", self.shift_group)
        self.find_button.setAutoDefault(False)
        self.find_button.setToolTip("Find the shift again from where this frame and the frame on screen match best")
        grid.addWidget(self.find_button, 0, 4)
        self.pixel_label = QLabel(self.shift_group)
        grid.addWidget(self.pixel_label, 1, 0, 1, 5)
        self.scale_check = QCheckBox("Scale this frame to the overlap", self.shift_group)
        self.scale_check.setToolTip("Put this frame on the dose of the frame on screen by the intensity of their "
                                    "overlap: for an exposure time or monitor that is missing or wrong")
        grid.addWidget(self.scale_check, 2, 0, 1, 5, Qt.AlignLeft)
        self.check_label = QLabel(self.shift_group)
        self.check_label.setWordWrap(True)
        self.check_label.setToolTip(CHECK_TIP)
        grid.addWidget(self.check_label, 3, 0, 1, 5)
        grid.setColumnStretch(5, 1)
        layout.addWidget(self.shift_group)

        self.status_label = QLabel(self)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel, self)
        self.combine_button = self.buttons.addButton("Combine and Open…", QDialogButtonBox.AcceptRole)
        for button in self.buttons.buttons():  # Enter in a shift box must not combine
            button.setAutoDefault(False)
            button.setDefault(False)
        layout.addWidget(self.buttons)
