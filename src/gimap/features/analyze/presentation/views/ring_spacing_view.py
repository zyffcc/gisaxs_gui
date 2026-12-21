"""Layout of d Along the Ring: the peak, the answer, d against sin²ψ, and how far the geometry moves it."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox, QDialogButtonBox, QHBoxLayout, QLabel, QVBoxLayout

from src.gimap.app.presentation.components import AdvancedSection
from src.gimap.app.presentation.components.curve_plot import CurvePlot
from src.gimap.app.presentation.i18n import DATA_VALUES

INTRO = ("The peak fitted again in sectors of 10° of χ, and a straight line of d against sin²ψ: d⊥ at ψ = 0 (q along "
         "the surface normal: planes parallel to the substrate) and d∥ at ψ = 90° (q in the plane). ψ is the angle of q "
         "from the surface normal, |χ| of the frame (not the Sample roll ψ of Geometry).")


def _label(parent, role: str = "") -> QLabel:
    label = QLabel(parent)
    label.setWordWrap(True)
    label.setTextFormat(Qt.PlainText)
    label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    if role:
        label.setProperty("gimapRole", role)
    return label


class RingSpacingView:
    def setup_ui(self):
        self.setWindowTitle("d Along the Ring")
        self.resize(680, 640)
        layout = QVBoxLayout(self)
        self.intro_label = _label(self, "muted")
        self.intro_label.setText(INTRO)
        layout.addWidget(self.intro_label)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Peak", self))
        self.peak_combo = QComboBox(self)
        self.peak_combo.setProperty(DATA_VALUES, True)
        self.peak_combo.setToolTip("One peak of the window's fit: it should be one family of planes")
        controls.addWidget(self.peak_combo)
        controls.addStretch(1)
        layout.addLayout(controls)
        self.source_label = _label(self, "muted")
        layout.addWidget(self.source_label)
        self.result_label = _label(self)
        self.result_label.setObjectName("ringSpacingResult")
        font = self.result_label.font()
        font.setBold(True)
        self.result_label.setFont(font)
        layout.addWidget(self.result_label)
        self.before_label = _label(self, "warning")
        self.before_label.setObjectName("ringSpacingBefore")
        self.before_label.hide()
        layout.addWidget(self.before_label)
        self.geometry_label = _label(self, "muted")
        self.geometry_label.setObjectName("ringSpacingGeometry")
        layout.addWidget(self.geometry_label)
        self.plot = CurvePlot("", self, log_y=False, sides=False)
        self.plot.log_check.hide()
        self.plot.marks_button.hide()
        self.plot.set_labels("sin²ψ", "d (Å)")
        self.plot.set_empty_text("Fitting the sectors…")
        layout.addWidget(self.plot, 1)
        self.key_label = _label(self, "muted")
        layout.addWidget(self.key_label)
        self.details_section = AdvancedSection(
            "How it was determined", "The directions used, the sectors left out, the errors, and how to read the "
            "difference", self)
        self.details_label = _label(self.details_section, "muted")
        self.details_section.add_widget(self.details_label)
        layout.addWidget(self.details_section)
        self.buttons = QDialogButtonBox(self)
        self.save_button = self.buttons.addButton("Save Table…", QDialogButtonBox.ActionRole)
        self.save_button.setToolTip("The sectors as a CSV table with the line and its settings, and a JSON record")
        self.save_button.setEnabled(False)
        self.methods_button = self.buttons.addButton("Copy Methods Text", QDialogButtonBox.ActionRole)
        self.methods_button.setToolTip("Copy a Methods paragraph: how the frame was reduced, how the window was fitted "
                                       "and how d was measured along the ring")
        self.methods_button.setEnabled(False)
        self.close_button = self.buttons.addButton(QDialogButtonBox.Close)
        for button in self.buttons.buttons():
            button.setAutoDefault(False)
        layout.addWidget(self.buttons)
