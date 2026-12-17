"""The folded section “Distance from a known peak” of the Detector geometry dialog: layout only."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout, QLabel, QPushButton

from src.gimap.app.presentation.components import AdvancedSection

KNOWN_PEAK_TITLE = "Distance from a known peak"
KNOWN_PEAK_TIP = ("Set the sample–detector distance from one peak whose spacing you know: a reflection of the film or "
                  "the substrate, or a calibrant on the sample. The beam centre, the detector tilt and the wavelength "
                  "are kept as they are, so they should be right first.")
SPACING_TIP = "Spacing d of the known reflection in Å; q = 2π/d is shown beside it, to check the unit"
FIND_TIP = ("Find this peak in I(q) and the distance that puts it at the known spacing. The distance field above is "
            "filled in; Save Profile uses it")
CHOICE_TIP = "Several peaks lie near the known spacing: choose the one that is this reflection"
CHOOSE = "Choose the peak…"


def build_known_peak_section(owner, parent) -> AdvancedSection:
    """The section, with ``known_d_spin``, ``known_q_label``, ``known_peak_button``, ``known_peak_combo`` (hidden until
    several peaks qualify), ``known_peak_choice_label`` and ``known_peak_label`` set on ``owner``."""
    section = AdvancedSection(KNOWN_PEAK_TITLE, KNOWN_PEAK_TIP, parent)
    section.setObjectName("analyzeKnownPeakSection")
    form = QFormLayout()
    spacing = QHBoxLayout()
    owner.known_d_spin = QDoubleSpinBox(section)
    owner.known_d_spin.setObjectName("analyzeKnownSpacing")
    owner.known_d_spin.setRange(0.0, 1000.0)
    owner.known_d_spin.setDecimals(4)
    owner.known_d_spin.setSingleStep(0.01)
    owner.known_d_spin.setSuffix(" Å")
    owner.known_d_spin.setSpecialValueText("Required")
    owner.known_d_spin.setToolTip(SPACING_TIP)
    owner.known_q_label = QLabel(section)
    owner.known_q_label.setObjectName("analyzeKnownQ")
    owner.known_q_label.setToolTip(SPACING_TIP)
    spacing.addWidget(owner.known_d_spin, 1)
    spacing.addWidget(owner.known_q_label)
    form.addRow("Known spacing d", spacing)
    owner.known_peak_combo = QComboBox(section)
    owner.known_peak_combo.setObjectName("analyzeKnownPeakChoice")
    owner.known_peak_combo.setToolTip(CHOICE_TIP)
    owner.known_peak_choice_label = QLabel("Peak to use", section)
    form.addRow(owner.known_peak_choice_label, owner.known_peak_combo)
    owner.known_peak_combo.hide()
    owner.known_peak_choice_label.hide()
    section.add_layout(form)
    buttons = QHBoxLayout()
    owner.known_peak_button = QPushButton("Find Distance", section)
    owner.known_peak_button.setObjectName("analyzeKnownPeakFind")
    owner.known_peak_button.setAutoDefault(False)
    owner.known_peak_button.setToolTip(FIND_TIP)
    buttons.addWidget(owner.known_peak_button)
    buttons.addStretch(1)
    section.add_layout(buttons)
    owner.known_peak_label = QLabel(section)
    owner.known_peak_label.setObjectName("analyzeKnownPeakResult")
    owner.known_peak_label.setWordWrap(True)
    owner.known_peak_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    section.add_widget(owner.known_peak_label)
    return section


__all__ = ["CHOICE_TIP", "CHOOSE", "FIND_TIP", "KNOWN_PEAK_TIP", "KNOWN_PEAK_TITLE", "SPACING_TIP",
           "build_known_peak_section"]
