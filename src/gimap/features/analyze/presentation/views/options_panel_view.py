"""Option sections of Analyze (frames, corrections, GIWAXS cuts), placed in the process steps."""

from __future__ import annotations

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation.components import AdvancedSection, SegmentedControl

from ..frames_model import MAX_SUM
from .command_bar import ElidedLabel
from .film_controls import FilmControls
from .normalisation_view import NormalisationView
from .reduction_errors_view import ReductionErrorsView

X_AXIS_ITEMS = (("q", "q"), ("2θ", "two_theta"))


def _spin(parent, low, high, value, decimals=3, step=0.01, suffix="") -> QDoubleSpinBox:
    spin = QDoubleSpinBox(parent)
    spin.setDecimals(decimals)
    spin.setRange(low, high)
    spin.setSingleStep(step)
    spin.setValue(value)
    spin.setKeyboardTracking(False)
    if suffix:
        spin.setSuffix(suffix)
    return spin


def _hint(text: str, parent) -> QLabel:
    label = QLabel(text, parent)
    label.setWordWrap(True)
    label.setProperty("gimapRole", "muted")
    return label


class OptionsPanelView(NormalisationView, ReductionErrorsView):
    """Builds the option sections — frames, corrections, normalisation, GIWAXS cuts — that the process steps show."""

    def build_option_sections(self, parent: QWidget) -> None:
        self._frames_section(parent)
        self._corrections_section(parent)
        self._detector_errors_section(parent)
        self._normalisation_section(parent)
        self._intensity_section(parent)
        self._giwaxs_section(parent)

    def _frames_section(self, parent) -> AdvancedSection:
        section = AdvancedSection(
            "Frames",
            "Sum consecutive frames for better statistics: the frame shown plus the next "
            "ones (following files, or following frames of a NeXus file). Batch export and "
            "watching sum groups of this size.",
            parent,
            expanded=True,
        )
        self.frames_section = section
        form = QFormLayout()
        form.setHorizontalSpacing(8)
        self.sum_spin = QSpinBox(section)
        self.sum_spin.setObjectName("analyzeSumSpin")
        self.sum_spin.setRange(1, MAX_SUM)
        self.sum_spin.setSuffix(" frames")
        self.sum_spin.setSpecialValueText("1 frame (no sum)")
        self.sum_spin.setKeyboardTracking(False)
        form.addRow("Sum", self.sum_spin)
        section.add_layout(form)
        return section

    def _corrections_section(self, parent) -> AdvancedSection:
        section = AdvancedSection(
            "Corrections",
            "Applied to the frame before any cut, so curves, q map and exports all use them.",
            parent,
            expanded=True,
        )
        self.corrections_section = section
        self._dark_row(section)  # subtracted first, then the background
        background = QHBoxLayout()
        self.background_label = ElidedLabel("No background", section, padding=0)
        self.background_label.setProperty("gimapRole", "muted")
        self.background_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.background_button = QToolButton(section)
        self.background_button.setText("Choose…")
        self.background_button.setToolTip("Frame subtracted from every analysed frame")
        self.background_clear_button = QToolButton(section)
        self.background_clear_button.setText("×")
        self.background_clear_button.setAutoRaise(True)
        self.background_clear_button.setToolTip("Stop subtracting the background")
        background.addWidget(self.background_label, 1)
        background.addWidget(self.background_button)
        background.addWidget(self.background_clear_button)
        section.add_layout(background)
        form = QFormLayout()
        form.setHorizontalSpacing(8)
        background_scale = QHBoxLayout()
        self.background_scale_auto = QCheckBox("Auto", section)
        self.background_scale_auto.setObjectName("analyzeBackgroundScaleAuto")
        self.background_scale_auto.setToolTip(
            "Auto scales the background by each frame's dose over the background's: the ratio of the exposure "
            "times, or of the monitor chosen under Normalisation (times the exposure ratio when the exposure is "
            "also divided out); for SAXS in transmission also by T / T_B when both transmissions are entered. "
            "Where the headers give no ratio, Scale is used.")
        self.background_scale_spin = _spin(section, -1e6, 1e6, 1.0, decimals=4, step=0.05)
        self.background_scale_spin.setToolTip("Scale applied to the background after its dark subtraction.")
        background_scale.addWidget(self.background_scale_auto)
        background_scale.addWidget(self.background_scale_spin, 1)
        self.background_ratio_label = QLabel("", section)  # the dose ratio found, beside an entered scale
        self.background_ratio_label.setObjectName("analyzeBackgroundRatio")
        self.background_ratio_label.setWordWrap(True)
        self.background_ratio_label.hide()
        self.background_frame_spin = QSpinBox(section)
        self.background_frame_spin.setRange(0, 100000)
        self.background_frame_spin.setToolTip("Frame of a NeXus background file")
        form.addRow("Scale", background_scale)
        form.addRow("", self.background_ratio_label)
        self.background_transmission_row = QWidget(section)  # SAXS in transmission only (the page shows it)
        transmission = QHBoxLayout(self.background_transmission_row)
        transmission.setContentsMargins(0, 0, 0, 0)
        self.background_transmission_check = QCheckBox("Background transmission T_B", self.background_transmission_row)
        self.background_transmission_check.setToolTip(
            "The transmission of the background measurement against the empty beam: 1 for air or the empty beam, "
            "that of the empty cell or of the buffer in it. With the sample's Transmission T under Normalisation, "
            "Auto scales the background by the dose ratio times T / T_B.")
        self.background_transmission_spin = _spin(self.background_transmission_row, 0.0001, 1.0, 1.0, decimals=4,
                                                  step=0.01)
        self.background_transmission_spin.setEnabled(False)
        transmission.addWidget(self.background_transmission_check)
        transmission.addWidget(self.background_transmission_spin, 1)
        form.addRow(self.background_transmission_row)
        form.addRow("Frame", self.background_frame_spin)
        section.add_layout(form)
        self.background_dark_check = QCheckBox("Background is already\ndark-subtracted", section)
        section.add_widget(self.background_dark_check)
        dark = QFormLayout()
        dark.setRowWrapPolicy(QFormLayout.WrapLongRows)
        scale = QHBoxLayout()
        self.background_dark_auto = QCheckBox("Auto", section)
        self.background_dark_auto.setToolTip(
            "Auto uses the background-to-dark exposure ratio, or the sample dark scale if either time is missing.")
        self.background_dark_spin = _spin(section, 0, 1e6, 1.0, decimals=6, step=0.05)
        scale.addWidget(self.background_dark_auto)
        scale.addWidget(self.background_dark_spin, 1)
        dark.addRow("Dark scale for background", scale)
        section.add_layout(dark)
        self._flat_field_row(section)

        limits = QGridLayout()
        limits.setHorizontalSpacing(6)
        self.minimum_check = QCheckBox("Min", section)
        self.minimum_spin = _spin(section, -1e12, 1e12, 0.0, decimals=2, step=1.0)
        self.maximum_check = QCheckBox("Max", section)
        self.maximum_spin = _spin(section, -1e12, 1e12, 1e6, decimals=2, step=100.0)
        for check in (self.minimum_check, self.maximum_check):
            check.setToolTip("Pixels whose raw value is outside Min–Max are ignored")
        limits.addWidget(self.minimum_check, 0, 0)
        limits.addWidget(self.minimum_spin, 0, 1)
        limits.addWidget(self.maximum_check, 1, 0)
        limits.addWidget(self.maximum_spin, 1, 1)
        section.add_widget(_hint("Valid raw intensity:", section))
        section.add_layout(limits)
        guard = QFormLayout()
        guard.setHorizontalSpacing(8)
        self.gap_guard_spin = QSpinBox(section)
        self.gap_guard_spin.setObjectName("analyzeGapGuardSpin")
        self.gap_guard_spin.setRange(0, 20)
        self.gap_guard_spin.setSuffix(" px")
        self.gap_guard_spin.setSpecialValueText("off")
        self.gap_guard_spin.setKeyboardTracking(False)
        self.gap_guard_spin.setToolTip(
            "Also ignore pixels this close to detector gaps and bad pixels, which often read "
            "wrong and show up as spikes in cuts. Remembered between sessions."
        )
        guard.addRow("Gap guard", self.gap_guard_spin)
        section.add_layout(guard)
        refraction = QFormLayout()
        refraction.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.refraction_check = QCheckBox("Refraction in the film, αc", section)
        self.refraction_check.setObjectName("analyzeRefractionCheck")
        self.refraction_check.setToolTip(
            "q_z inside the film: k(√(sin²αf − sin²αc) + √(sin²αi − sin²αc)); q∥ does not change. Pixels below αc "
            "are left out of the maps and the cuts in q_z. Off: the kinematic q_z in vacuum."
        )
        self.critical_angle_spin = _spin(section, 0.01, 2.0, 0.15, decimals=3, step=0.005, suffix="°")
        self.critical_angle_spin.setObjectName("analyzeCriticalAngleSpin")
        self.critical_angle_spin.setToolTip(
            "Critical angle αc of the film at this energy: from its composition and density, or a phase in Phases "
            "(From composition…), or from the Yoneda band"
        )
        self.critical_angle_spin.setMaximumWidth(130)
        self.critical_angle_composition_button = QToolButton(section)
        self.critical_angle_composition_button.setObjectName("analyzeCriticalAngleComposition")
        self.critical_angle_composition_button.setText("From composition…")
        self.critical_angle_composition_button.setToolTip(
            "αc of the film from its chemical formula and density, or from a phase in Phases, at the wavelength of the "
            "frame; ticks Refraction in the film")
        angle = QHBoxLayout()
        angle.setContentsMargins(0, 0, 0, 0)
        angle.addWidget(self.critical_angle_spin)
        angle.addWidget(self.critical_angle_composition_button)
        angle.addStretch(1)
        refraction.addRow(self.refraction_check, angle)
        section.add_layout(refraction)
        return section

    def _flat_field_row(self, section) -> None:
        """The flat field (detector response): its file, Choose… and ×, and what it did to the frame shown."""
        flat = QHBoxLayout()
        self.flat_field_label = ElidedLabel("No flat field", section, padding=0)
        self.flat_field_label.setObjectName("analyzeFlatFieldLabel")
        self.flat_field_label.setProperty("gimapRole", "muted")
        self.flat_field_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.flat_field_button = QToolButton(section)
        self.flat_field_button.setObjectName("analyzeFlatFieldButton")
        self.flat_field_button.setText("Choose…")
        self.flat_field_button.setToolTip(
            "Choose a uniformly exposed frame D_ff. Each sample is divided by its normalised response F_ff."
        )
        self.flat_field_clear_button = QToolButton(section)
        self.flat_field_clear_button.setText("×")
        self.flat_field_clear_button.setAutoRaise(True)
        self.flat_field_clear_button.setToolTip("Stop dividing by the flat field")
        flat.addWidget(self.flat_field_label, 1)
        flat.addWidget(self.flat_field_button)
        flat.addWidget(self.flat_field_clear_button)
        section.add_layout(flat)
        self.flat_dark_check = QCheckBox("Flat is already dark-subtracted", section)
        section.add_widget(self.flat_dark_check)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.flat_floor_spin = _spin(section, 0, 0.999999, 0.05, decimals=6, step=0.01)
        self.flat_floor_spin.setToolTip("Leave out pixels whose normalised response F_ff is at or below this value.")
        form.addRow("Flat-field threshold", self.flat_floor_spin)
        section.add_layout(form)
        self.flat_field_status = _hint("", section)
        self.flat_field_status.setObjectName("analyzeFlatFieldStatus")
        self.flat_field_status.hide()
        section.add_widget(self.flat_field_status)

    def _intensity_section(self, parent) -> AdvancedSection:
        section = AdvancedSection(
            "Intensity corrections (GIWAXS)",
            "Ring orientation uses polarisation by default. Map and radial intensity corrections are optional.",
            parent,
            expanded=False,
        )
        self.intensity_section = section
        self.solid_angle_check = QCheckBox("Solid angle of each pixel (cos³2θ)", section)
        self.solid_angle_check.setObjectName("analyzeSolidAngleCheck")
        self.solid_angle_check.setToolTip(
            "Pixels far from the beam see a smaller solid angle (flat detector): divide by cos³2θ, 1 at the beam"
        )
        section.add_widget(self.solid_angle_check)
        polarization = QHBoxLayout()
        self.polarization_check = QCheckBox("Polarisation, factor", section)
        self.polarization_check.setObjectName("analyzePolarizationCheck")
        self.polarization_spin = _spin(section, -1.0, 1.0, 0.99, decimals=3, step=0.01)
        self.polarization_spin.setObjectName("analyzePolarizationSpin")
        self.polarization_spin.setToolTip(
            "pyFAI's polarisation factor: 0.95–0.99 at a synchrotron (horizontal), 0 for an unpolarised "
            "laboratory source, −1 vertical"
        )
        polarization.addWidget(self.polarization_check)
        polarization.addWidget(self.polarization_spin)
        polarization.addStretch(1)
        section.add_layout(polarization)
        self.polarization_spin.setMaximumWidth(130)
        # Ring orientation divides out polarisation also when the frame is not corrected: said under the frame's own.
        ring = QHBoxLayout()
        ring.setContentsMargins(22, 0, 0, 0)
        self.orientation_polar_check = QCheckBox("When off, still correct ring profiles I(χ)", section)
        self.orientation_polar_check.setObjectName("analyzeOrientationPolarCheck")
        self.orientation_polar_check.setToolTip(
            "Ring orientation (Hermans f, pole model) with the factor the wavelength indicates: 0.99 (synchrotron), "
            "0 at a laboratory Kα wavelength. With Polarisation ticked, the ring profiles use its factor.")
        ring.addWidget(self.orientation_polar_check)
        ring.addStretch(1)
        section.add_layout(ring)
        self.film_controls = FilmControls(section)
        section.add_widget(self.film_controls)
        self._lorentz_row(section)
        return section

    def _giwaxs_section(self, parent) -> AdvancedSection:
        section = AdvancedSection(
            "More cut settings",
            "χ = 0° is the surface normal, ±90° the sample plane.",
            parent,
            expanded=False,
        )
        self.giwaxs_section = section
        form = QFormLayout()
        form.setHorizontalSpacing(8)
        # The band widths are edited with the regions (views/regions_view.py places them there).
        self.in_plane_spin = _spin(parent, 0.5, 45.0, 10.0, decimals=1, step=1.0, suffix=" °")
        self.in_plane_spin.setToolTip("Half width of the in-plane sectors around χ = ±90°")
        self.out_of_plane_spin = _spin(parent, 0.5, 45.0, 10.0, decimals=1, step=1.0, suffix=" °")
        self.out_of_plane_spin.setToolTip("Half width of the out-of-plane sector around χ = 0°")
        self.bins_spin = QSpinBox(section)
        self.bins_spin.setRange(0, 20000)
        self.bins_spin.setSingleStep(50)
        self.bins_spin.setSpecialValueText("auto")
        self.bins_spin.setKeyboardTracking(False)
        self.x_axis_control = SegmentedControl(section)
        for text, value in X_AXIS_ITEMS:
            self.x_axis_control.addItem(text, value)
        form.addRow("Radial bins", self.bins_spin)
        form.addRow("I(q) axis", self.x_axis_control)
        section.add_layout(form)

        # The custom sector (set by the automation and the AI) is shown as a row of the regions;
        # its controls stay here, hidden, so both paths set the same widgets.
        self.sector_holder = QWidget(section)
        self.sector_holder.hide()
        holder = QVBoxLayout(self.sector_holder)
        self.sector_check = QCheckBox("Custom sector", self.sector_holder)
        self.sector_check.setToolTip("I(q) over a χ range, and I(χ) over its q range")
        holder.addWidget(self.sector_check)
        sector = QGridLayout()
        sector.setHorizontalSpacing(6)
        self.sector_chi_min = _spin(section, -90.0, 90.0, -30.0, decimals=1, step=1.0, suffix=" °")
        self.sector_chi_max = _spin(section, -90.0, 90.0, 30.0, decimals=1, step=1.0, suffix=" °")
        self.sector_q_min = _spin(section, 0.0, 100.0, 0.0, decimals=3)
        self.sector_q_min.setSpecialValueText("any")
        self.sector_q_max = _spin(section, 0.0, 100.0, 0.0, decimals=3)
        self.sector_q_max.setSpecialValueText("any")
        sector.addWidget(QLabel("χ", section), 0, 0)
        sector.addWidget(self.sector_chi_min, 0, 1)
        sector.addWidget(self.sector_chi_max, 0, 2)
        sector.addWidget(QLabel("q", section), 1, 0)
        sector.addWidget(self.sector_q_min, 1, 1)
        sector.addWidget(self.sector_q_max, 1, 2)
        self.sector_grid = QWidget(self.sector_holder)
        self.sector_grid.setLayout(sector)
        holder.addWidget(self.sector_grid)

        self.box_check = QCheckBox("q box", section)
        self.box_check.setToolTip(
            "I(qz) and I(q∥) inside a q∥–qz rectangle: tick it and type its edges below, or drag it on the q map"
        )
        section.add_widget(self.box_check)
        box = QGridLayout()
        box.setHorizontalSpacing(6)
        self.box_par_min = _spin(section, -100.0, 100.0, 0.2, decimals=3)
        self.box_par_max = _spin(section, -100.0, 100.0, 0.6, decimals=3)
        self.box_qz_min = _spin(section, -100.0, 100.0, 0.0, decimals=3)
        self.box_qz_max = _spin(section, -100.0, 100.0, 0.1, decimals=3)
        box.addWidget(QLabel("q∥", section), 0, 0)
        box.addWidget(self.box_par_min, 0, 1)
        box.addWidget(self.box_par_max, 0, 2)
        box.addWidget(QLabel("qz", section), 1, 0)
        box.addWidget(self.box_qz_min, 1, 1)
        box.addWidget(self.box_qz_max, 1, 2)
        self.box_grid = QWidget(section)
        self.box_grid.setLayout(box)
        section.add_widget(self.box_grid)
        self.box_hint = _hint("Values in Å⁻¹.", section)
        section.add_widget(self.box_hint)
        return section


__all__ = ["OptionsPanelView", "X_AXIS_ITEMS"]
