"""Measured geometry and optional substrate of a Predict run, shared by the single and batch panels."""

from __future__ import annotations

import math

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout,
)

from src.gimap.app.presentation.i18n import language_changed, tr, trf

from ..application.substrate_level import CUSTOM, HC_KEV_NM, LAYER_CHOICES, SUBSTRATE_CHOICES, Substrate

EDIT_CUT = "Cut geometry and substrate…"
ON_SUBSTRATE = "four-term DWBA on {substrate}"
INSIDE_SPREAD = "particles spread through the top layer of {substrate}: four waves of its field"
INSIDE_DEPTH = "particles {depth} nm deep in the top layer of {substrate}: four waves of its field"
INSIDE_THICK = "particles inside a layer thicker than the beam reaches ({substrate})"
BAD_ANGLES = "Enter both cut angles between 0° and 90° for the known substrate."
BAD_NUMBER = "Enter a finite number for {field}."
TABLE_RANGE = "The material table covers 4.9–30 keV. Enter δ and β at this energy."
LAYER_MATERIAL = "Layer material"
"""Top layer: δ and β typed, or a material of the table (SiO₂ for a thermally oxidised wafer) at the beam's λ."""
PLACEMENT_CHOICES = (("surface", "On the top surface"), ("spread", "Spread through the top layer"),
                     ("depth", "All at one depth in the top layer"))
"""Where the particles are (``Substrate.placement``): on the surface, or inside the top layer (Physics and Methods
9.21)."""
PLACEMENT_TIP = ("Particles inside the layer (nanoparticles in a polymer film, pores in an oxide, the domains of a "
                 "block copolymer) scatter with the layer's own field: refraction and absorption in the layer change "
                 "the curve.")
DEPTH = "Depth of their centres (nm)"
NO_LAYER = "Tick Top layer and enter the layer the particles are in."
THICK = "Thicker than the beam reaches (the substrate under it does not count)"
THICK_MISSING = "Enter the layer's thickness, or tick Thicker than the beam reaches."
NO_BEAM = "Enter the photon energy or the wavelength of the beam."
DEFAULT_WAVELENGTH = 0.1
"""Model's λ before anyone entered one (``fit_model.INFO``): with both angles at 0 the dialog leaves the beam empty,
so that no energy is taken without being entered."""


class PredictSubstrateDialog(QDialog):
    def __init__(self, cut, parent=None, *, batch=False, record=None, beam_unit="wavelength"):
        """``beam_unit``: how the beam is shown (``wavelength`` or ``energy``), the one chosen last time."""
        super().__init__(parent)
        self.setWindowTitle(tr("Cut geometry and substrate"))
        self.setMinimumWidth(360)
        self.batch = batch
        layout = QVBoxLayout(self)
        if not batch:
            self._record_panel(layout, record or {})
        form = QFormLayout()
        layout.addLayout(form)
        self.form = form
        self.support = QComboBox()
        for key, label in SUBSTRATE_CHOICES:
            self.support.addItem(tr(label), key)
        form.addRow(tr("Substrate"), self.support)
        substrate = cut.get("substrate") or {}
        layers = substrate.get("layers") or ()
        placed = substrate.get("placement") or "surface"
        # a layer thicker than the beam reaches is saved as the substrate the particles are in or on
        thick = not layers and (placed != "surface" or bool(substrate.get("under")))
        shown = (substrate.get("under") or CUSTOM) if thick else substrate.get("material", "")
        self.support.setCurrentIndex(max(0, self.support.findData(shown)))
        self.delta = self._field("Substrate δ", None if thick else substrate.get("delta"))
        self.beta = self._field("Substrate β", None if thick else substrate.get("beta"))
        grazing = cut.get("grazing") or {}
        self.incidence = self._field("Incidence angle αi (°)", grazing.get("alpha_i"))
        self.exit = self._field("Exit angle αf (°)", grazing.get("alpha_f"))
        self.beam_unit = QComboBox()
        self.beam_unit.addItem(tr("Wavelength (nm)"), "wavelength")
        self.beam_unit.addItem(tr("Photon energy (keV)"), "energy")
        self.beam_unit.setCurrentIndex(max(0, self.beam_unit.findData(beam_unit)))
        self._unit = self.beam_unit.currentData()
        self.beam = QLineEdit()
        self._shown = None  # (unit, text, λ in nm): the value shown, kept whole (12.398 keV, not 0.100003 nm rounded)
        wavelength = grazing.get("wavelength")
        entered = wavelength and (grazing.get("alpha_i") or grazing.get("alpha_f") or wavelength != DEFAULT_WAVELENGTH)
        if entered:
            self._show_beam(float(wavelength))
        self.beam.setPlaceholderText(tr(NO_BEAM))
        form.addRow(self.beam_unit, self.beam)
        self.coated = QCheckBox(tr("Top layer"))
        form.addRow(self.coated)
        layer = layers[0] if layers else {}
        self.lower_layers = list(layers[1:])
        self.coated.setChecked(bool(layers))
        self.thickness = self._field("Layer thickness (nm)", layer.get("thickness_nm"))
        self.layer_material = QComboBox()
        for key, label in LAYER_CHOICES:  # (the typed constants last, as in the substrate combo)
            self.layer_material.addItem(tr(label), key)
        self.form.addRow(tr(LAYER_MATERIAL), self.layer_material)
        self.layer_material.setCurrentIndex(self.layer_material.findData(
            layer.get("material") or _table_material(layer, grazing.get("wavelength")) or CUSTOM))
        self.layer_delta = self._field("Layer δ", layer.get("delta"))
        self.layer_beta = self._field("Layer β", layer.get("beta"))
        self.placement = QComboBox()
        self.placement.setObjectName("fitParticlePlacement")
        for key, label in PLACEMENT_CHOICES:
            self.placement.addItem(tr(label), key)
        self.placement.setToolTip(tr(PLACEMENT_TIP))
        self.form.addRow(tr("Particles"), self.placement)
        if thick:
            self.coated.setChecked(True)
            medium = substrate.get("medium") or _table_material(substrate, wavelength) or CUSTOM
            self.layer_material.setCurrentIndex(self.layer_material.findData(medium))
            self.layer_delta.setText(str(substrate.get("delta", "")))
            self.layer_beta.setText(str(substrate.get("beta", "")))
        self.placement.setCurrentIndex(max(0, self.placement.findData(placed)))
        self.thick = QCheckBox(tr(THICK))
        self.thick.setObjectName("fitLayerThick")
        self.thick.setChecked(thick)
        self.form.addRow(self.thick)
        self.depth = self._field(DEPTH, substrate.get("depth_nm"))
        self.level_note = QLabel()
        self.level_note.setWordWrap(True)
        layout.addWidget(self.level_note)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setProperty("gimapRole", "warning")
        layout.addWidget(self.note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        self.beam_unit.currentIndexChanged.connect(self._convert)
        self.support.currentIndexChanged.connect(self.refresh)
        self.layer_material.currentIndexChanged.connect(self._fill_layer)
        self.beam.textChanged.connect(self._fill_layer)
        self._fill_layer()
        self.coated.toggled.connect(self.refresh)
        self.thick.toggled.connect(self.refresh)
        self.placement.currentIndexChanged.connect(self.refresh)
        for field in self.findChildren(QLineEdit):
            field.textChanged.connect(self.refresh)
        language_changed().connect(self.refresh)
        self.refresh()

    def _record_panel(self, layout, record):
        native = record.get("source") == "native_detector_columns"
        def positive(key, limit):
            value = record.get(key)
            if native and type(value) in (float, int) and 0 < value < limit:
                return float(value)
            return None

        self.record_angle = positive("alpha_i_deg", 90)
        self.record_wavelength = positive("wavelength_nm", math.inf)
        self.record_exit = positive("alpha_f_deg", 90) if record.get("cut", "horizontal") == "horizontal" else None
        self.record_note = QLabel()
        self.record_note.setWordWrap(True)
        self.record_note.setMinimumWidth(360)
        layout.addWidget(self.record_note)
        lines = []
        if native and record.get("source_points") and record.get("displayed_points"):
            lines.append(trf("File: {total} points · With selected halves: {shown}",
                             total=record["source_points"], shown=record["displayed_points"]))
        if native and record.get("intensity_unit") == "counts_per_pixel":
            lines.append(tr("Intensity: counts/pixel"))
        if self.record_exit and self.record_angle and self.record_wavelength:
            lines.append(trf("Analyze record: αi {angle} · αf {exit} · λ {wave}", angle=f"{self.record_angle:g}°",
                             exit=f"{self.record_exit:.4g}°", wave=f"{self.record_wavelength:g} nm"))
        elif self.record_angle or self.record_wavelength:
            lines.append(trf("Analyze record: αi {angle} · λ {wave}",
                             angle=f"{self.record_angle:g}°" if self.record_angle else "—",
                             wave=f"{self.record_wavelength:g} nm" if self.record_wavelength else "—"))
        else:
            lines.append(tr("No Analyze geometry loaded. Check the model settings against this measurement."))
        self.record_note.setText("\n".join(lines))
        self.record_exit = self.record_exit if self.record_angle and self.record_wavelength else None
        self.copy_record = QPushButton(tr("Copy αi, αf and λ to model fields" if self.record_exit
                                          else "Copy αi and λ to model fields"))
        self.copy_record.setVisible(bool(self.record_angle and self.record_wavelength))
        self.copy_record.clicked.connect(self._copy_record)
        layout.addWidget(self.copy_record)
        title = QLabel(tr("Model settings · Check the substrate separately" if self.record_exit
                          else "Model settings · Check αf and substrate separately"))
        title.setWordWrap(True)
        layout.addWidget(title)

    def keyPressEvent(self, event):
        """Return in a field goes to the next field: OK takes the values only when it is pressed."""
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and isinstance(self.focusWidget(), QLineEdit):
            self.focusNextChild()
            return
        super().keyPressEvent(event)

    def _show_beam(self, wavelength):
        unit = self.beam_unit.currentData()
        text = f"{wavelength if unit == 'wavelength' else HC_KEV_NM / wavelength:.6g}"
        self._shown = (unit, text, wavelength)
        self.beam.setText(text)

    def _copy_record(self):
        self.beam_unit.setCurrentIndex(self.beam_unit.findData("wavelength"))
        self.incidence.setText(str(self.record_angle))
        self._show_beam(float(self.record_wavelength))
        if self.record_exit:
            self.exit.setText(str(self.record_exit))

    def _field(self, title, value):
        field = QLineEdit("" if value is None else str(value))
        self.form.addRow(tr(title), field)
        return field

    def _wavelength(self, unit=None):
        """The beam field in nm (read in ``unit``, by default the one chosen), or None while it holds no positive
        number."""
        unit = unit or self.beam_unit.currentData()
        text = self.beam.text().strip()
        if self._shown and self._shown[:2] == (unit, text):
            return self._shown[2]
        try:
            beam = float(text.replace(",", "."))
        except ValueError:
            return None
        if not (math.isfinite(beam) and beam > 0):
            return None
        return beam if unit == "wavelength" else HC_KEV_NM / beam

    def _fill_layer(self, *_):
        """δ and β of a table material at the beam's λ, shown in the layer's fields (read only)."""
        material = self.layer_material.currentData()
        tabled = material != CUSTOM
        for field in (self.layer_delta, self.layer_beta):
            field.setReadOnly(tabled)
        wavelength = self._wavelength()
        if not tabled or wavelength is None:
            return
        try:
            delta, beta = Substrate(material).optical(wavelength)
        except ValueError:  # beyond the table: said by ``cut`` at OK
            return
        self.layer_delta.setText(f"{delta:.6g}")
        self.layer_beta.setText(f"{beta:.6g}")

    def _convert(self):
        """The beam in the unit just chosen (6 digits shown: 12.3984 keV, not 12.398419839999999; kept whole)."""
        wavelength = self._wavelength(self._unit)
        self._unit = self.beam_unit.currentData()
        if wavelength is not None:
            self._show_beam(wavelength)

    def refresh(self, *_):
        material = self.support.currentData()
        self.coated.setVisible(bool(material))
        inside = self.placement.currentData() != "surface" and not self.batch
        thick = bool(material) and self.coated.isChecked() and self.thick.isChecked() and not self.batch
        rows = ((material == CUSTOM and not thick, (self.delta, self.beta)),  # (under a thick layer: does not count)
                (material and self.coated.isChecked(),
                 (self.thickness, self.layer_material, self.layer_delta, self.layer_beta)),
                (material and not self.batch, (self.placement,)),  # (1D Predict of many curves: on the surface)
                (inside and self.placement.currentData() == "depth", (self.depth,)),
                (material or not self.batch, (self.incidence, self.exit, self.beam)))
        for visible, fields in rows:
            for field in fields:
                self.form.labelForField(field).setVisible(bool(visible))
                field.setVisible(bool(visible))
        self.thick.setVisible(bool(material and self.coated.isChecked() and not self.batch))
        self.thickness.setEnabled(not thick)
        try:
            current = self.cut()
            message = ""
        except ValueError as exc:
            message = str(exc)
        level = ""
        if not self.batch and not message:
            angles = current["grazing"]
            if not angles["alpha_i"] and not angles["alpha_f"]:
                level = tr("Both angles are zero. The effective interface model uses qz = 0.")
            elif not angles["alpha_f"]:
                level = tr("Single-angle Born term. The model uses αf = 0° even if the exit angle is unknown.")
            elif not angles["alpha_i"]:
                level = tr("Single-angle Born term. The model uses αi = 0°.")
        self.level_note.setText(level)
        self.level_note.setVisible(bool(level))
        self.note.setText(message)
        self.note.setVisible(bool(message))
        self.ok.setEnabled(not message)

    def _layer_constants(self, wavelength) -> dict:
        """δ and β of the top layer at ``wavelength``: typed, or the table's (not the rounded ones shown)."""
        if self.layer_material.currentData() == CUSTOM:
            return dict(delta=self._number(self.layer_delta, "Layer δ"), beta=self._number(self.layer_beta, "Layer β"))
        try:
            delta, beta = Substrate(self.layer_material.currentData()).optical(wavelength)
        except ValueError as exc:
            raise ValueError(tr(TABLE_RANGE)) from exc
        return dict(delta=float(delta), beta=float(beta))

    def _number(self, field, label, *, blank=None):
        text = field.text().strip().replace(",", ".")
        if not text and blank is not None:
            return blank
        try:
            value = float(text)
        except ValueError:
            value = math.nan
        if not math.isfinite(value):
            raise ValueError(trf(BAD_NUMBER, field=tr(label)))
        return value

    def cut(self):
        material = self.support.currentData()
        if not material and self.batch:
            return {}
        alpha_i = self._number(self.incidence, "Incidence angle αi (°)", blank=0.)
        alpha_f = self._number(self.exit, "Exit angle αf (°)", blank=0.)
        if not self.beam.text().strip():
            if alpha_i or alpha_f or material:
                raise ValueError(tr(NO_BEAM))
            return dict(grazing=dict(wavelength=DEFAULT_WAVELENGTH, alpha_i=0., alpha_f=0.))  # (q_z = 0: λ unused)
        beam = self._number(self.beam, self.beam_unit.currentText())
        if beam <= 0:
            raise ValueError(tr("Wavelength and photon energy must be positive."))
        wavelength = self._wavelength()
        if not (0 <= alpha_i < 90 and 0 <= alpha_f < 90):
            raise ValueError(tr("Cut angles must be at least 0° and below 90°."))
        cut = dict(grazing=dict(wavelength=wavelength, alpha_i=alpha_i, alpha_f=alpha_f))
        if material:
            if not (alpha_i and alpha_f):
                raise ValueError(tr(BAD_ANGLES))
            support = {"material": material}
            placement = "surface" if self.batch else self.placement.currentData()
            thick = self.coated.isChecked() and self.thick.isChecked() and not self.batch
            if material == CUSTOM and not thick:
                support.update(delta=self._number(self.delta, "Substrate δ"), beta=self._number(self.beta, "Substrate β"))
            if placement != "surface" and not self.coated.isChecked():
                raise ValueError(tr(NO_LAYER))
            if placement != "surface":
                support["placement"] = placement
                if placement == "depth":
                    support["depth_nm"] = self._number(self.depth, DEPTH)
            if placement != "surface" and not thick and not self.thickness.text().strip():
                raise ValueError(tr(THICK_MISSING))
            if thick:
                # a layer thicker than the beam reaches: a semi-infinite medium, which takes the substrate's place
                # (the particles in it or on it); its name and what lies under it are kept to be shown again
                medium = self.layer_material.currentData()
                support.update(material=CUSTOM, under=material, medium="" if medium == CUSTOM else medium,
                               **self._layer_constants(wavelength))
                cut["substrate"] = Substrate.from_dict(support).to_dict()
                return cut
            if self.coated.isChecked():
                top = dict(thickness_nm=self._number(self.thickness, "Layer thickness (nm)"))
                top.update(self._layer_constants(wavelength))  # (the table's values at this λ, not those shown)
                if self.layer_material.currentData() != CUSTOM:  # (named: taken at the cut's λ from then on)
                    top["material"] = self.layer_material.currentData()
                support["layers"] = [top, *self.lower_layers]
            elif self.lower_layers:
                support["layers"] = self.lower_layers
            try:
                known = Substrate.from_dict(support)
                known.optical(wavelength)
            except ValueError as exc:
                raise ValueError(tr(TABLE_RANGE if str(exc).startswith("The table of substrates") else str(exc))) from exc
            cut["substrate"] = known.to_dict()
        return cut


def _table_material(layer, wavelength):
    """The table material whose δ and β at ``wavelength`` a saved layer holds (to show it chosen again), or None."""
    try:
        delta, beta, wavelength = float(layer["delta"]), float(layer["beta"]), float(wavelength)
    except (KeyError, TypeError, ValueError):
        return None
    for key, _label in LAYER_CHOICES:
        if key == CUSTOM:
            continue
        try:
            known = Substrate(key).optical(wavelength)
        except ValueError:
            continue
        if all(math.isclose(value, table, rel_tol=1e-9, abs_tol=1e-15) for value, table in zip((delta, beta), known)):
            return key
    return None
