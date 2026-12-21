"""Measured geometry and optional substrate of a Predict run, shared by the single and batch panels."""

from __future__ import annotations

import math

from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout,
)

from src.gimap.app.presentation.i18n import language_changed, tr, trf

from ..application.substrate_level import CUSTOM, HC_KEV_NM, SUBSTRATE_CHOICES, Substrate

EDIT_CUT = "Cut geometry and substrate…"
ON_SUBSTRATE = "four-term DWBA on {substrate}"
BAD_ANGLES = "Enter both cut angles between 0° and 90° for the known substrate."
BAD_NUMBER = "Enter a finite number for {field}."
TABLE_RANGE = "The material table covers 4.9–30 keV. Enter δ and β at this energy."
LAYER_MATERIAL = "Layer material"
"""Top layer: δ and β typed, or a material of the table (SiO₂ for a thermally oxidised wafer) at the beam's λ."""


class PredictSubstrateDialog(QDialog):
    def __init__(self, cut, parent=None, *, batch=False, record=None):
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
        self.support.setCurrentIndex(max(0, self.support.findData(substrate.get("material", ""))))
        self.delta = self._field("Substrate δ", substrate.get("delta"))
        self.beta = self._field("Substrate β", substrate.get("beta"))
        grazing = cut.get("grazing") or {}
        self.incidence = self._field("Incidence angle αi (°)", grazing.get("alpha_i"))
        self.exit = self._field("Exit angle αf (°)", grazing.get("alpha_f"))
        self.beam_unit = QComboBox()
        self.beam_unit.addItem(tr("Wavelength (nm)"), "wavelength")
        self.beam_unit.addItem(tr("Photon energy (keV)"), "energy")
        self.beam = QLineEdit(str(grazing.get("wavelength", "")))
        form.addRow(self.beam_unit, self.beam)
        self.coated = QCheckBox(tr("Top layer"))
        form.addRow(self.coated)
        layers = substrate.get("layers") or ()
        layer = layers[0] if layers else {}
        self.lower_layers = list(layers[1:])
        self.coated.setChecked(bool(layers))
        self.thickness = self._field("Layer thickness (nm)", layer.get("thickness_nm"))
        self.layer_material = QComboBox()
        for key, label in SUBSTRATE_CHOICES:
            if key:  # (the typed constants last, as in the substrate combo)
                self.layer_material.addItem(tr(label), key)
        self.form.addRow(tr(LAYER_MATERIAL), self.layer_material)
        self.layer_material.setCurrentIndex(self.layer_material.findData(
            _table_material(layer, grazing.get("wavelength")) or CUSTOM))
        self.layer_delta = self._field("Layer δ", layer.get("delta"))
        self.layer_beta = self._field("Layer β", layer.get("beta"))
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

    def _copy_record(self):
        self.beam_unit.setCurrentIndex(self.beam_unit.findData("wavelength"))
        self.incidence.setText(str(self.record_angle))
        self.beam.setText(str(self.record_wavelength))
        if self.record_exit:
            self.exit.setText(str(self.record_exit))

    def _field(self, title, value):
        field = QLineEdit("" if value is None else str(value))
        self.form.addRow(tr(title), field)
        return field

    def _wavelength(self):
        """The beam field in nm, or None while it holds no positive number."""
        try:
            beam = float(self.beam.text().replace(",", "."))
        except ValueError:
            return None
        if not (math.isfinite(beam) and beam > 0):
            return None
        return beam if self.beam_unit.currentData() == "wavelength" else HC_KEV_NM / beam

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
        try:
            value = float(self.beam.text().replace(",", "."))
        except ValueError:
            return
        if math.isfinite(value) and value > 0:
            self.beam.setText(str(HC_KEV_NM / value))

    def refresh(self, *_):
        material = self.support.currentData()
        self.coated.setVisible(bool(material))
        rows = ((material == CUSTOM, (self.delta, self.beta)),
                (material and self.coated.isChecked(),
                 (self.thickness, self.layer_material, self.layer_delta, self.layer_beta)),
                (material or not self.batch, (self.incidence, self.exit, self.beam)))
        for visible, fields in rows:
            for field in fields:
                self.form.labelForField(field).setVisible(bool(visible))
                field.setVisible(bool(visible))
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
        beam = self._number(self.beam, self.beam_unit.currentText())
        if beam <= 0:
            raise ValueError(tr("Wavelength and photon energy must be positive."))
        wavelength = beam if self.beam_unit.currentData() == "wavelength" else HC_KEV_NM / beam
        if not (0 <= alpha_i < 90 and 0 <= alpha_f < 90):
            raise ValueError(tr("Cut angles must be at least 0° and below 90°."))
        cut = dict(grazing=dict(wavelength=wavelength, alpha_i=alpha_i, alpha_f=alpha_f))
        if material:
            if not (alpha_i and alpha_f):
                raise ValueError(tr(BAD_ANGLES))
            support = {"material": material}
            if material == CUSTOM:
                support.update(delta=self._number(self.delta, "Substrate δ"), beta=self._number(self.beta, "Substrate β"))
            if self.coated.isChecked():
                top = dict(thickness_nm=self._number(self.thickness, "Layer thickness (nm)"))
                layer_material = self.layer_material.currentData()
                if layer_material == CUSTOM:
                    top.update(delta=self._number(self.layer_delta, "Layer δ"),
                               beta=self._number(self.layer_beta, "Layer β"))
                else:  # the table's values at this λ, not the rounded ones shown
                    try:
                        delta, beta = Substrate(layer_material).optical(wavelength)
                    except ValueError as exc:
                        raise ValueError(tr(TABLE_RANGE)) from exc
                    top.update(delta=float(delta), beta=float(beta))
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
    for key, _label in SUBSTRATE_CHOICES:
        if key in ("", CUSTOM):
            continue
        try:
            known = Substrate(key).optical(wavelength)
        except ValueError:
            continue
        if all(math.isclose(value, table, rel_tol=1e-9, abs_tol=1e-15) for value, table in zip((delta, beta), known)):
            return key
    return None
