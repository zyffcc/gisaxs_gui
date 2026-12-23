"""Apply manual beam centres repeatedly and save detector geometry profiles.

The wavelength and the energy are one value in two units (typing one sets the other); the line under them says
where it came from — the file header, a ``.poni``, the profile in use, or the user — and, when nothing states it,
says so in the warning style: the fields then read “Required” and the geometry cannot be saved or exported until
one is typed (no wavelength is made up). The detector tilt is pyFAI's rot1, rot2, rot3 in degrees.
"""

from __future__ import annotations

import math
from typing import Optional

from PyQt5.QtCore import QSignalBlocker, pyqtSignal
from PyQt5.QtWidgets import QDialog, QWidget

from src.gimap.app.presentation.components.spin_input import replace_placeholder_on_click
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.theme import set_role

from ..application import DetectorGeometry, header_beam_center
from .known_peak_controls import KnownPeakControls
from .views.geometry_dialog_view import GeometryDialogView, PIXEL_NOTE_SIZED, PROFILE_NAME_WIDTH  # noqa: F401

HC_KEV_ANGSTROM = 12.398419843320026
SOURCE_HEADER, SOURCE_PONI, SOURCE_PROFILE, SOURCE_USER, SOURCE_NONE = "header", "poni", "profile", "user", ""
SOURCE_TEXTS = {
    SOURCE_HEADER: "Wavelength from the file header.",
    SOURCE_PONI: "Wavelength from {name}.",
    SOURCE_PROFILE: "Wavelength of profile “{name}”.",
    SOURCE_USER: "Wavelength entered by you.",
    SOURCE_NONE: "No wavelength or energy is known for this frame: enter one (q scales with it).",
}
WAVELENGTH_REQUIRED = "Enter the wavelength or the energy first: the file states none."
HEADER, PLACEHOLDER, ENTERED, FROM_FILE = "header", "placeholder", "entered", "file"
"""Where the distance and the beam centre in the fields came from (``FROM_FILE``: a .poni read into the dialog)."""
GEOMETRY_FROM_HEADER = {
    ("distance", "centre"): "Distance and beam centre from the file header: check them, headers are not always updated.",
    ("distance",): "Distance from the file header: check it, headers are not always updated.",
    ("centre",): "Beam centre from the file header: check it, headers are not always updated.",
}
GEOMETRY_PLACEHOLDER = {
    ("distance", "centre"): "The file states no distance and no beam centre: 1000 mm and the middle of the frame are "
                            "placeholders. Enter them, or calibrate on a standard.",
    ("distance",): "The file states no distance: 1000 mm is a placeholder. Enter it, find it from a known peak below, "
                   "or calibrate on a standard.",
    ("centre",): "The file states no beam centre: the middle of the frame is a placeholder. Enter it, or calibrate "
                 "on a standard.",
}
"""The line under the beam centre: where the distance and the centre a dialog opens with came from."""
PROFILE_CALIBRATED = "Saved profile {name}: calibrated in GIMaP on {standard} ({rings} rings, {date})."
PROFILE_CALIBRATED_UNDATED = "Saved profile {name}: calibrated in GIMaP on {standard} ({rings} rings)."
PROFILE_FROM = "Saved profile {name}: {source}."
"""The same line for the geometry of a saved profile: how the profile was made (``profile_line``)."""
SOURCE_PARTS = ((".poni loaded: ", ".poni loaded: {path}"),
                (".poni beside the frame: ", ".poni beside the frame: {path}"),
                (".poni opened with the frames: ", ".poni opened with the frames: {path}"))
"""The parts of a profile's stored source (English, as it was saved) that are shown in the interface language."""
FIELD_PARTS = {"distance": "distance: {name}", "beam centre": "beam centre: {name}", "wavelength": "wavelength: {name}"}
"""Where a value of a profile saved here came from (``source_text``): a file's name; the fixed words ("entered by
hand", "file header", "placeholder, not measured") have their whole part in the tables."""


def shown_source(source: str) -> str:
    """A profile's stored source with its known parts translated (a file's path or name as it is)."""
    parts = []
    for part in str(source or "").split(" · "):
        label, _sep, value = part.partition(": ")
        for prefix, template in SOURCE_PARTS:
            if part.startswith(prefix):
                part = trf(template, path=part[len(prefix):])
                break
        else:
            if tr(part) != part:  # a part the tables know: a standard's name, "distance: entered by hand" …
                part = tr(part)
            elif label == "wavelength" and value.startswith("profile "):
                part = trf("wavelength: profile {name}", name=value[len("profile "):])
            elif label in FIELD_PARTS and value:
                part = trf(FIELD_PARTS[label], name=value)  # a .poni's name
        parts.append(part)
    return " · ".join(parts)


def shown_profile_line(line: tuple[str, dict]) -> str:
    """The line of ``profile_line`` in the interface language: its standard and its stored source translated."""
    template, values = line
    shown = {**values, **{key: tr(values[key]) for key in ("standard",) if key in values},
             **({"source": shown_source(values["source"])} if "source" in values else {})}
    return trf(template, **shown)


def profile_line(profile) -> Optional[tuple[str, dict]]:
    """(template, values) of where the saved ``profile`` came from: its fitted calibration (standard, rings, date),
    else the source it was saved with; ``None`` without a profile."""
    if profile is None:
        return None
    found = getattr(profile, "geometry_calibration", None) or {}
    if found.get("status") == "fitted" and (found.get("standard_name") or found.get("standard")):
        standard, date = str(found.get("standard_name") or found.get("standard")), str(found.get("date") or "")[:10]
        values = {"name": profile.name, "standard": standard, "rings": str(int(found.get("rings") or 0))}
        return (PROFILE_CALIBRATED, {**values, "date": date}) if date else (PROFILE_CALIBRATED_UNDATED, values)
    source = str(getattr(profile, "source", "") or "").strip()
    return (PROFILE_FROM, {"name": profile.name, "source": source}) if source else None


def geometry_defaults(metadata: dict, shape: tuple[int, int]) -> dict:
    """Starting values from file metadata; the frame centre when the beam is unknown. The wavelength is ``None``
    when the file states neither it nor the energy (``wavelength_source`` says which); ``geometry_sources`` says
    whether the distance and the centre are the file header's or placeholders."""
    rows, columns = shape
    pixel_x = metadata.get("pixel_size_x_m") or 172e-6
    pixel_y = metadata.get("pixel_size_y_m") or pixel_x
    wavelength = metadata.get("wavelength_angstrom") or metadata.get("header_wavelength_angstrom")
    if not wavelength and metadata.get("energy_kev"):
        wavelength = HC_KEV_ANGSTROM / float(metadata["energy_kev"])
    distance = metadata.get("distance_m") or metadata.get("header_distance_m")
    center = None
    if metadata.get("beam_center_x_px") is not None and metadata.get("beam_center_y_px") is not None:
        center = (float(metadata["beam_center_x_px"]), float(metadata["beam_center_y_px"]))
    else:
        center = header_beam_center(metadata, shape)  # (None: none, or a placeholder far outside the frame)
    return {
        "distance_mm": float(distance or 1.0) * 1e3,
        "pixel_x_um": float(pixel_x) * 1e6,
        "pixel_y_um": float(pixel_y) * 1e6,
        "wavelength_angstrom": float(wavelength) if wavelength else None,
        "energy_kev": HC_KEV_ANGSTROM / float(wavelength) if wavelength else None,
        "wavelength_source": SOURCE_HEADER if wavelength else SOURCE_NONE,
        "center_x": center[0] if center is not None else columns / 2.0,
        "center_y": center[1] if center is not None else rows / 2.0,
        "geometry_sources": {"distance": HEADER if distance else PLACEHOLDER,
                             "centre": HEADER if center is not None else PLACEHOLDER},
        "incidence_deg": 0.0,
        "shape": (int(rows), int(columns)),
        "sample_roll_deg": 0.0,
        "rot1_deg": 0.0,
        "rot2_deg": 0.0,
        "rot3_deg": 0.0,
    }


class GeometryDialog(QDialog, GeometryDialogView, KnownPeakControls):
    unverified_rings = False
    applyCenterRequested = pyqtSignal()
    saveRequested = pyqtSignal()
    deleteRequested = pyqtSignal()
    validationFailed = pyqtSignal(str)
    loadPoniRequested = pyqtSignal()
    exportPoniRequested = pyqtSignal()
    knownPeakRequested = pyqtSignal(float, object)
    """Find Distance of “Distance from a known peak”: the spacing in Å and the chosen peak (``None``: not chosen)."""

    DELETED = 2
    """Legacy result retained for callers that compare the deleted result code."""

    def __init__(
        self,
        name: str,
        defaults: dict,
        parent: Optional[QWidget] = None,
        *,
        allow_delete: bool = False,
        center_step_px: float = 1.0,
    ):
        super().__init__(parent)
        self._orientation = defaults.get("orientation", 3)
        self.setup_geometry_ui(
            name, defaults, allow_delete=allow_delete, center_step_px=center_step_px,
        )
        self._shape = defaults.get("shape")
        self._show_pixel_note()
        self._exact_wavelength = defaults.get("wavelength_angstrom") or 0.
        self._exact_roll = defaults.get("sample_roll_deg", 0.0)
        self.roll_measurement = defaults.get("sample_roll_measurement")
        self.sample_roll_spin.valueChanged.connect(self._roll_typed)
        self._wavelength_source = (defaults.get("wavelength_source") or SOURCE_NONE,
                                   defaults.get("wavelength_source_name") or "")
        self.apply_button.clicked.connect(self.applyCenterRequested)
        self.save_button.clicked.connect(self._save_if_named)
        self.close_button.clicked.connect(self.reject)
        self.load_poni_button.clicked.connect(self.loadPoniRequested)
        self.export_poni_button.clicked.connect(self._export_if_known)
        if self.delete_button is not None:
            self.delete_button.clicked.connect(self.deleteRequested)
        self._geometry_fields = {
            self.distance_spin: "distance_mm", self.pixel_x_spin: "pixel_x_um", self.pixel_y_spin: "pixel_y_um",
            self.center_x_spin: "center_x", self.center_y_spin: "center_y", self.incidence_spin: "incidence_deg",
            self.rot1_spin: "rot1_deg", self.rot2_spin: "rot2_deg", self.rot3_spin: "rot3_deg",
        }
        self._original_values = {spin: (spin.value(), defaults[key]) for spin, key in self._geometry_fields.items()
                                 if key in defaults and spin.minimum() <= defaults[key] <= spin.maximum()}
        replace_placeholder_on_click(self.energy_spin, self.wavelength_spin, self.sample_roll_spin,
                                     *self._geometry_fields)
        self.wavelength_spin.valueChanged.connect(self._wavelength_typed)
        self.energy_spin.valueChanged.connect(self._energy_typed)
        self._show_wavelength_source()
        self._geometry_sources = dict(defaults.get("geometry_sources") or {})
        self._profile_line = defaults.get("profile_line")  # (template, values): where the saved profile came from
        self.distance_spin.valueChanged.connect(lambda _value: self._geometry_entered("distance"))
        for spin in (self.center_x_spin, self.center_y_spin):
            spin.valueChanged.connect(lambda _value: self._geometry_entered("centre"))
        self._show_geometry_source()
        self._setup_known_peak()

    # -- wavelength and energy --------------------------------------------------------------

    def _roll_typed(self, value):
        self._exact_roll = value
        self.roll_measurement = None

    def wavelength_known(self) -> bool:
        return self.wavelength_spin.value() > 0

    def _set_pair(self, wavelength: float) -> None:
        self._exact_wavelength = wavelength
        with QSignalBlocker(self.wavelength_spin), QSignalBlocker(self.energy_spin):
            self.wavelength_spin.setValue(wavelength if wavelength > 0 else 0.0)
            self.energy_spin.setValue(HC_KEV_ANGSTROM / wavelength if wavelength > 0 else 0.0)

    def _wavelength_typed(self, value: float) -> None:
        self._set_pair(value)
        self._wavelength_source = (SOURCE_USER if value > 0 else SOURCE_NONE, "")
        self._show_wavelength_source()

    def _energy_typed(self, value: float) -> None:
        self._set_pair(HC_KEV_ANGSTROM / value if value > 0 else 0.0)
        self._wavelength_source = (SOURCE_USER if value > 0 else SOURCE_NONE, "")
        self._show_wavelength_source()

    def set_wavelength(self, wavelength: Optional[float], source: str, name: str = "") -> None:
        """Show ``wavelength`` (Å; ``None``: not known) as coming from ``source`` (``SOURCE_*``; ``name``: the file
        or profile it names)."""
        self._set_pair(float(wavelength) if wavelength else 0.0)
        self._wavelength_source = (source if wavelength else SOURCE_NONE, name)
        self._show_wavelength_source()

    def wavelength_source(self) -> tuple[str, str]:
        return self._wavelength_source

    def _show_wavelength_source(self) -> None:
        source, name = self._wavelength_source
        known = self.wavelength_known()
        text = tr(SOURCE_TEXTS[source if known else SOURCE_NONE])
        self.wavelength_source_label.setText(text.format(name=name) if "{name}" in text else text)
        set_role(self.wavelength_source_label, None if known else "warning")
        for spin in (self.wavelength_spin, self.energy_spin):
            set_role(spin, None if known else "error")

    def _geometry_entered(self, field: str) -> None:
        if self._profile_line is not None:  # the values are no longer the saved profile's
            self._profile_line = None
            self._show_geometry_source()
        if self._geometry_sources.get(field) not in (None, ENTERED):
            self._geometry_sources[field] = ENTERED
            self._show_geometry_source()

    def geometry_sources(self) -> dict:
        """``{"distance": …, "centre": …}``: ``header``, ``placeholder`` or ``entered``; empty for a profile's."""
        return dict(self._geometry_sources)

    def _show_geometry_source(self) -> None:
        """Header values to check; placeholders in the warning style (they give a wrong q until replaced)."""
        fields = ("distance", "centre")
        header = tuple(field for field in fields if self._geometry_sources.get(field) == HEADER)
        placeholder = tuple(field for field in fields if self._geometry_sources.get(field) == PLACEHOLDER)
        lines = [tr(texts[found]) for texts, found in ((GEOMETRY_PLACEHOLDER, placeholder),
                                                       (GEOMETRY_FROM_HEADER, header)) if found]
        if self._profile_line is not None and not self._geometry_sources:
            lines.append(shown_profile_line(self._profile_line))
        self.geometry_source_label.setText("\n".join(lines))
        self.geometry_source_label.setVisible(bool(lines))
        set_role(self.geometry_source_label, "warning" if placeholder else None)
        self._fit_notes()

    def _fit_notes(self) -> None:
        """The wrapped notes (the pixel convention, those under Energy and Centre step) get the height their text
        needs at their width: the form
        kept the height of a shorter text (another language, a second line), and the note was cut off over the
        Profile αi row."""
        for label in (self.pixel_note, self.wavelength_source_label, self.geometry_source_label):
            width = label.width() if label.isVisible() and label.width() > 80 else label.sizeHint().width()
            lines = 2 * label.fontMetrics().lineSpacing() + 2 if label is self.wavelength_source_label else 0
            label.setMinimumHeight(max(lines, label.heightForWidth(width)) if label.text() else lines)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._fit_notes()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._fit_notes()

    def _show_pixel_note(self) -> None:
        """The pixel convention, with the frame's width × height when known (a y from the bottom: height − y)."""
        if self._shape:
            rows, columns = self._shape
            self.pixel_note.setText(trf(PIXEL_NOTE_SIZED, width=columns, height=rows))

    def refresh_language(self) -> None:
        self._show_pixel_note()
        self._show_wavelength_source()
        self._show_geometry_source()

    # -- actions ------------------------------------------------------------------------------

    def _save_if_named(self) -> None:
        if not self.wavelength_known():
            self._wavelength_missing()
        elif self.name_edit.text().strip():
            self.saveRequested.emit()
        else:
            self.name_edit.setFocus()
            self.set_status(tr("Enter a profile name before saving."), "warning")
            self.validationFailed.emit("Enter a profile name before saving.")

    def _export_if_known(self) -> None:
        if self.wavelength_known():
            self.exportPoniRequested.emit()
        else:
            self._wavelength_missing()

    def _wavelength_missing(self) -> None:
        self.wavelength_spin.setFocus()
        self.set_status(tr(WAVELENGTH_REQUIRED), "warning")
        self.validationFailed.emit(WAVELENGTH_REQUIRED)

    def set_status(self, text: str, level: str = "info") -> None:
        self.status_label.setText(text)
        set_role(self.status_label, "success" if level == "ok" else level)

    def _value(self, spin):
        """Keep calibration precision while the displayed digits have not been edited."""
        original = self._original_values.get(spin)
        if original and spin.value() == original[0]:
            return original[1]
        return spin.value()

    def center(self) -> tuple[float, float]:
        self.center_x_spin.interpretText()
        self.center_y_spin.interpretText()
        return self._value(self.center_x_spin), self._value(self.center_y_spin)

    def profile_name(self) -> str:
        return self.name_edit.text().strip()

    def set_geometry(self, geometry: DetectorGeometry, *, source: str, name: str = "") -> None:
        """Fill every field from ``geometry`` (a ``.poni`` read: ``source`` ``SOURCE_PONI``, ``name`` its file)."""
        self._orientation = geometry.orientation
        for spin, value in ((self.distance_spin, geometry.distance_m * 1e3),
                            (self.pixel_x_spin, geometry.pixel_size_x_m * 1e6),
                            (self.pixel_y_spin, geometry.pixel_size_y_m * 1e6),
                            (self.center_x_spin, geometry.beam_center_x_px),
                            (self.center_y_spin, geometry.beam_center_y_px),
                            (self.sample_roll_spin, geometry.sample_roll_deg),
                            (self.rot1_spin, math.degrees(geometry.rot1_rad)),
                            (self.rot2_spin, math.degrees(geometry.rot2_rad)),
                            (self.rot3_spin, math.degrees(geometry.rot3_rad))):
            spin.setValue(value)
            if spin in self._geometry_fields:
                self._original_values.pop(spin, None)
                if spin.minimum() <= value <= spin.maximum():
                    self._original_values[spin] = (spin.value(), value)
        self._exact_roll = geometry.sample_roll_deg
        self.set_wavelength(geometry.wavelength_angstrom, source, name)
        if source == SOURCE_PONI:  # the saved profile names the file, not a hand entry (an edit after: entered)
            self._poni_name = name or ".poni"
            self._geometry_sources = {"distance": FROM_FILE, "centre": FROM_FILE}
            self._show_geometry_source()

    def geometry(self) -> DetectorGeometry:
        """The geometry of the fields (``ValueError`` while the wavelength is not known)."""
        for spin in (self.pixel_x_spin, self.pixel_y_spin, self.distance_spin, self.center_x_spin,
                     self.center_y_spin, self.wavelength_spin, self.incidence_spin, self.sample_roll_spin, *self.rotation_spins):
            spin.interpretText()
        if not self.wavelength_known():
            raise ValueError(WAVELENGTH_REQUIRED)
        return DetectorGeometry(
            pixel_size_x_m=self._value(self.pixel_x_spin) * 1e-6,
            pixel_size_y_m=self._value(self.pixel_y_spin) * 1e-6,
            distance_m=self._value(self.distance_spin) * 1e-3,
            beam_center_x_px=self._value(self.center_x_spin),
            beam_center_y_px=self._value(self.center_y_spin),
            wavelength_angstrom=self._exact_wavelength,
            incidence_deg=self._value(self.incidence_spin),
            sample_roll_deg=self._exact_roll,
            rot1_rad=math.radians(self._value(self.rot1_spin)),
            rot2_rad=math.radians(self._value(self.rot2_spin)),
            rot3_rad=math.radians(self._value(self.rot3_spin)),
            orientation=self._orientation,
        )

    def source_text(self) -> str:
        """The profile's source for a save: entered by hand, and where the wavelength came from; the distance and the
        beam centre by name when one of them is the file header's, a placeholder (not measured) or a .poni's."""
        source, name = self._wavelength_source
        origin = {SOURCE_HEADER: "file header", SOURCE_PONI: name or ".poni", SOURCE_PROFILE: f"profile {name}",
                  SOURCE_USER: "entered by hand"}.get(source, "entered by hand")
        from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS

        warning = " · " + UNVERIFIED_RINGS if self.unverified_rings else ""
        known = self.known_peak_record()
        from src.gimap.shared.geometry.calibration_origin import FIELD_HEADER, FIELD_PLACEHOLDER, FIELD_TYPED

        said = {HEADER: FIELD_HEADER, PLACEHOLDER: FIELD_PLACEHOLDER, FROM_FILE: getattr(self, "_poni_name", ".poni")}
        fields = [(label, said.get(self._geometry_sources.get(field))) for field, label in
                  (("distance", "distance"), ("centre", "beam centre"))]
        if any(found for _label, found in fields):  # (not all typed: each says where it came from)
            first = " · ".join(f"{label}: {found or FIELD_TYPED}" for label, found in fields)
        else:
            first = FIELD_TYPED
        return f"{first} · wavelength: {origin}" + (f" · {known}" if known else "") + warning


__all__ = ["GeometryDialog", "PROFILE_CALIBRATED", "PROFILE_CALIBRATED_UNDATED", "PROFILE_FROM", "SOURCE_HEADER",
           "SOURCE_NONE", "SOURCE_PONI",
           "SOURCE_PROFILE", "SOURCE_USER", "WAVELENGTH_REQUIRED", "geometry_defaults", "profile_line"]
