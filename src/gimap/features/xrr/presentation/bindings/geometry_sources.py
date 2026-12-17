"""Where each geometry value of the XRR window came from, and keeping what the user typed.

Each value has a source: ``default`` (built in), ``calibration`` (the last applied Geometry
Calibration, read when the window opens), ``file`` (the metadata of the loaded first frame),
``image center`` (no beam centre in the file and none from a calibration) or ``typed`` (entered or
picked by the user). Loading a frame never replaces a typed value: a different value in the file is
reported instead. Display only; qz is computed from the values as they are.

The beam centre of the fields, and every beam centre this module writes into a sentence, is in the pixels
of Analyze (``pixel_coordinates``). The calibration and a file give pixel-centre indices: they are converted
where they are read (``_shown``), so that the same point stays the same point.
"""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

from src.gimap.app.presentation.i18n import language_changed, tr, trf
from src.gimap.app.presentation.theme import set_role

from ..pixel_coordinates import shown_coordinate, shown_image_center

# key, spin attribute, metadata key, metadata → window scale, calibration attribute
GEOMETRY_FIELDS = (
    ("distance", "distance_spin", "distance_m", 1000.0, "distance_mm"),
    ("energy", "energy_spin", "energy_kev", 1.0, "energy_kev"),
    ("pixel_x", "pixel_x_spin", "pixel_size_x_m", 1e6, "pixel_size_x_um"),
    ("pixel_y", "pixel_y_spin", "pixel_size_y_m", 1e6, "pixel_size_y_um"),
    ("center_x", "center_x_spin", "beam_center_x_px", 1.0, "beam_center_x_px"),
    ("center_y", "center_y_spin", "beam_center_y_px", 1.0, "beam_center_y_px"),
    *((key, f"{key}_spin", f"{key}_rad", math.degrees(1.0), f"{key}_deg") for key in ("rot1", "rot2", "rot3")),
    ("orientation", "orientation_spin", "pyfai_orientation", 1.0, "orientation"),
)
SPIN_OF = {key: spin_name for key, spin_name, *_rest in GEOMETRY_FIELDS}
CENTER_KEYS = ("center_x", "center_y")
"""The values that are positions on the detector: shown in the pixels of the window."""
GEOMETRY_KEY_PROPERTY = "gimapGeometryKey"
# How the sources read beside a field (empty: typed values need no mark) and in the summary.
SOURCE_TAGS = {
    "default": "built-in default",
    "calibration": "(from last calibration)",
    "file": "from file",
    "image center": "image center",
    "typed": "",
}
SOURCE_ROLES = {"default": "warning", "image center": "warning"}
SOURCE_TIPS = {
    "default": "A built-in default: check it before extracting.",
    "file": "Read from the metadata of the first frame.",
    "image center": "The middle of the image: the file has no beam center. Pick the direct beam on the preview.",
}
# Pairs named once when both values share a source.
PAIRS = (("pixel_x", "pixel_y", "pixel size"), ("center_x", "center_y", "beam center"))
FIELD_NAMES = {
    "distance": "distance",
    "energy": "energy",
    "pixel_x": "pixel size X",
    "pixel_y": "pixel size Y",
    "center_x": "beam center X",
    "center_y": "beam center Y",
    **{key: key for key in ("rot1", "rot2", "rot3")},
    "orientation": "pyFAI orientation",
}
UNITS = {"distance": "mm", "energy": "keV", "pixel_x": "µm", "pixel_y": "µm", "center_x": "px", "center_y": "px"}
UNITS.update({key: "°" for key in ("rot1", "rot2", "rot3")})
UNITS["orientation"] = ""
ROTATION_FIELDS = ("rot1", "rot2", "rot3", "orientation")
INVALID_FILE = "Unsupported detector geometry in the file ({values}). Check the values shown before extraction."
INVALID_CALIBRATION = "Unsupported detector geometry in the last calibration ({values}). Check the values shown before extraction."
# Values of the loaded file that were not used, and the calibration values the file replaced.
NOTE_LINES = (
    ("typed", "The file says: {values}"),
    ("calibration", "The last calibration says: {values}"),
)
SUMMARY_LINES = (
    ("calibration", "From the last calibration: {fields}"),
    ("typed", "Kept as typed: {fields}"),
)
"""What the summary says of the sources. A value from the file has its tag beside the field and no line here;
the values that are not in the file and were guessed are the one warning line (``GUESSED``)."""
GUESSED = (("default", "{fields} (defaults)"), ("image center", "{fields} (image center)"))
GUESSED_LINE = "Not in the file — check: {fields}"


def frame_label(ref) -> str:
    """What a frame of the series is called, in the interface language: its source (a set of module files:
    the scan), and the frame within it when the source holds several."""
    name = getattr(ref, "name", "") or ref.path.name
    numbered = ref.frame_index or getattr(ref, "frames_in_file", 1) > 1
    return trf("{name} · frame {frame}", name=name, frame=ref.frame_index + 1) if numbered else name


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _shown(key: str, value: float | None) -> float | None:
    """A value of the last calibration or of a file as its field shows it: a beam centre, which both give
    as a pixel-centre index, in the pixels of the window; every other value as it is."""
    return shown_coordinate(value) if key in CENTER_KEYS and value is not None else value


def _field_value(key, raw, scale, spin):
    """Read angles before Qt rounds or clamps them. Reduce full turns in the original units."""
    value = _number(raw)
    if value is None:
        return None
    if key == "rot3":
        period = math.tau if scale != 1.0 else 360.0
        value = math.remainder(value, period)
    shown = _shown(key, value * scale)
    if key in ROTATION_FIELDS and (
        isinstance(raw, bool) or not spin.minimum() <= shown <= spin.maximum()
        or (key == "orientation" and not shown.is_integer())
    ):
        return None
    return shown


def _when(timestamp: str) -> str:
    try:
        return datetime.fromisoformat(timestamp).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return timestamp


class GeometrySourcesMixin:
    """Own the provenance of the geometry fields."""

    def _init_geometry_sources(self) -> None:
        self._filling_geometry = False
        self._geometry_sources: dict[str, str] = {}
        self._base_geometry: dict[str, tuple[float, str]] = {}
        self._calibration = None
        self._calibration_elsewhere = None  # the calibrated frame shape when the series differs
        self._inspection_summary = None
        getter = getattr(self.view_model, "last_calibration", None)
        calibration = getter() if callable(getter) else None
        self._defaults: dict[str, float] = {}
        self._calibration_values: dict[str, float | None] = {}
        self._invalid_calibration: list[str] = []
        for key, spin_name, _meta, _scale, attribute in GEOMETRY_FIELDS:
            spin = getattr(self, spin_name)
            self._defaults[key] = spin.value()
            raw = getattr(calibration, attribute, None)
            self._calibration_values[key] = _field_value(key, raw, 1.0, spin)
            if key in ROTATION_FIELDS and raw is not None and self._calibration_values[key] is None:
                self._invalid_calibration.append(f"{attribute}={raw}")
            base = self._base_for(key)
            self._base_geometry[key] = base
            self._set_geometry_value(key, *base)
            spin.setProperty(GEOMETRY_KEY_PROPERTY, key)
            # A bound method, not a lambda holding the window: no reference cycle through Qt.
            spin.valueChanged.connect(self._geometry_spin_edited)
            # Typed by the person, also when it is the value shown already (a default confirmed): entered.
            spin.lineEdit().setProperty(GEOMETRY_KEY_PROPERTY, key)
            spin.lineEdit().textEdited.connect(self._geometry_spin_edited)
        if any(source == "calibration" for _value, source in self._base_geometry.values()):
            self._calibration = calibration
        self._refresh_geometry_texts()
        language_changed().connect(self._refresh_geometry_texts)

    def _calibration_fits(self, shape) -> bool:
        """Whether the last calibration was made on frames of this shape (unknown: assumed)."""
        calibrated = getattr(self._calibration, "image_shape", None)
        return shape is None or calibrated is None or tuple(calibrated) == tuple(int(v) for v in shape[:2])

    def _base_for(self, key: str, shape=None) -> tuple[float, str]:
        """The last calibration's value, else the built-in default. A calibration of frames of
        another shape (another detector) gives only the energy."""
        value = self._calibration_values.get(key)
        if value is not None and (key == "energy" or self._calibration_fits(shape)):
            return value, "calibration"
        return self._defaults[key], "default"

    def geometry_sources(self) -> dict[str, str]:
        """The source of each geometry value now (``default``, ``calibration``, ``file`` …)."""
        return dict(self._geometry_sources)

    def _set_geometry_value(self, key: str, value: float, source: str) -> None:
        spin = getattr(self, SPIN_OF[key])
        self._filling_geometry = True
        try:
            spin.setValue(float(value))
        finally:
            self._filling_geometry = False
        self._geometry_sources[key] = source
        self._show_geometry_source(key)

    def _geometry_spin_edited(self, _value) -> None:
        sender = self.sender()
        key = sender.property(GEOMETRY_KEY_PROPERTY) if sender is not None else None
        if key in SPIN_OF:
            self._geometry_value_edited(str(key))

    def _geometry_value_edited(self, key: str) -> None:
        if self._filling_geometry:
            return
        self._geometry_sources[key] = "typed"
        self._show_geometry_source(key)

    def _show_geometry_source(self, key: str) -> None:
        label = self.geometry_source_labels.get(key)
        if label is None:
            return
        source = self._geometry_sources.get(key, "default")
        label.setText(tr(SOURCE_TAGS.get(source, "")))
        label.setVisible(bool(SOURCE_TAGS.get(source)))
        label.setToolTip(self._source_tip(source))
        set_role(label, SOURCE_ROLES.get(source, "muted"))
        self._align_geometry_tags()

    def _align_geometry_tags(self) -> None:
        """While any value shows a tag, a hidden tag keeps its place and every tag is at least as wide as the
        widest word of those shown needs (a longer word would take room from its value alone): the value fields
        line up."""
        for rotations in (False, True):  # the rotations use a separate, collapsible form
            labels = [label for key, label in self.geometry_source_labels.items() if (key in ROTATION_FIELDS) == rotations]
            shown = [label for label in labels if not label.isHidden()]
            tagged = bool(shown)
            least = max((label.minimumSizeHint().width() for label in shown), default=0)
            for label in labels:
                policy = label.sizePolicy()
                if policy.retainSizeWhenHidden() != tagged:
                    policy.setRetainSizeWhenHidden(tagged)
                    label.setSizePolicy(policy)
                label.setMinimumWidth(least)

    def _source_tip(self, source: str) -> str:
        if source == "calibration" and self._calibration is not None:
            return trf(
                "From the last applied geometry calibration ({image}, {time}).",
                image=Path(self._calibration.source_image).name or "?",
                time=_when(self._calibration.timestamp),
            )
        return tr(SOURCE_TIPS.get(source, "")) if SOURCE_TIPS.get(source) else ""

    def _apply_metadata(self, metadata: dict, shape) -> dict:
        """Fill the geometry from a loaded frame. Return the values that were not used, as
        ``(key, value)``: ``typed`` — values of the file a typed value kept out; ``calibration`` —
        values of the last calibration a different value of the file replaced. Every value is as its
        field shows it."""
        image_center = dict(zip(CENTER_KEYS, shown_image_center(shape)))
        fits = self._calibration_fits(shape)
        self._calibration_elsewhere = None if fits else tuple(self._calibration.image_shape)
        notes = {"typed": [], "calibration": [], "invalid": []}
        for key, spin_name, meta_key, scale, _attribute in GEOMETRY_FIELDS:
            base = self._base_geometry[key] = self._base_for(key, shape)
            spin = getattr(self, spin_name)
            raw = metadata.get(meta_key)
            from_file = _field_value(key, raw, scale, spin)
            if key in ROTATION_FIELDS and raw is not None and from_file is None:
                notes["invalid"].append(f"{meta_key}={raw}")
            tolerance = 0.5 * 10.0 ** -spin.decimals()
            if self._geometry_sources.get(key) == "typed":
                if from_file is not None and abs(spin.value() - from_file) > tolerance:
                    notes["typed"].append((key, from_file))
                continue
            if from_file is not None:
                if base[1] == "calibration" and abs(base[0] - from_file) > tolerance:
                    notes["calibration"].append((key, base[0]))
                self._set_geometry_value(key, from_file, "file")
            elif key in image_center and base[1] == "default":
                self._set_geometry_value(key, image_center[key], "image center")
            else:
                self._set_geometry_value(key, *base)
        return notes

    def _values_text(self, values: list[tuple[str, float]]) -> str:
        """``distance 2500.000 mm, energy 9.50000 keV`` (as many decimals as the field shows)."""
        parts = []
        for key, value in values:
            decimals = getattr(self, SPIN_OF[key]).decimals()
            parts.append(f"{tr(FIELD_NAMES[key])} {value:.{decimals}f} {UNITS[key]}")
        return ", ".join(parts)

    def _source_lines(self, sources: dict[str, str], notes: dict) -> list[str]:
        named: dict[str, list[str]] = {}
        joined = {
            first: (second, pair_name)
            for first, second, pair_name in PAIRS
            if sources.get(first) == sources.get(second)
        }
        skipped = {second for second, _name in joined.values()}
        for key, *_rest in GEOMETRY_FIELDS:  # in the order of the form
            if key in ROTATION_FIELDS and sources.get(key) == "default":
                continue  # each zero default is labelled in the rotations form
            if key in skipped:
                continue
            name = joined[key][1] if key in joined else FIELD_NAMES[key]
            named.setdefault(sources.get(key, "default"), []).append(name)
        guessed = [
            trf(template, fields=", ".join(tr(name) for name in named[source]))
            for source, template in GUESSED
            if named.get(source)
        ]
        lines = ["⚠ " + trf(GUESSED_LINE, fields=", ".join(guessed))] if guessed else []
        if notes.get("invalid"):
            lines.append("⚠ " + trf(INVALID_FILE, values=", ".join(notes["invalid"])))
        lines += [
            trf(template, fields=", ".join(tr(name) for name in named[source]))
            for source, template in SUMMARY_LINES
            if named.get(source)
        ]
        lines += [
            trf(template, values=self._values_text(notes[kind]))
            for kind, template in NOTE_LINES
            if notes.get(kind)
        ]
        if self._calibration_elsewhere is not None:
            rows, columns = self._calibration_elsewhere
            lines.append(
                trf(
                    "The last calibration is of {width} × {height} frames, not of this series: "
                    "only its energy is used.",
                    width=columns,
                    height=rows,
                )
            )
        return lines

    def _show_inspection_summary(self, inspection, notes: dict) -> None:
        shape = inspection.first_frame.data.shape
        # Only what the text needs (not the frame), as it was when the frame was read: composed
        # again after a switch of the language.
        self._inspection_summary = (
            {
                "count": inspection.frame_count,
                "first": inspection.first_ref,  # named when the text is composed (the interface language)
                "width": shape[1],
                "height": shape[0],
            },
            dict(self._geometry_sources),
            {kind: list(values) for kind, values in notes.items()},
            getattr(inspection, "layout", None),
        )
        self._compose_inspection_summary()

    def _compose_inspection_summary(self) -> None:
        header_values, sources, notes, layout = self._inspection_summary
        header_values = {**header_values, "name": frame_label(header_values["first"])}
        del header_values["first"]
        header = trf("{count} frame(s) · first: {name} · shape {width} × {height}", **header_values)
        # Which kind of series was found (one file with all frames, module files, one frame per file …)
        # and what the reader had to say about its files.
        stored = [] if layout is None else [
            trf(layout.summary[0], **layout.summary[1]),
            *("⚠ " + trf(template, **values) for template, values in layout.warnings),
        ]
        self.series_summary.setText("\n".join([header, *stored, *self._source_lines(sources, notes)]))

    def _refresh_geometry_texts(self, *_args) -> None:
        for key, *_rest in GEOMETRY_FIELDS:
            self._show_geometry_source(key)
        notes = []
        if self._calibration is not None:
            notes.append(trf("Last calibration: {image} · {time}", image=Path(self._calibration.source_image).name or "?",
                             time=_when(self._calibration.timestamp)))
        if self._invalid_calibration:
            notes.append("⚠ " + trf(INVALID_CALIBRATION, values=", ".join(self._invalid_calibration)))
        self.geometry_note.setText("\n".join(notes))
        self.geometry_note.setVisible(bool(notes))
        if self._inspection_summary is not None:
            self._compose_inspection_summary()
            self._show_first_frame_label()
            redraw = getattr(self, "_redraw_detector", None)
            if callable(redraw):  # the title over the preview is this caption
                redraw()

    def _show_first_frame_label(self) -> None:
        """The caption of the preview while it shows the first frame of the inspected series."""
        if getattr(self, "_last_roi_center", None) is None and self._inspection_summary is not None:
            self.live_frame_label.setText(frame_label(self._inspection_summary[0]["first"]))


__all__ = ["GEOMETRY_FIELDS", "GeometrySourcesMixin", "frame_label"]
