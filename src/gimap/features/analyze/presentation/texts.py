"""Texts Analyze shows that the application and the domain make in English, in the interface language.

The reduction, the geometry resolution and the settings file keep their messages and curve titles in
English (they go into exported records, and the assistant reads them). What the page shows of them is
translated here: an exact text through ``tr``, a message made from a known template by recognising the
template and filling the Chinese one with the same values. Numbers, units, symbols and names stay as
they are. Text that matches nothing is shown as it came.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, Optional

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.detector_io.nexus_layout import ERROR_TEMPLATES, FRAME_BEYOND, LEFT_UNFINISHED

from ..application import RECTANGLE
from ..application.flat_detector import DETECTOR_ROTATION_MESSAGE, FLAT_DETECTOR_MESSAGE
from ..application.flat_field import FLAT_FIELD_TEMPLATES
from ..application.frame_preprocessing import BAD_VALUE, NORMALISATION_TEMPLATES, SIGMA_OF_CHANGED, SIGMA_OF_OTHER
from ..application.geometry_resolution import CENTER_NOT_USED, CENTER_NOT_USED_HEADER
from ..application.gisaxs_cuts import CUT_TEMPLATES
from ..application.detector_positions import POSITION_TEMPLATES
from ..application.geometry_resolution import CENTER_NOT_USED, CENTER_NOT_USED_HEADER, PROFILE_HELD, PROFILE_REFUSED
from ..application.geometry_files import PIXEL_MISMATCH, SHAPE_MISMATCH
from ..application.frame_import import OTHER_DETECTOR
from ..application.technique import BY_RINGS
from ..domain.specular_cut import SPECULAR_IN_CUT
from .views.mask_tools_view import RULES, SHAPES
from ..application.indexing import CIF_COMPOSITION, SYMMETRY_TEMPLATES
from ..application.series_events import NO_EVENTS, NO_TIME_COLUMN
from ..application.series_quantity import NO_CLOCK, NO_QUANTITY, NO_SAMPLES
from ..domain.peak_window import TEMPLATES as PEAK_WINDOW_TEMPLATES
from ..application.peak_window import SPREAD_UNKNOWN, WINDOW_DECIDES, WINDOW_SPREAD, WINDOW_SPREAD_ONLY
from ..application.peak_window_follow import FOLLOW_TEMPLATES
from ..application.peak_window_narrow import TEMPLATES as NARROW_TEMPLATES
from ..application.peak_window_calibration import TEMPLATES as PEAK_WINDOW_CALIBRATION
from ..application.peak_window_batch import NO_WINDOW_CURVE
from ..application.qmap_gallery import NO_Q_MAP
from ..application.batch_orientation import TEMPLATES as ORIENTATION_TEMPLATES
from ..application.peak_window_footprint import TEMPLATES as FOOTPRINT_TEMPLATES
from ..application.peak_window_texture import SECTORS_NOT_DETERMINED, SECTORS_SHOWN, TEXTURED, TEXTURED_NOTE
from ..domain.peak_window_sectors import TEMPLATES as SECTOR_TEMPLATES
from src.gimap.shared.material_formula import TEMPLATES as FORMULA_TEMPLATES
from src.gimap.shared.mesophase import TEMPLATES as MESOPHASE_TEMPLATES
from src.gimap.shared.crystallite_size import SIZE_TEMPLATES

NO_PROFILE = "No instrument profile for {detector} ({shape}). Calibrate once or enter the geometry to get q curves."
PROFILE_SHAPE = "Profile “{name}” is for {profile_shape} frames; this frame is {shape}."
EMPTY_CUT = "{title}: no valid pixels in the cut band."
EMPTY_SECTOR = "{title}: no valid pixels in this sector."
"""Messages of a frame (``FrameAnalysis.messages``: ``use_cases.py``, ``domain/gisaxs.py``, ``domain/giwaxs.py``)."""
PROFILE_ADDED = "Instrument profile “{name}” added from the settings file."
PROFILE_MISSING = "Instrument profile “{name}” is not here: the geometry is matched automatically."
MASK_FILE_MISSING = "Mask file not found, left out: {path}"
BACKGROUND_MISSING = "Background frame not found, left out: {path}"
FLAT_FIELD_MISSING = "Flat-field file not found, left out: {path}"
DARK_MISSING = "Dark frame not found, left out: {path}"
LOG_MONITOR_DROPPED = "The frames are not divided by {name}: choose the monitor again under Series ▸ Logged quantity."
"""Notes of a settings file applied (``batch_model.apply_settings``)."""
REGION_Q_EMPTY = "Region {name}: the q range is empty."
REGION_CHI_EMPTY = "Region {name}: the χ range is empty."
"""A region set by hand that holds nothing (``domain/regions.py``; the name comes quoted)."""
MASK_SHAPE = "The mask {name} is {mask_shape}; the frame is {shape}."
"""A mask image of another detector size, refused on loading (``application/frame_preprocessing.py``)."""
MASK_SHAPE_KEPT = ("The mask {name} is {mask_shape}; the frame is {shape}. Clear it (Mask & corrections ▸ Clear Masks) "
                   "or load the mask of this detector.")
"""… a mask in use that does not fit the frame shown: how to take it out."""
FEWER_FRAMES = "{name} has fewer frames than asked for ({error})."
"""``error`` is the reader's “frame 40 of 12” (``nexus_layout.FRAME_BEYOND``), said in the interface language too."""
READ_ERRORS = (
    "{name} is not there any more (moved or deleted).",
    "{name} cannot be opened: {error}.",
    "{name} is empty (0 bytes) — it may still be being written, or the copy failed.",
    *(template for template in ERROR_TEMPLATES if template != FRAME_BEYOND),
    "{name} cannot be read: no permission (is it open in another program?).",
    "{name} holds no frames yet.",
    FEWER_FRAMES,
    "{name} is not a detector image GIMaP can read (CBF, TIFF, EDF or NeXus).",
    "{name} is compressed with a filter this installation cannot read: install the Python package hdf5plugin.",
    "{name} looks damaged or incomplete (the NeXus/HDF5 file could not be opened) — if it is still being written, "
    "try again later.",
    "{name} could not be read: the file looks damaged, incomplete or of another kind ({error}).",
    "{name} could not be read as TIFF. Check that the copy is complete or choose another frame. Reader details ({error}).",
    "{name} could not be read ({error}).",
)
"""Why a frame could not be read (``infrastructure/adapters/frames.py`` ``readable_read_error``, written out
here: presentation does not import infrastructure; a test keeps the two alike). The file name and the reader's
own words (``error``) stay as they are; the sentence before the last-resort one, so each finds its own. The
NeXus / HDF5 reader's own sentences (``nexus_layout.ERROR_TEMPLATES``: a file its writer holds or left unfinished,
a file without a detector image, a dataset that holds no frames) come as they are."""


def curve_title(title: str) -> str:
    """A curve's title in the interface language: its name translated, its values after the comma kept
    (“Box I(qz), q∥ = 0.100–0.200 Å⁻¹” → “框 I(qz), q∥ = 0.100–0.200 Å⁻¹”)."""
    head, comma, values = str(title).partition(", ")
    return tr(head) + comma + values.replace(" to ", tr(" to "))  # (“q∥ = −0.140 to −0.060 Å⁻¹”)


def _same(text: str) -> str:
    return text


def _sector_reasons(text: str) -> str:
    """“out of plane: why; in plane: why” (``peak_window_texture.texture_note``) in the interface language."""
    parts = []
    for part in text.split("; "):
        name, colon, reason = part.partition(": ")
        parts.append(trf("{sector}: {reason}", sector=tr(name), reason=message_text(reason)) if colon
                     else message_text(part))
    return tr("; ").join(parts)


def _frame_beyond(text: str) -> str:
    """“frame 40 of 12” as the reader says it, in the interface language (anything else: as it came)."""
    found = _FRAME_BEYOND.fullmatch(text)
    return trf(FRAME_BEYOND, **found.groupdict()) if found is not None else text


TEMPLATES: tuple[tuple[str, dict[str, Callable[[str], str]]], ...] = (
    (NO_PROFILE, {"detector": tr}),  # “this detector” when the file names none
    (PROFILE_SHAPE, {}),
    (CENTER_NOT_USED, {}),
    (CENTER_NOT_USED_HEADER, {}),
    (FLAT_DETECTOR_MESSAGE, {}),
    (DETECTOR_ROTATION_MESSAGE, {}),
    (EMPTY_CUT, {"title": curve_title}),
    (EMPTY_SECTOR, {"title": curve_title}),
    (PROFILE_ADDED, {}),
    (PROFILE_MISSING, {}),
    (MASK_FILE_MISSING, {}),
    (BACKGROUND_MISSING, {}),
    (FLAT_FIELD_MISSING, {}),
    (DARK_MISSING, {}),
    (LOG_MONITOR_DROPPED, {}),
    *((template, {"what": tr} if template == BAD_VALUE else {}) for template in NORMALISATION_TEMPLATES),
    *((template, {}) for template in FLAT_FIELD_TEMPLATES),  # a flat field that cannot be used, and why
    (REGION_Q_EMPTY, {}),
    (REGION_CHI_EMPTY, {}),
    (MASK_SHAPE_KEPT, {}),  # (before the shorter form, which would match its first sentence)
    (MASK_SHAPE, {}),
    (SPECULAR_IN_CUT, {}),  # the reflected beam in the horizontal GISAXS cut
    *((template, {}) for template in CUT_TEMPLATES),  # a GISAXS cut that cannot be made or holds nothing
    (SIGMA_OF_OTHER, {}),  # a σ frame GIMaP wrote for another frame
    (SIGMA_OF_CHANGED, {}),  # … or for this frame before it changed
    *((template, {}) for template in POSITION_TEMPLATES),  # a frame Combine Detector Positions cannot take
    (PROFILE_REFUSED, {}),
    (PROFILE_HELD, {}),
    (SHAPE_MISMATCH, {}),
    (PIXEL_MISMATCH, {}),
    (OTHER_DETECTOR, {"detector": tr}),  # “detector not named” when the file names none
    (BY_RINGS, {}),
    *((template, {}) for template in SYMMETRY_TEMPLATES),  # how a CIF phase got its symmetry, or why not
    (CIF_COMPOSITION, {"sites": tr, "formula": tr, "z": tr}),
    (NO_TIME_COLUMN, {}),  # an events file of the Series map that cannot be used
    (NO_EVENTS, {}),
    (NO_CLOCK, {}),  # a log of the Series tab that cannot be used
    (NO_QUANTITY, {}),
    (NO_SAMPLES, {}),
    *((template, {}) for template in PEAK_WINDOW_TEMPLATES),  # Fit Peaks in a Window: why not, and each note
    (WINDOW_SPREAD, {}), (WINDOW_SPREAD_ONLY, {}), (WINDOW_DECIDES, {}), (SPREAD_UNKNOWN, {}),  # the window's edges
    *((template, {}) for template in NARROW_TEMPLATES),  # a peak whose width a narrower window changes
    *((template, {}) for template in FOLLOW_TEMPLATES),  # a batch window that moved with its peak
    *((template, {}) for template in PEAK_WINDOW_CALIBRATION),  # how far the calibration lets a q be trusted
    (NO_WINDOW_CURVE, {}),  # a frame of a batch without the curve of the window
    (NO_Q_MAP, {}),  # a frame of the q-map gallery of a Series map without its q map
    *((template, {}) for template in ORIENTATION_TEMPLATES),  # the note of a frame of an orientation batch
    *((template, {}) for template in SIZE_TEMPLATES),  # why a peak has no Scherrer size
    *((template, {}) for template in FOOTPRINT_TEMPLATES),  # the footprint: why it is not removed, how L moves
    *((template, {}) for template in (*SECTOR_TEMPLATES, TEXTURED_NOTE, TEXTURED, SECTORS_SHOWN)),  # the sectors' Xc
    (SECTORS_NOT_DETERMINED, {"reasons": lambda text: _sector_reasons(text)}),
    *((template, {}) for template in MESOPHASE_TEMPLATES),  # why the peaks name no ordered structure
    *((template, {"error": _frame_beyond} if template == FEWER_FRAMES else {}) for template in READ_ERRORS),
    *((template, {}) for template in FORMULA_TEMPLATES),  # a film's formula that cannot be used
)
"""English templates of the messages made elsewhere, with what to do with each value (default: keep it)."""


def _pattern(template: str) -> re.Pattern:
    parts = re.split(r"\{(\w+)\}", template)
    pattern = "".join(re.escape(part) if index % 2 == 0 else f"(?P<{part}>.+?)" for index, part in enumerate(parts))
    return re.compile(pattern, re.DOTALL)


_FRAME_BEYOND = _pattern(FRAME_BEYOND)
_LEFT_UNFINISHED = _pattern(LEFT_UNFINISHED)
_PATTERNS = tuple((template, _pattern(template), values) for template, values in TEMPLATES)


def message_text(message: str) -> str:
    """``message`` (made in English by the application or the domain) in the interface language."""
    message = str(message)
    # The reduction record describes the geometry. On screen the angle can be entered directly.
    if message == "Set αi in the geometry for correct qz.":
        return tr("For qz, enter the measured incidence angle in the αi field above the image.")
    if message == "Incidence angle is 0°: the sample horizon equals the beam centre row. Set αi in the geometry for correct qz.":
        return tr("At αi = 0° the horizon is at the beam centre row. For qz, enter the measured incidence angle "
                  "in the αi field above the image.")
    exact = tr(message)
    if exact != message:
        return exact
    for template, pattern, convert in _PATTERNS:
        found = pattern.fullmatch(message)
        if found is not None:
            values = {name: convert.get(name, _same)(value) for name, value in found.groupdict().items()}
            return trf(template, **values)
    return message


def tilt_summary(geometry, translate: Callable[[str], str] = str) -> list[str]:
    """The detector tilt in use (pyFAI's rotations of the geometry), for the geometry summary and step rail."""
    if geometry is None or not getattr(geometry, "tilted", False):
        return []
    return [translate("detector tilt {tilt}°").format(tilt=f"{geometry.tilt_deg:.2f}")]


def flat_detector_summary(estimate, translate: Callable[[str], str] = str) -> list[str]:
    """Separate scalar |q| and direction notes for the geometry summary and step rail."""
    if estimate is None:
        return []
    parts = []
    if estimate.q_needs_attention:
        error = "?" if estimate.q_error_max is None else f"{100 * estimate.q_error_max:.2g}"
        parts.append(translate("tilt {tilt}° left out: |q| up to {error} % off").format(
            tilt=f"{estimate.tilt_deg:.2f}", error=error))
    if estimate.beam_axis_rotation_deg:
        parts.append(translate("Rot3 {rotation}° left out: χ and qy/qz directions affected").format(
            rotation=f"{estimate.beam_axis_rotation_deg:.4g}"))
    return parts


def left_unfinished(message: str) -> bool:
    """``message`` is the reader's sentence for a file its writer left open and never closed: nothing to wait
    for, something to act on (the sentence says how)."""
    return _LEFT_UNFINISHED.fullmatch(str(message)) is not None


def mask_text(shape) -> str:
    """One ordered edit as the Mask step lists it."""
    if shape.kind == "image":
        return trf("Mask file: {name}", name=Path(shape.path).name)
    if shape.kind in RULES or shape.kind == "clear":
        name = tr(RULES.get(shape.kind, "Clear Masks"))
        if shape.value is None:
            return name
        unit = "px" if shape.kind in ("grow", "shrink") else tr("counts")
        if shape.relative:
            unit = tr("× median")
        return f"{name} ({shape.value:g} {unit})"
    description = _shape_text(shape)
    return trf("Include: {shape}", shape=description) if shape.mode == "include" else description


def _shape_text(shape) -> str:
    if shape.kind == "q_annulus":
        low, high = shape.points[0]
        return f"{tr(SHAPES[shape.kind])} ({low:g}–{high:g} Å⁻¹)"
    if shape.kind in ("brush", "eraser"):
        return trf("{tool}, radius {radius} px", tool=tr(SHAPES[shape.kind]), radius=f"{shape.radius:g}")
    if shape.kind in ("circle", "annulus"):
        radii = "–".join(f"{math.dist(shape.points[0], p):.2f}" for p in shape.points[1:])
        return trf("{tool}, radius {radius} px", tool=tr(SHAPES[shape.kind]), radius=radii)
    if shape.kind == "ellipse":
        (x0, y0), (x1, y1) = shape.points
        return f"{tr('Ellipse')} ({abs(x1 - x0):.2f} × {abs(y1 - y0):.2f} px)"
    xs = [x for x, _y in shape.points]
    ys = [y for _x, y in shape.points]
    x, y = f"{min(xs):.0f}–{max(xs):.0f}", f"{min(ys):.0f}–{max(ys):.0f}"
    if shape.kind == RECTANGLE:
        return trf("Rectangle: x {x}, y {y}", x=x, y=y)
    return trf("Polygon ({n} points): x {x}, y {y}", n=len(shape.points), x=x, y=y)


def detector_text(analysis) -> Optional[str]:
    """The name the frame gives its detector, else the name of the instrument profile it matched (``None``:
    neither: say nothing rather than “Detector: Detector”)."""
    name = getattr(analysis, "detector_name", None)
    if name:
        return str(name)
    resolution = getattr(analysis, "resolution", None)
    profile = getattr(resolution, "profile", None) if resolution is not None else None
    if getattr(resolution, "how", None) == "file":  # a .poni beside the frame: its name is a file, not a detector
        return str(profile.detector_name) if profile is not None and profile.detector_name else None
    return str(profile.name) if profile is not None and getattr(profile, "name", None) else None


def note_text(note: str) -> str:
    """A fit table's note (English parts joined by "; ", a peak's prefixed ``peak 2:``) in the interface language."""
    whole = message_text(str(note or ""))
    if whole != str(note or ""):  # (a note translated as one sentence)
        return whole
    parts = []
    for part in str(note or "").split("; "):
        found = re.fullmatch(r"peak (\d+): (.*)", part.strip(), re.S)
        words = message_text((found.group(2) if found else part).replace(" x its error", " × its error"))
        parts.append(trf(PEAK_NOTE, peak=trf("peak {n}", n=found.group(1)), note=words) if found else words)
    return "; ".join(part for part in parts if part)


PEAK_NOTE = "{peak}: {note}"

__all__ = [
    "BACKGROUND_MISSING", "EMPTY_CUT", "EMPTY_SECTOR", "MASK_FILE_MISSING", "MASK_SHAPE", "NO_PROFILE", "PROFILE_ADDED",
    "PROFILE_MISSING", "PROFILE_SHAPE", "READ_ERRORS", "REGION_CHI_EMPTY", "REGION_Q_EMPTY", "TEMPLATES", "curve_title",
    "detector_text", "flat_detector_summary", "left_unfinished", "mask_text", "message_text", "note_text", "PEAK_NOTE",
]
