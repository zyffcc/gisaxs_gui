"""Format the frame and its resolved geometry for the Analyze Geometry step."""

from pathlib import Path
from typing import Callable, Optional

from src.gimap.shared.detector_io.radiation import HC_KEV_ANGSTROM
from src.gimap.shared.geometry.calibration_origin import (
    AUTOMATIC_SEARCH, OPENED_WITH_FRAMES, geometry_field_sources, origin_of)
from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS
from src.gimap.shared.numbers import applied_angle

from ..application import TECHNIQUE_NAMES
from .texts import flat_detector_summary, tilt_summary
from src.gimap.shared.geometry.conventions import size_text


ORIGIN_WORDS = {OPENED_WITH_FRAMES: "opened with the frames", AUTOMATIC_SEARCH: "found automatically"}
"""Who picked the profile's calibration (``shared/geometry/calibration_origin``), after its name; a calibration the
person chose (loaded, entered, calibrated, named) needs no words, nor the ``.poni`` "beside the frame"."""


FROM_HEADER = {
    ("distance",): "Distance from the file header: not checked against a calibration standard.",
    ("centre",): "Beam centre from the file header: not checked against a calibration standard.",
    ("distance", "centre"): ("Distance and beam centre from the file header: not checked against a calibration "
                             "standard."),
}
PLACEHOLDER = {
    ("distance",): "Distance is a placeholder",
    ("centre",): "Beam centre is a placeholder",
    ("distance", "centre"): "Distance and beam centre are placeholders",
}
PLACEHOLDER_LINE = {
    ("distance",): "Distance is a placeholder, not measured: the q values are wrong until it is entered or calibrated.",
    ("centre",): ("Beam centre is a placeholder, not measured: the q values are wrong until it is entered or "
                  "calibrated."),
    ("distance", "centre"): ("Distance and beam centre are placeholders, not measured: the q values are wrong until "
                             "they are entered or calibrated."),
}
"""Said while the frame has the distance or the beam centre of a profile saved with it so (Enter Geometry): in the
Geometry card, and a placeholder also as a point to check on the Geometry step (``PLACEHOLDER``)."""


def unchecked_fields(analysis) -> dict[str, tuple]:
    """``{"header": fields, "placeholder": fields}`` (``("distance",)``, ``("centre",)`` or both) that the frame's
    geometry still has from its profile and the profile names as the file header's or a placeholder; empty when a
    fitted calibration is in the profile."""
    resolution = getattr(analysis, "resolution", None)
    profile = getattr(resolution, "profile", None)
    geometry = getattr(analysis, "geometry", None)
    calibration = getattr(profile, "geometry_calibration", None) or {}
    given = getattr(profile, "geometry", None)
    if given is None or geometry is None or calibration.get("status") == "fitted":
        return {}
    same = {"distance": abs(geometry.distance_m - given.distance_m) <= 1e-9,  # (NaN: not the same)
            "centre": all(abs(getattr(geometry, key) - getattr(given, key)) <= 1e-3
                          for key in ("beam_center_x_px", "beam_center_y_px"))}
    said = geometry_field_sources(getattr(profile, "source", None))
    found = {kind: tuple(field for field in ("distance", "centre") if said.get(field) == kind and same[field])
             for kind in ("header", "placeholder")}
    return {kind: fields for kind, fields in found.items() if fields}


def incidence_angle_text(analysis):
    return applied_angle(analysis.geometry.incidence_deg, getattr(analysis, "incidence_measurement", None))


def pixel_text(geometry, translate: Callable[[str], str] = str) -> str:
    """“pixel 172 µm”, or “pixel 75 × 172 µm” (x × y) when the two sides differ: to check the detector at a glance."""
    x, y = geometry.pixel_size_x_m * 1e6, geometry.pixel_size_y_m * 1e6
    size = f"{x:.4g} µm" if f"{x:.4g}" == f"{y:.4g}" else f"{x:.4g} × {y:.4g} µm"
    return f"{translate('pixel')} {size}"


BESIDE_PREFIX = ".poni beside the frame: "


def beside_frame_name(resolution, frame_path=None) -> Optional[str]:
    """The name of the ``.poni`` beside the frame the geometry comes from: read for this frame (``how`` file), or a
    profile matched for it that was saved from a file in the folder of ``frame_path`` (the same geometry); ``None``:
    another source, or a profile saved beside a frame of another folder."""
    how, profile = getattr(resolution, "how", None), getattr(resolution, "profile", None)
    if profile is None or how not in ("file", "matched"):
        return None
    source = str(getattr(profile, "source", "") or "")
    if how == "file":
        return str(profile.name)
    if not source.startswith(BESIDE_PREFIX) or not frame_path:
        return None
    poni = Path(source.split(" · ")[0][len(BESIDE_PREFIX):].strip())
    try:
        here = poni.parent.resolve() == Path(frame_path).parent.resolve()
    except OSError:
        here = False
    return (poni.name or None) if here else None


def geometry_summary(analysis, translate: Callable[[str], str] = str) -> str:
    """The frame and its geometry in one line. ``translate`` turns each English template into the interface
    language before it is filled (the page passes ``tr``); names, numbers and units are kept. A frame whose
    file names no detector is described by its size alone."""
    if analysis is None:
        return translate("No frame loaded")
    head = " ".join(part for part in (analysis.detector_name, size_text(analysis.shape)) if part)
    geometry = analysis.geometry
    if geometry is None:
        return translate("{frame} · no geometry").format(frame=head)
    profile = analysis.resolution.profile
    beside = beside_frame_name(analysis.resolution, getattr(analysis, "path", None))  # (as the bar says it)
    how = "file" if beside else analysis.resolution.how
    origin = {
        "matched": translate("profile “{name}” (matched)").format(name=profile.name) if profile else "",
        "chosen": translate("profile “{name}”").format(name=profile.name) if profile else "",
        "file": translate("{name} beside the frame").format(name=beside) if profile else "",
    }.get(how, "")
    picked = origin_of(analysis.resolution.how, getattr(profile, "source", None))
    if origin and how != "file" and picked in ORIGIN_WORDS:
        origin = f"{origin} · {translate(ORIGIN_WORDS[picked])}"
    parts = [
        head, f"D = {geometry.distance_m * 1e3:.1f} mm", pixel_text(geometry, translate),
        f"λ = {geometry.wavelength_angstrom:.4f} Å ({HC_KEV_ANGSTROM / geometry.wavelength_angstrom:.5g} keV)",
        f"αi = {incidence_angle_text(analysis)}°",
        f"ψ = {applied_angle(getattr(geometry, 'sample_roll_deg', 0.), getattr(analysis, 'sample_roll_measurement', None))}°",
        translate(TECHNIQUE_NAMES.get(analysis.kind, (analysis.kind or "").upper())), origin,
    ]
    flat = getattr(analysis, "flat_detector", None)  # a .poni tilt the flat geometry leaves out
    parts.extend((*tilt_summary(geometry, translate), *flat_detector_summary(flat, translate)))
    text = " · ".join(part for part in parts if part)
    if UNVERIFIED_RINGS in (getattr(profile, "source", None) or ""):  # said while the geometry is in use
        text += "\n" + translate(UNVERIFIED_RINGS)
    unchecked = unchecked_fields(analysis)
    if "placeholder" in unchecked:
        text += "\n" + translate(PLACEHOLDER_LINE[unchecked["placeholder"]])
    if "header" in unchecked:
        text += "\n" + translate(FROM_HEADER[unchecked["header"]])
    return text
