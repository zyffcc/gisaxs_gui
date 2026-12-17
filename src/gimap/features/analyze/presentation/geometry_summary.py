"""Format the frame and its resolved geometry for the Analyze Geometry step."""

from typing import Callable

from src.gimap.shared.geometry.calibration_origin import AUTOMATIC_SEARCH, OPENED_WITH_FRAMES, origin_of
from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS
from src.gimap.shared.numbers import applied_angle

from ..application import TECHNIQUE_NAMES
from .texts import flat_detector_summary, tilt_summary


ORIGIN_WORDS = {OPENED_WITH_FRAMES: "opened with the frames", AUTOMATIC_SEARCH: "found automatically"}
"""Who picked the profile's calibration (``shared/geometry/calibration_origin``), after its name; a calibration the
person chose (loaded, entered, calibrated, named) needs no words, nor the ``.poni`` "beside the frame"."""


def incidence_angle_text(analysis):
    return applied_angle(analysis.geometry.incidence_deg, getattr(analysis, "incidence_measurement", None))


def geometry_summary(analysis, translate: Callable[[str], str] = str) -> str:
    """The frame and its geometry in one line. ``translate`` turns each English template into the interface
    language before it is filled (the page passes ``tr``); names, numbers and units are kept. A frame whose
    file names no detector is described by its size alone."""
    if analysis is None:
        return translate("No frame loaded")
    rows, columns = analysis.shape
    head = " ".join(part for part in (analysis.detector_name, f"{rows}×{columns}") if part)
    geometry = analysis.geometry
    if geometry is None:
        return translate("{frame} · no geometry").format(frame=head)
    profile = analysis.resolution.profile
    origin = {
        "matched": translate("profile “{name}” (matched)").format(name=profile.name) if profile else "",
        "chosen": translate("profile “{name}”").format(name=profile.name) if profile else "",
        "file": translate("{name} beside the frame").format(name=profile.name) if profile else "",
    }.get(analysis.resolution.how, "")
    picked = origin_of(analysis.resolution.how, getattr(profile, "source", None))
    if origin and analysis.resolution.how != "file" and picked in ORIGIN_WORDS:
        origin = f"{origin} · {translate(ORIGIN_WORDS[picked])}"
    parts = [
        head, f"D = {geometry.distance_m * 1e3:.1f} mm", f"λ = {geometry.wavelength_angstrom:.4f} Å",
        f"αi = {incidence_angle_text(analysis)}°",
        f"ψ = {applied_angle(getattr(geometry, 'sample_roll_deg', 0.), getattr(analysis, 'sample_roll_measurement', None))}°",
        translate(TECHNIQUE_NAMES.get(analysis.kind, (analysis.kind or "").upper())), origin,
    ]
    flat = getattr(analysis, "flat_detector", None)  # a .poni tilt the flat geometry leaves out
    parts.extend((*tilt_summary(geometry, translate), *flat_detector_summary(flat, translate)))
    text = " · ".join(part for part in parts if part)
    if UNVERIFIED_RINGS in (getattr(profile, "source", None) or ""):  # said while the geometry is in use
        text += "\n" + translate(UNVERIFIED_RINGS)
    return text
