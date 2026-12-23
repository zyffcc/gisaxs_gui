"""The geometry of one frame: the instrument profile, and where its beam centre comes from.

The beam centre is the profile's (the calibrated one) unless the session overrides it, or the
user asked to trust file headers and the file has a header centre. A session centre is a
position on one detector: it is used only on frames of the shape it was set on, so opening a
frame of another detector (another set-up) never takes it over; that frame gets its header or
profile centre and a message saying so.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from src.gimap.shared.geometry.detector_response import DetectorResponse
from src.gimap.shared.geometry.detector_tilt import DetectorTilt

from .models import CENTER_HEADER, CENTER_PROFILE, CENTER_SESSION, GeometryResolution
from .ports import InstrumentProfileStore
from src.gimap.shared.geometry.conventions import size_text

CENTER_NOT_USED = (
    "The beam centre you set for {set_shape} frames is not used for this {shape} frame (profile centre used)."
)
CENTER_NOT_USED_HEADER = (
    "The beam centre you set for {set_shape} frames is not used for this {shape} frame (file header centre used)."
)


def header_beam_center(
    metadata: Mapping[str, Any], shape: tuple[int, int]
) -> Optional[tuple[float, float]]:
    """Canonical beam centre from the file header, if the loader found a usable one."""
    center = metadata.get("header_beam_center") if metadata else None
    if center is None:
        return None
    try:
        x, y = (float(value) for value in center)
    except (TypeError, ValueError):
        return None
    rows, columns = shape
    # A header centre far outside the frame is a placeholder, not a position.
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if not (-columns <= x <= 2 * columns and -rows <= y <= 2 * rows):
        return None
    return x, y


def shape_text(shape) -> str:
    """``981×1043``: width × height of a frame (``size_text``)."""
    return size_text(shape)


class SaveInstrumentProfile:
    def __init__(self, profiles: Optional[InstrumentProfileStore]):
        self.profiles = profiles

    def __call__(
        self,
        name: str,
        geometry: DetectorGeometry,
        *,
        detector_name: Optional[str],
        shape: Optional[tuple[int, int]],
        source: str,
        dropped_tilt: Optional[DetectorTilt] = None,
        detector_response: Optional[DetectorResponse] = None,
        sample_roll_measurement: Optional[dict] = None,
        poni_reference: Optional[dict] = None,
        confirmed_folder=None,
    ) -> InstrumentProfile:
        """``dropped_tilt``: the tilt of the ``.poni`` the geometry comes from, which the flat geometry leaves out.
        ``poni_reference``: the calibration file the geometry was read from; ``confirmed_folder``: the folder of
        the frames it was taken for (they and the file's own folder take it without asking: ``confirmed_for``)."""
        if self.profiles is None:
            raise ValueError("Instrument profiles are not available in this session.")
        existing = self.profiles.find(name)
        same_file = bool(existing is not None and poni_reference
                         and (existing.poni_reference or {}).get("sha256") == poni_reference.get("sha256"))
        if existing is not None:
            profile = existing.updated(geometry, source=source, dropped_tilt=dropped_tilt)
        else:
            profile = InstrumentProfile(
                name=name,
                geometry=geometry,
                detector_name=detector_name,
                detector_shape=shape,
                source=source,
                dropped_tilt=dropped_tilt,
            )
        if sample_roll_measurement is not None:
            profile = replace(profile, sample_roll_measurement=sample_roll_measurement)
        if detector_response is not None:
            profile = replace(profile, detector_response=detector_response)
        if poni_reference:
            # Another file under the same name starts again from its own folders.
            profile = replace(profile, poni_reference=dict(poni_reference), folders=profile.folders if same_file else ())
            if confirmed_folder:
                profile = profile.with_folder(confirmed_folder)
        self.profiles.save(profile)
        return profile




def _made_from(profile, beside, path) -> bool:
    """Whether a saved profile was made from the ``.poni`` beside the frame or for frames of its folder (its source
    names the file or the folder: a centre or geometry saved in Analyze, the file loaded): then it is the newer word
    on these frames and wins over the file itself."""
    source = str(profile.source or "")
    named = beside.source.split(": ", 1)[-1]
    kept, now = profile.poni_reference or {}, beside.poni_reference or {}
    if kept.get("sha256") and now.get("sha256") and kept.get("path") == now.get("path") and kept["sha256"] != now["sha256"]:
        return False  # the file was written again since the profile was read from it: the file is the newer word
    return bool(source) and (named in source or str(Path(path).parent) in source)


def _same_shape(first, second) -> bool:
    return tuple(int(value) for value in first) == tuple(int(value) for value in second)


def _same_file(first, second) -> bool:
    """Whether two paths name one file (links and ``/private`` on macOS, case on Windows resolved)."""
    try:
        return Path(str(first)).resolve() == Path(str(second)).resolve()
    except (OSError, RuntimeError, ValueError):
        return str(first) == str(second)


class ResolveGeometry:
    """Pick the geometry for a frame.

    In this order: the profile picked by hand, when it is for frames of this size (or the person said to use it
    anyway: ``force_profile``); the ``.poni`` beside the frame (``geometry_files.SiblingPoni``), when it fits the
    frame; a profile matched by detector name and frame size; else none. A profile picked by hand for frames of
    another size is not used, and the resolution says so (``refused_profile``): a frame of another detector never
    takes the geometry in use silently. A matched profile read from a calibration file is used for the frames of
    the folders it was confirmed for (``InstrumentProfile.confirmed_for``); in another folder it is held back until
    the person confirms it there (``held_profile``): the file may be another experiment's. A ``.poni`` carries no
    incident angle: when it is used, the profile matched for the detector, if it has one, still gives α_i (a GISAXS
    frame is not reduced at α_i = 0 because of it).

    The beam centre is the geometry's (the calibrated one) unless the session overrides it, or the user asked to
    trust file headers and the file has a header centre. A session override wins over the header — on frames of
    the shape it was set on (``beam_center_shape``; ``None``: any frame).
    """

    def __init__(self, profiles: Optional[InstrumentProfileStore], sibling=None):
        self.profiles = profiles
        self.sibling = sibling

    def _pick(self, profile_name, detector_name, shape, path, pixel_size_m, force_profile):
        refused = None
        if self.profiles is not None and profile_name:
            profile = self.profiles.find(profile_name)
            if profile is not None:
                fits = profile.detector_shape is None or _same_shape(profile.detector_shape, shape)
                if fits or force_profile:
                    return profile, "chosen", None, None, self._unused_beside(profile, shape, path, pixel_size_m,
                                                                              detector_name)
                refused = profile
        matched = self.profiles.match(detector_name=detector_name, shape=shape) if self.profiles is not None else None
        beside = self.sibling(path, shape, pixel_size_m, detector_name) if self.sibling is not None and path else None
        held = None
        if matched is not None and path and not matched.confirmed_for(Path(path).parent):
            held, matched = matched, None  # nor does its incidence angle go to a .poni beside the frame
        if beside is not None and not (matched is not None and _made_from(matched, beside, path)):
            incidence = matched.geometry.incidence_deg if matched is not None else 0.0
            if incidence and not beside.geometry.incidence_deg:
                # A .poni carries no incident angle: the profile of this detector keeps giving it.
                beside = replace(beside, geometry=beside.geometry.with_incidence(float(incidence)))
            return beside, "file", refused, None, None
        if matched is not None:
            return matched, "matched", refused, None, None
        return None, "missing", refused, held, None

    def _unused_beside(self, profile, shape, path, pixel_size_m, detector_name) -> Optional[str]:
        """The name of the ``.poni`` beside the frame that fits it but is not the file the picked profile was read
        from (``None``: no such file): the Geometry step says it is not used."""
        if self.sibling is None or not path:
            return None
        beside = self.sibling(path, shape, pixel_size_m, detector_name)
        if beside is None:
            return None
        here, picked = beside.poni_reference or {}, profile.poni_reference or {}
        file = here.get("path") or beside.source.split(": ", 1)[-1]
        if here.get("sha256") and here.get("sha256") == picked.get("sha256"):
            return None  # the profile was read from this file (or a copy of it)
        if file and picked.get("path") and _same_file(picked["path"], file):
            return None
        return Path(str(file)).name or None

    def __call__(
        self,
        *,
        detector_name: Optional[str],
        shape: tuple[int, int],
        profile_name: Optional[str] = None,
        incidence_deg: Optional[float] = None,
        sample_roll_deg: Optional[float] = None,
        beam_center: Optional[tuple[float, float]] = None,
        use_header_center: bool = False,
        header_center: Optional[tuple[float, float]] = None,
        distance_m: Optional[float] = None,
        beam_center_shape: Optional[tuple[int, int]] = None,
        path=None,
        pixel_size_m=None,
        force_profile: bool = False,
    ) -> GeometryResolution:
        profile, how, refused, held, unused = self._pick(profile_name, detector_name, shape, path, pixel_size_m,
                                                         force_profile)
        refusal = dict(refused_profile=refused.name, refused_shape=tuple(refused.detector_shape)) if refused else {}
        if held is not None:
            refusal.update(held_profile=held.name, held_folders=held.calibration_folders())
        if profile is None:
            return GeometryResolution(None, None, "missing", header_center=header_center, **refusal)
        geometry = profile.geometry
        source = CENTER_PROFILE
        fits = beam_center is not None and (beam_center_shape is None or _same_shape(beam_center_shape, shape))
        ignored = (
            tuple(int(value) for value in beam_center_shape)
            if beam_center is not None and not fits and beam_center_shape is not None else None
        )
        if fits:
            geometry = geometry.with_beam_center(*(float(value) for value in beam_center))
            source = CENTER_SESSION
        elif use_header_center and header_center is not None:
            geometry = geometry.with_beam_center(*header_center)
            source = CENTER_HEADER
        if incidence_deg is not None:
            geometry = geometry.with_incidence(float(incidence_deg))
        if sample_roll_deg is not None:
            geometry = geometry.with_sample_roll(sample_roll_deg)
        if distance_m is not None:
            geometry = replace(geometry, distance_m=float(distance_m))
        return GeometryResolution(geometry, profile, how, source, header_center, ignored, **refusal,
                                  unused_beside=unused)


PROFILE_REFUSED = ("Profile “{name}” is for {profile_shape} frames; this {shape} frame is from another detector, so it "
                   "is not used.")


PROFILE_HELD = ("Calibration “{name}” comes from another folder ({folder}). Check that it belongs to these frames, "
                "then use it for this folder.")


def held_profile_message(resolution: GeometryResolution) -> Optional[str]:
    """Why the matched calibration was not used for this frame: it was confirmed for other folders only."""
    if resolution is None or not resolution.held_profile:
        return None
    folders = resolution.held_folders or ("?",)
    return PROFILE_HELD.format(name=resolution.held_profile, folder=Path(folders[-1]).name or folders[-1])


def refused_profile_message(resolution: GeometryResolution, shape) -> Optional[str]:
    """Why the profile picked by hand was not used for this frame (``None`` when it was, or none was picked)."""
    if resolution is None or not resolution.refused_profile or resolution.refused_shape is None:
        return None
    return PROFILE_REFUSED.format(name=resolution.refused_profile, profile_shape=shape_text(resolution.refused_shape),
                                  shape=shape_text(shape))


def center_not_used_message(
    resolution: GeometryResolution, shape, translate: Callable[[str], str] = str,
) -> Optional[str]:
    """Why the session beam centre was not used for this frame (``None`` when it was, or none was set).

    ``translate`` turns the English template into the interface language before it is filled in.
    """
    if resolution is None or resolution.ignored_center_shape is None or resolution.geometry is None:
        return None
    template = CENTER_NOT_USED_HEADER if resolution.center_source == CENTER_HEADER else CENTER_NOT_USED
    return translate(template).format(set_shape=shape_text(resolution.ignored_center_shape), shape=shape_text(shape))


__all__ = [
    "PROFILE_HELD",
    "PROFILE_REFUSED",
    "held_profile_message",
    "refused_profile_message",
    "CENTER_NOT_USED",
    "CENTER_NOT_USED_HEADER",
    "ResolveGeometry",
    "center_not_used_message",
    "header_beam_center",
    "shape_text",
]
