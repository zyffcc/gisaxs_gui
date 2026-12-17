"""Does a calibration file the automatic search found belong to the frame?

A ``.poni`` the person named, or one lying beside the frame, is theirs. One the search picked up in another folder
(a sibling data set, a folder further up) may come from another experiment: it is adopted only when nothing the two
files say about themselves contradicts it: another detector shape and it is skipped; another energy and it is used
(the distance and the beam centre do not depend on the energy) and the run says so among its decisions."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

from src.gimap.shared.geometry.header_check import ENERGY_TOLERANCE
from src.gimap.shared.geometry.orientation import KNOWN_DETECTORS, detector_shape

from ..domain.calibration_files import folder_place
from ..domain import suffix
from .calibration_tools import file_key
from .poni_input import poni_shape

OTHER_SHAPE = (
    "{name} lies in another folder and was made for a detector of {shape} pixels, the frame has {frame_shape}: "
    "another experiment's calibration"
)
OTHER_ENERGY = (
    "{name} was found by the search in another folder than the frame's and was made at {energy} keV, while the "
    "frame was measured at {frame_energy} keV: its distance and beam centre are used with the frame's energy."
)
OTHER_ENERGY_DECISION = "{name}: made at another energy than the frame's"
NOT_THIS_FRAME = (
    "the calibration does not match this frame: {name} was made for a detector of {shape} pixels{detector}, "
    "the frame has {frame_shape}"
)
SEARCHED_ITEM = "calibration found by the search"
SEARCHED_WHY = (
    "Nobody named the calibration: the search found {path} ({place}). A file from another folder may belong to "
    "another experiment or detector, and nothing in it is checked against a standard image of this measurement."
)
SEARCHED_HINT = "Name the calibration file of this measurement (this path when it is the right one)."
class UnverifiedCalibration(Exception):
    """Stop the search before it can silently substitute a different geometry."""


def calibration_shape(info: dict, text: Optional[str] = None) -> Optional[tuple[int, int]]:
    """The detector shape a calibration file states: its own record, a ``.poni``'s ``max_shape``, else the shape of
    the detector it names."""
    shape = info.get("shape") or poni_shape(text or "") or detector_shape(info.get("detector"))
    return tuple(int(value) for value in shape) if shape else None


def shape_mismatch(path: str, info: dict, frame: dict, text: Optional[str] = None) -> Optional[str]:
    """Why a calibration file — given, noted or found — is not this frame's: it states (or names a detector of)
    another shape than the frame's; ``None`` when it states none or the shapes agree (either orientation)."""
    shape, frame_shape = calibration_shape(info, text), frame.get("shape")
    if not shape or not frame_shape:
        return None
    frame_shape = tuple(int(v) for v in frame_shape)
    # On a flipped axis the extent sets the beam coordinate. A transposed shape has different extents.
    oriented = (info.get("detector_tilt") or {}).get("orientation", 3) != 3
    if shape == frame_shape or (not oriented and sorted(shape) == sorted(frame_shape)):
        return None
    named = f" ({info['detector']})" if info.get("detector") and not (info.get("shape") or poni_shape(text or "")) else ""
    return NOT_THIS_FRAME.format(name=Path(path).name, shape=list(shape), detector=named, frame_shape=list(frame_shape))


def beside_frame(frame_path: str, path: str) -> bool:
    """``path`` lies in the frame's folder or in a folder below it."""
    if not frame_path:
        return False
    frame_folder = file_key(Path(frame_path).resolve().parent)
    return folder_place(frame_folder, file_key(Path(path).resolve()))[0] == 0


def searched_mismatch(
    path: str, info: dict, frame: dict, text: Optional[str] = None,
) -> Optional[str]:
    """Why a calibration file found by the search in ANOTHER folder than the frame's must not be adopted, in words;
    ``None`` when nothing contradicts it (or it lies beside the frame).

    ``info`` is ``inspect_file``'s payload, ``frame`` the status of the open frame, ``text`` the ``.poni``'s text."""
    if beside_frame(str(frame.get("path") or ""), path):
        return None
    name = Path(path).name
    shape, frame_shape = calibration_shape(info, text), frame.get("shape")
    if shape and frame_shape and sorted(int(v) for v in shape) != sorted(int(v) for v in frame_shape):
        return OTHER_SHAPE.format(name=name, shape=list(shape), frame_shape=list(frame_shape))
    return None


def searched_other_energy(path: str, info: dict, frame: dict, frame_energy_kev: Optional[float]) -> Optional[str]:
    """What to say when a calibration file the search found in another folder was made at another energy than the
    frame's: its distance and beam centre do not depend on the energy and are used, but it is the mark of another
    set-up, so the run writes it among its decisions (next to the one that says where the search found the file)
    instead of adopting it silently. ``None`` otherwise."""
    energy = info.get("energy_kev")
    if beside_frame(str(frame.get("path") or ""), path) or not (energy and frame_energy_kev):
        return None
    if abs(energy - frame_energy_kev) <= ENERGY_TOLERANCE * frame_energy_kev:
        return None
    return OTHER_ENERGY.format(name=Path(path).name, energy=f"{energy:.4g}", frame_energy=f"{frame_energy_kev:.4g}")


__all__ = ["ENERGY_TOLERANCE", "KNOWN_DETECTORS", "NOT_THIS_FRAME", "OTHER_ENERGY", "OTHER_ENERGY_DECISION", "OTHER_SHAPE",
           "SEARCHED_HINT", "SEARCHED_ITEM", "SEARCHED_WHY", "beside_frame", "calibration_shape", "detector_shape",
           "poni_shape", "same_geometry", "searched_mismatch", "searched_other_energy", "shape_mismatch"]


RELATIVE_SAME = 1e-6
"""Distance, wavelength and pixel sizes of two calibration files that describe one geometry differ by less than
this fraction: what writing one calibration both as a GIMaP ``.json`` and as a ``.poni`` changes in the last digits."""
CENTRE_SAME_PX = 1e-3
ROTATION_SAME_RAD = 1e-6
SAME_GEOMETRY_DECISION = "{used} used; {other} gives the same geometry"
SAME_GEOMETRY_WHY = (
    "the two files agree in distance, beam centre, wavelength, pixel size and detector rotations within rounding: "
    "one calibration saved twice, counted once (the GIMaP calibration is preferred)"
)


def _close(one, other, *, relative=0.0, absolute=0.0) -> bool:
    if one is None or other is None:
        return one is None and other is None
    return math.isclose(float(one), float(other), rel_tol=relative, abs_tol=absolute)


def same_geometry(one: dict, other: dict) -> bool:
    """Two calibration files (``inspected_geometry`` values) describe one geometry: the distance, wavelength and
    pixel sizes within ``RELATIVE_SAME``, the beam centre within ``CENTRE_SAME_PX`` and rot1–rot3 within
    ``ROTATION_SAME_RAD`` (no tilt counts as zero)."""
    if not one or not other:
        return False
    for key in ("distance_mm", "wavelength_angstrom", "pixel_size_x_m", "pixel_size_y_m"):
        if not _close(one.get(key), other.get(key), relative=RELATIVE_SAME):
            return False
    for key in ("beam_center_x_px", "beam_center_y_px"):
        if not _close(one.get(key), other.get(key), absolute=CENTRE_SAME_PX):
            return False
    tilts = (one.get("detector_tilt") or {}, other.get("detector_tilt") or {})
    return all(_close(tilts[0].get(f"rot{i}_rad", 0.0), tilts[1].get(f"rot{i}_rad", 0.0), absolute=ROTATION_SAME_RAD)
               for i in (1, 2, 3))


class CalibrationChoices:
    """Pause desktop analysis when the calibrations near the frame disagree; one calibration saved twice (a
    GIMaP ``.json`` and a ``.poni`` with the same geometry) is one choice, the ``.json`` first."""

    _same_as_json: frozenset = frozenset()
    """``file_key`` of the resolved ``.poni`` files that repeat a GIMaP ``.json`` near the frame: never tried."""

    @staticmethod
    def _candidate_values(values):
        details = dict(distance_mm=values["distance_mm"], wavelength_angstrom=values.get("wavelength_angstrom"),
                       beam_center_px=[values["beam_center_x_px"], values["beam_center_y_px"]])
        tilt = values.get("detector_tilt")
        if tilt:
            details["rotations_deg"] = [math.degrees(tilt[f"rot{i}_rad"]) for i in (1, 2, 3)]
        return details

    def _candidate_details(self, files):
        details, geometries = {}, {}
        for path, original in files:
            if suffix(original) not in (".poni", ".json"):
                continue
            info = self._call("inspect_file", {"path": original}) or {}
            if info.get("distance_mm") is not None:
                values = self.catalog.inspected_geometry(original)
                if values:
                    details[path] = self._candidate_values(values)
                    geometries[path] = values
        return details, geometries

    def _distinct(self, paths: list[str], geometries: dict) -> list[str]:
        """``paths`` without the files that repeat the geometry of another one (a ``.json`` is kept before an
        equal ``.poni``); each repeat is a decision."""
        ordered = sorted(paths, key=lambda path: suffix(path) != ".json")
        kept: list[str] = []
        for path in ordered:
            same = next((other for other in kept if same_geometry(geometries.get(path), geometries.get(other))), None)
            if same is None:
                kept.append(path)
                continue
            self._same_as_json = self._same_as_json | {file_key(path)}
            self._decide("calibration", SAME_GEOMETRY_DECISION.format(used=Path(same).name, other=Path(path).name),
                         SAME_GEOMETRY_WHY)
        return kept

    def _confirm_candidates(self, files: list[dict], *, from_notes=False) -> bool:
        """Show the recorded values without applying any one file or changing an instrument profile, when
        calibrations near the frame (or named in the notes) give different geometries."""
        frame = str(self._start_path or (self.catalog.results.status or {}).get("path") or "")
        local = {}
        for item in files:
            path = str(Path(item["path"]).resolve())
            if from_notes or beside_frame(frame, path):
                local.setdefault(file_key(path), (path, item["path"]))
        if len(local) < 2:
            return False
        details, geometries = self._candidate_details(local.values())
        distinct = self._distinct([path for path, _ in local.values()], geometries)
        if len(distinct) < 2:
            return False
        reason = ("The notes mention several calibrations." if from_notes
                  else "Several calibration files near this frame need confirmation.")
        self._attention(SEARCHED_ITEM, reason,
                        "calibration", "Check the measurement log, choose the matching file, then run again.")
        self._run.attention[-1].update(candidate_reason="multiple_notes" if from_notes else "multiple_local",
                                       candidate_details={path: details[path] for path in distinct if path in details},
                                       candidates=distinct)
        return True

    def _repeats_json(self, path: str) -> bool:
        """``path`` is a ``.poni`` that repeats a GIMaP ``.json`` near the frame (``_distinct``)."""
        return file_key(str(Path(path).resolve())) in self._same_as_json
