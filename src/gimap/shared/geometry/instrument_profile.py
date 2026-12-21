"""Named, reusable detector geometry ("instrument profile").

A profile is what calibration produces and what loading a file should reuse:
one :class:`DetectorGeometry` plus the facts used to recognise the detector
(its name from the file header and its frame shape).  Persistence lives in
``src.gimap.integrations.state.instrument_profiles``.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .detector_geometry import DetectorGeometry
from .detector_response import DetectorResponse
from .sample_roll_record import measurement_record
from .detector_tilt import DetectorTilt

SCHEMA_VERSION = 1
TILT_KEY, OLD_TILT_KEY = "tilt", "dropped_tilt"
"""The key a profile's ``.poni`` tilt is saved under. Up to 0.2.0 it was ``dropped_tilt`` (when the geometry left
the tilt out); the tilt is applied now, so it is written as ``tilt`` and the old key is still read."""
OTHER_SCALE_SETUP = "This standard calibration belongs to another instrument set-up."


def _normalized_name(value: Optional[str]) -> str:
    return " ".join(str(value or "").split()).casefold()


def _poni_reference(values):
    ref = values.get("poni_reference")
    if not isinstance(ref, dict) or not all(isinstance(ref.get(key), str) and ref[key] for key in ("file", "path", "sha256")):
        return None
    if len(ref["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in ref["sha256"]):
        return None
    return {key: ref.get(key) for key in ("file", "path", "sha256", "bytes")}


def folder_key(folder) -> str:
    """One spelling of a folder, so that two paths of it compare equal (links resolved, case on Windows)."""
    return os.path.normcase(os.path.realpath(os.fspath(folder)))


def _source_file(source: str) -> Optional[str]:
    """The calibration file an older file-backed profile names in its source (``… [path]`` or ``…: path``)."""
    text = str(source or "").split(" · ")[0].strip()
    if text.endswith("]") and "[" in text:
        return text[text.rindex("[") + 1:-1].strip() or None
    for prefix in (".poni loaded: ", ".poni beside the frame: ", ".poni opened with the frames: "):
        if text.startswith(prefix):
            return text[len(prefix):].strip() or None
    return None


def scale_geometry(geometry: DetectorGeometry) -> dict[str, float]:
    """Detector dimensions, orientation and wavelength used to identify the calibrated set-up."""
    return {key: getattr(geometry, key) for key in (
        "distance_m", "wavelength_angstrom", "pixel_size_x_m", "pixel_size_y_m",
        "rot1_rad", "rot2_rad", "rot3_rad")}


@dataclass(frozen=True)
class InstrumentProfile:
    name: str
    geometry: DetectorGeometry
    detector_name: Optional[str] = None
    detector_shape: Optional[tuple[int, int]] = None
    source: str = ""
    updated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    dropped_tilt: Optional[DetectorTilt] = None
    """The tilt of the ``.poni`` the geometry was read from (``None``: none known). The name is historical: up to
    0.2 the geometry left this tilt out. Now a geometry without rotations takes the tilt's rotations
    (``__post_init__``), so a profile saved by an older GIMaP is read with its detector tilted as the ``.poni`` says.
    """
    standard_calibration: Optional[dict] = field(default=None, hash=False)
    """Absolute intensity scale and its measurement record, saved separately from the geometry source."""
    geometry_calibration: Optional[dict] = field(default=None, hash=False)
    """The calibration the geometry was fitted by, in numbers (``calibration_record``: standard, orders, ring-point RMS,
    1σ of the distance, centre and tilt, date, image name); ``None`` for a geometry from a file, entered, or saved by
    an older GIMaP. The ``source`` says the same in words."""
    detector_response: DetectorResponse = field(default_factory=DetectorResponse)
    sample_roll_measurement: Optional[dict] = field(default=None, hash=False)
    manual_only: bool = False
    """A project can bring its own geometry without volunteering it for unrelated detector frames."""

    poni_reference: Optional[dict] = field(default=None, hash=False)
    """Historical field for a captured file (PONI or GIMaP calibration JSON). Absent for manual and legacy profiles."""

    folders: tuple[str, ...] = field(default=(), hash=False)
    """The folders of frames a file-backed profile was confirmed for (it was loaded or saved there, or the person
    said to use it there). With the calibration file's own folder, these are where it is matched without asking
    (``confirmed_for``)."""

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("An instrument profile needs a name.")
        if self.detector_shape is not None:
            rows, columns = (int(value) for value in self.detector_shape)
            if rows <= 0 or columns <= 0:
                raise ValueError(f"Invalid detector shape {self.detector_shape!r}.")
            object.__setattr__(self, "detector_shape", (rows, columns))
        tilt = self.dropped_tilt
        if tilt is not None and not self.geometry.requires_projection:
            object.__setattr__(
                self, "geometry", replace(self.geometry, rot1_rad=tilt.rot1_rad, rot2_rad=tilt.rot2_rad,
                                          rot3_rad=tilt.rot3_rad, orientation=tilt.orientation)
            )

    def match_score(self, *, detector_name: Optional[str], shape: Optional[tuple[int, int]]) -> int:
        """0 = unrelated; higher is a better match for a loaded file.

        A known shape that differs rules the profile out, because a q map for
        another frame size is never right.  Otherwise name and shape each add.
        """
        if self.manual_only:
            return 0
        score = 0
        if self.detector_shape is not None and shape is not None:
            if tuple(int(value) for value in shape[:2]) != self.detector_shape:
                return 0
            score += 1
        wanted = _normalized_name(detector_name)
        own = _normalized_name(self.detector_name)
        if wanted and own and (wanted == own or wanted.startswith(own) or own.startswith(wanted)):
            score += 2
        return score

    @property
    def from_poni_file(self) -> bool:
        """Includes older file-backed profiles without a captured digest."""
        source = self.source or ""
        return bool(self.poni_reference or source.startswith((".poni loaded: ", ".poni beside the frame: ",
                                                               ".poni opened with the frames: "))
                    or (source.startswith(("automatic analysis:", "assistant:")) and ".poni" in source.lower()))

    @property
    def calibration_file(self) -> Optional[str]:
        """The calibration file (``.poni``, GIMaP calibration JSON) the geometry was read from, when known."""
        return (self.poni_reference or {}).get("path") or _source_file(self.source) or None

    def calibration_folders(self) -> tuple[str, ...]:
        """The folders whose frames this profile is matched to without asking: the folder of its calibration file
        and the folders it was confirmed for. Empty for a profile entered or calibrated in GIMaP."""
        found = list(self.folders)
        ref = self.poni_reference or {}
        path = ref.get("path") or _source_file(self.source)
        if path:
            found.append(str(Path(path).parent))
        return tuple(dict.fromkeys(found))

    def confirmed_for(self, folder) -> bool:
        """Whether frames in ``folder`` may take this profile without being asked: always for a profile that does
        not come from a calibration file; for one that does, in the folders of ``calibration_folders``. A
        calibration found elsewhere may belong to another experiment, so the person confirms it once per folder."""
        if not self.from_poni_file:
            return True
        key = folder_key(folder)
        return any(folder_key(known) == key for known in self.calibration_folders())

    def with_folder(self, folder) -> "InstrumentProfile":
        """The profile confirmed for the frames of ``folder`` too."""
        return replace(self, folders=tuple(dict.fromkeys((*self.folders, str(folder)))))

    def check_scale_setup(self, record, geometry, shape) -> None:
        required_shape = record.get("detector_shape")
        if (self.name != record.get("instrument_profile") or geometry is None
                or scale_geometry(geometry) != record.get("instrument_geometry")
                or (required_shape and shape and list(shape) != required_shape)):
            raise ValueError(OTHER_SCALE_SETUP)

    def updated(
        self, geometry: DetectorGeometry, *, source: str, dropped_tilt: Optional[DetectorTilt] = None
    ) -> "InstrumentProfile":
        """The profile with a new geometry; its ``dropped_tilt`` is the one given (a new geometry from elsewhere has
        none known)."""
        return replace(
            self,
            geometry=geometry,
            source=source,
            poni_reference=None,
            updated_at=datetime.now(timezone.utc).isoformat(),
            dropped_tilt=dropped_tilt,
            sample_roll_measurement=(self.sample_roll_measurement if self.geometry.sample_roll_deg == geometry.sample_roll_deg else None),
            geometry_calibration=None,  # a geometry from elsewhere: its calibration, if any, is set by the caller
            standard_calibration=(self.standard_calibration if scale_geometry(self.geometry) == scale_geometry(geometry)
                                  else None),
        )

    def to_dict(self) -> dict[str, Any]:
        values = {
            "name": self.name,
            "detector_name": self.detector_name,
            "detector_shape": list(self.detector_shape) if self.detector_shape else None,
            "geometry": asdict(self.geometry),
            "source": self.source,
            "updated_at": self.updated_at,
        }
        if self.poni_reference:
            values["poni_reference"] = dict(self.poni_reference)
        if self.manual_only:
            values["manual_only"] = True
        if self.folders:  # written only when there are some: older files stay as they were
            values["confirmed_folders"] = list(self.folders)
        if self.dropped_tilt is not None:  # written only when there is one: older files stay as they were
            values[TILT_KEY] = self.dropped_tilt.to_dict()
        if self.sample_roll_measurement is not None:
            values["sample_roll_measurement"] = self.sample_roll_measurement
        if self.standard_calibration is not None:
            values["standard_calibration"] = self.standard_calibration
        if self.geometry_calibration is not None:  # written only when there is one: older files stay as they were
            values["geometry_calibration"] = dict(self.geometry_calibration)
        if self.detector_response != DetectorResponse():
            values["detector_response"] = asdict(self.detector_response)
        return values

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "InstrumentProfile":
        shape = values.get("detector_shape")
        return cls(
            name=str(values["name"]),
            geometry=DetectorGeometry(**dict(values["geometry"])),
            detector_name=values.get("detector_name"),
            detector_shape=tuple(shape) if shape else None,
            source=str(values.get("source", "")),
            updated_at=str(values.get("updated_at", "")),
            dropped_tilt=DetectorTilt.from_dict(values.get(TILT_KEY) or values.get(OLD_TILT_KEY)),
            standard_calibration=values.get("standard_calibration"),
            geometry_calibration=(dict(values["geometry_calibration"])
                                  if isinstance(values.get("geometry_calibration"), Mapping) else None),
            detector_response=DetectorResponse(**(values.get("detector_response") or {})),
            sample_roll_measurement=measurement_record(values.get("sample_roll_measurement")),
            manual_only=bool(values.get("manual_only", False)),
            poni_reference=_poni_reference(values),
            folders=tuple(str(item) for item in values.get("confirmed_folders") or () if isinstance(item, str) and item),
        )


def best_profile(
    profiles: Iterable[InstrumentProfile],
    *,
    detector_name: Optional[str],
    shape: Optional[tuple[int, int]],
) -> Optional[InstrumentProfile]:
    """Highest-scoring profile for a loaded frame; ties go to the newest."""
    ranked = [
        (profile.match_score(detector_name=detector_name, shape=shape), profile.updated_at, profile)
        for profile in profiles
    ]
    ranked = [item for item in ranked if item[0] > 0]
    if not ranked:
        return None
    return max(ranked, key=lambda item: (item[0], item[1]))[2]
