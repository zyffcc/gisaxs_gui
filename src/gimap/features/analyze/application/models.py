"""Requests and results exchanged between the Analyze view model and use cases."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from src.gimap.shared.geometry.detector_tilt import FlatDetectorError

from ..domain import GISAXS, GIWAXS, BadPixels, Corrections, GisaxsCutSettings, GiwaxsSettings, NormalisationUse, Reduction
from ..domain.background_scale import BackgroundScale
from ..domain.correction_spread import CorrectionSpread
from ..domain.corrections import guard_invalid
from .flat_field import FlatFieldUse
from .incidence_record import nominal_incidence, same_measurement_frame, selected_incidence_record

AUTO = "auto"
MODES = (AUTO, "gisaxs", "giwaxs", "transmission")

CENTER_PROFILE = "profile"
CENTER_HEADER = "header"
CENTER_SESSION = "session"

FrameRef = tuple[Path, int]
"""A frame of a detector file: ``(path, frame index)``."""


@dataclass(frozen=True)
class AnalysisRequest:
    path: Path
    frame_index: int = 0
    mode: str = AUTO
    """``auto`` classifies from the geometry; ``gisaxs``/``giwaxs``/``transmission`` force a reduction."""
    profile_name: Optional[str] = None
    """Use this profile instead of the automatic match (for frames of its size, or with ``force_profile``)."""
    forced_shapes: tuple = ()
    """Frame sizes ``(rows, columns)`` on which ``profile_name`` is used although it is for another size (the person
    said so: Use Anyway)."""
    incidence_deg: Optional[float] = None
    """Grazing angle for this measurement; ``None`` keeps the profile's value."""
    incidence_from_names: bool = False
    """A frame whose header gives no αi takes the one its file name gives (``name_values``: the person chose so)."""
    gisaxs: GisaxsCutSettings = field(default_factory=GisaxsCutSettings)
    giwaxs: GiwaxsSettings = field(default_factory=GiwaxsSettings)
    beam_center: Optional[tuple[float, float]] = None
    """Canonical beam centre replacing the profile's for this session (``None``: keep it)."""
    use_header_center: bool = False
    """Use the beam centre written in the file header, when there is one."""
    corrections: Corrections = field(default_factory=Corrections)
    """Background subtraction and valid intensity range, applied before reducing."""
    distance_m: Optional[float] = None
    """Detector distance replacing the profile's (series alignment); ``None`` keeps it."""
    summed_frames: tuple[FrameRef, ...] = ()
    """Further frames added to this one before any correction (frame summing)."""
    with_map: bool = True
    """``False``: the curves only, no q map (a series map needs one curve of every frame)."""
    beam_center_shape: Optional[tuple] = None
    """``(rows, columns)`` of the frame ``beam_center`` was set on: it is used only on frames of that
    shape (another detector gets its header or profile centre). ``None``: on every frame."""
    series_cut: Optional[dict] = field(default=None, hash=False)
    """The cut of a series this frame is cut at (the view model's ``series_cut()``: the automatic cut of one frame,
    held for every frame of a series run); the reduction's record then says so (``held_cut``). ``None``: its own."""
    with_record: bool = True
    """A display-only Series map discards each reduced frame, so it needs no export record or file digests."""
    log_monitor: Optional[Any] = field(default=None, compare=False, hash=False)
    """The monitor column of the run's log the frames are divided by (``Normalisation.monitor == "log"``): each frame
    takes its own value from it (``series_monitor.MonitorTable``; compared through the normalisation it goes with)."""

    sample_roll_deg: Optional[float] = None
    """Sample roll override. None takes the value in the resolved geometry."""
    sample_roll_measurement: Optional[dict] = field(default=None, hash=False)
    incidence_measurement: Optional[dict] = field(default=None, hash=False)
    incidence_locked: bool = False
    yoneda_critical_deg: Optional[float] = None
    """Critical angle of the material producing the Yoneda band, independent of film refraction."""
    yoneda_material: Optional[str] = None

    batch_poni: Optional[Path] = None
    """Explicit folder selection, used by this batch only. Never resolve a substitute profile."""

    def with_scoped_roll(self) -> AnalysisRequest:
        """Match frame-specific measurements before applying a request to another frame or sum."""
        result = self
        if self.incidence_measurement and not same_measurement_frame(self.incidence_measurement, self):
            result = replace(self, incidence_measurement=None)
        measured = self.sample_roll_measurement or {}
        if measured.get("origin") == "automatic" and not same_measurement_frame(measured, self):
            result = replace(result, sample_roll_deg=None, sample_roll_measurement=None)
        return result

    @property
    def needs_input_identities(self) -> bool:
        """A display-only series checks the source when reusing this frame's measured incidence."""
        return self.with_record or bool(self.incidence_measurement)

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"Unknown analysis mode {self.mode!r}; expected one of {MODES}.")
        object.__setattr__(
            self,
            "summed_frames",
            tuple((Path(path), int(index)) for path, index in self.summed_frames),
        )
        if self.beam_center_shape is not None:
            object.__setattr__(self, "beam_center_shape", tuple(int(value) for value in self.beam_center_shape))

    @property
    def frames(self) -> tuple[FrameRef, ...]:
        """Every frame analysed: this one first, then the summed ones."""
        return ((Path(self.path), int(self.frame_index)),) + self.summed_frames


@dataclass(frozen=True)
class GeometryResolution:
    geometry: Optional[DetectorGeometry]
    profile: Optional[InstrumentProfile]
    how: str
    """``chosen`` (the profile picked by hand), ``file`` (the ``.poni`` beside the frame), ``matched`` (a profile
    matched by detector name and frame size) or ``missing``."""
    center_source: str = CENTER_PROFILE
    """Where the beam centre of ``geometry`` came from: profile, header or session."""
    header_center: Optional[tuple[float, float]] = None
    """Canonical beam centre written in the file header, if the file has one."""
    ignored_center_shape: Optional[tuple[int, int]] = None
    """The frame shape a session beam centre was set for, when it was not used for this frame (another shape)."""
    refused_profile: Optional[str] = None
    """The profile picked by hand when it was not used because it is for frames of another size (another
    detector): a frame never takes the geometry of another detector without being told to."""
    refused_shape: Optional[tuple[int, int]] = None
    held_profile: Optional[str] = None
    """A matched profile read from a calibration file that was not used because it was confirmed for frames of
    other folders only (``InstrumentProfile.confirmed_for``): one click confirms it for this folder."""
    held_folders: tuple[str, ...] = ()
    """The folders ``held_profile`` was confirmed for."""
    unused_beside: Optional[str] = None
    """The name of a ``.poni`` beside the frame that fits it but is not used, because a profile was picked by hand."""


@dataclass(frozen=True)
class FrameAnalysis:
    """A loaded frame and, when a geometry is known, its reduction."""

    path: Path
    frame_index: int
    frame_count: int
    data: np.ndarray
    valid: np.ndarray
    detector_name: Optional[str]
    metadata: dict
    resolution: GeometryResolution
    reduction: Optional[Reduction]
    kind: Optional[str]
    messages: tuple[str, ...] = ()
    raw_data: Optional[np.ndarray] = None
    """The frame as loaded, before corrections (``None``: same as ``data``)."""
    raw_valid: Optional[np.ndarray] = None
    corrections: Corrections = field(default_factory=Corrections)
    summed_frames: tuple[FrameRef, ...] = ()
    """Frames added to this one (``data`` is their sum)."""
    bad_pixels: Optional[BadPixels] = None
    """Hot and dead pixels left out automatically (``Corrections.bad_pixels``)."""
    drawn_mask: Optional[np.ndarray] = None
    """User mask after all image, shape and rule edits, before combining with detector validity."""
    filled_pixels: Optional[np.ndarray] = None
    """Pixels filled from the mirror side (``Corrections.mirror_fill``, GIWAXS)."""
    intensity_scale: Optional[np.ndarray] = None
    """Corrected intensity corresponding to one sample count, including flat, geometric and frame scaling."""
    flat_field: Optional[FlatFieldUse] = None
    """The flat field the frame was divided by (``Corrections.flat_field_path``): file, SHA-256, mean, pixels
    it leaves out; ``None`` without one."""
    detected_kind: Optional[str] = None
    """GISAXS or GIWAXS as Auto would classify the frame from its geometry, whatever the mode chosen
    (``kind`` is the reduction used); ``None`` without a geometry."""
    flat_detector: Optional[FlatDetectorError] = None
    """A ``.poni`` tilt the flat geometry leaves out, and how far |q| is off for it on this frame's valid pixels
    (``flat_detector.py``); ``None`` when the profile names no tilt."""
    correction_spread: Optional[CorrectionSpread] = None
    """How much solid angle and polarisation, where they are off, would change the curves against q (GIWAXS and
    transmission, with the frame on screen: ``correction_spread``)."""
    header_values: dict = field(default_factory=dict)
    """What the header offers for the normalisation (``normalisation.header_values``; of a sum: the sums)."""
    normalisation: Optional[NormalisationUse] = None
    """The constant the frame was multiplied by and its terms (``Corrections.normalisation``); ``None``: none."""
    reference_peak_scale: Optional[float] = None
    """Factor subsequently applied to the reduced curves and q map of a series, after frame normalisation."""
    error_model_used: Optional[str] = None
    pixel_variance: Optional[np.ndarray] = None
    """Sample shot variance or supplied variance, in squared corrected pixel units."""
    extra_variance: Optional[np.ndarray] = None
    """Variance from the measured reference frames, in the same units."""
    reference_dark: Optional[dict] = None
    """Dark scales used for the reference frames, with their sources."""
    background_scale_used: Optional[BackgroundScale] = None
    """The scale the background frame was subtracted with, where it came from and the dose ratio found."""
    request: Optional[AnalysisRequest] = None
    """Cut settings actually used, including any per-frame overrides in a series."""
    frame_files: dict = field(default_factory=dict)
    """Paths and digests of the detector files at read time, including all members of every summed frame."""
    correction_files: dict = field(default_factory=dict)
    """Paths and digests of the inputs to the pixel corrections."""
    geometry_files: dict = field(default_factory=dict)
    """Calibration file read for this frame, when its geometry came from a sibling .poni."""

    batch_suffix: str = ""
    """In a batch, what tells this source's output names and labels from another source's of the same name
    (``batch_names.source_suffixes``). The source path and its metadata stay as they are."""
    added_geometry_headers: tuple = ()
    """Distance (mm) and wavelength (Å) of each added frame, in sum order."""

    @property
    def user_mask_coverage(self) -> Optional[dict[str, int]]:
        """Combined user mask at its actual place in preprocessing, before the gap guard."""
        mask = self.drawn_mask
        if mask is None:
            return None
        raw = self.raw_valid if self.raw_valid is not None else self.valid
        usable = raw if self.bad_pixels is None else raw & ~self.bad_pixels.mask
        marked = int(np.count_nonzero(mask))
        added = int(np.count_nonzero(mask & usable))
        before = int(raw.size - np.count_nonzero(usable))
        return {"marked": marked, "already_excluded": marked - added, "newly_excluded": added,
                "excluded_before": before, "excluded_after": before + added}

    @property
    def gap_guard_record(self) -> Optional[dict[str, int]]:
        """What the gap guard left out of this frame: the pixels invalid in it (stored codes, bad pixels, the user
        mask) and those within the guard of them (``None`` without a guard, or for a combined frame, whose frames
        were guarded before combining). The flat field's own exclusions are not counted."""
        guard = int(getattr(self.corrections, "gap_guard_px", 0) or 0)
        raw = self.raw_valid if self.raw_valid is not None else None
        if guard <= 0 or raw is None or (self.metadata or {}).get("combined_positions"):
            return None
        usable = np.asarray(raw, dtype=bool)
        if self.bad_pixels is not None:
            usable = usable & ~self.bad_pixels.mask
        if self.drawn_mask is not None:
            usable = usable & ~np.asarray(self.drawn_mask, dtype=bool)
        guarded = guard_invalid(usable, guard)
        return {"guard_px": guard, "invalid_in_frame": int(np.count_nonzero(~np.asarray(raw, dtype=bool))),
                "left_out": int(np.count_nonzero(usable & ~guarded))}

    @property
    def incidence_preview(self) -> bool:
        """A missing angle fell back to zero. A recorded or explicitly entered zero is different."""
        return (self.kind in (GISAXS, GIWAXS) and self.geometry is not None
                and self.geometry.incidence_deg == 0 and nominal_incidence(self)[0] is None
                and (self.incidence_measurement or {}).get("applied_deg") is None)

    @property
    def incidence_measurement(self) -> Optional[dict]:
        return selected_incidence_record(self.request, self.resolution, self.metadata, self.frame_files, self.correction_files)

    @property
    def sample_roll_measurement(self) -> Optional[dict]:
        if self.request and (self.request.sample_roll_deg is not None or self.request.sample_roll_measurement):
            return self.request.sample_roll_measurement
        return self.resolution.profile.sample_roll_measurement if self.resolution.profile else None

    @property
    def calibrated_curve_unit(self) -> Optional[str]:
        if self.normalisation is None or self.normalisation.standard_calibration is None:
            return None
        return self.normalisation.unit if self.reference_peak_scale is None else "relative"

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(int(value) for value in self.data.shape[:2])

    @property
    def geometry(self) -> Optional[DetectorGeometry]:
        return self.resolution.geometry

    @property
    def frame_total(self) -> int:
        """Number of frames summed into ``data`` (1 without summing)."""
        return 1 + len(self.summed_frames)


__all__ = [
    "AUTO",
    "AnalysisRequest",
    "CENTER_HEADER",
    "CENTER_PROFILE",
    "CENTER_SESSION",
    "FrameAnalysis",
    "FrameRef",
    "GeometryResolution",
    "MODES",
]
