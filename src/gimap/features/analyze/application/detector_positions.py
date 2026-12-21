"""Combine Detector Positions: frames of one sample taken with the detector moved, put on the pixel grid of the
frame on screen to fill its module gaps (``domain.detector_positions``; Physics and Methods 4.13).

The result is written as a TIFF with a JSON record beside it, as Save raw sum writes a sum, and opens like any frame:
geometry, masks and corrections of the frame on screen apply to it unchanged, since it is on the same grid.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.gimap.shared.bad_pixels import find_bad_pixels
from src.gimap.shared.detector_io import load_detector_image, output_frame, write_frame
from src.gimap.shared.detector_io.models import detector_values
from src.gimap.shared.detector_io.radiation import HC_KEV_ANGSTROM
from src.gimap.shared.reproduction import file_reference
from src.gimap.shared.version import SOFTWARE as RELEASE

from ..domain.detector_positions import (
    Agreement, FoundShift, agreement, combine, find_shift, residual, shifted, shifted_valid,
)
from ..domain.normalisation import header_values
from ..domain.corrections import guard_invalid
from ..domain.validity import valid_pixels
from .frame_preprocessing import floating

SCHEMA = 1
RATIO_WARN, RATIO_STOP = 0.05, 0.15
"""The moved frame, dose-scaled, may differ from the frame on screen where both are bright by up to ``RATIO_WARN``
(beam current, a monitor's noise) unremarked; beyond ``RATIO_STOP`` the two are not combined unless the moved frame
is scaled to the overlap."""
EXCESS_WARN, EXCESS_STOP = 0.03, 0.10
"""The scatter of the ratio between 16-px blocks beyond counting statistics: a pattern that differs (a moved sample,
beam damage, another αi, a wrong shift) rather than a brightness."""
RESIDUAL_WARN = 0.25
"""A shift whose fraction of a pixel is larger than this is said with the error it leaves in q."""
"""A typed shift that the overlap puts farther than this away is said, with the shift the overlap gives."""
WRITTEN_KEYS = ("detector_name", "pixel_size_x_m", "pixel_size_y_m", "energy_kev", "wavelength_angstrom",
                "distance_m")

NO_DARK = ("The dark frame and the flat field move with the detector, so they cannot be applied to frames combined "
           "on one grid. Combine frames without them (Mask & corrections ▸ Corrections); photon-counting detectors "
           "with module gaps need neither.")
OTHER_DETECTOR = "{name} is {shape} pixels, the frame on screen {reference}: combine frames of one detector."
NEEDS_EXPOSURE = ("{name} has no exposure time in its header, the frame on screen has one: the two cannot be put on "
                  "one dose. Scale it to the overlap.")
SAME_FRAME = "{name} is the frame on screen."
NO_OVERLAP = "{name} does not overlap the frame on screen enough to find the shift: type it."
OK_LINE = "Overlap: {ratio}× the intensity of the frame on screen, the same pattern ({pixels} bright pixels)."
BRIGHTER = ("Overlap: {ratio}× the intensity of the frame on screen: more than the beam drifts. Usual causes: a wrong "
            "exposure or monitor in a header, an attenuator, a change of the beam. Leave this frame out when the "
            "others fill the gaps, or scale it to the overlap.")
BRIGHTER_TIME = ("Overlap: {ratio}× the intensity of the frame on screen: more than the beam drifts. Its header gives "
                 "t = {exposure} s, the frame on screen t = {reference} s; the overlap matches t = {implied} s. Usual "
                 "causes: a wrong exposure in a header, an attenuator, a change of the beam. Leave this frame out when "
                 "the others fill the gaps, or scale it to the overlap.")
SAME_PATTERN = "The pattern of the overlap is the same ({pixels} bright pixels): only the intensity differs."
PATTERN = ("Overlap: the pattern differs by {excess} % beyond counting noise ({pixels} bright pixels): a moved sample, "
           "beam damage, another αi or a wrong shift.")
FEW_BRIGHT = "Overlap: too few bright pixels in common to compare the two frames."
RATIO_ONLY = ("Overlap: {ratio}× the intensity of the frame on screen ({pixels} bright pixels); too few bright regions "
              "to compare the pattern.")
NEEDS_MONITOR = ("{name} has no monitor {monitor} in its header, the frame on screen has one: the two cannot be put on "
                 "one dose. Scale it to the overlap.")
CANNOT_SCALE = "{name} cannot be scaled to the overlap: too few bright pixels in common."
REPEATS_AT = ("The overlap matches almost as well at Δrow {rows}, Δcol {cols} px: the pattern repeats. Check that the "
              "shift is the one the detector was moved by, or type it.")
TYPED_ELSEWHERE = "The overlap fits best at Δrow {rows}, Δcol {cols} px (typed: {typed_rows}, {typed_cols})."
FRACTION = "The shift is applied in whole pixels: {fraction} px off, Δq up to {dq} Å⁻¹ in the pixels it fills."
FRACTION_NO_Q = "The shift is applied in whole pixels: {fraction} px off in the pixels it fills."
SCALED = "Scaled to the overlap: ×{factor}."
DOUBLE_COUNTED = ("{combined} holds {frame} already (Combine Detector Positions): a sum of the two counts it twice. "
                  "Leave one of them out of the sum.")
DOUBLE_HELD = ("{first} and {second} both hold {frame} (Combine Detector Positions): a sum of them counts it twice. "
               "Leave one of them out of the sum.")
COMBINED_HOLDS = ("{combined} holds {frame} already (an earlier Combine Detector Positions): combining the two counts "
                  "it twice. Combine the original frames instead.")
COMBINED_BOTH_HOLD = ("{first} and {second} both hold {frame} (Combine Detector Positions): combining them counts it "
                      "twice. Combine the original frames instead.")
POSITION_TEMPLATES = (OTHER_DETECTOR, SAME_FRAME, NO_OVERLAP, NEEDS_EXPOSURE, NEEDS_MONITOR, DOUBLE_COUNTED,
                      DOUBLE_HELD, COMBINED_HOLDS, COMBINED_BOTH_HOLD)
"""Messages with values that the interface translates (``presentation/texts.TEMPLATES``)."""
COVERAGE = "Without data after combining: {pixels} px ({share} % of the detector)."
COVERAGE_GUARD = ("Without data after combining: {pixels} px ({share} %). The gap guard widens every gap by {guard} px "
                  "on each side, more than the shifts cover; with a guard of {smaller} px: {fewer} px "
                  "({fewer_share} %). It keeps pixels nearer the module edges: look for spikes at the gaps in the "
                  "cuts.")
GUARD_SAID, GUARD_SAID_ABOVE = 0.001, 0.5
"""The gap guard is named as what leaves pixels without data when it leaves more than ``GUARD_SAID`` of the detector
and more than ``GUARD_SAID_ABOVE`` of what no guard leaves (where gaps of the frames cross) empty beyond that …"""
FILLED_SHARE = 0.1
"""… and the smaller guard offered is the largest that leaves at most this share of that excess."""
NO_EXPOSURES = ("No exposure time in the headers: the frames are combined as equally exposed. The overlap ratio "
                "shows whether they were.")


@dataclass(frozen=True)
class PositionFrame:
    """A frame read for combining: counts, the pixels with data (bad pixels removed on its own grid) and its dose."""

    path: Path
    frame_index: int
    data: np.ndarray
    valid: np.ndarray
    exposure_s: Optional[float]
    monitors: dict
    metadata: dict = field(repr=False, default_factory=dict)
    bad_pixels: int = 0
    frames_in_file: int = 1
    guard_px: int = 0
    """The gap guard (Physics and Methods 4.7) applied on the frame's own grid."""
    detector_valid: Optional[np.ndarray] = field(repr=False, default=None)
    """The pixels with data before the gap guard (bad pixels removed): ``with_guard`` starts from them."""

    def with_guard(self, guard_px: int) -> "PositionFrame":
        """The frame with the gap guard ``guard_px`` instead of its own."""
        guard = max(0, int(guard_px))
        if guard == self.guard_px or self.detector_valid is None:
            return self
        return replace(self, valid=guard_invalid(self.detector_valid, guard), guard_px=guard)

    @property
    def name(self) -> str:
        return self.path.name + (f" · frame {self.frame_index + 1}" if self.frames_in_file > 1 else "")

    def has_monitor(self, monitor: str) -> bool:
        return bool(monitor) and _positive(self.monitors.get(monitor))

    def dose(self, monitor: str = "") -> float:
        """Exposure × the named monitor where the header has them, else 1 for what it lacks."""
        value = float(self.exposure_s) if _positive(self.exposure_s) else 1.0
        if self.has_monitor(monitor):
            value *= float(self.monitors[monitor])
        return value


def _without_bad(data, valid, metadata, remove_bad: bool, guard_px: int = 0) -> tuple[np.ndarray, int, np.ndarray]:
    """Hot and dead pixels found on the frame's own grid, then the gap guard around every invalid pixel: both move
    with the detector, so they are applied before the shift. Also the pixels before the guard."""
    bad_count = 0
    if remove_bad:
        bad = find_bad_pixels(data, valid, counts=not floating(metadata)).mask
        bad_count = int(np.count_nonzero(bad & valid))
        valid = valid & ~bad
    return (guard_invalid(valid, int(guard_px)) if guard_px > 0 else valid), bad_count, valid


def _exposure(values: dict) -> Optional[float]:
    value = values.get("exposure_time_s")
    return float(value) if _positive(value) else None


def read_position(path, frame_index: int = 0, *, remove_bad: bool = True, frames_in_file: int = 1,
                  guard_px: int = 0) -> PositionFrame:
    """A frame of a file, read as Analyze reads it; ``guard_px``: the gap guard of the frame on screen."""
    image = load_detector_image(path, frame_idx=int(frame_index))
    data = detector_values(image.data)
    metadata = dict(image.metadata or {})
    valid = valid_pixels(data, image.mask, negatives_valid=floating(metadata))
    valid, bad, before = _without_bad(data, valid, metadata, remove_bad, guard_px)
    values = header_values(metadata)
    return PositionFrame(Path(path), int(frame_index), np.asarray(data, dtype=np.float64), valid, _exposure(values),
                         dict(values.get("monitors") or {}), metadata, bad, max(1, int(frames_in_file)),
                         max(0, int(guard_px)), before)


def reference_position(analysis, *, remove_bad: bool = True) -> PositionFrame:
    """The frame on screen (of a sum, the sum) before masks and corrections."""
    corrections = getattr(analysis, "corrections", None)
    if corrections is not None and (getattr(corrections, "dark_path", "")
                                    or getattr(corrections, "flat_field_path", "")):
        raise ValueError(NO_DARK)
    raw = analysis.raw_data if analysis.raw_data is not None else analysis.data
    valid = analysis.raw_valid if analysis.raw_valid is not None else analysis.valid
    metadata = dict(analysis.metadata or {})
    guard = max(0, int(getattr(corrections, "gap_guard_px", 0) or 0))
    valid, bad, before = _without_bad(raw, np.asarray(valid, bool), metadata, remove_bad, guard)
    values = analysis.header_values or header_values(metadata)
    return PositionFrame(Path(analysis.path), int(analysis.frame_index), np.asarray(raw, dtype=np.float64), valid,
                         _exposure(values), dict(values.get("monitors") or {}), metadata, bad,
                         max(1, int(getattr(analysis, "frame_count", 1) or 1)), guard, before)


def same_detector(reference: PositionFrame, frame: PositionFrame) -> None:
    if frame.data.shape != reference.data.shape:
        raise ValueError(OTHER_DETECTOR.format(name=frame.name, shape="×".join(map(str, frame.data.shape)),
                                               reference="×".join(map(str, reference.data.shape))))
    if frame.path == reference.path and frame.frame_index == reference.frame_index:
        raise ValueError(SAME_FRAME.format(name=frame.name))


def find_position(reference: PositionFrame, frame: PositionFrame) -> FoundShift:
    """The shift of ``frame`` against the frame on screen, from their overlap."""
    same_detector(reference, frame)
    found = find_shift(reference.data, reference.valid, frame.data, frame.valid)
    if found is None:
        raise ValueError(NO_OVERLAP.format(name=frame.name))
    return found


def q_per_pixel(geometry, metadata: Optional[dict] = None) -> Optional[float]:
    """2π·p / (λ·D) in Å⁻¹: an upper bound of the change of q across one pixel (largest at small angles). From the
    geometry in use, else from the header's pixel size, wavelength (or energy) and distance (a frame without a beam
    centre has no geometry yet)."""
    metadata = metadata or {}
    energy = metadata.get("energy_kev")
    sources = (
        (getattr(geometry, "pixel_size_x_m", None), getattr(geometry, "wavelength_angstrom", None),
         getattr(geometry, "distance_m", None)),
        (metadata.get("pixel_size_x_m"),
         metadata.get("wavelength_angstrom") or (HC_KEV_ANGSTROM / float(energy) if _positive(energy) else None),
         metadata.get("distance_m")),
    )
    for pixel, wavelength, distance in sources:
        if all(_positive(value) for value in (pixel, wavelength, distance)):
            return 2.0 * math.pi * float(pixel) / (float(wavelength) * float(distance))
    return None


def _positive(value) -> bool:
    try:
        return math.isfinite(float(value)) and float(value) > 0
    except (TypeError, ValueError):
        return False


@dataclass(frozen=True)
class PositionCheck:
    """What the dialog says under a moved frame, and whether it may be combined."""

    rows: int
    cols: int
    scale: float
    """The factor on the frame's dose from scaling it to the overlap (1: not scaled)."""
    agreement: Optional[Agreement]
    blocked: bool
    lines: tuple = ()
    """``(template, values, level)``: level ``ok``, ``warn`` or ``stop``."""


def check_position(reference: PositionFrame, frame: PositionFrame, rows: float, cols: float, *, monitor: str = "",
                   found: Optional[FoundShift] = None, typed: bool = False, scale_to_overlap: bool = False,
                   dq_per_px: Optional[float] = None) -> PositionCheck:
    """The frame moved by the whole shift nearest (``rows``, ``cols``) against the frame on screen."""
    same_detector(reference, frame)
    lines = []
    twice = combined_twice([(reference.path.name, reference.metadata), (frame.path.name, frame.metadata)])
    if twice is not None:  # (a combined frame and one it holds: the overlap would agree, the counts would not)
        return PositionCheck(int(round(rows)), int(round(cols)), 1.0, None, True, ((*twice, "stop"),))
    whole_rows, whole_cols = int(round(rows)), int(round(cols))
    fraction = found.residual if found is not None and not typed else residual(rows, cols)
    if fraction > RESIDUAL_WARN:
        if dq_per_px:
            lines.append((FRACTION, {"fraction": f"{fraction:.2f}", "dq": f"{fraction * dq_per_px:.2g}"}, "warn"))
        else:
            lines.append((FRACTION_NO_Q, {"fraction": f"{fraction:.2f}"}, "warn"))
    if typed and found is not None and found.whole != (whole_rows, whole_cols):
        lines.append((TYPED_ELSEWHERE, {"rows": f"{found.rows:.1f}", "cols": f"{found.cols:.1f}",
                                        "typed_rows": f"{rows:g}", "typed_cols": f"{cols:g}"}, "warn"))
    elif not typed and found is not None and found.repeat is not None:
        lines.append((REPEATS_AT, {"rows": found.repeat[0], "cols": found.repeat[1]}, "warn"))
    blocked = False
    if not scale_to_overlap:
        if (reference.exposure_s is None) != (frame.exposure_s is None):
            lines.append((NEEDS_EXPOSURE, {"name": frame.name}, "stop"))
            blocked = True
        elif reference.exposure_s is None:
            lines.append((NO_EXPOSURES, {}, "warn"))  # an assumption to check, not a silent default
        if monitor and reference.has_monitor(monitor) != frame.has_monitor(monitor):
            lines.append((NEEDS_MONITOR, {"name": frame.name, "monitor": monitor}, "stop"))
            blocked = True
    moved, moved_valid = shifted(frame.data, frame.valid, whole_rows, whole_cols)
    dose_ratio = reference.dose(monitor) / frame.dose(monitor)
    found_agreement = agreement(reference.data, reference.valid, moved, moved_valid, dose_ratio)
    scale = 1.0
    usable = found_agreement is not None and math.isfinite(found_agreement.ratio) and found_agreement.ratio > 0
    if scale_to_overlap and not usable:
        lines.append((CANNOT_SCALE, {"name": frame.name}, "stop"))
        blocked = True
    if found_agreement is None:
        lines.append((FEW_BRIGHT, {}, "warn"))
    else:
        ratio = found_agreement.ratio
        excess = found_agreement.excess
        if scale_to_overlap and usable:
            scale = ratio
            lines.append((SCALED, {"factor": f"{1.0 / ratio:.3g}"}, "ok"))
            ratio = 1.0
        if excess is None:
            level = "stop" if abs(ratio - 1.0) > RATIO_STOP else "warn"
            blocked = blocked or level == "stop"
            lines.append((RATIO_ONLY, {"ratio": f"{ratio:.3g}", "pixels": found_agreement.pixels}, level))
        elif excess > EXCESS_STOP:
            lines.append((PATTERN, {"excess": f"{100 * excess:.0f}", "pixels": found_agreement.pixels}, "stop"))
            blocked = True
        elif abs(ratio - 1.0) > RATIO_WARN:
            level = "stop" if abs(ratio - 1.0) > RATIO_STOP else "warn"
            blocked = blocked or level == "stop"
            if frame.exposure_s and reference.exposure_s and not monitor:
                lines.append((BRIGHTER_TIME, {"ratio": f"{ratio:.3g}", "exposure": f"{frame.exposure_s:g}",
                                              "reference": f"{reference.exposure_s:g}",
                                              "implied": f"{frame.exposure_s * ratio:.3g}"}, level))
            else:
                lines.append((BRIGHTER, {"ratio": f"{ratio:.3g}"}, level))
            if excess > EXCESS_WARN:  # (whether the frame is of this spot at all: said before it is scaled)
                lines.append((PATTERN, {"excess": f"{100 * excess:.0f}", "pixels": found_agreement.pixels}, "warn"))
            elif math.isfinite(excess):
                lines.append((SAME_PATTERN, {"pixels": found_agreement.pixels}, "ok"))
        elif excess > EXCESS_WARN:
            lines.append((PATTERN, {"excess": f"{100 * excess:.0f}", "pixels": found_agreement.pixels}, "warn"))
        else:
            lines.append((OK_LINE, {"ratio": f"{ratio:.3g}", "pixels": found_agreement.pixels}, "ok"))
    return PositionCheck(whole_rows, whole_cols, scale, found_agreement, blocked, tuple(lines))


@dataclass(frozen=True)
class Coverage:
    """How many pixels no frame has data for once combined, for each gap guard up to ``guard_px``."""

    guard_px: int
    total: int
    without: dict
    """Gap guard (px) → pixels without data."""

    @property
    def suggested(self) -> Optional[int]:
        """A smaller gap guard that fills most of what this one leaves empty, or ``None``."""
        now, least = self.without[self.guard_px], self.without[0]
        if now - least <= max(GUARD_SAID * self.total, GUARD_SAID_ABOVE * least):
            return None
        return next(guard for guard in range(self.guard_px - 1, -1, -1)
                    if self.without[guard] - least <= FILLED_SHARE * (now - least))

    def line(self) -> tuple[str, dict]:
        """What the dialog says of it: ``(template, values)``."""
        def share(pixels):
            return f"{100.0 * pixels / max(self.total, 1):.2g}"
        now, smaller = self.without[self.guard_px], self.suggested
        if smaller is None:
            return COVERAGE, {"pixels": now, "share": share(now)}
        fewer = self.without[smaller]
        return COVERAGE_GUARD, {"pixels": now, "share": share(now), "guard": self.guard_px, "smaller": smaller,
                                "fewer": fewer, "fewer_share": share(fewer)}


def coverage(reference: PositionFrame, placed: Sequence[tuple[PositionFrame, int, int]], guard_px: int) -> Coverage:
    """The pixels left without data when the frames ``placed`` (frame, Δrow, Δcol in whole pixels) are combined with
    ``reference``, with each gap guard from 0 to ``guard_px``."""
    guard = max(0, int(guard_px))
    without = {}
    for value in range(guard + 1):
        covered = reference.with_guard(value).valid.copy()
        for frame, rows, cols in placed:
            covered |= shifted_valid(frame.with_guard(value).valid, int(rows), int(cols))
        without[value] = int(covered.size - np.count_nonzero(covered))
    return Coverage(guard, int(reference.valid.size), without)


def _held_twice(frames) -> Optional[tuple]:
    """``("holds", values)``: a frame of ``frames`` (file name, metadata) is one a combined frame among them was made
    from; ``("both", values)``: two combined frames hold the same frame; ``None`` otherwise."""
    names = {name for name, _metadata in frames}
    holders: dict[str, str] = {}
    for name, metadata in frames:
        combined = (metadata or {}).get("combined_positions") or {}
        for item in combined.get("inputs") or ():
            other = item.get("name") if isinstance(item, dict) else None
            if not other or other == name:
                continue
            if other in names:
                return "holds", {"combined": name, "frame": other}
            if holders.get(other, name) != name:
                return "both", {"first": holders[other], "second": name, "frame": other}
            holders[other] = name
    return None


def counted_twice(frames) -> Optional[str]:
    """Why a sum of ``frames`` (file name, metadata) counts a frame twice (``DOUBLE_COUNTED`` or ``DOUBLE_HELD``),
    or ``None``."""
    found = _held_twice(frames)
    if found is None:
        return None
    return (DOUBLE_COUNTED if found[0] == "holds" else DOUBLE_HELD).format(**found[1])


def combined_twice(frames) -> Optional[tuple]:
    """Why combining ``frames`` (file name, metadata) counts a frame twice: ``(template, values)`` with
    ``COMBINED_HOLDS`` or ``COMBINED_BOTH_HOLD``, or ``None``."""
    found = _held_twice(frames)
    if found is None:
        return None
    return (COMBINED_HOLDS if found[0] == "holds" else COMBINED_BOTH_HOLD), found[1]


def positions_count(choices) -> int:
    """The detector positions among the reference and ``choices`` (frames at the same whole shift are one)."""
    return len({(0, 0)} | {(choice.check.rows, choice.check.cols) for choice in choices})


@dataclass(frozen=True)
class PositionChoice:
    """A moved frame with the shift chosen for it."""

    frame: PositionFrame
    rows: float
    cols: float
    how: str
    """``typed`` or ``found`` (from the overlap)."""
    check: PositionCheck
    found: Optional[FoundShift] = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _reserve(folder: Path, stem: str) -> tuple[Path, Path, Path]:
    for index in range(1, 10001):
        base = stem if index == 1 else f"{stem}_{index}"
        paths = (folder / f"{base}.tif", folder / f"{base}_sigma.tif", folder / f"{base}.json")
        made = []
        try:
            for path in paths:
                path.touch(exist_ok=False)
                made.append(path)
            return paths
        except FileExistsError:
            for path in made:
                path.unlink(missing_ok=True)
    raise ValueError("No free file name for the combined frame in this folder.")


def combine_positions(reference: PositionFrame, choices: Sequence[PositionChoice], folder, *, monitor: str = "",
                      software: str = "", guard_px: Optional[int] = None, left_out: Sequence = ()) -> Path:
    """Write the frames combined on the grid of ``reference`` (TIFF, its σ as ``_sigma.tif``, a JSON record) and
    check the TIFF read back; the TIFF's path. ``guard_px``: the gap guard of every frame (default: their own).
    ``left_out``: ``(path, what its check said)`` of each frame taken out again, named in the record."""
    if guard_px is not None:
        reference = reference.with_guard(guard_px)
        choices = [replace(choice, frame=choice.frame.with_guard(guard_px)) for choice in choices]
    if not choices:
        raise ValueError("Add at least one frame taken at another detector position.")
    blocked = [choice.frame.name for choice in choices if choice.check.blocked]
    if blocked:
        raise ValueError("Not combined: " + ", ".join(blocked) + " (see the lines under each frame).")
    twice = combined_twice([(reference.path.name, reference.metadata),
                            *((choice.frame.path.name, choice.frame.metadata) for choice in choices)])
    if twice is not None:
        raise ValueError(twice[0].format(**twice[1]))
    frames = [(reference.data, reference.valid, reference.dose(monitor))]
    for choice in choices:
        moved, moved_valid = shifted(choice.frame.data, choice.frame.valid, choice.check.rows, choice.check.cols)
        frames.append((moved, moved_valid, choice.frame.dose(monitor) * choice.check.scale))
    combined = combine(frames)
    covered = np.bincount(combined.coverage.ravel(), minlength=len(frames) + 1)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    positions = positions_count(choices)
    stem = f"{reference.path.stem[:48]}_positions{positions}"
    image, sigma_path, record_path = _reserve(folder, stem)
    written = output_frame(combined.data, "tiff", invalid=~combined.valid)
    digest = hashlib.sha256(np.ascontiguousarray(written.data, dtype=written.data.dtype.newbyteorder("<"))).hexdigest()
    header = {key: reference.metadata[key] for key in WRITTEN_KEYS if reference.metadata.get(key) is not None}
    if reference.exposure_s:
        header["exposure_time_s"] = float(reference.exposure_s)
    if monitor and reference.monitors.get(monitor):
        header.update(monitor=float(reference.monitors[monitor]), monitor_source=monitor)
    angle = reference.metadata.get("incidence_deg")  # (a header's or a file name's: the frames are of one sample)
    if isinstance(angle, (int, float)) and math.isfinite(angle) and 0 < angle < 90:
        said = str(reference.metadata.get("incidence_source") or "header")[:200]
        header.update(incidence_deg=float(angle), incidence_source=f"{said} (of {reference.path.name[:80]})")
    placed = [{"name": reference.path.name[:120], "rows": 0, "cols": 0,
               **({"exposure_s": float(reference.exposure_s)} if reference.exposure_s else {})}]
    for choice in choices:
        entry = {"name": choice.frame.path.name[:120], "rows": choice.check.rows, "cols": choice.check.cols}
        if choice.frame.exposure_s:
            entry["exposure_s"] = float(choice.frame.exposure_s)  # (the Data step says the time measured in all)
        if choice.check.scale != 1.0:
            entry["intensity_factor"] = float(f"{1.0 / choice.check.scale:.6g}")  # (scaled to the overlap)
        placed.append(entry)
    info = {"schema": SCHEMA, "frames": len(frames), "positions": positions, "shape": list(combined.data.shape),
            "dtype": written.data.dtype.name, "pixels_sha256": digest, "record": record_path.name,
            "sigma": sigma_path.name, "gap_guard_px": reference.guard_px, "uncovered": int(covered[0]),
            "inputs": placed}
    header["gimap_detector_positions"] = info
    inputs = [{"file": str(reference.path), "frame": reference.frame_index + 1, "role": "reference",
               "exposure_s": reference.exposure_s, "monitor": reference.monitors.get(monitor) if monitor else None,
               "bad_pixels_removed": reference.bad_pixels, "gap_guard_px": reference.guard_px,
               "sha256": _sha256(reference.path)}]
    for choice in choices:
        check = choice.check
        inputs.append({
            "file": str(choice.frame.path), "frame": choice.frame.frame_index + 1, "role": "moved detector",
            "shift_px": {"rows": choice.rows, "cols": choice.cols, "how": choice.how},
            "applied_px": {"rows": check.rows, "cols": check.cols},
            "fraction_left_px": residual(choice.rows, choice.cols) if choice.how == "typed" else (
                choice.found.residual if choice.found is not None else None),
            "overlap_score": choice.found.score if choice.found is not None else None,
            "overlap_ratio": check.agreement.ratio if check.agreement is not None else None,
            "overlap_pattern_excess": check.agreement.excess if check.agreement is not None else None,
            "scaled_to_overlap": check.scale if check.scale != 1.0 else None,
            "exposure_s": choice.frame.exposure_s,
            "monitor": choice.frame.monitors.get(monitor) if monitor else None,
            "bad_pixels_removed": choice.frame.bad_pixels, "gap_guard_px": choice.frame.guard_px,
            "sha256": _sha256(choice.frame.path)})
    record = {
        "gimap_detector_positions": info,
        "operation": ("frames of one sample with the detector moved, shifted in whole pixels onto the grid of the "
                      "reference (no interpolation) after removing each frame's own invalid and bad pixels; each "
                      "pixel = reference dose × sum of counts / sum of doses of the frames valid there "
                      "(Physics and Methods 4.13)"),
        "dose": "exposure" + (f" × monitor {monitor}" if monitor else "") if reference.exposure_s else "equal",
        "inputs": inputs,
        **({"left_out": [{"file": str(path), "check": str(said)[:600]} for path, said in left_out]}
           if left_out else {}),
        "pixels_filled": combined.filled,
        "pixels_by_frames": {str(n): int(covered[n]) for n in range(len(covered)) if covered[n]},
        "sigma_frame": sigma_path.name,
        "pixel_values": written.record,
        "software": software or RELEASE,
    }
    try:
        write_frame(image, written.data, "tiff", header)
        sigma = output_frame(combined.sigma, "tiff", invalid=~combined.valid)
        write_frame(sigma_path, sigma.data, "tiff", {"gimap_sigma_of": image.name, "gimap_sigma_of_sha256": digest})
        check = load_detector_image(image)
        read_valid = valid_pixels(detector_values(check.data), check.mask,
                                  negatives_valid=written.data.dtype.kind == "f")
        if (check.data.shape != combined.data.shape or not np.array_equal(read_valid, combined.valid)
                or not np.allclose(check.data[combined.valid], written.data[combined.valid], rtol=0, atol=0)):
            raise ValueError("The combined frame did not read back as written. Check the folder and try again.")
        record.update(output=file_reference(image), tiff_readback="verified")
        record_path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    except Exception:
        for path in (image, sigma_path, record_path):
            path.unlink(missing_ok=True)
        raise
    return image


def carry_calibration(profile, combined) -> Optional[Path]:
    """The calibration of the reference frame (``profile``, read from a calibration file) beside the combined frame
    under its name, so Analyze finds it there (``geometry_files.sibling_poni``): the ``.poni`` it was read from,
    copied; or, from another file, its geometry written as a ``.poni``. ``None``: nothing placed (a file of that
    name is there already, or it could not be written)."""
    from .geometry_files import write_poni_file

    source, target = Path(profile.calibration_file or ""), Path(combined).with_suffix(".poni")
    try:
        if target.exists():
            return None
        if source.suffix.lower() == ".poni" and source.is_file():
            shutil.copyfile(source, target)
        else:
            write_poni_file(profile.geometry, target, shape=profile.detector_shape, source=str(profile.source or ""))
    except (OSError, ValueError):
        return None
    return target


__all__ = ["EXCESS_STOP", "EXCESS_WARN", "NO_DARK", "POSITION_TEMPLATES", "PositionCheck", "PositionChoice",
           "PositionFrame", "RATIO_STOP", "RATIO_WARN", "RESIDUAL_WARN", "Coverage", "carry_calibration",
           "check_position", "combine_positions", "combined_twice", "counted_twice", "coverage", "find_position",
           "positions_count", "q_per_pixel", "read_position", "reference_position", "same_detector"]
