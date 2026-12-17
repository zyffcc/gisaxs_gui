"""Frames on disk: the frames of a folder, what one says of itself, and its pixels put on the cells."""

from __future__ import annotations

import math
import os
import re
from collections import Counter, OrderedDict
from dataclasses import replace
from pathlib import Path

import numpy as np

from src.gimap.shared.detector_io import DetectorImage, load_detector_image
from src.gimap.shared.detector_io.completeness import edf_written
from src.gimap.shared.detector_io.side_files import ALPHA, read_side_values
from src.gimap.shared.events import stamp_seconds
from src.gimap.shared.file_digest import sha256_of
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.q_mapping import grazing_q_map

from ..application.frame_watch import FolderEntry
from ..application.messages import FRAME_WITHOUT_ANGLE, MASK_SHAPE, NOT_A_FRAME
from ..domain.run import Cells, FrameFacts
from ..domain.spray.grid import Binning, binning, default_grid, ideal_pixels
from ..domain.spray.optics import optics
from ..domain.spray.pixels import counted, specular_spot

SUFFIXES = (".edf", ".cbf", ".tif", ".tiff")
TIMES_AGREE_S = 1.5
"""A file's modification time is the frame's when it agrees with the header's time (whole seconds, plus writing)."""
KEPT_GEOMETRIES = 8
"""Incidence angles whose cells are kept (a map of a Pilatus 2M takes 10 MB)."""
_NUMBER = re.compile(r"(\d+)")


def natural(name: str) -> list:
    return [int(part) if part.isdigit() else part.casefold() for part in _NUMBER.split(name)]


def list_frames(folder: str | Path) -> tuple[str, ...]:
    """The detector frames of a folder in the order of their numbers (not its subfolders); in a folder with several
    formats, those of the format most of them have."""
    root = Path(folder).resolve()
    with os.scandir(root) as listing:
        names = [item.name for item in listing if os.path.splitext(item.name)[1].casefold() in SUFFIXES]
    if not names:
        return ()
    most = Counter(os.path.splitext(name)[1].casefold() for name in names).most_common(1)[0][0]
    prefix = os.path.join(str(root), "")
    return tuple(prefix + name for name in sorted((n for n in names if n.casefold().endswith(most)), key=natural))


def look(folder: str | Path, skip: frozenset) -> tuple[FolderEntry, ...]:
    """Every frame of the folder but those in ``skip``, with its size and time and whether an EDF says it is whole.

    Where the beamline writes a side file with the incidence angle beside each frame (the first frame that has one
    tells), a frame without its side file is not whole yet: read without it, it would get another angle."""
    root = Path(folder).resolve()
    prefix, found, texts = os.path.join(str(root), ""), [], set()
    with os.scandir(root) as listing:
        for item in listing:
            stem, suffix = os.path.splitext(item.name)
            if suffix.casefold() == ".txt":
                texts.add(stem)
            if suffix.casefold() not in SUFFIXES or prefix + item.name in skip:
                continue
            try:
                state = item.stat()
            except OSError:  # its writer holds it: seen at the next look
                continue
            found.append((prefix + item.name, stem, (state.st_size, state.st_mtime_ns)))
    needs_side = bool(found and texts) and _has_angle(Path(prefix + min(texts, key=natural) + ".txt"))
    entries = []
    for path, stem, stamp in found:
        complete = edf_written(Path(path)) if path.casefold().endswith(".edf") and stamp[0] else None
        if needs_side and not (stem in texts and _has_angle(Path(prefix + stem + ".txt"))):
            complete = False
        entries.append(FolderEntry(path, stamp, complete))
    return tuple(sorted(entries, key=lambda entry: natural(entry.path)))


def _has_angle(path: Path) -> bool:
    return ALPHA in (read_side_values(path) or {})


def usable_angle(value: float) -> bool:
    return math.isfinite(value) and 0.0 < value < 10.0


def stated_angle(metadata: dict) -> float | None:
    """The incidence angle (°) a frame or its side file states."""
    try:
        angle = float(metadata.get("incidence_deg"))
    except (TypeError, ValueError):
        return None
    return angle if usable_angle(angle) else None


def frame_time(metadata: dict) -> float | None:
    """When the exposure ended: the file's time when the header's agrees with it, else the header's, else the file's."""
    return _frame_clock(metadata)[0]


def _frame_clock(metadata: dict) -> tuple[float | None, str]:
    stamped, written = (stamp_seconds(str(metadata.get(key) or "")) for key in ("timestamp", "file_time"))
    if written is not None and (stamped is None or abs(stamped - written) <= TIMES_AGREE_S):
        return written, "file_time"
    return stamped, "timestamp" if stamped is not None else ""


def facts(image: DetectorImage, path: str, fallback_deg: float, *, digest: bool = True) -> FrameFacts:
    metadata = image.metadata or {}
    alpha, source = stated_angle(metadata), str(metadata.get("incidence_source") or "frame header")
    if alpha is None:
        if not usable_angle(fallback_deg):
            raise ValueError(FRAME_WITHOUT_ANGLE.format(file=Path(path).name))
        alpha, source = float(fallback_deg), "instrument profile"
    try:
        seconds = float(metadata.get("exposure_time_s"))
    except (TypeError, ValueError):
        seconds = math.nan
    monitors = metadata.get("side_monitors")
    monitors = {str(k): float(v) for k, v in monitors.items()} if isinstance(monitors, dict) else {}
    assumed = not (math.isfinite(seconds) and seconds > 0)
    end, source_clock = _frame_clock(metadata)
    return FrameFacts(str(path), alpha, source, 1.0 if assumed else seconds,
                      end, (sha256_of(path) or "") if digest else "", monitors, exposure_assumed=assumed,
                      end_time_source=source_clock)


class FrameReader:
    """Reads frames of one run and puts them on the cells (in a worker process); keeps the cells of its geometries."""

    def __init__(self) -> None:
        self._binnings: OrderedDict = OrderedDict()

    def binning(self, geometry: dict, shape: tuple[int, int], alpha_deg: float) -> tuple[Binning, np.ndarray]:
        """(the cells of the pixels, the disc around the specular spot) of one incidence angle."""
        key = (tuple(sorted(geometry.items())), shape, round(alpha_deg, 5))
        if key in self._binnings:
            self._binnings.move_to_end(key)
            return self._binnings[key]
        detector = replace(geometry_of(geometry), incidence_deg=float(alpha_deg))
        q = grazing_q_map(shape, detector)
        constants = optics(detector_energy(detector))
        cells = binning(default_grid(), constants.k0, q.sin_exit, 10.0 * q.qy)
        result = self._binnings[key] = (cells, specular_spot(shape, q.sin_exit, 10.0 * q.qy, alpha_deg))
        while len(self._binnings) > KEPT_GEOMETRIES:
            self._binnings.popitem(last=False)
        return result

    def read(self, path: str, geometry: dict, mask: np.ndarray | None) -> tuple[FrameFacts, np.ndarray, np.ndarray, dict]:
        """(facts, values, usable pixels, pixels left out by reason) of a frame."""
        image = load_detector_image(path)
        data = np.asarray(image.data)
        if data.ndim != 2 or not data.size:
            raise ValueError(NOT_A_FRAME.format(file=Path(path).name))
        kind = str((image.metadata or {}).get("stored_dtype") or data.dtype)
        known = np.zeros(data.shape, bool) if image.mask is None else np.asarray(image.mask, bool)
        if mask is not None:
            if mask.shape != data.shape:
                raise ValueError(MASK_SHAPE.format(rows=mask.shape[0], columns=mask.shape[1],
                                                   frame_rows=data.shape[0], frame_columns=data.shape[1]))
            known = known | mask
        valid = counted(data, known, counting=not kind.startswith("float"))
        left_out = {"gaps_and_mask": int(known.sum()), "bad_pixels": int((~valid & ~known).sum())}
        return facts(image, path, float(geometry["incidence_deg"])), data, valid, left_out

    def cells(self, found: FrameFacts, data: np.ndarray, valid: np.ndarray, geometry: dict,
              shadow: np.ndarray | None) -> Cells:
        cells, spot = self.binning(geometry, data.shape, found.alpha_deg)
        usable = valid & ~spot if shadow is None else valid & ~spot & ~shadow
        counts, pixels = cells.bin(data, usable)
        return Cells(found.alpha_deg, counts, pixels, pixels * found.seconds, (found,))


def geometry_of(record: dict) -> DetectorGeometry:
    return DetectorGeometry(**dict(record, orientation=int(record.get("orientation", 3))))


def pixels_by_area(geometry: dict) -> np.ndarray:
    """The pixels every cell would hold by its area in q, for the detector of a geometry."""
    detector = geometry_of(geometry)
    pixel = math.sqrt(detector.pixel_size_x_m * detector.pixel_size_y_m)
    return ideal_pixels(default_grid(), optics(detector_energy(detector)).k0, pixel / detector.distance_m)


def geometry_record(geometry: DetectorGeometry) -> dict[str, float]:
    names = ("pixel_size_x_m", "pixel_size_y_m", "distance_m", "beam_center_x_px", "beam_center_y_px",
             "wavelength_angstrom", "incidence_deg", "rot1_rad", "rot2_rad", "rot3_rad", "sample_roll_deg")
    return {name: float(getattr(geometry, name)) for name in names} | {"orientation": int(geometry.orientation)}


def detector_energy(geometry: DetectorGeometry) -> float:
    """Photon energy in keV."""
    return 12.398419843320026 / geometry.wavelength_angstrom


__all__ = [
    "FrameReader", "SUFFIXES", "detector_energy", "facts", "frame_time", "geometry_of", "geometry_record",
    "list_frames", "look", "natural", "pixels_by_area", "stated_angle", "usable_angle",
]
