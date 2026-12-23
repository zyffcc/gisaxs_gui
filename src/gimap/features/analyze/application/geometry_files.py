"""pyFAI ``.poni`` files in Analyze: Load .poni…, Export .poni…, and the ``.poni`` beside a frame.

* **Load .poni…** reads a file (``shared/geometry/poni``), checks it against the frame shown — the frame shape when
  the file states one (``Detector_config: max_shape``), the pixel size when the frame's header states one (1 %) —
  and turns it into an instrument profile of the frame's detector: the direct beam, the distance to it, the pixel
  sizes, rot1–rot3 and the wavelength, with the file named as the source. A file without a wavelength needs one
  from the user.
* **Export .poni…** writes the geometry in use as PONI version 2.1 (pixel sizes, frame shape, distance, PONI,
  rot1–rot3, wavelength). The incidence angle is no part of a ``.poni``.
* **The .poni beside a frame**: in the frame's own folder, the ``.poni`` of the frame's own name, else the longest
  name the frame's begins with, else a single longer one that begins like the frame's (and is not the calibration of
  a frame of its own name), else the only ``.poni`` there. Several unrelated ones are no answer (none is taken). Its
  geometry is used for the frame when the file fits it (as above), ahead of an instrument profile matched only by
  detector name and frame size; the source says which file it was. The ``.poni`` files of a folder of few entries are
  listed at every call; those of a folder of more than ``SLOW_LISTING_ENTRIES`` once ``SIBLING_PACE`` times what its
  listing before took (at least ``SLOW_LISTING_S``) has passed (a folder written ten frames a second changes all the
  time, and listing its 36 000 entries for every frame took a fifth of a second of each: such a folder is now listed at
  most about every 1.5 s). Not by the folder's modification time: Windows does not always change it at once.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from src.gimap.shared.geometry.poni import (
    POINT_OF_NORMAL_INCIDENCE, UNVERIFIED_RINGS, PoniFile, format_poni, read_poni)
from src.gimap.shared.file_digest import captured_file
from src.gimap.shared.geometry.conventions import size_text

PIXEL_TOLERANCE = 0.01
"""A ``.poni`` whose pixel size differs from the frame header's by more than this share is for another detector."""
SHAPE_MISMATCH = "The .poni file is for {poni_shape} frames; this frame is {shape}."
PIXEL_MISMATCH = "The .poni file has {poni_um} µm pixels; the frame header says {frame_um} µm."
NO_WAVELENGTH = "The .poni file states no wavelength: enter the wavelength or the energy."
SIBLING_SOURCE = ".poni beside the frame: {path}"
LOADED_SOURCE = ".poni loaded: {path}"
POSSIBLE_ENCODINGS = ("utf-8", "latin-1")
SIBLING_PACE = 10.0
"""A folder of slow listing that changed is listed again for its ``.poni`` files once this many times the listing
before took has passed since it."""
SLOW_LISTING_S = 0.02
"""A listing that took longer than this is of a folder of many entries (``SIBLING_PACE``); others are redone at once."""
SLOW_LISTING_ENTRIES = 1000
"""Folders of no more entries are listed at every call (well under a millisecond): Windows does not always change a
folder's modification time at once when a file is added to it (in a test, half the time), so a ``.poni`` put beside
the frames was not always seen; and a few files listed slowly on a busy computer are no folder of a long run."""
_PONI_ENTRIES: dict[str, int] = {}
"""Folder → how many entries its last listing held."""
_PONI_LISTINGS: dict[str, tuple[float, int, list, float]] = {}
"""Folder → (when listed, its modification time then, its ``.poni`` files sorted, how long the listing took)."""


def geometry_references(resolution):
    """Source calibration when it is available. The profile's complete values survive removal of that file."""
    ref = resolution.profile.poni_reference if resolution.profile else None
    if ref and ref.get("path") and ref.get("sha256"):
        return {ref["path"]: dict(ref)}
    return {}


def _shape_text(shape) -> str:
    return size_text(shape)


def read_poni_file(path, *, frame_shape=None) -> PoniFile:
    """The ``.poni`` at ``path`` (``ValueError`` when it is no geometry file; ``OSError`` when unreadable)."""
    raw = Path(path).read_bytes()
    return _parse_poni(raw, captured_file(path, raw), frame_shape)


def _parse_poni(raw, reference, frame_shape):
    for encoding in POSSIBLE_ENCODINGS:
        try:
            poni = read_poni(raw.decode(encoding), frame_shape=frame_shape)
            return replace(poni, reference=reference)
        except UnicodeDecodeError:
            continue
    raise ValueError("The .poni file is not a text file.")


def poni_problem(poni: PoniFile, shape, pixel_size_m: Optional[tuple[Optional[float], Optional[float]]] = None) -> Optional[str]:
    """Why ``poni`` does not fit a frame of ``shape`` (rows, columns) and header pixel size (x, y in metres; ``None``
    when the header has none), or ``None`` when nothing says it is for another detector."""
    if poni.shape is not None and shape is not None and tuple(int(v) for v in poni.shape) != tuple(int(v) for v in shape[:2]):
        return SHAPE_MISMATCH.format(poni_shape=_shape_text(poni.shape), shape=_shape_text(shape))
    if pixel_size_m:
        frame_x = pixel_size_m[0]
        if frame_x and abs(poni.tilt.pixel2_m - frame_x) > PIXEL_TOLERANCE * frame_x:
            return PIXEL_MISMATCH.format(poni_um=f"{poni.tilt.pixel2_m * 1e6:g}", frame_um=f"{frame_x * 1e6:g}")
    return None


def poni_profile(
    poni: PoniFile, path, *, name: str, detector_name: Optional[str], shape, source_template: str = LOADED_SOURCE,
    wavelength_angstrom: Optional[float] = None, incidence_deg: float = 0.0,
) -> InstrumentProfile:
    """An instrument profile with the geometry of ``poni`` for frames of ``shape`` (``ValueError`` without a
    wavelength). Its ``dropped_tilt`` is the file's own description, so what the tilt changes stays known."""
    if not poni.wavelength_angstrom and not wavelength_angstrom:
        raise ValueError(NO_WAVELENGTH)
    geometry = poni.geometry(wavelength_angstrom=wavelength_angstrom, incidence_deg=incidence_deg)
    source = source_template.format(path=str(path))
    if poni.insufficient_support:
        source += " · " + UNVERIFIED_RINGS
    return InstrumentProfile(
        name=name, geometry=geometry, detector_name=detector_name, poni_reference=poni.reference, sample_roll_measurement=poni.sample_roll_measurement,
        detector_shape=tuple(int(v) for v in shape[:2]) if shape is not None else poni.shape,
        source=source, dropped_tilt=poni.tilt if poni.tilted else None,
    )


def write_poni_file(geometry: DetectorGeometry, path, *, shape=None, source: str = "", sample_roll_measurement=None) -> Path:
    """Write ``geometry`` as a ``.poni`` (version 2.1) at ``path``; returns the path."""
    comments = ("Written by GIMaP (Analyze ▸ Geometry ▸ Export .poni…)",) + ((f"Geometry: {source}",) if source else ())
    if UNVERIFIED_RINGS in source:
        comments += (UNVERIFIED_RINGS,)
    if geometry.rot1_rad or geometry.rot2_rad:  # (untilted, pyFAI's Distance is D)
        comments += (POINT_OF_NORMAL_INCIDENCE.format(distance=f"{geometry.distance_m * 1e3:.2f}"),)
    target = Path(path)
    target.write_text(format_poni(geometry, shape=shape, comments=comments,
                                  sample_roll_measurement=sample_roll_measurement), encoding="utf-8")
    return target


def _poni_files(folder: Path) -> list:
    """The ``.poni`` files in ``folder``, sorted; listed again when the folder changed (``SIBLING_PACE``;
    ``OSError``: the folder cannot be listed)."""
    key = str(folder).casefold()
    changed = os.stat(folder).st_mtime_ns  # (kept with the listing, and ``OSError`` for a folder that is not there)
    now = time.monotonic()
    kept = _PONI_LISTINGS.get(key)
    many = _PONI_ENTRIES.get(key, 0) > SLOW_LISTING_ENTRIES
    if kept is not None and many and now - kept[0] < SIBLING_PACE * max(kept[3], SLOW_LISTING_S):
        return kept[2]
    found, listed = [], 0
    with os.scandir(folder) as entries:
        for entry in entries:
            listed += 1
            name = entry.name.lower()  # (``os.path.splitext(name)[1] == ".poni"``, without its cost per entry)
            if name.endswith(".poni") and name[:-5].strip(".") and entry.is_file():
                found.append(Path(entry.path))
    found.sort()
    if len(_PONI_LISTINGS) > 1000:
        _PONI_LISTINGS.clear()
        _PONI_ENTRIES.clear()
    _PONI_LISTINGS[key] = (now, changed, found, time.monotonic() - now)
    _PONI_ENTRIES[key] = listed
    return found


def local_ponis(folder: Path) -> tuple[Path, ...]:
    """Distinct targets, including unreadable candidates so they cannot make a choice for us."""
    found = {}
    try:
        for path in _poni_files(folder):
            try:
                target = path.resolve(strict=True)
            except (OSError, RuntimeError):
                target = path
            found.setdefault(target, path)
    except OSError:
        return ()
    return tuple(found.values())


def sibling_poni(frame_path) -> Optional[Path]:
    """The ``.poni`` beside a frame (see the module docstring), or ``None``."""
    frame = Path(frame_path)
    folder = frame.parent
    try:
        found = _poni_files(folder)
    except OSError:
        return None
    if not found:
        return None
    stem = frame.stem.lower()
    exact = [entry for entry in found if entry.stem.lower() == stem]
    if exact:
        return exact[0]
    begins = [entry for entry in found if stem.startswith(entry.stem.lower())]  # ``run7.poni`` of ``run7_00012``
    if begins:
        return max(begins, key=lambda entry: len(entry.stem))  # the most specific name
    # A longer name that begins like the frame's (``LaB6_calibrated.poni`` of ``LaB6.tif``), when it is the only one
    # and not the calibration of a frame of its own name (``run_2.poni`` of ``run_2.tif``, not of ``run.tif``).
    longer = [entry for entry in found if entry.stem.lower().startswith(stem)
              and not (folder / f"{entry.stem}{frame.suffix}").exists()]
    if len(longer) == 1:
        return longer[0]
    return found[0] if len(found) == 1 else None


@dataclass
class _Cached:
    stamp: tuple
    poni: Optional[PoniFile]
    path: Optional[Path]


class SiblingPoni:
    """``(frame_path, shape, pixel_size_m, detector_name)`` → the profile of the ``.poni`` beside the frame, or
    ``None`` (no file, no wavelength, or one that does not fit the frame). The file read last is kept until its
    folder or the file changes. ``selected``: this ``.poni`` instead of the one found beside the frame (the
    calibration chosen for a folder in Batch Export)."""

    def __init__(self, selected=None) -> None:
        self._selected = Path(selected) if selected else None
        self._cache: dict[str, _Cached] = {}

    def _read(self, frame_path, shape) -> tuple[Optional[Path], Optional[PoniFile]]:
        folder = Path(frame_path).parent
        try:
            stamp = (os.stat(folder).st_mtime_ns, tuple(shape))
        except OSError:
            return None, None
        path = self._selected or sibling_poni(frame_path)
        if path is not None:
            try:
                stamp += (str(path), os.stat(path).st_mtime_ns)
            except OSError:
                return None, None
        key = f"{folder}|{Path(frame_path).stem}"
        cached = self._cache.get(key)
        if cached is not None and cached.stamp == stamp:
            return cached.path, cached.poni
        poni = None
        if path is not None:
            try:
                poni = read_poni_file(path, frame_shape=shape)
            except (OSError, ValueError):
                poni = None
        self._cache[key] = _Cached(stamp, poni, path)
        return path, poni

    def __call__(self, frame_path, shape, pixel_size_m=None, detector_name: Optional[str] = None) -> Optional[InstrumentProfile]:
        if frame_path is None:
            return None
        path, poni = self._read(frame_path, shape)
        if poni is None or not poni.wavelength_angstrom or poni_problem(poni, shape, pixel_size_m) is not None:
            return None
        named = detector_name or (poni.detector if poni.detector.lower() not in ("", "detector") else None)
        return poni_profile(poni, path, name=path.name, detector_name=named, shape=shape,
                            source_template=SIBLING_SOURCE)


__all__ = [
    "LOADED_SOURCE", "NO_WAVELENGTH", "PIXEL_MISMATCH", "SHAPE_MISMATCH", "SIBLING_SOURCE", "SiblingPoni",
    "poni_problem", "poni_profile", "read_poni_file", "sibling_poni", "write_poni_file",
]
