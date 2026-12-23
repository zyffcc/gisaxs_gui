"""Where the geometry of every frame of a batch comes from, said before Batch Export writes anything.

The frames are grouped by folder. A folder whose frames have a ``.poni`` beside them (``geometry_files.sibling_poni``)
uses it; the folder of the frame on screen uses what that frame uses (a profile picked or matched, the ``.poni``
beside it); in another folder each frame takes the profile picked when it is for frames of its size, else the
profile that matches its detector and size, and a frame without one gives no q curves. When no frame can have a
geometry at all (none on screen, no ``.poni`` beside any frame, no instrument profile saved), only detector pictures and converted frames are available.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Callable, Optional, Sequence

from .geometry_files import local_ponis, read_poni_file, sibling_poni

FOLDER_PONI = "{n} frame(s) in {folder}: geometry from {poni} beside them."
FOLDER_SHOWN = "{n} frame(s) in {folder}: {source}, as the frame on screen."
FOLDER_PROFILE = ("{n} frame(s) in {folder}: the profile picked or the one that fits their detector and size, read "
                  "frame by frame; a frame without one gives no q curves.")
NO_GEOMETRY = "No geometry: q curves cannot be made. Load a .poni, enter the geometry or calibrate first."
GEOMETRY_FACTS = (FOLDER_PONI, FOLDER_SHOWN)
"""The lines that say where a folder's geometry comes from and need no look (the dialog shows them muted); the
others say that a frame may find none."""


def batch_geometry_lines(
    files: Sequence, current_path, current_source: Optional[str], *, have_profiles: bool,
    find_poni: Callable = sibling_poni,
) -> tuple[list[tuple[str, dict]], bool]:
    """``([(template, values), …], possible)``: one sentence per folder of ``files`` (English templates and their
    values, for the page to translate) and whether any frame can have a geometry. ``current_source``: what the frame
    on screen uses (``None``: it has no geometry)."""
    folders: "OrderedDict[Path, list]" = OrderedDict()
    for path in files:
        folders.setdefault(Path(path).parent, []).append(Path(path))
    current_folder = Path(current_path).parent if current_path is not None else None
    lines, possible = [], bool(current_source) or have_profiles
    for folder, paths in folders.items():
        poni = find_poni(paths[0])
        values = {"n": len(paths), "folder": folder.name or str(folder)}
        if poni is not None:
            lines.append((FOLDER_PONI, {**values, "poni": poni.name}))
            possible = True
        elif folder == current_folder and current_source:
            lines.append((FOLDER_SHOWN, {**values, "source": current_source}))
        else:
            lines.append((FOLDER_PROFILE, values))
    if len(lines) == 1 and lines[0][0] == FOLDER_SHOWN:
        lines = []  # one folder, as the frame on screen: the set-up line names its geometry already
    return lines, possible


__all__ = ["FOLDER_PONI", "FOLDER_PROFILE", "FOLDER_SHOWN", "GEOMETRY_FACTS", "NO_GEOMETRY", "batch_geometry_lines"]


@dataclass(frozen=True)
class FolderCalibration:
    """The calibration file of the frames of one folder of a batch (``folder_calibrations``): the file, its SHA-256
    and the file it resolves to; ``choices``: the files to choose from when the folder holds several that differ;
    ``selected``: this file is used for every frame of the folder (``batch_job``)."""

    path: Optional[Path] = None
    digest: str = ""
    target: Optional[Path] = None
    distance_mm: Optional[float] = None
    choices: tuple = ()
    selected: bool = False
    geometry: Optional[tuple] = field(default=None, compare=False, repr=False)
    """What the file describes (geometry and detector), to tell files of the same calibration (``_one_of``)."""


def _candidate(folder, path):
    try:
        target = path.resolve(strict=True)
        if target.is_file() and target.stat().st_size <= 2_000_000:
            poni = read_poni_file(target)
            if poni.wavelength_angstrom:
                geometry = poni.geometry()
                key = (geometry, poni.detector, poni.shape)
                return FolderCalibration(path, poni.reference["sha256"], target, geometry.distance_m * 1000,
                                         selected=True, geometry=key)
    except (OSError, ValueError, RuntimeError, ArithmeticError):
        pass
    return FolderCalibration(path)


def _one_of(choices) -> Optional[FolderCalibration]:
    """The one calibration that several files of a folder all hold (the same bytes, or the same geometry and
    detector written twice), else ``None``: then the person chooses."""
    if not choices or any(not item.digest for item in choices):
        return None
    if len({item.digest for item in choices}) == 1 or len({item.geometry for item in choices}) == 1:
        return choices[0]
    return None


def confirmed_folders(preview, current, selections):
    """Only a choice shown to the user may override the frame's regular geometry."""
    if current != preview:
        return None
    result = dict(current)
    for folder, source in current.items():
        if source.choices:
            chosen = selections.get(folder)
            if chosen not in source.choices or not chosen.selected or not chosen.digest:
                return None
            result[folder] = chosen
    return result


def folder_calibrations(files):
    """Fingerprint a local calibration once per source folder, never once per frame.

    A folder holding several calibration files that differ offers them to choose from (``choices``); files that
    hold the same calibration count as one. A single folder without such a choice gives ``{}``. Each worker checks
    what it actually used.
    """
    sources = {}
    for path in files:
        sources.setdefault(Path(path).parent, path)
    result = {}
    for folder, frame in sources.items():
        candidates = local_ponis(folder)
        if len(candidates) > 1:
            choices = tuple(_candidate(folder, path) for path in candidates)
            result[folder] = _one_of(choices) or FolderCalibration(choices=choices)
            continue
        path = sibling_poni(frame)
        if path is None:
            result[folder] = FolderCalibration()
            continue
        try:
            actual = path.resolve(strict=True)
            digest = sha256(actual.read_bytes()).hexdigest()
        except (OSError, RuntimeError):
            actual, digest = None, ""
        result[folder] = FolderCalibration(path, digest, actual if digest else None)
    if len(sources) == 1 and not any(source.choices or source.selected for source in result.values()):
        return {}
    return result


def different_calibrations(sources):
    return len({item.digest for item in sources.values()}) > 1 or any(
        item.path and not item.digest for item in sources.values()
    )


def needs_folder_angles(sources, request):
    """Whether Batch Export asks for each folder's calibration and αi: when a folder holds calibrations that differ,
    or an αi set by hand (entered for the frames of one folder) would be used for the frames of several folders.
    An αi from the file headers or the profiles needs no question."""
    if any(source.choices for source in sources.values()):
        return True
    manual = request.incidence_deg is not None or request.incidence_measurement is not None
    return manual and len(sources) > 1
