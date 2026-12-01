"""The files of a run: what its folder says before the analysis, its spray log, and the record of the analysis.

The geometry is that of the only ``.poni`` file in the run's folder or, without one, of the saved instrument profile
that matches the detector.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Callable

from src.gimap.shared.detector_io import load_detector_image
from src.gimap.shared.events import read_events
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.poni import read_poni
from src.gimap.shared.xray_scattering import ENERGY_RANGE_KEV

from ..application.frame_watch import FolderEntry
from ..application.messages import ENERGY, NO_ANGLE, NO_FRAME_READ, NO_GEOMETRY, OTHER_SHAPE, UNUSABLE
from ..application.models import Geometry, Overview
from ..domain.run import Pulses
from . import frames

LIVE_S = 120.0
"""A folder whose newest frame is older than this holds a finished run."""
LOG_WORDS = ("spray", "pulse", "event")
MAX_LOG_BYTES = 4 * 1024 * 1024


def spray_log(folder: Path) -> tuple[Path | None, Pulses]:
    """The spray log of a run and its pulses: the newest CSV file in its folder, or in the folder above, with
    “spray”, “pulse” or “event” in its name and a column of times."""
    for place in (folder, folder.parent):
        try:
            found = [path for path in place.glob("*.csv") if any(word in path.stem.casefold() for word in LOG_WORDS)
                     and path.stat().st_size <= MAX_LOG_BYTES]
        except OSError:
            continue
        for path in sorted(found, key=lambda one: one.stat().st_mtime, reverse=True):
            try:
                events = read_events(path)
            except (OSError, ValueError, UnicodeDecodeError):
                continue
            return path, Pulses(tuple(e.seconds for e in events), tuple(e.label for e in events))
    return None, Pulses()


class LocalRunFolder:
    """``profiles``: the saved instrument profiles; ``read``: loads a frame (tests give their own)."""

    def __init__(self, profiles, read: Callable = load_detector_image):
        self._profiles, self._read = profiles, read

    def look(self, folder: str, skip: frozenset) -> tuple[FolderEntry, ...]:
        return frames.look(folder, skip)

    def overview(self, folder: str, now: float) -> Overview:
        paths = frames.list_frames(folder)
        log, pulses = spray_log(Path(folder))
        found = Overview(str(folder), paths, pulses=pulses, pulse_file=log.name if log is not None else "")
        if not paths:
            return found
        found = replace(found, live=now - Path(paths[-1]).stat().st_mtime < LIVE_S)
        try:
            image = self._read(paths[0])
        except Exception as error:  # noqa: BLE001 - whatever a damaged or foreign file raises
            return replace(found, problem=NO_FRAME_READ.format(file=Path(paths[0]).name, reason=error))
        rows, columns = image.data.shape
        detector = image.detector_name or ""
        found = replace(found, detector=detector, shape=(int(rows), int(columns)))
        try:
            source, detector_geometry = self._geometry(Path(folder), image, (int(rows), int(columns)))
        except ValueError as error:
            return replace(found, problem=str(error))
        energy = frames.detector_energy(detector_geometry)
        low, high = ENERGY_RANGE_KEV
        if not low <= energy <= high:
            return replace(found, problem=ENERGY.format(profile=source, energy=f"{energy:.4g}", low=f"{low:g}",
                                                        high=f"{high:g}"))
        geometry = Geometry(source, frames.geometry_record(detector_geometry), energy)
        if frames.stated_angle(image.metadata or {}) is None and not frames.usable_angle(detector_geometry.incidence_deg):
            return replace(found, problem=NO_ANGLE.format(file=Path(paths[0]).name, profile=source))
        return replace(found, geometry=geometry, before_first_pulse=self._before(paths, pulses))

    def _geometry(self, folder: Path, image, shape: tuple[int, int]) -> tuple[str, DetectorGeometry]:
        """(where it comes from, the geometry); ``ValueError`` says why there is none."""
        files = sorted(folder.glob("*.poni"))
        if len(files) == 1:
            try:
                poni = read_poni(files[0].read_text(encoding="utf-8", errors="replace"), frame_shape=shape)
                if poni.shape is not None and tuple(poni.shape) != shape:
                    raise ValueError(OTHER_SHAPE.format(rows=poni.shape[0], columns=poni.shape[1]))
                return files[0].name, poni.geometry()
            except (OSError, ValueError) as error:
                raise ValueError(UNUSABLE.format(file=files[0].name, reason=error)) from error
        name = image.detector_name
        profile = self._profiles.match(detector_name=name, shape=shape) if self._profiles is not None else None
        if profile is None:
            raise ValueError(NO_GEOMETRY.format(detector=name or "?", columns=shape[1], rows=shape[0]))
        return profile.name, profile.geometry

    def pulses(self, overview: Overview) -> Overview:
        log, pulses = spray_log(Path(overview.folder))
        if log is None or pulses.times == overview.pulses.times:
            return overview
        paths = frames.list_frames(overview.folder)
        return replace(overview, frames=paths, pulses=pulses, pulse_file=log.name,
                       before_first_pulse=self._before(paths, pulses))

    def _before(self, paths: tuple[str, ...], pulses: Pulses) -> int | None:
        """How many frames ended before the first pulse. They were taken in the order of their numbers, so a few are
        read, not all of them."""
        if not pulses.times or not paths:
            return None
        low, high = 0, len(paths)  # frames before ``low`` ended before the pulse, those from ``high`` on after it
        while low < high:
            middle = (low + high) // 2
            time = self._time(paths[middle])
            if time is None:
                return None
            if time <= pulses.times[0]:
                low = middle + 1
            else:
                high = middle
        return low

    def _time(self, path: str) -> float | None:
        try:
            return frames.frame_time(self._read(path).metadata or {})
        except Exception:  # noqa: BLE001 - whatever a damaged or foreign file raises
            return None


class JsonLinesRecord:
    def __init__(self, folder: Path, header: dict):
        self.folder = folder
        folder.mkdir(parents=True)
        self._handle = open(folder / "run.jsonl", "x", encoding="utf-8", newline="\n")
        self.write(header)

    def write(self, entry: dict) -> None:
        self._handle.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


class LocalRecords:
    def open(self, folder: Path, header: dict) -> JsonLinesRecord:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for number in range(100):
            name = f"2d_prediction_{stamp}" + (f"_{number + 1}" if number else "")
            if not (folder / name).exists():
                return JsonLinesRecord(folder / name, header)
        raise FileExistsError(folder)

    def write_table(self, path: Path, header: list[str], columns: list[str], rows: list[list[str]]) -> None:
        def cell(text: str) -> str:
            return '"' + text.replace('"', '""') + '"' if any(c in text for c in ',"\n') else text

        lines = [f"# {line}" for line in header] + [",".join(cell(one) for one in row) for row in (columns, *rows)]
        with open(path, "w", encoding="utf-8-sig", newline="\n") as handle:
            handle.write("\n".join(lines) + "\n")


__all__ = ["LIVE_S", "LocalRecords", "LocalRunFolder", "spray_log"]
