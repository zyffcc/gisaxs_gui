"""The files of a run: what its folder says before the analysis, its spray log, and the record of the analysis.

The geometry is that of the only ``.poni`` file in the run's folder or, without one, of the saved instrument profile
that matches the detector.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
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
            except (OSError, ValueError, csv.Error, OverflowError):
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
        before, ambiguous = self._before(paths, pulses)
        return replace(found, geometry=geometry, before_first_pulse=before, ambiguous_pulse=ambiguous,
                       first_frame_end=frames.frame_time(image.metadata or {}))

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

    def pulses(self, overview: Overview, ready: tuple[str, ...] | None = None) -> Overview:
        log, pulses = spray_log(Path(overview.folder))
        # A log may arrive before the last reference image finishes writing. Only the
        # watcher's complete frames may settle that boundary, even with an unchanged log.
        if log is None:
            pulses = overview.pulses
        if pulses.times == overview.pulses.times:
            if not overview.waiting_for_sample or ready is None or len(ready) <= len(overview.frames):
                return overview
        paths = frames.list_frames(overview.folder) if ready is None else ready
        before, ambiguous = self._before(paths, pulses)
        return replace(overview, frames=paths, pulses=pulses, pulse_file=log.name if log else overview.pulse_file,
                       before_first_pulse=before, ambiguous_pulse=ambiguous)

    def _before(self, paths: tuple[str, ...], pulses: Pulses) -> tuple[int | None, bool]:
        """(how many frames certainly ended before the first pulse, whether frames after them were left out because
        their end, known only to the whole second, falls in the second of the first pulse).

        The frames were taken in the order of their numbers (``paths`` is in that order: ``img_2`` before ``img_10``),
        so a few are read, not all of them. A copy can lose the fraction of a file time: a frame that ended at the
        whole second t, with the first pulse in [t, t + 1 s), may or may not have been sprayed. Such frames are not
        taken for the bare substrate; the frames before them are."""
        if not pulses.times or not paths:
            return None, False
        first, times = pulses.times[0], {}

        def time_of(index: int) -> float | None:
            if index not in times:
                times[index] = self._time(paths[index])
            return times[index]

        low, high = 0, len(paths)  # frames before ``low`` ended before the pulse, those from ``high`` on after it
        while low < high:
            middle = (low + high) // 2
            time = time_of(middle)
            if time is None:
                return None, False
            if time <= first:
                low = middle + 1
            else:
                high = middle
        count = low
        while count > 0:
            time = time_of(count - 1)
            if time is None:
                return None, False
            if not (float(time).is_integer() and time <= first < time + 1.0):
                break
            count -= 1
        return count, count < low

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
        try:
            self.write(header)
        except Exception:
            self.close()
            raise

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
        # A full disk must not leave a truncated table in place of a previous export.
        path = Path(path)
        payload = ("\n".join(lines) + "\n").encode("utf-8-sig")
        temp = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temp = Path(handle.name)
                if handle.write(payload) != len(payload):
                    raise OSError("Incomplete table write")
            temp.replace(path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


__all__ = ["LIVE_S", "LocalRecords", "LocalRunFolder", "spray_log"]
