"""What the Compare page does: series from curve files or from Analyze's Series map, the comparison,
and its tables with a JSON record.

A folder is one series when it holds one kind of curve. A folder Analyze wrote — a Batch Export, its
``curves`` folder, the exports of single frames — holds several (I(q), I(χ), every cut region): one of them
is chosen (``kind``), read from its file per frame or, when the batch wrote only tables, from the table of
that curve (``sources.py``)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Protocol, Sequence

import numpy as np

from src.gimap.shared.series_interpolation import interpolate_curve
from src.gimap.shared.series_store import NEWER_STORE, NO_CURVES, NO_SERIES, NOT_A_STORE, SeriesStore, read_curves, stacked
from src.gimap.shared.version import SOFTWARE

from ..domain import COMPARE_ERRORS, Comparison, SeriesData, compare
from .sources import (
    CONFLICTING_Q,
    CURVE_COLUMNS, ConflictingColumns, ConflictingQUnit,
    KIND_IN_NAME,
    NO_SUCH_KIND,
    NO_TABLE,
    NOT_NUMBERS,
    SEVERAL_KINDS,
    CurveKind,
    FolderContent,
    FolderReader,
    chosen_kind,
)

CURVE_SUFFIXES = (".dat", ".txt", ".csv", ".xy", ".chi")
PROGRESS_EVERY = 25
"""Curve files read between two calls of ``progress`` (``series_from_files``)."""
Progress = Callable[[int, int], None]
"""``progress(done, total)``: curve files read so far, of how many."""
DIFFERENCE_NOTE = "Compared points have equal weight. No weighting by σ and no statistical significance test."


def compared_range_text(comparison) -> str:
    """The x range the curves were compared on, with the range asked for when one was (“Compared range: qy (Å⁻¹)
    from -0.1999 to -0.03054 (asked: -0.2 to -0.03).”): the result depends on it."""
    compared = np.asarray(comparison.compared, dtype=float)
    compared = compared[np.isfinite(compared)]
    if compared.size == 0:
        return ""
    text = f"Compared range: {comparison.x_label} from {compared.min():.4g} to {compared.max():.4g}"
    asked = comparison.requested_range
    if asked and len(asked) == 2 and None not in asked:
        text += f" (asked: {float(asked[0]):g} to {float(asked[1]):g})"
    return text + "."


METHOD = (
    "Curves on the q range every series covers (the first series' points, the others interpolated); log10 I "
    "compared in shape (each frame's mean removed) unless the level is included; odd frames per series (no finite positive data or a frame "
    "matching neither the frames before nor after it) left out; main components of all kept frames; end state: "
    "mean shape of the last frames; difference of two end states: RMS of their log I difference, as an unsigned percentage; "
    "groups (3+ series): Ward clustering of the end states, split where a merge distance jumps (≥ 2×)."
)
# Why a series cannot be made from files: the English of each error (``str(exc)``), from these templates so that
# the page can say it in the interface language (``ERRORS``: these and the comparison's own).
TOO_FEW_FILES = "A series needs at least two curve files."
TOO_FEW_READ = "Fewer than two curves could be read: {files}"
SAMPLE_UNREAD = "Could not read the curve of {files}"
"""A sample (one curve file) whose file could not be read (``{files}``: as in ``TOO_FEW_READ``)."""
UNREAD_FILE = "{name} ({error})"
"""One file of ``TOO_FEW_READ`` (``{files}``: these joined with “; ”)."""
DIFFERENT_FILE_AXES = "The files have different x axes: {axes}"
TOO_FEW_IN_FOLDER = "Fewer than two curve files ({suffixes}) in {folder}."
TOO_FEW_IN_TABLE = "The table {name} holds fewer than two frames."
TOO_FEW_IN_STORE = "The results database holds fewer than two frames of {name} · {curve}."
STAGE_PERCENT = ("change of I from the stage before, relative to the rest of the curve (the mean change of log I "
                 "over the compared range removed), in %")
"""What ``percent`` of a series' ``stage_details`` means (the record says it next to the numbers)."""
UNIT_FAILED = "Could not read the files of {name} again. Restore them and choose the q unit again, or remove this series."
FILE_MISSING = "file missing or unreadable"
"""Why a frame of a project's series is empty: its file could not be read when the project was opened."""
ERRORS = (UNIT_FAILED, CONFLICTING_Q, TOO_FEW_FILES, TOO_FEW_READ, SAMPLE_UNREAD, DIFFERENT_FILE_AXES, TOO_FEW_IN_FOLDER, TOO_FEW_IN_TABLE,
          SEVERAL_KINDS, CURVE_COLUMNS, NO_SUCH_KIND, NO_TABLE, NOT_NUMBERS, TOO_FEW_IN_STORE, NOT_A_STORE, NEWER_STORE, NO_SERIES, NO_CURVES,
          *COMPARE_ERRORS)
"""Every error template of Compare's files and comparison (a template without values is an exact text)."""


class CurveReader(Protocol):
    def read(self, path: Path) -> tuple[np.ndarray, np.ndarray, str]:
        """``(x, intensity, x_label)`` of a curve file; q in Å⁻¹, angles in degrees."""

    def is_batch_table(self, path: Path) -> bool:
        ...

    def read_table(self, path: Path) -> tuple[np.ndarray, np.ndarray, tuple, str]:
        """``(x, intensities (frames × points), frame labels, x_label)`` of a table with one column per frame."""

    # Optional: ``observation(path)`` — what a curve file says of itself (Analyze's ``# observation:`` line), a
    # dict, or ``None``; a reader without it gives series without it.


class TableWriter(Protocol):
    def write_table(self, path: Path, comments: Sequence[str], header: Sequence[str], rows: Sequence[Sequence]) -> Path: ...

    def write_record(self, path: Path, record: dict) -> Path: ...


@dataclass(frozen=True)
class CompareSettings:
    q_range: Optional[tuple] = None
    shape_only: bool = True
    end_frames: int = 10


def natural_key(path) -> list:
    """File names in counting order (frame_2 before frame_10)."""
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", Path(path).name)]


def curve_files(folder: Path, pattern: str = "*") -> list[Path]:
    files = [path for path in Path(folder).glob(pattern or "*")
             if path.is_file() and path.suffix.lower() in CURVE_SUFFIXES and not path.name.startswith(".")]
    return sorted(files, key=natural_key)


class CompareService:
    def __init__(self, reader: CurveReader, writer: TableWriter, folders: Optional[FolderReader] = None):
        """``folders``: tells the kinds of curves in a folder apart; without it a folder is one kind."""
        self.reader, self.writer, self.folders = reader, writer, folders

    # -- series ------------------------------------------------------------------------------

    def series_from_files(self, paths: Sequence[Path], name: Optional[str] = None, *,
                          progress: Optional[Progress] = None, source: Optional[Path] = None,
                          cancelled: Optional[Callable[[], bool]] = None,
                          missing_q_unit: Optional[str] = None, keep_places: bool = False,
                          one_curve: bool = False) -> SeriesData:
        """One series from curve files (in counting order); frames on the first file's grid. ``progress(done,
        total)`` is called before the first file and then every ``PROGRESS_EVERY`` files: an in-situ folder of
        a thousand curves takes seconds (longer the first time), and the caller can say how far it is.
        ``source``: where the series is from when that is not the folder of its files (the batch folder).
        ``missing_q_unit``: the unit (``nm`` or ``angstrom``) of the files that state none. ``keep_places``: a file
        that cannot be read (a project's file moved away) stays as an empty frame in its place (``missing_rows``),
        so the frames keep their numbers; otherwise it is left out. ``one_curve``: a sample — one file, one curve,
        named after the file — compared with the others as a series of one frame."""
        paths = sorted((Path(path) for path in paths), key=natural_key)
        if missing_q_unit not in (None, "nm", "angstrom"):
            raise ValueError("Invalid q unit.")
        if one_curve and len(paths) != 1:
            raise ValueError("A sample is one curve file.")
        if len(paths) < 2 and not one_curve:
            raise ValueError(TOO_FEW_FILES)
        curves, failed = [], []
        """``(path, x, y, x_label, sha256, q unit, mixed separators)`` of every file read, ``None`` for one kept in
        its place unread."""
        read_for_series = getattr(self.reader, "read_for_series", None)
        for done, path in enumerate(paths):
            if cancelled is not None and cancelled():
                raise InterruptedError("Import cancelled")
            if progress is not None and done % PROGRESS_EVERY == 0:
                progress(done, len(paths))
            try:
                if read_for_series is not None:
                    (x, y, label), digest, unit, mixed = read_for_series(path)
                    if unit is None and missing_q_unit == "nm" and label.endswith("(Å⁻¹)"):
                        x = x / 10.0
                else:
                    (x, y, label), digest, unit, mixed = self.reader.read(path), "", None, False
                curves.append((path, x, y, label, digest, unit, mixed))
            except (ConflictingColumns, ConflictingQUnit):
                raise
            except (OSError, ValueError) as exc:
                failed.append(UNREAD_FILE.format(name=path.name, error=exc))
                if keep_places:
                    curves.append(None)
        read = [curve for curve in curves if curve is not None]
        if one_curve and not read:
            raise ValueError(SAMPLE_UNREAD.format(files="; ".join(failed)))
        if len(read) < 2 and not one_curve:
            raise ValueError(TOO_FEW_READ.format(files="; ".join(failed[:3])))
        x_labels = {curve[3] for curve in read}
        if len(x_labels) > 1:
            raise ValueError(DIFFERENT_FILE_AXES.format(axes=", ".join(sorted(x_labels))))
        grid = np.sort(read[0][1])
        grid = grid[np.isfinite(grid)]
        image = np.full((len(curves), grid.size), np.nan)
        for row, curve in enumerate(curves):
            if cancelled is not None and cancelled():
                raise InterruptedError("Import cancelled")
            if curve is not None:
                image[row] = interpolate_curve(grid, curve[1], curve[2])
        kept = [path for path, curve in zip(paths, curves) if curve is not None] if not keep_places else paths
        missing = tuple(row for row, curve in enumerate(curves) if curve is None)
        stated = read_for_series is not None and read[0][3].endswith("(Å⁻¹)")  # else q in Å⁻¹ by the reader's contract

        def each(column, empty):
            return tuple(empty if curve is None else curve[column] for curve in curves)

        facts = getattr(self.reader, "observation", None)
        observation = facts(read[0][0]) if callable(facts) else None  # the first file read speaks for the series
        return SeriesData(name or (paths[0].stem if one_curve else paths[0].parent.name), grid, image, tuple(path.name for path in kept),
                          x_label=read[0][3], source=str(source or paths[0].parent), paths=tuple(str(path) for path in kept),
                          file_points=tuple(0 if curve is None else int(np.sum(np.isfinite(curve[1]) & np.isfinite(curve[2])))
                                            for curve in curves),
                          mixed_separators=each(6, False), file_sha256=each(4, ""), missing_q_unit=missing_q_unit,
                          file_q_units=each(5, None) if stated else (), missing_rows=missing,
                          observation=observation if isinstance(observation, dict) else None)

    def series_from_table(self, table: Path, name: Optional[str] = None, *, source: Optional[Path] = None) -> SeriesData:
        """One series from a table with x in its first column and one column per frame (a Batch Export's
        ``<batch>_<curve>_frames`` table): its columns are the frames, their headers the labels."""
        table = Path(table)
        x, image, labels, x_label = self.reader.read_table(table)
        if image.shape[0] < 2:
            raise ValueError(TOO_FEW_IN_TABLE.format(name=table.name))
        order = np.argsort(x, kind="stable")
        return SeriesData(name or table.stem, x[order], image[:, order], tuple(labels), x_label=x_label,
                          source=str(source or table.parent), batch_table=self.reader.is_batch_table(table))

    def folder_content(self, folder: Path, pattern: str = "*") -> FolderContent:
        """What a series from ``folder`` is called and the kinds of curves the folder holds (``sources.py``)."""
        folder = Path(folder)
        if self.folders is not None:
            return self.folders.content(folder, pattern)
        files = curve_files(folder, pattern)
        return FolderContent(folder.name, (CurveKind("", files=tuple(files), frames=len(files)),) if files else ())

    def folder_kinds(self, folder: Path, pattern: str = "*") -> list[CurveKind]:
        return list(self.folder_content(folder, pattern).kinds)

    def series_from_folder(self, folder: Path, pattern: str = "*", *, kind: Optional[str] = None,
                           progress: Optional[Progress] = None,
                           cancelled: Optional[Callable[[], bool]] = None) -> SeriesData:
        """The series of ``folder``: its one kind of curve, or the kind named ``kind`` (``SeveralKinds`` when
        there are several and none is named). A kind among several is named in the series' name."""
        folder = Path(folder)
        content = self.folder_content(folder, pattern)
        if cancelled is not None and cancelled():
            raise InterruptedError("Import cancelled")
        too_few = TOO_FEW_IN_FOLDER.format(suffixes=", ".join(CURVE_SUFFIXES), folder=folder.name)
        if not content.kinds:
            raise ValueError(too_few)
        chosen = chosen_kind(folder, content.kinds, kind)
        name = content.name
        if chosen.key and len(content.kinds) > 1:
            name = KIND_IN_NAME.format(name=name, kind=chosen.key)
        if len(chosen.files) >= 2:
            return self.series_from_files(chosen.files, name, progress=progress, source=folder, cancelled=cancelled)
        if chosen.table is not None:
            return self.series_from_table(chosen.table, name, source=folder)
        raise ValueError(too_few)

    @staticmethod
    def store_contents(path: Path) -> list[tuple[str, str, int]]:
        """``(series, curve, frames)`` of every curve of every series recorded in a results database."""
        with SeriesStore(Path(path), read_only=True) as store:
            return [(name, curve, count) for name in store.series_names()
                    for curve, count, _label in store.curve_keys(name)]

    @staticmethod
    def series_from_store(path: Path, series: Optional[str] = None, curve: Optional[str] = None) -> SeriesData:
        """One curve of one series of a results database (``shared/series_store``; the series recorded last and its
        first curve when none is named), on the x of its first frame, frames in their order."""
        name, curve, curves = read_curves(Path(path), series, curve)
        if len(curves) < 2:
            raise ValueError(TOO_FEW_IN_STORE.format(name=name, curve=curve))
        x, image = stacked(curves)
        labels = tuple(item.label or Path(item.file).name for item in curves)
        times = _times([item.time_s for item in curves])
        return SeriesData(KIND_IN_NAME.format(name=name, kind=curve), x, image, labels, x_label=curves[0].x_label,
                          source=str(path), paths=tuple(item.file for item in curves), times=times,
                          time_from="results database" if times else "")

    @staticmethod
    def series_from_map(series_map, name: str) -> SeriesData:
        """Analyze's Series map (``x``, ``image``, ``labels``, ``x_label``)."""
        times = _times(getattr(series_map, "times", None))
        return SeriesData(name, np.asarray(series_map.x, dtype=float), np.array(series_map.image, copy=True),
                          tuple(series_map.labels), x_label=str(series_map.x_label), source="Analyze", times=times,
                          time_from=str(getattr(series_map, "time_from", "") or "") if times else "")

    # -- the comparison ------------------------------------------------------------------------

    @staticmethod
    def compare(series: Sequence[SeriesData], settings: CompareSettings) -> Comparison:
        for item in series:
            if item.unit_read_failed:
                raise ValueError(UNIT_FAILED.format(name=item.name))
        return compare(series, q_range=settings.q_range, shape_only=settings.shape_only, end_frames=settings.end_frames)

    # -- tables ----------------------------------------------------------------------------------

    @staticmethod
    def _unit_notes(series):
        notes = []
        for item in series:
            if item.unstated_units:
                origin = "chosen" if item.missing_q_unit else "assumed"
                name = " ".join(item.name.splitlines())
                notes.append(f"{name}: q unit {origin} for files without units: {item.missing_q_unit or 'angstrom'}^-1")
        return notes

    def export_series_table(self, series: Sequence[SeriesData], comparison: Comparison, path: Path) -> Path:
        """CSV: one row per series (frames, odd frames, stages, half / 90 % of the change, group, distances)."""
        names = comparison.names
        header = ["series", "frames", "odd_frames", "stages", "half_of_change_frame", "ninety_percent_frame",
                  "largest_step_from", "largest_step_to", "largest_step_percent", "sudden", "group",
                  "change_start_to_end_percent"]
        header += [f"differs_from_{name}_percent" for name in names]
        header += [f"start_differs_from_{name}_percent" for name in names]
        header += ["start_frame_numbers", "end_frame_numbers", "overlap_frame_numbers"]
        rows = []
        for index, (item, result) in enumerate(zip(series, comparison.results)):
            label = lambda row: item.labels[row] if row is not None and row < len(item.labels) else ""  # noqa: E731
            step = getattr(result, "step", None)
            rows.append([result.name, result.rows, len(result.odd), result.stages.count if result.stages else "",
                         label(result.half_row), label(result.ninety_row),
                         *(("", "", "", "") if step is None else (label(step.before), label(step.after),
                                                                  round(step.percent, 1), "yes" if step.sudden else "no")),
                         comparison.groups[index] if len(comparison.results) >= 3 else "",
                         round(result.change_percent, 3)]
                        + [round(float(value), 3) for value in comparison.distance[index]]
                        + [round(float(value), 3) for value in comparison.start_distance[index]]
                        + [" ".join(map(str, frames)) for frames in
                           (result.start_frame_numbers, result.end_frame_numbers, result.overlap_frame_numbers)])
        samples = all(int(result.rows) < 2 for result in comparison.results)  # (one curve each: no start or end)
        comments = (["GIMaP Compare: samples of one curve each, their groups and how far each is from every other",
                     comparison.group_text(), "differs_from_* is the difference of the two curves.",
                     *self._state_notes(comparison, samples=True), *self._unit_notes(series)] if samples else
                    ["GIMaP Compare: every series, its odd frames and stages, how fast it changed and where it ended",
                     comparison.group_text(), "differs_from_* is the end difference.",
                     *self._state_notes(comparison), *self._unit_notes(series)])
        written = self.writer.write_table(Path(path), [line for line in comments if line], header, rows)
        self.writer.write_record(Path(path).with_suffix(".json"), self.record(series, comparison))
        return written

    @staticmethod
    def _state_notes(comparison, *, samples: bool = False):
        mode = "shape only" if comparison.shape_only else "shape and overall intensity"
        frames = ([f"Mode: {mode}."] if samples else
                  [f"Start and end: the first and last fifth of the non-odd frames of each series (at least 1, at "
                   f"most {comparison.end_frames}; start_frame_numbers, end_frame_numbers), numbered from 1. "
                   f"Mode: {mode}.",
                   "Groups: only for three or more series."])
        return [*frames, compared_range_text(comparison), DIFFERENCE_NOTE,
                f"Comparison: {len(comparison.compared)} points used, {len(comparison.excluded_x)} excluded for "
                "insufficient shared data. See excluded_x in the JSON record."]

    def export_frames_table(self, series: Sequence[SeriesData], comparison: Comparison, path: Path) -> Path:
        """CSV: one row per frame of every series (odd and why, stage, place along the main changes)."""
        components = comparison.results[0].scores.shape[1] if comparison.results else 0
        header = ["series", "frame", "file", "odd", "why", "stage"] + [f"component_{i + 1}" for i in range(components)]
        header += ["in_start", "in_end", "time_s"]
        rows = []
        for item, result in zip(series, comparison.results):
            first, last = set(result.start_frame_numbers), set(result.end_frame_numbers)
            odd = {frame.row: frame for frame in result.odd}
            times = item.times if item.times is not None else ()
            for row in range(result.rows):
                frame = odd.get(row)
                time = times[row] if row < len(times) and np.isfinite(times[row]) else ""
                stage = result.stages.stage_of(row) if result.stages else ""
                why = FILE_MISSING if row in item.missing_rows else frame.reason if frame else ""
                rows.append([result.name, row + 1, item.labels[row], bool(frame), why, stage]
                            + [float(value) if np.isfinite(value) else "" for value in result.scores[row]]
                            + [row + 1 in first, row + 1 in last, round(float(time), 3) if time != "" else ""])
        written = self.writer.write_table(Path(path), ["GIMaP Compare: every frame of every series", *self._state_notes(comparison),
                                                        *self._unit_notes(series)], header, rows)
        self.writer.write_record(Path(path).with_suffix(".json"), self.record(series, comparison))
        return written

    @staticmethod
    def record(series: Sequence[SeriesData], comparison: Comparison) -> dict:
        return {
            "software": "GIMaP", "software_version": SOFTWARE, "title": "Compare", "method": METHOD,
            "x_label": comparison.x_label,
            "uncertainty_weighted": False, "significance_test": False,
            "x_requested": comparison.requested_range,
            "excluded_x": list(comparison.excluded_x), "compared_points": len(comparison.compared),
            "grid_policy": "Linear interpolation preserves missing intensities and gaps over ten local steps. "
                           "Positive finite data in every series and at least 95% of all frames per compared point.",
            "x_compared": [float(comparison.compared.min()), float(comparison.compared.max())],
            "shape_only": comparison.shape_only, "end_frames": comparison.end_frames,
            "components_explained": [round(float(value), 5) for value in comparison.explained[:5]],
            "groups": comparison.group_text(), "q_unit_notes": CompareService._unit_notes(series),
            "series": [
                {"name": result.name, "source": item.source, "frames": result.rows,
                 "group": comparison.groups[index] if len(comparison.results) >= 3 else None,
                 "start_frame_numbers": list(result.start_frame_numbers),
                 "end_frame_numbers": list(result.end_frame_numbers),
                 "overlap_frame_numbers": list(result.overlap_frame_numbers),
                 "missing_q_unit": item.missing_q_unit,
                 "time_from": item.time_from or None,
                 **({"sample": True} if result.rows < 2 else {}),
                 **({"intensity_unit": item.observation.get("intensity_unit"),
                     "background_subtracted": bool(item.observation.get("background_subtracted")),
                     **({"alpha_i_deg": item.observation["alpha_i_deg"]}
                        if item.observation.get("alpha_i_deg") is not None else {})}
                    if isinstance(item.observation, dict) else {}),
                 "inputs": [{"path": path, "sha256": sha,
                             **({"finite_points": item.file_points[i]} if item.file_points else {}),
                             **({"mixed_separators": item.mixed_separators[i]} if item.mixed_separators else {}),
                             **({"q_unit": item.file_q_units[i]} if item.file_q_units else {}),
                             **({"missing": True} if i in item.missing_rows else {}),
                             **({"changed_since_project_saved": True} if i in item.changed_rows else {})}
                            for i, (path, sha) in enumerate(zip(item.paths, item.file_sha256))],
                 "odd_frame_log10_roundoff": item.log_roundoff,
                 "odd_frames": [{"frame": frame.row + 1, "file": item.labels[frame.row],
                                 "why": FILE_MISSING if frame.row in item.missing_rows else frame.reason}
                                for frame in result.odd],
                 "stages": None if result.stages is None else [
                     {"first": item.labels[first], "last": item.labels[last]} for first, last in result.stages.ranges()],
                 "stage_details": None if result.stages is None else stage_details(result.stages, comparison.x_label),
                 "half_of_change": None if result.half_row is None else item.labels[result.half_row],
                 "ninety_percent": None if result.ninety_row is None else item.labels[result.ninety_row],
                 "strongest_peak_still_moves": bool(getattr(result, "peak_moving", False)),
                 "strongest_peak_drift": None if getattr(result, "drift", None) is None else dict(
                     zip(("first_centre", "last_centre", "widths"), (round(float(v), 6) for v in result.drift))),
                 "largest_step": step_record(getattr(result, "step", None), item.labels, result),
                 "change_start_to_end_percent": round(result.change_percent, 3),
                 "differs_at_the_end_percent": {other: round(float(value), 3) for other, value in
                                                zip(comparison.names, comparison.distance[index])},
                 "differs_at_the_start_percent": {other: round(float(value), 3) for other, value in
                                                  zip(comparison.names, comparison.start_distance[index])}}
                for index, (item, result) in enumerate(zip(series, comparison.results))
            ],
        }


def _times(values) -> Optional[tuple]:
    """Seconds since the first frame (NaN where a frame has none), or ``None`` when fewer than two frames have one."""
    if values is None:
        return None
    times = np.array([np.nan if value is None else value for value in values], dtype=float)
    return tuple(float(value) for value in times) if np.isfinite(times).sum() >= 2 else None


def step_record(step, labels, result) -> Optional[dict]:
    """The largest step of a series for its record (Physics and Methods (11.53a)–(11.53c))."""
    if step is None:
        return None
    finite = lambda value: None if value == float("inf") else round(float(value), 2)  # noqa: E731
    return {"from": labels[step.before], "to": labels[step.after], "from_frame": step.before + 1,
            "to_frame": step.after + 1, "percent_of_overall_change": round(step.percent, 1),
            "ratio_to_overall_change": round(float(step.share), 4), "sudden": bool(step.sudden),
            "main_components": int(result.scores.shape[1]),
            "times_noise_step": finite(step.noise_ratio), "times_median_step": finite(step.usual_ratio)}


def stage_details(stages, x_label: str) -> dict:
    """Where a series changed most from one stage to the next, as the page's tooltip of its stages says it: for
    every boundary the x where the curve grows most and falls most (``x`` on ``x_label``, with its unit) and by how
    much (``percent``, ``STAGE_PERCENT``), and the same as an English sentence."""
    axis = str(x_label).split(" (")[0].split(" or ")[0].strip().strip("|") or "x"  # “qy (Å⁻¹)” → “qy”

    def places(found) -> list:
        return [{"x": float(f"{x:.6g}"), "percent": round(float(percent), 1)} for x, percent in found]

    def sentence(change) -> str:
        grows = ", ".join(f"{x:.4g} (+{percent:.0f} %)" for x, percent in change.rises)
        drops = ", ".join(f"{x:.4g} ({percent:.0f} %)" for x, percent in change.falls)
        parts = [f"grows most at {axis} {grows}" if grows else "", f"falls most at {axis} {drops}" if drops else ""]
        return f"Stage {change.stage - 1} → {change.stage}: " + "; ".join(part for part in parts if part)

    return {"x_label": str(x_label), "percent": STAGE_PERCENT, "changes": [
        {"from_stage": change.stage - 1, "to_stage": change.stage, "grows_most": places(change.rises),
         "falls_most": places(change.falls), "text": sentence(change)} for change in stages.stage_changes()]}


__all__ = ["CURVE_SUFFIXES", "ERRORS", "CompareService", "CompareSettings", "CurveReader", "METHOD", "PROGRESS_EVERY",
           "Progress", "STAGE_PERCENT", "TOO_FEW_IN_TABLE", "TOO_FEW_READ", "TableWriter", "UNREAD_FILE", "curve_files",
           "natural_key", "stage_details"]
