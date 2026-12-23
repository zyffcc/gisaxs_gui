"""Write reduced curves as CSV files with a JSON provenance sidecar.

What the text files hold (``export_text``):

* The symbols the application itself writes — units, axis names, mathematical signs, typographic
  punctuation — in a plain spelling: ``q (1/A)``, ``chi (deg)``, ``2theta (deg)``, ``3 x its error``,
  ``+/-``, ``chi^2_r``. A usual export is therefore plain ASCII, which every program reads alike in every
  locale (a spreadsheet program takes a CSV for the legacy code page of the computer).
* Any other character — a region, file or folder named in another script — as it is, in UTF-8. It used to
  become “?”. No byte-order mark is written: in front of the first ``#`` it would make that line data for
  numpy.loadtxt, gnuplot, Fitting's check of a fit input and every reader that skips ``#`` lines.
* The path of the source file (the ``# source:`` line) exactly as it is, symbols included: it says where the
  numbers come from, and a folder “10°C” spelled “10degC” is no folder.

Which frame the numbers are of follows the source (``_frame_lines``): ``# frame: 4 of 12 (index 3)`` — counted
from 1 as on screen, with the 0-based index the file names carry —, ``# sum of …`` for summed frames and
``# files: …`` when the frame was read from several files (the module files of a detector).

A Fitting input is written under another name and renamed when it is complete: a program that watches the
folder for ``*_fit_input.dat`` never reads half a curve.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.gimap.shared.export_text import export_text
from src.gimap.shared.figures import gap_ranges
from src.gimap.shared.nxcansas import write_nxcansas

from ...application.export_record import provenance_lines, ring_correction_line
from ...domain import Curve


def _text_file(path: Path):
    """``path`` opened for writing as UTF-8. ``errors="replace"``: a file name the system could not decode
    (it reaches Python as a lone surrogate, which UTF-8 cannot hold) is written with “?” instead of ending
    the export."""
    return path.open("w", encoding="utf-8", errors="replace", newline="")


def _slug(text: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in text).strip("_")


def curve_file_names(curves: Sequence[Curve]) -> list[str]:
    """The part of each curve's file name after the frame's stem: a cut region is named by its name (its I(χ)
    with ``_chi``: ``ring_q1_0``, ``ring_q1_0_chi``), every other curve by its key. A region name two regions share,
    that another curve's key already is, or that is empty once cleaned, gets the region's key after it
    (``ring_q1_0_region3``), so no file overwrites another."""
    keys = {_slug(curve.key) for curve in curves}
    owners: dict[str, set[str]] = {}
    parts = []
    for curve in curves:
        region = (curve.region or {}).get("cut_region") if isinstance(curve.region, Mapping) else None
        own = curve.key[:-4] if curve.key.endswith("_chi") else curve.key  # region1_chi → region1
        base = _slug(str(region)) if region else None
        parts.append((curve, base, own))
        if base is not None:
            owners.setdefault(base, set()).add(own)
    names = []
    for curve, base, own in parts:
        if base is None:
            names.append(_slug(curve.key))
            continue
        if not base or len(owners[base]) > 1 or base in keys:
            base = f"{base}_{_slug(own)}" if base else _slug(own)
        names.append(base + ("_chi" if curve.key.endswith("_chi") else ""))
    return names if len(set(names)) == len(names) else [_slug(curve.key) for curve in curves]


FIT_INPUT_MARKER = "# GIMaP Analyze fit input"
SEPARATORS = {".csv": ",", ".txt": "\t", ".dat": " "}
"""The column separator of a text table, by its suffix (comma, tab, space)."""


def _separator(path: Path) -> str:
    return SEPARATORS.get(Path(path).suffix.lower(), ",")


def _source_line(metadata: Mapping[str, Any]) -> str:
    """``# source: <path>``: the path as it is (module docstring), not :func:`export_text` of it."""
    return f"# source: {metadata.get('source_file', '')}\n"


NAMES_IN_A_LINE = 12
"""A header line names at most this many files; the JSON record beside the file has every one."""


def _names(names: Sequence[Any], limit: int = NAMES_IN_A_LINE) -> str:
    names = [Path(str(name)).name for name in names]
    if len(names) <= limit:
        return ", ".join(names)
    head = limit // 2
    return ", ".join(names[:head]) + f", ... ({len(names) - 2 * head} more) ..., " + ", ".join(names[-head:])


def _frame_lines(metadata: Mapping[str, Any]) -> list[str]:
    """The ``#`` lines that say which frame of its source a file holds (module docstring); none of them for a
    record that names no frame."""
    lines: list[str] = []
    if "frame_index" not in metadata:
        return lines
    index, count = int(metadata.get("frame_index") or 0), int(metadata.get("frame_count") or 0)
    lines.append(f"# frame: {index + 1}{f' of {count}' if count else ''} (index {index})\n")
    summed = metadata.get("summed_frames") or ()
    if isinstance(summed, (list, tuple)) and summed:
        source = str(metadata.get("source_file", ""))
        frames = [(source, index), *((str(item.get("file", "")), int(item.get("frame_index") or 0)) for item in summed)]
        if all(path == source for path, _index in frames):  # consecutive frames of one source
            first, last = frames[0][1], frames[-1][1]
            lines.append(f"# sum of {len(frames)} frames: {first + 1} to {last + 1}{f' of {count}' if count else ''} "
                         f"(index {first} to {last}); intensities are sums over these frames\n")
        else:
            lines.append(f"# sum of {len(frames)} frames: {_names([path for path, _index in frames])}; "
                         "intensities are sums over these frames\n")
    combined = metadata.get("combined_positions")
    if isinstance(combined, Mapping) and combined.get("frames"):
        lines.extend(_combined_lines(combined))
    files = metadata.get("source_files") or ()
    if len(files) > 1:
        lines.append(f"# files: this frame is read from {len(files)} files: {_names(files)}\n")
    return lines


def _combined_lines(combined: Mapping[str, Any]) -> list[str]:
    """A frame combined from detector positions: its frames with their whole-pixel shifts (and the factor of one
    scaled to the overlap), the gap guard of each, the pixels no frame covered and its record."""
    frames = combined["frames"]
    positions = combined.get("positions")
    said = f"{frames} frames at {positions} detector positions" if positions and positions < frames else (
        f"{frames} detector positions")
    lines = [f"# combined from {said} (record {export_text(str(combined.get('record') or 'beside the frame'))}): "
             "counts at the dose of the first frame\n"]
    inputs = [item for item in combined.get("inputs") or () if isinstance(item, Mapping)]
    if inputs:
        parts = []
        for number, item in enumerate(inputs):
            shift = "reference" if number == 0 else f"shifted {item.get('rows')} rows, {item.get('cols')} columns"
            factor = f", intensity ×{item['intensity_factor']:.4g} (scaled to the overlap)" if item.get(
                "intensity_factor") else ""
            parts.append(f"{export_text(str(item.get('name')))} ({shift}{factor})")
        lines.append(f"# frames combined: {'; '.join(parts)}\n")
    if combined.get("gap_guard_px") is not None:
        uncovered = combined.get("uncovered")
        left = f"; pixels no frame covers: {uncovered}" if uncovered is not None else ""
        lines.append(f"# gap guard of each frame before combining: {combined['gap_guard_px']} px{left}\n")
    return lines


def _pixel_lines(region: dict) -> list[str]:
    """The detector rows and columns of a region as people count pixels (both ends included): the region's own
    ``rows`` and ``columns`` are the edges of its pixels, the first included and the last not."""
    parts = []
    for name in ("rows", "columns"):
        edges = region.get(name) or region.get(f"pixel_{name}")
        if isinstance(edges, (list, tuple)) and len(edges) == 2 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and float(v).is_integer()
                for v in edges):  # (whole pixels only)
            first, stop = sorted((int(edges[0]), int(edges[1])))
            parts.append(f"{name} {first}-{max(first, stop - 1)}")
    if not parts:
        return []
    return [f"# pixels: {', '.join(parts)} (both ends included; the region's rows and columns are pixel edges)\n"]


def _gap_lines(curve: Curve) -> list[str]:
    """Where the curve has no point (a detector gap, a masked range, the missing wedge): no row is written there."""
    ranges = gap_ranges(curve.x)
    if not ranges:
        return []
    said = "; ".join(f"{low:.6g} and {high:.6g}" for low, high in ranges)
    return [f"# no points between (unit of the first column): {said}\n"]


def _record_lines(metadata: Mapping[str, Any], settings: str = "") -> list[str]:
    """The ``#`` lines the command line's CSVs start with too (``provenance_lines``): the release, each input file
    with its SHA-256 and the geometry. None for a record that names no source (a table of several frames)."""
    if not metadata.get("source_file") or not metadata.get("input_sha256"):
        return []
    return [f"# {export_text(line)}\n" for line in provenance_lines(metadata, "Analyze", settings or None, frame=False)]


def _cell(text: str, separator: str) -> str:
    """A cell that keeps the columns: no separator inside it. The programs that read a space-separated file
    split it at any white space — also the ideographic space (U+3000) and the no-break space (U+00A0) a name
    can hold, and a tab — so each of them becomes ``_`` there."""
    if separator != " ":
        return text
    return "".join("_" if character.isspace() else character for character in text)


def _table(stream, separator: str):
    return csv.writer(stream, delimiter=separator, quoting=csv.QUOTE_MINIMAL)


class CsvCurveWriter:
    """One ``<stem>_<curve>.csv`` per curve plus ``<stem>_analysis.json``.

    The CSV starts with ``#`` comment lines (source, curve, region) so it stays
    readable by numpy.loadtxt, Origin and spreadsheet programs.
    """

    def write_xy(self, curve: Curve, path: Path, metadata: Mapping[str, Any]) -> Path:
        """``x I sigma pixels`` columns (whitespace separated) with ``#`` provenance lines.

        Programs that read two or three columns ignore ``pixels`` (the number
        of detector pixels averaged into each point).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        observation = metadata.get("observation")
        unfinished = path.with_name(f".{path.name}.part")  # no ``*_fit_input.dat``: a watched folder skips it
        try:
            with _text_file(unfinished) as stream:
                stream.write(f"{FIT_INPUT_MARKER} (q in 1/A)\n")
                stream.write(_source_line(metadata))
                stream.writelines(_frame_lines(metadata))
                stream.writelines(_record_lines(metadata))
                stream.write(f"# curve: {export_text(curve.title)}\n")
                stream.writelines(_gap_lines(curve))
                if observation:
                    stream.write(f"# observation: {json.dumps(_jsonable(observation), sort_keys=True)}\n")
                stream.write(f"# columns: {export_text(curve.x_label)}  I  sigma  pixels\n")
                for x, intensity, sigma, pixels in zip(curve.x, curve.intensity, curve.sigma, curve.pixels):
                    stream.write(f"{x:.17g} {intensity:.17g} {sigma:.17g} {int(pixels)}\n")
            os.replace(unfinished, path)  # complete, or not there at all
        finally:
            if unfinished.exists():
                unfinished.unlink()
        return path

    def write_table(self, path: Path, comments, header, rows) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _text_file(path) as stream:
            for line in comments:
                stream.write(f"# {export_text(str(line))}\n")
            separator = _separator(path)
            blank = "nan" if separator == " " else ""  # an empty cell would shift a space-separated row
            writer = _table(stream, separator)
            writer.writerow([_cell(export_text(str(name)), separator) for name in header])
            for row in rows:
                cells = []
                for value in row:
                    if isinstance(value, float) and value != value:
                        cells.append(blank)
                    elif isinstance(value, float):
                        cells.append(f"{value:.8g}")  # the precision of combined batch tables
                    else:
                        cells.append(_cell(export_text(str(value)), separator) or blank)
                writer.writerow(cells)
        return path

    def write_map(self, image, x_axis, y_axis, path: Path, labels: tuple[str, str], metadata: Mapping[str, Any]) -> Path:
        """CSV with the x axis in the first row and the y axis in the first column; empty cells are blank."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _text_file(path) as stream:
            title = metadata.get("title") or "GIMaP Analyze q map (q in 1/A): mean intensity per cell, blank = no pixel"
            stream.write(f"# {export_text(str(title))}\n")
            if metadata.get("row_names"):  # a series: one line per row
                for name in metadata["row_names"]:
                    stream.write(f"# frame {export_text(str(name))}\n")
            else:
                stream.write(_source_line(metadata))
                stream.writelines(_frame_lines({"frame_index": 0, **metadata}))
                stream.writelines(_record_lines(metadata))
            stream.write(f"# rows: {export_text(labels[1])} (first column); columns: {export_text(labels[0])} (first row)\n")
            separator = _separator(path)
            blank = "nan" if separator == " " else ""
            writer = _table(stream, separator)
            corner = _cell(f"{export_text(labels[1])} \\ {export_text(labels[0])}", separator)
            writer.writerow([corner, *(f"{value:.6g}" for value in x_axis)])
            for z, row in zip(y_axis, image):
                writer.writerow([f"{z:.6g}", *(blank if value != value else f"{value:.6g}" for value in row)])
        return path

    def write_record(self, path: Path, record: Mapping[str, Any]) -> Path:
        return write_record(path, record)

    def write_text(self, path: Path, text: str) -> Path:
        return _replace_text(Path(path), text)

    def write_nxcansas(self, path: Path, curves: Sequence[Any]) -> Path:
        """The curves as one NXcanSAS file (``shared.nxcansas``; complete or not there at all)."""
        return write_nxcansas(path, curves)

    def write(
        self,
        curves: Sequence[Curve],
        destination: Path,
        stem: str,
        metadata: Mapping[str, Any],
        text_format: str = "csv",
        also: Sequence[str] = (),
        region_names: bool = False,
    ) -> list[Path]:
        """``also``: the names of the other files the same export writes next to these (the curve for Fitting),
        listed with the curves in the record's ``files``."""
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        suffix = f".{text_format}" if f".{text_format}" in SEPARATORS else ".csv"
        separator = SEPARATORS[suffix]
        names = curve_file_names(curves) if region_names else [_slug(curve.key) for curve in curves]
        for curve, name in zip(curves, names):  # (a batch keeps the keys: its tables and README name them)
            path = destination / f"{stem}_{name}{suffix}"
            with _text_file(path) as stream:
                stream.write("# GIMaP Analyze export (q in 1/A, angles in deg)\n")
                stream.write(_source_line(metadata))
                stream.writelines(_frame_lines({"frame_index": 0, **metadata}))
                stream.writelines(_record_lines(metadata, f"{stem}_analysis.json"))
                stream.write(f"# curve: {export_text(curve.title)}\n")
                stream.write(f"# region: {json.dumps(_jsonable(curve.region))}\n")
                stream.writelines(_pixel_lines(curve.region or {}))
                corrections = ring_correction_line(curve.region or {})
                if corrections:
                    stream.write(f"# {export_text(corrections)}\n")
                stream.writelines(_gap_lines(curve))
                writer = _table(stream, separator)
                writer.writerow(
                    [_cell(export_text(curve.x_label), separator), _cell(export_text(curve.y_label), separator), "sigma", "pixels"]
                )
                for row in zip(curve.x, curve.intensity, curve.sigma, curve.pixels):
                    writer.writerow([f"{row[0]:.17g}", f"{row[1]:.17g}", f"{row[2]:.17g}", int(row[3])])
            written.append(path)
        sidecar = destination / f"{stem}_analysis.json"
        payload = dict(metadata)
        payload["files"] = [path.name for path in written] + [str(name) for name in also]
        sidecar.write_text(
            json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        written.append(sidecar)
        return written


def _replace_text(path: Path, text: Any) -> Path:
    """``text`` (a string, or a function that writes to an open text file) as the file ``path``, complete or not
    there at all: a program that reads the file as soon as it appears (a script watching the folder, the next step
    of a batch) never reads half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    unfinished = path.with_name(f".{path.name}.part")
    try:
        with unfinished.open("w", encoding="utf-8") as stream:
            if callable(text):
                text(stream)
            else:
                stream.write(text)
        os.replace(unfinished, path)
    finally:
        if unfinished.exists():
            unfinished.unlink()
    return path


def write_record(path: Path, record: Mapping[str, Any]) -> Path:
    """A JSON record (settings, frames, files) next to the exported files (complete or not there at all). Written
    as it is encoded: the record of a long batch is never one string in memory."""
    def write(stream) -> None:
        json.dump(_jsonable(dict(record)), stream, indent=2, ensure_ascii=False)
        stream.write("\n")

    return _replace_text(Path(path), write)


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


__all__ = ["CsvCurveWriter", "FIT_INPUT_MARKER", "curve_file_names", "export_text"]
