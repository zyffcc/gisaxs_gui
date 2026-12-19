"""Curve files in, tables and records out."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

import numpy as np

from src.gimap.shared.peak_tables import reject_peak_table as _reject_peaks
from src.gimap.shared.curve_roles import checked_roles
from src.gimap.shared.curve_units import NM, _first_cell as first_cell, q_header

from ..application.sources import CURVE_COLUMNS, CONFLICTING_Q, NO_TABLE, NOT_NUMBERS, ConflictingColumns, ConflictingQUnit

CURVE = "curve:"
"""… and one that says which curve the file holds, with this (``# curve: In-plane sector I(q)``)."""
TABLE_TITLE = "): "
"""What a table of a batch says before its curve (``# GIMaP Analyze batch export (GIMaP Analyze 1): I(q)``)."""
HEAD_LINES = 12
"""Comment lines at the top of a file that are looked at for its title."""
OBSERVATION = "observation:"
"""The comment line in which a curve Analyze wrote says what it is (JSON: intensity unit, background subtracted …)."""
OBSERVATION_LINES = 40
"""Comment lines looked at for it (a summed frame or a long record comes first)."""


def axis_label(name: str) -> str:
    """The x axis a column is, by its name as Analyze writes it (plain or with symbols) or as others do:
    ``chi (deg)`` → ``χ (°)``, ``|chi| (deg)`` → ``|χ| (°)``, ``2theta (deg)`` → ``2θ (°)``, ``qy (1/A)`` →
    ``qy (Å⁻¹)`` …; anything else is q."""
    text = name.lower().replace("_", " ")
    if "theta" in text or "θ" in text:
        return "2θ (°)"
    if "chi" in text or "χ" in text:
        return "|χ| (°)" if "|" in text else "χ (°)"
    for symbol in ("qy", "qz"):
        if symbol in text:
            return f"{symbol} (Å⁻¹)"
    if any(mark in text for mark in ("q par", "q∥", "q||", "qpar", "qxy")):
        return "q∥ (Å⁻¹)"
    return "q (Å⁻¹)"


def _axis(lines, path: Path) -> tuple[str, str | None]:
    try:
        column, unit = q_header(lines)
    except ValueError as exc:
        raise ConflictingQUnit(CONFLICTING_Q.format(name=path.name)) from exc
    label = axis_label(column)
    return label, unit if label.endswith("(Å⁻¹)") else None


_DELIMITERS = re.compile(r"[ ,;\t]+")
_BLANK = re.compile(r"([,;\t]) *\1")
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_PAIR = re.compile(rf"^{_NUMBER}([ ;,\t]+)(?:{_NUMBER}|nan|inf)(?=[ ;,\t]|$)", re.I)
_DECIMAL_Q = re.compile(r"^[+-]?\d+,\d+(?:[Ee][+-]?\d+)? *[;\t]")


def _layout(lines, csv_file):
    """Choose one layout for the whole file. Only a legacy text file may mix separators."""
    formats = set()
    for line in lines:
        values = line.lstrip(" ;\t,")
        decimal = _DECIMAL_Q.match(values)
        if decimal:
            formats.add(decimal[0][-1])
        elif match := _PAIR.match(values):
            sep = match[1]
            formats.add(next((s for s in (";", "\t", ",") if s in sep), " "))
    if not csv_file and len(formats) > 1:
        return "mixed"
    return next((s for s in (";", "\t", ",") if s in formats), " ")


def _declared(roles, lines, layout) -> tuple:
    """Column names count only as a header: as many names as the data has columns, or every name known with q
    first (``# q I sigma`` above an unnamed extra column). A sentence that mentions q and I is not one: the
    columns are then read by place (q, I)."""
    if not roles:
        return roles
    first = next((line for line in lines if line.lstrip(" ;,\t")[:1] in "0123456789.+-"), "")
    content = first.strip(" ;,\t")
    width = len(content.split(layout)) if layout in (";", "\t", ",") else len(_DELIMITERS.split(content))
    return roles if len(roles) == width or ("unknown" not in roles and roles[0] == "q") else ()


def _numbers(line, layout, intensity=1):
    if intensity != 1:
        # Keep blank cells in delimited input. No missing value may shift sigma into I.
        cells = line.split() if layout == " " else line.split(layout)
        if not cells or not cells[0].strip():
            return None
        x, y = cells[0].strip(), cells[intensity].strip() if len(cells) > intensity else ""
        if layout in (";", "\t"):
            x, y = x.replace(",", "."), y.replace(",", ".")
        return float(x), float(y) if y else np.nan, False
    return _first_pair(line, layout)


def _first_pair(line, layout):
    """Return x, I, and whether a second column could be blank in free-form text."""
    if layout == "mixed":
        if line.lstrip(" ").startswith((",", "\t")):
            return None
        content = line.lstrip(" ;")
        if decimal := _DECIMAL_Q.match(content):
            return _numbers(content, decimal[0][-1])
        if line.lstrip().startswith(";") and ";" not in content:
            return None
        cells = _DELIMITERS.split(content, 2)
        if len(cells) < 2:
            return None
        gap = content[len(cells[0]):].lstrip(" ")
        return float(cells[0]), float(cells[1]), bool(_BLANK.match(gap))
    if layout == " ":
        cells = line.strip(" ").split(" ")
        cells = [cell for cell in cells if cell]
    else:
        cells = line.split(layout, 2)
    if len(cells) < 2:
        return None
    x, y = cells[0].strip(), cells[1].strip()
    if layout in (";", "\t"):
        x, y = x.replace(",", "."), y.replace(",", ".")
    return float(x), float(y) if y else np.nan, False


def reject_peak_table(lines):
    try:
        _reject_peaks(lines)
    except ValueError as exc:
        raise ConflictingColumns(str(exc)) from exc


class TextCurveReader:
    """Two or more columns (x, I, …), ``#`` comments, comma, tab or space separated; a header row is
    allowed. The x axis is read from the header row — the last line of words before the numbers —, else
    from a q comment or a ``# columns:`` line: q, qy, qz, χ, 2θ (``axis_label``). q in nm⁻¹ (said there) is converted
    to Å⁻¹."""

    def read(self, path: Path) -> tuple[np.ndarray, np.ndarray, str]:
        curve, _digest, _unit, _mixed, _blank = self.read_columns(path)
        return curve

    def read_for_series(self, path: Path):
        """``((x, I, x label), sha256 of the bytes read, q unit the file states or None, mixed separators)``.
        Exclude an ambiguous second field before a later number can be taken as intensity."""
        curve, digest, unit, mixed, blank = self.read_columns(path)
        if blank:
            curve[1][blank] = np.nan
        return curve, digest, unit, mixed

    def read_columns(self, path: Path):
        """Raw numeric pairs for legacy callers, plus column boundaries for comparison and a digest."""
        raw = Path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        text = raw.decode("utf-8-sig", errors="replace").splitlines()
        del raw
        reject_peak_table(text)
        label, unit = _axis(text, Path(path))
        lines = [line for line in text if line.strip() and not line.lstrip().startswith(("#", "%", "//"))]
        layout = _layout(lines, Path(path).suffix.casefold() == ".csv")
        try:
            roles = _declared(checked_roles(text), lines, layout)
        except ValueError as exc:
            raise ConflictingColumns(CURVE_COLUMNS.format(name=path.name)) from exc
        intensity = 1
        if roles:
            if roles[0] != "q" or roles.count("intensity") != 1:
                raise ConflictingColumns(CURVE_COLUMNS.format(name=path.name))
            intensity = roles.index("intensity")
            if intensity != 1 and layout == "mixed":
                raise ConflictingColumns(CURVE_COLUMNS.format(name=path.name))
        rows, blank = [], []
        for line in lines:
            try:
                pair = _numbers(line, layout, intensity)
            except ValueError:
                continue
            if pair is not None:
                if pair[2]:
                    blank.append(len(rows))
                rows.append(pair[:2])
        if len(rows) < 3:
            raise ValueError("fewer than three points of two numbers")
        data = np.asarray(rows, dtype=float)
        x = data[:, 0] / 10.0 if unit == NM else data[:, 0]
        return (x, data[:, 1], label), digest, unit, layout == "mixed", blank

    @staticmethod
    def _table_rows(path: Path) -> list[list[str]]:
        """The rows of a table as cells, comment lines left out: comma- or tab-separated (cells may hold
        spaces, a comma-separated one may be quoted), else separated by white space."""
        lines = [line for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
                 if line.strip() and not line.lstrip().startswith("#")]
        reject_peak_table(lines)
        if not lines:
            return []
        separator = "," if "," in lines[0] else "\t" if "\t" in lines[0] else None
        return list(csv.reader(lines, delimiter=separator)) if separator else [line.split() for line in lines]

    def read_table(self, path: Path) -> tuple[np.ndarray, np.ndarray, tuple, str]:
        """A table with x in its first column and one column per frame (Analyze's ``<batch>_<curve>_frames``):
        ``(x, intensities (frames × points), the frames' names, x label)``; an empty cell is no data (NaN)."""
        rows = self._table_rows(Path(path))
        if len(rows) < 4 or len(rows[0]) < 2:
            raise ValueError(NO_TABLE)
        header, width = rows[0], len(rows[0])
        try:
            data = np.asarray([[float(cell) if cell.strip() else np.nan for cell in (row + [""] * width)[:width]]
                               for row in rows[1:]], dtype=float)
        except ValueError as exc:
            raise ValueError(NOT_NUMBERS.format(error=exc)) from exc
        label, unit = _axis([header[0]], Path(path))
        divisor = 10.0 if unit == NM else 1.0
        kept = np.isfinite(data[:, 0])
        return data[kept, 0] / divisor, data[kept, 1:].T, tuple(name.strip() for name in header[1:]), label

    @staticmethod
    def is_batch_table(path: Path) -> bool:
        with Path(path).open(encoding="utf-8-sig", errors="replace") as stream:
            return stream.readline(256).startswith("# GIMaP Analyze batch export (")

    def table_frames(self, path: Path) -> int:
        """How many frames a table holds (its columns after the first)."""
        with Path(path).open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if line.strip() and not line.lstrip().startswith("#"):
                    cells = next(csv.reader([line])) if "," in line else line.split("\t") if "\t" in line else line.split()
                    return max(0, len(cells) - 1)
        return 0

    @staticmethod
    def observation(path: Path):
        """The ``# observation:`` record of a curve Analyze wrote (a dict), ``None`` for any other file."""
        try:
            with Path(path).open(encoding="utf-8", errors="replace") as stream:
                for _ in range(OBSERVATION_LINES):
                    line = stream.readline()
                    if not line.startswith("#"):
                        return None
                    text = line.lstrip("#").strip()
                    if text.startswith(OBSERVATION):
                        record = json.loads(text[len(OBSERVATION):])
                        return record if isinstance(record, dict) else None
        except (OSError, ValueError):
            pass
        return None

    def title(self, path: Path) -> str:
        """Which curve a file holds, as its first comment lines say it (``# curve: …``; a table of a batch
        names it after its own title); ``""`` when they do not."""
        try:
            with Path(path).open(encoding="utf-8", errors="replace") as stream:
                for _ in range(HEAD_LINES):
                    line = stream.readline()
                    if not line.startswith("#"):
                        break
                    text = line.lstrip("#").strip()
                    if text.lower().startswith(CURVE):
                        return text[len(CURVE):].strip()
                    if TABLE_TITLE in text and "batch export" in text:
                        return text.split(TABLE_TITLE, 1)[1].strip()
        except OSError:
            pass
        return ""


class CsvTableWriter:
    def write_table(self, path: Path, comments: Sequence[str], header: Sequence[str], rows) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="") as stream:
            for line in comments:
                stream.write(f"# {line}\n")
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        return path

    def write_record(self, path: Path, record: dict) -> Path:
        path = Path(path)
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return path


__all__ = ["CsvTableWriter", "TextCurveReader", "axis_label", "first_cell"]
