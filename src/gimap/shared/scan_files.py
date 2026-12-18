"""Scan files of beamline control programs, read as tables of numbers: DESY's FIO files (PETRA III online, Sardana)
and SPEC files.

FIO: sections begin with a line ``%c`` (comments), ``%p`` (parameters, ``name = value``) or ``%d`` (data). The data
section names its columns first, one per line (`` Col 1 om DOUBLE``), then holds one point per line, its numbers
separated by blanks. Lines beginning with ``!`` are comments.

SPEC: one file holds many scans. A scan begins with ``#S <number> <command>``; ``#L`` names its columns (separated
by two blanks, as SPEC writes them); the lines that follow without ``#`` are its points. ``#E`` gives the epoch the
column ``Epoch`` counts from (seconds since 1970).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

NO_DATA = "{name} holds no column of numbers."
NO_SCAN = "{name} holds no scan (no #S line with #L column names)."
_COLUMN = re.compile(r"^\s*Col\s+\d+\s+(?P<name>\S+)(?:\s+\S+)?\s*$")


@dataclass(frozen=True)
class ScanTable:
    name: str
    """The file name; for a scan of a SPEC file also ``#S`` and its number."""
    columns: dict = field(default_factory=dict)
    """Column name → its numbers (NaN where a point has none), in the file's order."""
    parameters: dict = field(default_factory=dict)
    """FIO ``%p``: name → number (or text)."""
    command: str = ""
    """The scan command (SPEC ``#S``; FIO: the first comment line)."""
    number: Optional[int] = None
    """SPEC: the scan number."""
    index: Optional[int] = None
    """SPEC: its place among the scans of the file, from 0 (a file appended after a restart can repeat a number)."""
    epoch: Optional[float] = None
    """SPEC ``#E``: what the column ``Epoch`` counts from."""

    @property
    def points(self) -> int:
        return len(next(iter(self.columns.values()))) if self.columns else 0


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _table(names: list[str], rows: list[list[str]]) -> dict:
    columns = {}
    for index, name in enumerate(names):
        values = np.array([_number(row[index]) if index < len(row) else np.nan for row in rows], dtype=float)
        if name and np.isfinite(values).any():
            columns.setdefault(name, values)
    return columns


def read_fio(path) -> ScanTable:
    """A FIO file's data columns and parameters (``ValueError`` when it holds no column of numbers)."""
    path = Path(path)
    section, names, rows, parameters, comments = "", [], [], {}, []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("!"):
            continue
        if line in ("%c", "%p", "%d"):
            section = line
            continue
        if section == "%c":
            comments.append(line)
        elif section == "%p" and "=" in line:
            key, value = (part.strip() for part in line.split("=", 1))
            parameters[key] = _number(value) if np.isfinite(_number(value)) else value
        elif section == "%d":
            column = _COLUMN.match(raw)
            if column and not rows:
                names.append(column.group("name"))
            elif names:
                rows.append(line.split())
    columns = _table(names, rows)
    if not columns:
        raise ValueError(NO_DATA.format(name=path.name))
    return ScanTable(path.name, columns, parameters, comments[0] if comments else "")


def looks_like_spec(path) -> bool:
    """Whether a text file is a SPEC file (``#S`` and ``#L`` lines in its first 200 kB)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            head = handle.read(200_000)
    except OSError:
        return False
    return bool(re.search(r"^#S\s+\d+", head, re.M) and re.search(r"^#L\s", head, re.M))


def read_spec(path) -> tuple[ScanTable, ...]:
    """Every scan of a SPEC file that has column names and points (``ValueError`` when none has)."""
    path = Path(path)
    scans, epoch = [], None
    number, command, names, rows = None, "", [], []

    def close():
        columns = _table(names, rows) if names else {}
        if number is not None and columns:
            scans.append(ScanTable(f"{path.name} #S {number}", columns, {}, command, number=number, epoch=epoch,
                                   index=len(scans)))

    continued = False  # (inside an MCA spectrum: ``@A`` and its lines ending in a backslash)
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip()
        if continued or line.startswith("@"):
            continued = line.endswith("\\")
            continue
        if line.startswith("#E "):
            value = _number(line[3:].strip().split()[0]) if line[3:].strip() else float("nan")
            epoch = value if np.isfinite(value) else epoch
        elif line.startswith("#S "):
            close()
            parts = line[3:].strip().split(None, 1)
            number = int(parts[0]) if parts and parts[0].isdigit() else None
            command, names, rows = (parts[1] if len(parts) > 1 else ""), [], []
        elif line.startswith("#L "):
            names = [name.strip() for name in re.split(r"\s{2,}", line[3:].strip())]
        elif line.startswith("#") or not line.strip():
            continue
        elif number is not None and names:
            rows.append(line.split())
    close()
    if not scans:
        raise ValueError(NO_SCAN.format(name=path.name))
    seen: dict = {}
    for place, table in enumerate(scans):  # a number used again: “#S 3 (2nd)”
        seen[table.number] = seen.get(table.number, 0) + 1
        if seen[table.number] > 1 or sum(other.number == table.number for other in scans) > 1:
            scans[place] = ScanTable(f"{table.name} ({_ordinal(seen[table.number])})", table.columns, {},
                                     table.command, number=table.number, epoch=table.epoch, index=table.index)
    return tuple(scans)


def _ordinal(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


__all__ = ["NO_DATA", "NO_SCAN", "ScanTable", "looks_like_spec", "read_fio", "read_spec"]
