"""Quantities the file names of a series give — a stage temperature, a time, a potential — as its frame axis
(User Manual 5.6; Physics and Methods 11.18).

A number counts only with its unit written right after it: ``film_120C_0003.tif`` → 120 °C, ``T25degC``, ``300K``,
``30min``, ``2h``, ``-0.2V``, ``E=150mV``, ``5mbar``, ``x12.5mm``, ``Au_5nm``, ``RH60``, ``8keV``. Single-letter
units are case-sensitive (``C``, ``K``, ``s``, ``h``, ``V``), longer ones are not. The number stands apart from other
letters and digits, or after a tag of its own (``T``, ``t``, ``E``, ``U``, ``x``, ``y``, ``z``, ``RH``), so sample
names (``P3HT``, ``PC71BM``, ``PEG2K``, ``Si100``), run counters (``_00031``) and beamline names give nothing. ``p``
between digits is a decimal point (``0p5V``); ``-`` is a sign only where it stands apart (``_-0.2V``, not
``film-25C``, ``sample-T-30C``), and only for a quantity that can be negative (°C, V, mV, a position); the end of a
range (``25-80C``) counts for nothing. Units that read as concentrations in another case (``mM``, ``uM``, ``nM``) are
case-sensitive too. A name with two different values of one quantity gives none of it. A quantity is offered when the
names of at least half of the rows give it and it takes at least two values (a constant sample name or exposure is
no axis). A row of a sum takes the name of its first frame.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from src.gimap.shared.quantity_log import FRAME, Matched, QuantityLog

from .name_values import file_stem, name_number
from .series_quantity import RowQuantity

FROM_NAMES = "the file names"
NAME_PREFIX = "name:"
"""The data of a quantity of the file names among the frame-axis items."""
LEAST_SHARE = 0.5


@dataclass(frozen=True)
class _Kind:
    name: str
    unit: str
    units: str
    """The unit as names write it (a regular expression)."""
    tags: str = ""
    """Words that may stand before the number (a regular expression)."""
    signed: bool = False
    """Can be negative (a ``-`` standing apart before the number is its sign)."""


_KINDS = (
    _Kind("Temperature (°C)", "°C", r"C|(?i:deg_?C|°C)", r"T|(?i:temp)", True),
    _Kind("Temperature (K)", "K", r"K", r"T|(?i:temp)"),
    _Kind("Time (s)", "s", r"s|(?i:sec)", r"t|(?i:time)"),
    _Kind("Time (min)", "min", r"(?i:min)", r"t|(?i:time)"),
    _Kind("Time (h)", "h", r"h|(?i:hrs?)", r"t|(?i:time)"),
    _Kind("Potential (V)", "V", r"V", r"E|U", True),
    _Kind("Potential (mV)", "mV", r"mV", r"E|U", True),
    _Kind("Pressure (mbar)", "mbar", r"(?i:mbar)", r"p|(?i:pressure)"),
    _Kind("Pressure (bar)", "bar", r"(?i:bar)", r"p|(?i:pressure)"),
    _Kind("Position (mm)", "mm", r"mm", r"x|y|z|(?i:pos)", True),
    _Kind("Position (µm)", "µm", r"um|µm|μm", r"x|y|z|(?i:pos)", True),
    _Kind("Thickness (nm)", "nm", r"nm", r"d|(?i:thick)"),
    _Kind("Relative humidity (%)", "%", r"(?:%|(?i:pct))?RH", ""),
    _Kind("Energy (keV)", "keV", r"keV", r"E"),
    _Kind("Energy (eV)", "eV", r"eV", r"E"),
)
_NUMBER = r"(?P<minus>-)?(?P<number>\d+(?:[.p]\d+)?)"
_END = r"(?![A-Za-z0-9])"


def _pattern(kind: _Kind) -> re.Pattern:
    tag = rf"(?:(?P<tag>{kind.tags})(?P<between>[_=]?))?" if kind.tags else ""
    return re.compile(r"(?<![A-Za-z0-9.])(?<!\d-)" + tag + _NUMBER + rf"(?:{kind.units})" + _END)


_PATTERNS = tuple((kind, _pattern(kind)) for kind in _KINDS)
_RH_BEFORE = re.compile(r"(?<![A-Za-z0-9.])RH[_=]?" + r"(?P<number>\d+(?:[.p]\d+)?)(?:%|(?i:pct))?" + _END)
_POSITION_TAG = re.compile(r"[xyz]")


@dataclass(frozen=True)
class NameQuantity:
    """A quantity of the file names on the rows of a map."""

    name: str
    """The column: ``Temperature (°C)``, or ``x (mm)`` when the names tag the position."""
    unit: str
    values: np.ndarray
    """At every row (NaN: its name gives none)."""
    example: tuple[str, str, float]
    """``(file name, word, value)`` of the first row that has one."""

    @property
    def named(self) -> int:
        return int(np.isfinite(self.values).sum())

    def quantity(self, numbers) -> RowQuantity:
        """As the quantity of the frame axis (``RowQuantity``, as a logged one)."""
        log = QuantityLog(FROM_NAMES, FRAME, "frame", np.asarray(numbers, dtype=float), {self.name: self.values},
                          {self.name: self.unit})
        return RowQuantity(self.name, self.unit, log, 0.0,
                           Matched(np.asarray(self.values, dtype=float), untimed=int(self.values.size - self.named)))

    def record(self) -> dict:
        """What the exports say of it (``built_with["name_axis"]``)."""
        name, word, value = self.example
        return {"column": self.name, "unit": self.unit, "from": FROM_NAMES, "rows": int(self.values.size),
                "named": self.named, "example": f"{name}: {word} = {value:g} {self.unit}",
                "rule": "the number written with its unit in each row's file name (a sum: its first frame's)",
                "values": [None if not math.isfinite(value) else float(value) for value in self.values]}


def _negative(kind: _Kind, stem: str, match: re.Match, tag: str) -> bool:
    """Whether the ``-`` before the number is its sign: only for a quantity that can be negative, and not where the
    name joins its words with hyphens (``sample-T-30C``: a separator before the tag) unless ``_`` or ``=`` stands right
    before the ``-`` (``T_-30C``, ``E=-0.2V``)."""
    if not kind.signed:
        return False
    if tag and match.group("between"):
        return True
    before = stem[match.start() - 1] if match.start() > 0 else ""
    return before != "-"


def name_values(name: str) -> dict[tuple[str, str], tuple[float, str]]:
    """``{(column, unit): (value, word)}`` of a file name; a quantity written twice with two values is left out."""
    stem = file_stem(name)
    found: dict[tuple[str, str], dict[float, str]] = {}
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(stem):
            value = name_number(match.group("number"))
            if value is None:
                continue
            tag = match.groupdict().get("tag") or ""
            if match.group("minus") and _negative(kind, stem, match, tag):
                value = -value
            column = (f"{tag} ({kind.unit})" if kind.unit in ("mm", "µm") and _POSITION_TAG.fullmatch(tag)
                      else kind.name)
            found.setdefault((column, kind.unit), {}).setdefault(value, match.group(0))
    for match in _RH_BEFORE.finditer(stem):
        value = name_number(match.group("number"))
        if value is not None:
            found.setdefault(("Relative humidity (%)", "%"), {}).setdefault(value, match.group(0))
    return {key: next(iter(values.items())) for key, values in found.items() if len(values) == 1}


def _row_name(series, row: int) -> str:
    facts = getattr(series, "facts", ()) or ()
    if len(facts) == series.rows and getattr(facts[row], "source", ""):
        return Path(str(facts[row].source)).name
    refs = getattr(series, "refs", ()) or ()
    return Path(str(refs[row][0])).name if len(refs) == series.rows and refs[row] else ""


def name_quantities(series) -> tuple[NameQuantity, ...]:
    """The quantities the names of ``series``' rows give that can be its frame axis: in at least ``LEAST_SHARE`` of
    the rows and with at least two values; the most common first."""
    rows = int(series.rows)
    if rows < 2:
        return ()
    names = [_row_name(series, row) for row in range(rows)]
    parsed = [name_values(name) if name else {} for name in names]
    keys = list(dict.fromkeys(key for values in parsed for key in values))
    offered = []
    for key in keys:
        values = np.array([values[key][0] if key in values else np.nan for values in parsed], dtype=float)
        named = int(np.isfinite(values).sum())
        if named < LEAST_SHARE * rows or np.unique(values[np.isfinite(values)]).size < 2:
            continue
        first = next(row for row in range(rows) if key in parsed[row])
        offered.append((named, NameQuantity(key[0], key[1], values, (names[first], *parsed[first][key][::-1]))))
    offered.sort(key=lambda item: -item[0])  # (stable: in the order the names write them when as common)
    return tuple(quantity for _named, quantity in offered)


def find_name_quantity(series, column: str) -> Optional[NameQuantity]:
    return next((quantity for quantity in name_quantities(series) if quantity.name == column), None)


__all__ = ["FROM_NAMES", "LEAST_SHARE", "NAME_PREFIX", "NameQuantity", "find_name_quantity", "name_quantities",
           "name_values"]
