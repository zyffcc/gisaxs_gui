"""The incidence angle a file name carries (``film_ai0.12_00031.tif``), for frames whose header gives none
(User Manual 4.1; Physics and Methods 4.1).

A number counts only with a tag of its own, standing apart from other letters and digits: ``ai0.12``, ``alpha_i_0.15``,
``alpha0p20``, ``aoi=0.3``, ``inc_0.15``, ``incidence0.2``, or a number with ``deg`` after it (``0.4deg``) that no other
angle's name (φ, ψ, χ, a rotation or tilt, θ or 2θ) stands before. So the counter of a run (``_00031``), sample names
(``P3HT``, ``PCBM60``, ``Si100``), words such as ``chain`` and beamline names such as ``P08`` give nothing. ``p`` stands
for the decimal point only between digits (``0p20``). A name with two different angles, or an angle outside
(``LEAST_DEG``, ``MOST_DEG``], gives none.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

LEAST_DEG, MOST_DEG = 0.0, 5.0
"""An incidence angle from a name lies above the first and at most at the second (°): grazing incidence."""

_APART = r"(?<![A-Za-z0-9])"
_END = r"(?![A-Za-z0-9])"
_NUMBER = r"(?P<number>\d+(?:[.p]\d+)?)"
_TAGGED = re.compile(_APART + r"(?:ai|alpha(?:[_\-]?i)?|aoi|inc|incidence)[_=\-]?" + _NUMBER + r"(?:_?deg)?" + _END,
                     re.IGNORECASE)
_DEGREES = re.compile(r"(?<![A-Za-z0-9.])" + _NUMBER + r"_?deg" + _END + r"(?!_?[cCkKfF](?![A-Za-z0-9]))",
                      re.IGNORECASE)
"""(not the end of a number, ``12deg`` of ``0.12deg``; nor degrees Celsius, Kelvin or Fahrenheit, ``1.5deg_C``)"""
_OTHER_ANGLE = re.compile(r"(?<![A-Za-z0-9])(?:phi|psi|chi|rot|tilt|2th|th|tth|theta|2theta|omega|om)[_=\-]?$",
                          re.IGNORECASE)
_SUFFIX = re.compile(r"(?:\.[A-Za-z][A-Za-z0-9]{0,5})+$")


@dataclass(frozen=True)
class NameValue:
    """A number of a file name with the word it came from."""

    value: float
    token: str
    """The word of the name (``ai0.12``)."""


def name_number(text: str) -> Optional[float]:
    """A number of a name (``p`` between digits: the decimal point)."""
    try:
        value = float(text.replace("p", ".").replace("P", "."))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def file_stem(path) -> str:
    """The file name without its extensions (``.tif``, ``.edf.gz``), whose dots are no decimal points."""
    return _SUFFIX.sub("", Path(str(path)).name)


def name_incidence(path) -> Optional[NameValue]:
    """The incidence angle a file name gives (°), or ``None``: no tag, two different angles, or outside
    (``LEAST_DEG``, ``MOST_DEG``]."""
    stem = file_stem(path)
    found: dict[float, str] = {}
    for match in _TAGGED.finditer(stem):
        value = name_number(match.group("number"))
        if value is not None:
            found.setdefault(value, match.group(0))
    for match in _DEGREES.finditer(stem):
        value = name_number(match.group("number"))
        if value is not None and not _OTHER_ANGLE.search(stem[: match.start()]):
            found.setdefault(value, match.group(0))
    if len(found) != 1:
        return None
    value, token = next(iter(found.items()))
    return NameValue(value, token) if LEAST_DEG < value <= MOST_DEG else None


def with_name_incidence(metadata: dict, path, on: bool) -> dict:
    """``metadata`` of a frame read from ``path``; ``on`` (the person chose the file names) and no αi in its header:
    with the angle of its name, its source (``file name <name>: <word>``) and the word. ``incidence_names_applied``
    says that the names were asked (a frame read before is read again when the choice changes)."""
    if not on:
        return metadata
    metadata["incidence_names_applied"] = True
    if metadata.get("incidence_deg") is None:
        found = name_incidence(path)
        if found is not None:
            metadata.update(incidence_deg=found.value, incidence_source=f"file name {Path(str(path)).name}: {found.token}",
                            incidence_name_token=found.token)
    return metadata


@dataclass(frozen=True)
class NamedAngles:
    """The incidence angles the names of listed frames give."""

    named: int
    total: int
    angles: tuple[float, ...]
    """The different angles, ascending."""
    example: Optional[tuple[str, NameValue]] = None
    """A name and its angle (the first one that has one)."""

    @property
    def most(self) -> bool:
        """At least half of the frames have one."""
        return self.total > 0 and 2 * self.named >= self.total


def named_angles(paths: Iterable) -> NamedAngles:
    names = list(dict.fromkeys(Path(str(path)).name for path in paths))
    found = [(name, name_incidence(name)) for name in names]
    found = [(name, value) for name, value in found if value is not None]
    angles = tuple(sorted({value.value for _name, value in found}))
    return NamedAngles(len(found), len(names), angles, found[0] if found else None)


__all__ = ["LEAST_DEG", "MOST_DEG", "NameValue", "NamedAngles", "file_stem", "name_incidence", "name_number",
           "named_angles", "with_name_incidence"]
