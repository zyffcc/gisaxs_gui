"""Recognize exported GIWAXS peak CSVs by schema. They contain no I(q) column."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

MEASUREMENTS = ("q (A^-1)", "sigma_q (A^-1)", "d (A)", "sigma_d (A)", "FWHM (A^-1)", "sigma_FWHM (A^-1)",
                "area", "sigma_area", "SNR")
_DETAILS = ("orientation", "size (nm)", "size_is_lower_bound", "size_note", "flags", "caveat", "phase", "hkl",
            "delta_q (A^-1)", "ambiguous", "tentative", "alternatives")
EXTRACT = MEASUREMENTS + ("flags",)
REGULAR = MEASUREMENTS + _DETAILS
_WITHOUT_AREA_ERROR = tuple(name for name in MEASUREMENTS if name != "sigma_area")
EARLIER = (_WITHOUT_AREA_ERROR + ("flags",), _WITHOUT_AREA_ERROR + _DETAILS)
"""Tables exported before the area had its error: read, with an empty sigma_area."""
PEAK_TABLE = "This peak table has no intensity curve. Open it separately from Start to review the peaks."
INVALID = "Incomplete or inconsistent peak table. Check the original CSV and export it again."
CHECKS = ("header_wavelength", "header_distance", "header_incidence")
CODES = ("at_edge", "resolution_limited", "overlap", "poor_fit", "review")


def peak_header(line: str) -> bool:
    text = line.lstrip("\ufeff \t")
    if not text.startswith(('q (A^-1)', '"q (A^-1)"')):
        return False
    return tuple(c.strip() for c in next(csv.reader([text]))) in (EXTRACT, REGULAR, *EARLIER)


def extract_marker(line: str) -> bool:
    return line.startswith("# GIMaP ") and " GIWAXS peak extract;" in line


def reject_peak_table(lines) -> None:
    for line in lines:
        if extract_marker(line.lstrip("\ufeff \t")):
            raise ValueError(PEAK_TABLE)
        if not line.strip() or line.lstrip("\ufeff \t").startswith(("#", "%", "//")):
            continue
        if peak_header(line):
            raise ValueError(PEAK_TABLE)
        break


@dataclass(frozen=True)
class PeakTable:
    rows: tuple[tuple[str, ...], ...]
    checks: tuple[str, ...]
    review_angle: bool
    truncated: bool | None
    limited: bool


def _comment(text, info):
    if text.startswith("# peak_search:"):
        try:
            search = json.loads(text.partition(":")[2])
        except (ValueError, RecursionError):
            return
        if isinstance(search, dict) and isinstance(search.get("truncated"), bool):
            info["truncated"] = str(search["truncated"]).lower()
    elif text.startswith(("# header_wavelength=", "# header_incidence=", "# review_angle=")):
        for field in text[2:].split():
            key, _, value = field.partition("=")
            if key in (*CHECKS, "review_angle", "truncated"):
                if key in info and value != info[key]:
                    raise ValueError(INVALID)
                info[key] = value


def _row(cells, header):
    if len(cells) != len(header):
        raise ValueError(INVALID)
    earlier = header in EARLIER
    numbers = tuple(value.strip() for value in cells[:len(_WITHOUT_AREA_ERROR) if earlier else len(MEASUREMENTS)])
    try:
        if not numbers[0] or any(value and not math.isfinite(float(value)) for value in numbers):
            raise ValueError(INVALID)
    except ValueError as exc:
        raise ValueError(INVALID) from exc
    # Free text and assignments in a regular export do not belong in this numeric preview.
    flags = cells[header.index("flags")].replace(",", " ").split()
    codes = [code for code in CODES if code in flags]
    if len(flags) != len(codes) or ("caveat" in header and cells[header.index("caveat")]):
        if "review" not in codes:
            codes.append("review")
    if earlier:
        numbers = (*numbers[:7], "", *numbers[7:])
    return (*numbers, " ".join(codes))


def read_peak_table(path) -> PeakTable | None:
    """Stop at the first header of a normal curve. Inspect the exported checks without rendering raw comments."""
    path = Path(path)
    if path.suffix.lower() not in (".csv", ".dat", ".txt") or not path.is_file():
        return None
    info = {}
    marked = False
    with path.open(encoding="utf-8-sig", errors="replace", newline="") as stream:
        for line in stream:
            text = line.strip()
            if not text:
                continue
            if text.startswith("#"):
                marked |= extract_marker(text)
                _comment(text, info)
                continue
            if not peak_header(text):
                if marked:
                    raise ValueError(INVALID)
                return None
            header = tuple(cell.strip() for cell in next(csv.reader([text])))
            break
        else:
            if marked:
                raise ValueError(INVALID)
            return None
        try:
            rows = tuple(_row(row, header) for row in csv.reader(stream, strict=True) if row)
        except csv.Error as exc:
            raise ValueError(INVALID) from exc
    states = ("conflict", "within_tolerance", "unverified")
    checks = tuple(info[key] if info.get(key) in states else "unverified" for key in CHECKS)
    truncated = {"true": True, "false": False}.get(info.get("truncated"))
    return PeakTable(rows, checks, info.get("review_angle") == "true", truncated, header in (EXTRACT, EARLIER[0]))
