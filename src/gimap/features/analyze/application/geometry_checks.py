"""Header checks for the geometry actually used by each reduction in a batch or map."""
from __future__ import annotations

import math

from src.gimap.shared.geometry.header_check import (
    header_distance_disagreement, header_geometry, header_wavelength_disagreement,
)


def _positive(value, scale=1.0):
    try:
        number = float(value) * scale
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number > 0 and math.isfinite(number) else None


def geometry_header(metadata):
    """``(distance in mm, wavelength in Å)`` the header states, ``None`` where it states none: an unset detector
    server's 1.0 m and 1.0 Å are no values (``header_check.header_placeholder``)."""
    data = metadata or {}
    distance = data.get("distance_m") or data.get("header_distance_m")
    wave = data.get("wavelength_angstrom") or data.get("header_wavelength_angstrom")
    distance, wave = header_geometry(distance, wave)
    return _positive(distance, 1e3), _positive(wave)


_CHECKS = (header_distance_disagreement, header_wavelength_disagreement)


def geometry_checks(analysis):
    """For each quantity keep the first conflict, else first unknown, else the first header.

    The fourth field identifies the member within a summed row, counting from one.
    """
    geometry = getattr(analysis, "geometry", None)
    applied = (_positive(getattr(geometry, "distance_m", None), 1e3),
               _positive(getattr(geometry, "wavelength_angstrom", None)))
    first = geometry_header(getattr(analysis, "metadata", None))
    members = (first, *getattr(analysis, "added_geometry_headers", ()))
    if len(members) <= len(getattr(analysis, "summed_frames", ())):
        members += ((None, None),)  # old cached sum, no headers for the added frames
    checks = []
    for i, (used, check) in enumerate(zip(applied, _CHECKS)):
        selected = ("within_tolerance", first[i], used, 1)
        for position, pair in enumerate(members, 1):
            if check(pair[i], used):
                selected = ("conflict", pair[i], used, position)
                break
            if (pair[i] is None or used is None) and selected[0] != "unverified":
                selected = ("unverified", pair[i], used, position)
        checks.append(selected)
    return tuple(checks)


def header_conflicts(analysis):
    return tuple(check(header, used) for check, (_, header, used, _) in zip(_CHECKS, geometry_checks(analysis)))


def check_record(checks):
    return {key: {"status": status, "header": header, "used": used, "member": member}
            for key, (status, header, used, member) in zip(("distance_mm", "wavelength_A"), checks)}


CONFLICT_SUMMARY = "Check geometry before comparing q: the file header differs from the geometry used in {n} {frames}"


def _numbers(numbers) -> str:
    """``3–5, 9`` for the frame numbers 3, 4, 5, 9 (at most ``_SHOWN`` runs, then ``…``)."""
    runs: list[list] = []
    for number in numbers:
        if runs and isinstance(number, int) and isinstance(runs[-1][1], int) and number == runs[-1][1] + 1:
            runs[-1][1] = number
        else:
            runs.append([number, number])
    texts = [f"{a}" if a == b else f"{a}–{b}" for a, b in runs[:_SHOWN]]
    return ", ".join(texts) + (", …" if len(runs) > _SHOWN else "")


_SHOWN = 6


def conflict_lines(rows):
    """One line for all frames whose header disagrees with the geometry used (their numbers as listed, even if
    frames failed or were skipped) and the first disagreement; the record keeps each frame's own."""
    found, first = [], None
    for number, checks in rows:
        details = []
        for (name, unit), (status, header, used, member) in zip((("distance", "mm"), ("wavelength", "A")), checks):
            if status == "conflict":
                prefix = f"member {member}: " if member > 1 else ""
                details.append(f"{prefix}{name} header {header:.7g} {unit}, used {used:.7g} {unit}")
        if details:
            found.append(number)
            first = first or (number, " / ".join(details))
    if not found:
        return []
    frames = f"frame ({_numbers(found)})" if len(found) == 1 else f"frames ({_numbers(found)})"
    return [CONFLICT_SUMMARY.format(n=len(found), frames=frames) + f"; frame {first[0]}: {first[1]}"]
