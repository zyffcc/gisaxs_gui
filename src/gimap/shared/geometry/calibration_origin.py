"""Who picked the calibration a frame's geometry comes from: one of three origins, in Analyze's records and the
automatic analysis's report alike.

* ``opened_with_frames``: a ``.poni`` opened together with the frames (dropped with them, or selected with them in
  the open dialog). It counts as named by the person.
* ``chosen``: picked by the person — Load .poni…, a profile chosen in the Geometry step, a settings file, the
  calibration named in the Results step (Choose calibration…) or in the notes, a geometry entered or calibrated.
* ``automatic_search``: found without being named — the ``.poni`` lying beside the frame, a calibration the
  automatic analysis's search found.

The origin is read from how Analyze resolved the geometry (``how``: chosen, file, matched) and from the source the
instrument profile was saved with. Profiles keep their source between sessions: a saved profile matched later by the
detector's name and frame size keeps the origin of the calibration it was made from (one the person loaded,
entered or calibrated is ``chosen``; one the search found stays ``automatic_search``).
"""

from __future__ import annotations

import re
from typing import Optional

OPENED_WITH_FRAMES, CHOSEN, AUTOMATIC_SEARCH = "opened_with_frames", "chosen", "automatic_search"
ORIGINS = (OPENED_WITH_FRAMES, CHOSEN, AUTOMATIC_SEARCH)
OPENED_SOURCE = ".poni opened with the frames: {path}"
"""The source of the instrument profile made from a ``.poni`` opened together with the frames."""
NAMED_MARK = "named by the person: "
"""Put by the automatic analysis before the origin in the source of a profile it saved from a calibration the person
named (Choose calibration…, the notes): ``automatic analysis: named by the person: <file> [<path>]``. Such a profile
is the person's choice, not the search's."""
RUN_PREFIXES = ("automatic analysis:", "assistant:")
"""Sources of profiles the automatic analysis or the AI saved."""


def origin_of(how: Optional[str], source: Optional[str]) -> Optional[str]:
    """The origin of a geometry Analyze resolved ``how`` (chosen, file, matched) from a profile saved with ``source``;
    ``None`` without a calibration (missing) or for a geometry read back from a record."""
    source = str(source or "")
    if how not in ("chosen", "file", "matched"):
        return None
    if source.startswith(OPENED_SOURCE.partition("{path}")[0]):
        return OPENED_WITH_FRAMES
    if how == "file" or source.startswith(".poni beside the frame: "):
        return AUTOMATIC_SEARCH
    if source.startswith(RUN_PREFIXES):
        return CHOSEN if NAMED_MARK in source else AUTOMATIC_SEARCH
    return CHOSEN


FIELD_HEADER, FIELD_PLACEHOLDER = "file header", "placeholder, not measured"
FIELD_TYPED = "entered by hand"
"""How the Enter Geometry dialog's save names a distance or beam centre it did not have typed: ``distance: file header
· beam centre: placeholder, not measured · wavelength: …``."""


def geometry_field_sources(source: Optional[str]) -> dict[str, str]:
    """``{"distance": …, "centre": …}`` with ``header``, ``placeholder`` or ``typed`` for each field the source of a
    profile saved from the Enter Geometry dialog names so (only what comes before its wavelength part, which can hold
    a file or profile name); empty for any other source."""
    text = str(source or "")
    if " · wavelength: " not in text:
        return {}
    head, tail = text.split(" · wavelength: ", 1)
    if head == FIELD_TYPED:  # (every field typed: the dialog names none)
        origin = tail.split(" · ", 1)[0]
        if origin not in (FIELD_HEADER, FIELD_TYPED) and not origin.startswith("profile "):
            return {}  # a wavelength from a .poni: a profile saved before the dialog named the .poni per field
        return {"distance": "typed", "centre": "typed"}
    found = {}
    for part in head.split(" · "):
        label, _, said = part.partition(": ")
        field = {"distance": "distance", "beam centre": "centre"}.get(label)
        kind = {FIELD_HEADER: "header", FIELD_PLACEHOLDER: "placeholder", FIELD_TYPED: "typed"}.get(said)
        if field and kind:
            found[field] = kind
    return found


def wavelength_source(source: Optional[str]) -> str:
    """``typed`` or ``header`` for the wavelength of a profile saved from the Enter Geometry dialog (its source's
    ``wavelength: …`` part), else "" (a .poni's or a profile's, or any other source)."""
    text = str(source or "")
    if " · wavelength: " not in text:
        return ""
    origin = text.split(" · wavelength: ", 1)[1].split(" · ", 1)[0]
    return {FIELD_TYPED: "typed", FIELD_HEADER: "header"}.get(origin, "")


ISO_TIME = re.compile(r"(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})(?::\d{2}(?:\.\d+)?)?(?:\+00:00|Z)")
CALIBRATION_KEY = re.compile(r"calibration [a-z0-9_]+")


def readable_source(source: Optional[str]) -> str:
    """A profile's source to show a person, one part per line: a GIMaP calibration's ``calibration <key>`` part left
    out (the label names the standard in words) and a time in UTC written ``2026-12-23 02:14 UTC``. The stored source,
    which records and exports keep, is unchanged."""
    parts = []
    for part in str(source or "").split(" · "):
        part = part.strip()
        if not part or CALIBRATION_KEY.fullmatch(part):
            continue
        parts.append(ISO_TIME.sub(lambda found: f"{found.group(1)} {found.group(2)} UTC", part))
    return "\n".join(parts)


__all__ = ["AUTOMATIC_SEARCH", "CHOSEN", "FIELD_HEADER", "FIELD_PLACEHOLDER", "FIELD_TYPED", "NAMED_MARK",
           "OPENED_SOURCE", "OPENED_WITH_FRAMES", "ORIGINS", "RUN_PREFIXES", "geometry_field_sources", "origin_of",
           "readable_source", "wavelength_source"]
