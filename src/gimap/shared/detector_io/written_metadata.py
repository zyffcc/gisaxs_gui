"""Values GIMaP wrote into a frame it saved (Format Converter, Batch Export), read back where the file's own
header gives none.

A converted frame carries the values the reader found in its source, as JSON: the ``metadata_json`` attribute of
an HDF5 image, the ``GIMaP_metadata`` header key of EDF (whose reader drops the JSON's outer braces) and the
``# GIMaP_metadata`` line of a CBF header (which fabio does not parse), the TIFF description ``GIMaP_metadata=…``. Only
the values of the measurement come back (detector, pixel size, energy, distance, exposure time), never what
describes the source file itself (its format, data type, frame index, transformations), and a value the file states
otherwise wins. A pixel size the reader only inferred from the frame shape gives way to a recorded one that was not
itself inferred. What came back is listed in ``metadata["restored_metadata"]``.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .radiation import energy_to_wavelength

FROM = "GIMaP metadata written with the frame"
TAG = "GIMaP_metadata="
NUMBERS = ("pixel_size_x_m", "pixel_size_y_m", "energy_kev", "wavelength_angstrom", "distance_m", "exposure_time_s")
FIELDS = ("detector_name",) + NUMBERS[:-1]
"""The ``DetectorImage`` fields among the restored values (the exposure time lives in the metadata only)."""
_MAX_TEXT = 4_000_000
_CBF_HEAD = 1 << 20


def written_record(text: Any) -> dict:
    """The JSON GIMaP wrote with a frame, or ``{}`` (none, not JSON, too long, not an object)."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    if not isinstance(text, str) or len(text) > _MAX_TEXT:
        return {}
    text = text.strip()
    if text.startswith(TAG):
        text = text[len(TAG):]
    for candidate in (text, "{" + text.rstrip("; ") + "}") if not text.startswith("{") else (text,):
        try:
            record = json.loads(candidate)
        except (ValueError, RecursionError):
            continue
        return record if isinstance(record, dict) else {}
    return {}


def cbf_written_text(path) -> str | None:
    """The ``# GIMaP_metadata {…}`` line of a CBF header, read from the file (``None``: not there)."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(_CBF_HEAD)
    except OSError:
        return None
    head = head.split(b"--CIF-BINARY-FORMAT-SECTION--", 1)[0].decode("ascii", errors="replace")
    match = re.search(r"^[ \t]*#[ \t]*GIMaP_metadata[ \t]+(\{[^\r\n]*\})[ \t\r]*$", head, re.MULTILINE)
    return match.group(1) if match else None


def _positive(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def restore_written(metadata: dict, text: Any) -> list[str]:
    """Fill ``metadata`` from what GIMaP wrote with the frame (``text``) where it has no value; the keys restored."""
    record = written_record(text)
    if not record:
        return []
    restored: list[str] = []
    name = record.get("detector_name")
    if metadata.get("detector_name") is None and isinstance(name, str) and name.strip() and len(name) <= 200:
        metadata["detector_name"] = name.strip()
        restored.append("detector_name")
    guessed = metadata.get("pixel_size_source") == "frame shape"
    recorded_guess = record.get("pixel_size_source") == "frame shape"
    for key in NUMBERS:
        value = record.get(key)
        if key == "exposure_time_s" and "gimap_raw_sum" in record:
            continue  # the exposure of a saved sum is its total, read with the sum (``loading._saved_detector_sum``)
        replaceable = key.startswith("pixel_size") and guessed and not recorded_guess
        if (metadata.get(key) is None or replaceable) and _positive(value):
            metadata[key] = float(value)
            restored.append(key)
    if any(key.startswith("pixel_size") for key in restored):
        if recorded_guess:
            metadata["pixel_size_source"] = "frame shape"  # the source's own was a guess: still one to check
        elif guessed:
            del metadata["pixel_size_source"]
    monitor = record.get("monitor")  # the monitor a combined frame is scaled to (Combine Detector Positions)
    if metadata.get("monitor") is None and _positive(monitor):
        source = record.get("monitor_source")
        metadata["monitor"] = float(monitor)
        metadata["monitor_source"] = source.strip() if isinstance(source, str) and 0 < len(source.strip()) <= 80 \
            else "monitor"
        restored.append("monitor")
    angle = record.get("incidence_deg")  # of a combined frame: its reference frame's (Combine Detector Positions)
    if (metadata.get("incidence_deg") is None and type(angle) in (int, float) and math.isfinite(angle)
            and 0 < angle < 90):
        source = record.get("incidence_source")
        metadata["incidence_deg"] = float(angle)
        metadata["incidence_source"] = source if isinstance(source, str) and 0 < len(source) <= 300 else FROM
        restored.append("incidence_deg")
    if "energy_kev" in restored and metadata.get("wavelength_angstrom") is None:
        metadata["wavelength_angstrom"] = energy_to_wavelength(metadata["energy_kev"])
        restored.append("wavelength_angstrom")
    if restored:
        metadata["restored_metadata"] = {"from": FROM, "keys": restored}
        if "exposure_time_s" in restored:
            metadata["exposure_source"] = FROM
    return restored


def sync_fields(image) -> None:
    """Set the ``DetectorImage`` fields the restored values belong to (readers take them from the metadata)."""
    for key in (image.metadata.get("restored_metadata") or {}).get("keys", ()):
        if key in FIELDS:
            setattr(image, key, image.metadata[key])


__all__ = ["FROM", "cbf_written_text", "restore_written", "sync_fields", "written_record"]
