"""PONI values for computation, with a separate display payload for the assistant."""

import json
import re
from typing import Optional

from ..domain import energy_kev, parse_poni


_MAX_SHAPE = re.compile(r'"max_shape"\s*:\s*(\[[^\]]*\])')


def poni_shape(text: str) -> Optional[tuple[int, int]]:
    """The detector shape (rows, columns) a ``.poni`` states in ``Detector_config``; ``None`` when it states none."""
    found = _MAX_SHAPE.search(text or "")
    if not found:
        return None
    try:
        rows, columns = (int(value) for value in json.loads(found.group(1)))
    except (TypeError, ValueError):
        return None
    return (rows, columns) if rows > 0 and columns > 0 else None


def inspect_poni(explorer, path, shape):
    read = getattr(explorer, "read_poni_source", None)
    text, reference = read(path) if read else (explorer.read_text(path), None)
    geometry = parse_poni(text, frame_shape=shape)
    values = {
        "distance_mm": geometry.distance_mm,
        "beam_center_x_px": geometry.beam_center_x_px,
        "beam_center_y_px": geometry.beam_center_y_px,
        "wavelength_angstrom": geometry.wavelength_angstrom,
        "pixel_size_x_m": geometry.pixel_size_x_m,
        "pixel_size_y_m": geometry.pixel_size_y_m,
        "sample_roll_deg": geometry.sample_roll_deg,
        "sample_roll_measurement": geometry.sample_roll_measurement,
    }
    if geometry.insufficient_support:
        values["insufficient_support"] = True
    if geometry.detector:  # (names the profile when the frame's header has no detector name)
        values["detector_name"] = geometry.detector
    if geometry.tilt is not None:  # dropped by the flat geometry: Analyze says what that costs in |q|
        values["detector_tilt"] = geometry.tilt.to_dict()
    payload = {
        "kind": "pyFAI calibration (.poni)", **values,
        "energy_kev": energy_kev(geometry.wavelength_angstrom),
        "detector": geometry.detector, "tilt_deg": geometry.tilt_deg, "notes": list(geometry.notes),
    }
    if geometry.comments:  # (what the file says of itself, such as when and with what it was calibrated)
        payload["comments"] = list(geometry.comments)
    shape_in_file = poni_shape(text)
    if shape_in_file:
        payload["poni_shape"] = shape_in_file
    if reference:
        values["poni_reference"] = reference
    return geometry, values, payload
