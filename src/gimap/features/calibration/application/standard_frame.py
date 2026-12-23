"""An image whose file name names a calibration standard, checked against the geometry in use (Analyze).

A geometry made on the image puts the standard's rings within about 0.1 % of its lines; a geometry from another set-up
(a .poni or profile of another distance) moves them all by nearly one factor. The image's clear rings
(``ring_positions``) are judged against the standard's lines at one common factor (``shared/calibrant_offset``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from src.gimap.shared.calibrant_offset import judge_rings
from src.gimap.shared.geometry import DetectorGeometry

from ..domain import STANDARDS, detect_standard_keys, ring_positions


def named_standard(path) -> Optional[str]:
    """The standard the file name (not the folders) names, or ``None``."""
    keys = detect_standard_keys(Path(str(path)).name) if path else ()
    return keys[0] if keys and keys[0] in STANDARDS else None


def check_standard_frame(path, data: np.ndarray, valid: np.ndarray,
                         geometry: Optional[DetectorGeometry]) -> Optional[dict]:
    """``None`` when the file name names no standard or there is no geometry; else ``key``, ``standard`` (its
    name), ``positions`` (the rings found, Å⁻¹) and ``judge_rings``'s record (``count``, ``ok``, ``offset``,
    ``spread``, ``largest``, ``matching_distance_mm``)."""
    key = named_standard(path)
    if key is None or geometry is None:
        return None
    standard = STANDARDS[key]
    lines = standard.q_values_inv_angstrom
    positions = ring_positions(np.asarray(data, dtype=np.float64), np.asarray(valid, dtype=bool), geometry, lines)
    return {"key": key, "standard": standard.display_name, "positions": positions,
            **judge_rings(positions, lines, distance_mm=geometry.distance_m * 1e3,
                          wavelength_a=geometry.wavelength_angstrom)}


__all__ = ["check_standard_frame", "named_standard"]
