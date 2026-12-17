"""Framework-neutral detector frame exchanged across feature boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class DetectorImage:
    """A detector frame in the application's established display orientation."""

    data: np.ndarray
    mask: np.ndarray | None
    source_path: Path
    detector_name: str | None = None
    pixel_size_x_m: float | None = None
    pixel_size_y_m: float | None = None
    energy_kev: float | None = None
    wavelength_angstrom: float | None = None
    distance_m: float | None = None
    beam_center_x_px: float | None = None
    beam_center_y_px: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def detector_values(raw: np.ndarray, invalid=None) -> np.ndarray:
    """A NaN-capable array that keeps stored counts exact. Small integer frames still use four bytes.

    ``invalid`` marks pixels that hold a code rather than a count (an unsigned sentinel): they become NaN in the
    caller, so their value neither needs eight bytes nor counts against the ±2^53 bound."""
    raw = np.asarray(raw)
    dtype = np.float32
    if raw.dtype.kind == "f" and raw.itemsize > 4:
        dtype = np.float64
    elif raw.dtype.kind in "iu" and raw.itemsize >= 4 and raw.size:
        low = int(raw.min()) if raw.dtype.kind == "i" else 0
        high = int(raw.max())
        if (low < -(2**24) or high > 2**24) and invalid is not None:
            values = raw[~np.asarray(invalid, dtype=bool)]
            low = int(values.min()) if values.size and raw.dtype.kind == "i" else 0
            high = int(values.max()) if values.size else 0
        if low < -(2**24) or high > 2**24:
            if low < -(2**53) or high > 2**53:
                raise ValueError("Detector counts outside ±2^53 cannot be read with guaranteed integer precision.")
            dtype = np.float64
    return np.asarray(raw, dtype=dtype)
