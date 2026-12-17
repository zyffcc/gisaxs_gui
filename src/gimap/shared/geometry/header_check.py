"""Compare the file header with the geometry in use without replacing either.

A header's distance is often nominal (a motor position, the distance of another configuration), so the calibration
stands; but a large disagreement is also what a calibration of another experiment looks like, and only the person can
tell which. Analyze's Data step and the automatic analysis say it in the same words."""

from __future__ import annotations

import math
from typing import Optional

def _angle(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 90:
        return None
    return float(value)


def incidence_evidence(metadata, used_deg):
    """Compare two recorded settings after unit conversion, without judging a frame estimate."""
    header = metadata or {}
    angle, used = _angle(header.get("incidence_deg")), _angle(used_deg)
    source = header.get("incidence_source") if angle is not None else None
    state = "unverified"
    if angle is not None and used is not None:
        same = math.isclose(angle, used, rel_tol=1e-9, abs_tol=1e-9)
        state = "within_tolerance" if same else "conflict"
    return {"header_incidence_deg": angle, "header_incidence_source": source, "header_incidence_status": state}


PLACEHOLDER_WAVELENGTH_ANGSTROM = 1.0
PLACEHOLDER_DISTANCE_M = 1.0
"""A Pilatus camserver that the beamline did not set writes ``Wavelength 1.0000 A`` and ``Detector_distance
1.0000 m``: such a header states no geometry (``header_placeholder``)."""


def _known(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def header_placeholder(distance_m, wavelength_angstrom) -> bool:
    """Whether a header's distance and wavelength are the defaults of an unset detector server, not values: both
    are 1.0 (m, Å), or one is 1.0 and the other is missing, zero or not a number. One value of 1.0 next to a real
    other value is compared as usual."""
    distance, wavelength = _known(distance_m), _known(wavelength_angstrom)
    unset_distance = distance is None or math.isclose(distance, PLACEHOLDER_DISTANCE_M, rel_tol=1e-6)
    unset_wavelength = wavelength is None or math.isclose(wavelength, PLACEHOLDER_WAVELENGTH_ANGSTROM, rel_tol=1e-6)
    return unset_distance and unset_wavelength and (distance is not None or wavelength is not None)


def header_geometry(distance_m, wavelength_angstrom) -> tuple[Optional[float], Optional[float]]:
    """``(distance in m, wavelength in Å)`` of a header to compare with the geometry used: ``(None, None)`` for the
    placeholders of ``header_placeholder``, and ``None`` for a value that is missing, zero or not a number."""
    if header_placeholder(distance_m, wavelength_angstrom):
        return None, None
    return _known(distance_m), _known(wavelength_angstrom)


ENERGY_TOLERANCE = 2e-3
"""Relative to the acquisition energy, equivalently relative to the wavelength used for q."""
HEADER_WAVELENGTH_ITEM = "X-ray wavelength"
HEADER_WAVELENGTH_WHY = "The file header gives λ = {header} Å. The curves use λ = {used} Å."
HEADER_WAVELENGTH_HINT = "Verify the wavelength in the measurement log before comparing q or inferring lattice changes."


def header_wavelength_disagreement(header_angstrom, used_angstrom) -> Optional[dict]:
    """|E_used − E_header| / E_header equals |λ_header − λ_used| / λ_used."""
    try:
        header, used = float(header_angstrom), float(used_angstrom)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(header) and math.isfinite(used) and header > 0 and used > 0):
        return None
    if used * (1 - ENERGY_TOLERANCE) <= header <= used * (1 + ENERGY_TOLERANCE):
        return None
    return {"header": f"{header:.7g}", "used": f"{used:.7g}"}


HEADER_DISTANCE_LIMIT = 0.05
"""Relative difference between the header's and the calibration's distance beyond which it is said."""
HEADER_DISTANCE_ITEM = "detector distance"
HEADER_DISTANCE_WHY = (
    "The file header gives a detector distance of {header} mm, the calibration in use {used} mm ({percent} % apart); "
    "q is computed with the calibration's."
)
HEADER_DISTANCE_HINT = (
    "Check that the calibration belongs to this set-up. A header often holds only the nominal motor distance; then "
    "the calibration holds, and Keep Calibration in Analyze's Geometry step settles it. Otherwise choose or make the "
    "right calibration."
)


def header_distance_disagreement(
    header_mm: Optional[float], used_mm: Optional[float], limit: float = HEADER_DISTANCE_LIMIT,
) -> Optional[dict]:
    """``{"header", "used", "percent"}`` (as printed: mm with four significant digits, whole per cent) when both
    distances are known and differ by more than ``limit`` of the calibration's; else ``None``."""
    try:
        header, used = float(header_mm), float(used_mm)
    except (TypeError, ValueError):
        return None
    if not (header > 0 and used > 0) or abs(header - used) <= limit * used:
        return None
    return {"header": f"{header:.4g}", "used": f"{used:.4g}", "percent": f"{100 * abs(header - used) / used:.0f}"}


__all__ = ["header_geometry", "header_placeholder", "PLACEHOLDER_DISTANCE_M", "PLACEHOLDER_WAVELENGTH_ANGSTROM",
           "incidence_evidence", "ENERGY_TOLERANCE", "HEADER_WAVELENGTH_HINT", "HEADER_WAVELENGTH_ITEM", "HEADER_WAVELENGTH_WHY",
           "header_wavelength_disagreement", "HEADER_DISTANCE_HINT", "HEADER_DISTANCE_ITEM", "HEADER_DISTANCE_LIMIT", "HEADER_DISTANCE_WHY",
           "header_distance_disagreement"]
