"""How far refraction in a film moves a kinematic q_z, and when that is worth saying (Physics and Methods 2.6).

Analyze can compute q_z inside the film from its critical angle α_c (``q_mapping.refracted_qz``). Without it q_z is
the one in vacuum, too large near and below α_c. Run Automatic Analysis and Fit Peaks in a Window (Analyze) share the
rule here, so the two never disagree: with no α_c given and 0 < αi < 2 α_c,max (α_c,max the largest critical angle of
common films at the wavelength, organic films to lead-halide perovskites) the shift is said at its largest.
"""

from __future__ import annotations

import math
from typing import Optional

CRITICAL_DEG_PER_A = (0.10, 0.25)
"""Critical angles of common films per Å of wavelength (αc ∝ λ): organic films to lead-halide perovskites."""
REFRACTION_DEG_PER_A = 2 * CRITICAL_DEG_PER_A[1]
"""αi below twice the largest common critical angle is near enough it to check."""
DENSEST_CRITICAL_DEG_PER_A = 0.44
"""The critical angle of osmium, the densest solid (5.4 e⁻/Å³: 0.40° per Å of wavelength), with a tenth to spare: no
Yoneda band lies above it at any wavelength."""
IN_PLANE_CHI_DEG = 70.0
"""A curve whose |χ| stays at or above this lies near the sample plane: refraction barely moves its q."""


def refraction_shift(wavelength: float, incidence: float, critical: float, q_z: Optional[float] = None) -> float:
    """The kinematic overestimate of q_z (Å⁻¹) for a film of critical angle ``critical`` (degrees): the incident and
    exit parts k(sin α − √(sin²α − sin²αc)) of ``refracted_qz``, each k·sin α below αc. The exit part at the αf of
    ``q_z`` (an exit of at least αc), or its largest value k·sin αc without one."""
    k = 2.0 * math.pi / wavelength
    sin_c = math.sin(math.radians(critical))

    def part(sine: float) -> float:
        return sine - math.sqrt(max(0.0, sine * sine - sin_c * sin_c))

    sin_in = math.sin(math.radians(incidence))
    sin_exit = sin_c if q_z is None else max(sin_c, q_z / k - sin_in)
    return k * (part(sin_in) + part(sin_exit))


CRITICAL_DEFAULT = "the field's default, not entered"
"""``Corrections.critical_angle_source`` of an αc ticked on with the field's starting value untouched: a value that
belongs to no film, said in the run's Needs attention and in Methods."""


def film_qz(q_z: float, wavelength: float, incidence: float, critical: float) -> float:
    """The q_z inside a film of critical angle ``critical`` (degrees) of a kinematic ``q_z`` (Å⁻¹); NaN below the
    exit angle αc, where q_z in the film tells no exit angle (``q_mapping.refracted_qz``)."""
    k = 2.0 * math.pi / wavelength
    if q_z / k - math.sin(math.radians(incidence)) < math.sin(math.radians(critical)):
        return math.nan
    return q_z - refraction_shift(wavelength, incidence, critical, q_z)


def vacuum_qz(q_z: float, wavelength: float, incidence: float, critical: float) -> float:
    """The kinematic q_z of ``q_z`` inside a film of critical angle ``critical``: the exact inverse of ``film_qz``,
    sin αf = √((q_z/k − √(sin²αi − sin²αc))² + sin²αc); NaN for a q_z below the incident part alone."""
    k = 2.0 * math.pi / wavelength
    sin_in, sin_c = math.sin(math.radians(incidence)), math.sin(math.radians(critical))
    exit_part = q_z / k - math.sqrt(max(0.0, sin_in * sin_in - sin_c * sin_c))
    if exit_part < 0:
        return math.nan
    return k * (sin_in + math.sqrt(exit_part * exit_part + sin_c * sin_c))


def assumed_critical(wavelength: float) -> float:
    """The largest critical angle of common films at ``wavelength`` (Å), in degrees."""
    return CRITICAL_DEG_PER_A[1] * float(wavelength)


def highest_critical(wavelength: float) -> float:
    """The largest critical angle of any material at ``wavelength`` (Å), in degrees (``DENSEST_CRITICAL_DEG_PER_A``)."""
    return DENSEST_CRITICAL_DEG_PER_A * float(wavelength)


def common_critical_range(wavelength: float) -> tuple[float, float]:
    """The critical angles of common films at ``wavelength`` (Å), in degrees."""
    return tuple(value * float(wavelength) for value in CRITICAL_DEG_PER_A)


def refraction_matters(wavelength, incidence, critical=None) -> bool:
    """Whether a kinematic q_z is worth a caveat: no critical angle given and 0 < αi < 2 α_c,max."""
    try:
        wavelength, incidence = float(wavelength), float(incidence)
        critical = 0.0 if critical is None else float(critical)
    except (TypeError, ValueError):
        return False
    if math.isfinite(critical) and critical > 0:
        return False
    return (math.isfinite(wavelength) and wavelength > 0 and math.isfinite(incidence)
            and 0.0 < incidence < REFRACTION_DEG_PER_A * wavelength)


def near_sample_plane(chi_deg) -> bool:
    """Whether a curve over ``chi_deg`` (low, high; None: every χ) stays at |χ| ≥ ``IN_PLANE_CHI_DEG``."""
    if chi_deg is None:
        return False
    low, high = sorted(float(value) for value in chi_deg)
    nearest = 0.0 if low <= 0.0 <= high else min(abs(low), abs(high))
    return nearest >= IN_PLANE_CHI_DEG


__all__ = ["CRITICAL_DEFAULT", "CRITICAL_DEG_PER_A", "DENSEST_CRITICAL_DEG_PER_A", "IN_PLANE_CHI_DEG",
           "REFRACTION_DEG_PER_A", "assumed_critical", "film_qz", "vacuum_qz", "common_critical_range",
           "highest_critical", "near_sample_plane", "refraction_matters", "refraction_shift"]
