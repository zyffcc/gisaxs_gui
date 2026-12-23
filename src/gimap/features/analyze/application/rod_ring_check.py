"""Rods or rings on the frame shown: whether the first in-plane reflection of the horizontal cut continues as a Bragg
rod above the top of every ring through it (``domain/rod_ring``; Physics and Methods 8.4)."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..domain.gisaxs import gisaxs_maps
from ..domain.gisaxs_cuts import row_band_q
from ..domain.rod_ring import RodRing, reflection_contrast, rod_or_ring

GISAXS = "gisaxs"


def _cut_qz(analysis) -> tuple[float, float]:
    """``(q_z, K_i)`` in Å⁻¹: q_z at the middle of the horizontal cut's band and the incident beam's normal wave-vector
    component, in the frame's q_z. With the film's critical angle set, those in the film: K_i = k(sin²α_i − sin²α_c)^½
    and q_z = K_i + K_f at the band's middle exit angle (K_f = 0 below α_c, where the exit wave runs along the
    surface); otherwise the vacuum ones, K_i = k sin α_i."""
    geometry = analysis.geometry
    k = geometry.wavevector_inv_angstrom
    horizontal = analysis.reduction.curve("horizontal")
    region = dict(horizontal.region or {}) if horizontal is not None else {}
    if region.get("rows") and not (region.get("qz_edges") and region.get("alpha_f_edges_deg")):
        region = {**row_band_q(geometry, *map(float, region["rows"])), **region}
    if geometry.refraction:
        floor = math.sin(geometry.critical_rad) ** 2
        incident = k * math.sqrt(max(math.sin(geometry.incidence_rad) ** 2 - floor, 0.0))
        angles = [float(value) for value in region.get("alpha_f_edges_deg") or () if math.isfinite(float(value))]
        if angles:
            exit_angle = math.radians(0.5 * (min(angles) + max(angles)))
            return incident + k * math.sqrt(max(math.sin(exit_angle) ** 2 - floor, 0.0)), incident
    else:
        incident = k * math.sin(geometry.incidence_rad)
    values = [float(value) for value in region.get("qz_edges") or () if math.isfinite(float(value))]
    return (0.5 * (min(values) + max(values)) if values else math.nan), incident


def _cut_rows(analysis) -> Optional[tuple[float, float]]:
    """The detector rows (start, stop) of the horizontal cut's band; None when the frame does not say."""
    horizontal = analysis.reduction.curve("horizontal")
    region = dict(horizontal.region or {}) if horizontal is not None else {}
    rows = region.get("rows") or (getattr(analysis.reduction, "markers", None) or {}).get("horizontal_band")
    if not rows or len(rows) != 2:
        return None
    start, stop = sorted(float(value) for value in rows)
    return (start, stop) if stop > start else None


def _cut_exit_deg(analysis) -> Optional[float]:
    """The exit angle (°) at the middle of the horizontal cut's band; None when the frame does not say."""
    horizontal = analysis.reduction.curve("horizontal")
    region = dict(horizontal.region or {}) if horizontal is not None else {}
    if region.get("rows") and not region.get("alpha_f_edges_deg"):
        region = {**row_band_q(analysis.geometry, *map(float, region["rows"])), **region}
    angles = [float(value) for value in region.get("alpha_f_edges_deg") or () if math.isfinite(float(value))]
    middle = 0.5 * (min(angles) + max(angles)) if angles else math.nan
    return middle if middle > 0 else None


def rod_ring_of(analysis, q1: float, width: float, thickness_nm: Optional[float] = None) -> dict:
    """The record of ``rod_or_ring`` for the reflection at |q_y| = ``q1`` (FWHM ``width``, Å⁻¹) of the frame's
    horizontal cut (``thickness_nm``: the film's, when known); ``{}`` without a GISAXS frame and geometry."""
    reduction, geometry = getattr(analysis, "reduction", None), getattr(analysis, "geometry", None)
    if reduction is None or reduction.kind != GISAXS or geometry is None:
        return {}
    qz_cut, incident = _cut_qz(analysis)
    if not math.isfinite(qz_cut):
        return {}
    if getattr(analysis, "data", None) is None or getattr(analysis, "valid", None) is None:
        return {}  # (a stand-in without the frame's pixels)
    data = np.asarray(analysis.data, dtype=np.float64)
    maps = gisaxs_maps(data.shape, geometry)
    measured_pixels = np.asarray(analysis.valid, dtype=bool)
    valid = measured_pixels & maps.above_horizon
    measured = data[valid]
    counts = bool(measured.size) and float(np.min(measured)) >= 0 and bool(np.all(measured == np.round(measured)))
    rows = _cut_rows(analysis)  # (the cut's own rows, below the film's α_c too: q_y does not refract)
    reference = (reflection_contrast(data, measured_pixels, maps.qy, rows, q1, width, counts=counts)
                 if rows is not None else None)
    found: RodRing = rod_or_ring(data, valid, maps.qy, maps.qz, q1, width, qz_cut, incident, counts=counts,
                                 thickness_nm=thickness_nm, reference=reference)
    record = {**found.record(), "qz_cut_inv_A": qz_cut, "incident_inv_A": incident,
              "vacuum_qz": not geometry.refraction}
    if not geometry.refraction:  # 2π/|q| for a film α_c from 0 to the cut's exit angle (at the Yoneda band, α_c)
        upper = _cut_exit_deg(analysis)  # (a cut at or above α_i: no range, the vacuum value)
        if upper is not None and upper < float(geometry.incidence_deg):
            k = geometry.wavevector_inv_angstrom
            inside = math.sin(geometry.incidence_rad) ** 2 - math.sin(math.radians(upper)) ** 2
            film = math.hypot(float(q1), k * math.sqrt(max(inside, 0.0)))
            record.update(ring_spacing_range_nm=[found.ring_spacing_nm, 2.0 * math.pi / film / 10.0],
                          critical_upper_deg=upper)
    return record


__all__ = ["rod_ring_of"]
