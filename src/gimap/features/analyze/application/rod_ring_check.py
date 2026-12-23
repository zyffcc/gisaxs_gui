"""Rods or rings on the frame shown: whether the first in-plane reflection of the horizontal cut continues as a Bragg
rod above the top of every ring through it (``domain/rod_ring``; Physics and Methods 8.4)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from ..domain.gisaxs import gisaxs_maps
from ..domain.gisaxs_cuts import row_band_q
from src.gimap.shared.cut_spacing import first_reflection, ring_q1, ring_structure, ring_structure_fitted
from src.gimap.shared.mesophase import Structure
from src.gimap.shared.refraction_notes import highest_critical

from ..domain.rod_ring import RodRing, film_qz, reflection_contrast, rod_or_ring

GISAXS = "gisaxs"


def _band(analysis) -> dict:
    """The horizontal cut's region, with the q_z and exit angles of its rows' edges filled in from its rows."""
    horizontal = analysis.reduction.curve("horizontal")
    region = dict(horizontal.region or {}) if horizontal is not None else {}
    if region.get("rows") and not (region.get("qz_edges") and region.get("alpha_f_edges_deg")):
        region = {**row_band_q(analysis.geometry, *map(float, region["rows"])), **region}
    return region


def _exit_angles(region: dict) -> list[float]:
    return [float(value) for value in region.get("alpha_f_edges_deg") or () if math.isfinite(float(value))]


def _cut_qz(analysis, critical_deg: Optional[float] = None) -> tuple[float, float, float]:
    """``(q_z, K_i, half span)`` in Å⁻¹: q_z of the horizontal cut's band, averaged over its rows, the incident beam's
    normal wave-vector component, and half the band's spread of q_z. With the film's critical angle (set, or
    ``critical_deg``), those in the film: K_i = k(sin²α_i − sin²α_c)^½ and q_z = K_i + K_f (K_f = 0 below α_c, where
    the exit wave runs along the surface, ``film_qz``); otherwise the vacuum ones, K_i = k sin α_i."""
    geometry = analysis.geometry
    k = geometry.wavevector_inv_angstrom
    region = _band(analysis)
    critical = float(critical_deg if critical_deg is not None
                     else (geometry.critical_angle_deg if geometry.refraction else 0.0))
    floor = math.sin(math.radians(critical)) ** 2
    incident = k * math.sqrt(max(math.sin(geometry.incidence_rad) ** 2 - floor, 0.0))
    angles = _exit_angles(region)
    if angles:
        mean, half = film_qz(k, float(geometry.incidence_deg), critical, angles)
        return mean, incident, half
    values = [float(value) for value in region.get("qz_edges") or () if math.isfinite(float(value))]
    if not values or critical > 0:
        return math.nan, incident, math.nan
    return 0.5 * (min(values) + max(values)), incident, 0.5 * (max(values) - min(values))


def _cut_rows(analysis) -> Optional[tuple[float, float]]:
    """The detector rows (start, stop) of the horizontal cut's band; None when the frame does not say."""
    horizontal = analysis.reduction.curve("horizontal")
    region = dict(horizontal.region or {}) if horizontal is not None else {}
    rows = region.get("rows") or (getattr(analysis.reduction, "markers", None) or {}).get("horizontal_band")
    if not rows or len(rows) != 2:
        return None
    start, stop = sorted(float(value) for value in rows)
    return (start, stop) if stop > start else None


def _cut_exit_deg(analysis, where: str = "middle") -> Optional[float]:
    """The exit angle (°) at the middle (``where``: or the ``top``, or the ``bottom``) of the horizontal cut's band;
    None when the frame does not say."""
    angles = _exit_angles(_band(analysis))
    if not angles:
        return None
    angle = {"top": max(angles), "bottom": min(angles)}.get(where, 0.5 * (min(angles) + max(angles)))
    return angle if angle > 0 else None


def _incident(geometry, critical_deg: float) -> float:
    """K_i = k(sin²α_i − sin²α_c)^½ (Å⁻¹)."""
    floor = math.sin(math.radians(max(critical_deg, 0.0))) ** 2
    return geometry.wavevector_inv_angstrom * math.sqrt(max(math.sin(geometry.incidence_rad) ** 2 - floor, 0.0))


def rod_ring_of(analysis, q1: float, width: float, thickness_nm: Optional[float] = None, q1_err: float = 0.0) -> dict:
    """The record of ``rod_or_ring`` for the reflection at |q_y| = ``q1`` (FWHM ``width``, standard error ``q1_err``,
    Å⁻¹) of the frame's horizontal cut (``thickness_nm``: the film's, when known); ``{}`` without a GISAXS frame and
    geometry."""
    reduction, geometry = getattr(analysis, "reduction", None), getattr(analysis, "geometry", None)
    if reduction is None or reduction.kind != GISAXS or geometry is None:
        return {}
    if geometry.refraction and float(geometry.critical_angle_deg) >= float(geometry.incidence_deg):
        analysis = _InVacuum(analysis)  # (no beam would enter such a film: the rings are looked above in vacuum)
        geometry = analysis.geometry
    qz_cut, incident, half_span = _cut_qz(analysis)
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
              "qz_cut_half_span_inv_A": half_span, "vacuum_qz": not geometry.refraction}
    if record.get("qz_range_inv_A"):  # (at the three digits every text gives: a record rounded again reads the same)
        record["qz_range_inv_A"] = [float(f"{float(value):.3g}") for value in record["qz_range_inv_A"]]
    radius = math.hypot(float(q1), qz_cut)  # (q_y and the band's spread of q_z move |q| by q_y/|q| and q_z/|q|)
    spread = math.hypot(float(q1) * float(q1_err or 0.0), qz_cut * half_span)
    record["ring_spacing_err_nm"] = found.ring_spacing_nm * spread / radius ** 2
    if not geometry.refraction:  # 2π/|q| for a film α_c from 0 to the top of the cut's band (at the Yoneda band, α_c)
        upper = _cut_exit_deg(analysis, "top")  # (a cut at or above α_i: no range, the vacuum value)
        if upper is not None:  # (no film's α_c is larger than the densest material's)
            upper = min(upper, highest_critical(float(geometry.wavelength_angstrom)))
        if upper is not None and upper < float(geometry.incidence_deg):
            film = math.hypot(float(q1), _cut_qz(analysis, upper)[0])
            record.update(ring_spacing_range_nm=[found.ring_spacing_nm, 2.0 * math.pi / film / 10.0],
                          critical_upper_deg=upper)
    return record


class _InVacuum:
    """A frame seen without refraction: for a film's α_c at or above α_i, which no incident beam would enter."""

    def __init__(self, analysis) -> None:
        self._analysis = analysis
        self.geometry = analysis.geometry.with_critical_angle(0.0)

    def __getattr__(self, name):
        return getattr(self._analysis, name)


CRITICAL_STEP_DEG = 0.01
"""The change of the film's αc for which the change of the rings' d is given."""


@dataclass(frozen=True)
class RingLattice:
    """The maxima of the horizontal cut indexed as rings of one structure in |q| = (q_y² + q′_z²)^½."""

    structure: Structure
    """Its q₁ and error in |q|; the error joins that of the positions and half the band's spread of q′_z."""
    critical_deg: float
    """The film's αc the |q| were taken at."""
    tentative: bool
    """True when that αc is not the film's own but the cut's exit angle (the film's critical angle not set)."""
    qz: float
    qz_half_span: float
    shift_nm: float
    """How much d₁ changes when αc is ``CRITICAL_STEP_DEG`` higher."""
    critical_set_deg: float = math.nan
    """The film's αc set when the maxima index no lattice at it (then they are suggested at the cut's exit angle)."""
    incident_only: bool = False
    """q′_z = K_i alone (a cut on the film's Yoneda band), not K_i + K_f averaged over the cut's rows."""
    fitted: bool = False
    """q′_z fitted with the maxima (``ring_structure_fitted``): neither α_i nor α_c enters Q₁; ``critical_deg`` is
    then the αc the rings are drawn at (the film's set, else the band's exit angle) and ``qz_half_span`` the
    standard error of q′_z."""
    drawn_from_band: bool = False
    """With q′_z fitted: ``critical_deg`` is the band's exit angle (the film's α_c not set below α_i)."""

    def record(self) -> dict:
        record = {**self.structure.record(), "also": [list(pair) for pair in self.structure.also],
                  "critical_deg": self.critical_deg, "tentative": self.tentative,
                  "qz_cut_inv_A": self.qz, "qz_cut_half_span_inv_A": self.qz_half_span,
                  "d1_shift_per_0.01deg_critical_nm": self.shift_nm if math.isfinite(self.shift_nm) else None}
        if math.isfinite(self.critical_set_deg):
            record["critical_set_deg"] = self.critical_set_deg
        record["qz_cut"] = "fitted" if self.fitted else "K_i" if self.incident_only else "K_i + K_f"
        if self.fitted:
            record["critical_from"] = "band" if self.drawn_from_band else "film"
        return record


def ring_lattice(analysis, found, record: dict, incidence_error_deg: float = 0.0) -> Optional[RingLattice]:
    """Rings of an ordered structure: when no rod continues above the rings through the cut's maximum (``record``
    of ``rod_ring_of``) and its maxima name no structure in q_y, their ratios in |q| (Physics and Methods 8.4). With
    the film's critical angle set they are taken in the film at it (``_rings_at``); without it, or when they index
    no lattice at the αc set or that αc is not below α_i, they are only suggested at α_c = the exit angle of the
    middle of the cut's band (``_suggested``), with the αc set in the record. Before both, on four maxima or more,
    with q′_z fitted (``_fitted``; ``incidence_error_deg``: the standard error of an α_i measured on the frame).
    None when they name none."""
    if not record or record.get("verdict") != "not_rod" or found is None or found.structure is not None:
        return None
    fitted = _fitted(analysis, found, incidence_error_deg)
    if fitted is not None:
        return fitted
    geometry = analysis.geometry
    if not geometry.refraction:
        return _suggested(analysis, found)
    critical = float(geometry.critical_angle_deg)
    rings = _rings_at(analysis, found, critical) if 0.0 < critical < float(geometry.incidence_deg) else None
    if rings is not None:
        return rings
    suggested = _suggested(analysis, found)
    return replace(suggested, critical_set_deg=critical) if suggested is not None else None


FITTED_INCIDENCE_DEG = 0.015
"""The least error of α_i the bracket of a fitted q′_z allows for (twice that of an α_i measured on the frame)."""


def _fitted(analysis, found, incidence_error_deg: float) -> Optional[RingLattice]:
    """Rings with q′_z fitted (``ring_structure_fitted``) on a cut on the film's Yoneda band below α_i, q′_z within
    the K_i that α_i ± δ allows (δ = max(2σ(α_i), ``FITTED_INCIDENCE_DEG``)): from α_c at the band, whose
    θ_Y = α_i + α_f stays with its pixel row, to K_i = k sin(α_i + δ) at α_c = 0. They are drawn at the film's α_c
    set, else at the band's exit angle."""
    geometry = analysis.geometry
    middle = _cut_exit_deg(analysis)
    low, high = _cut_exit_deg(analysis, "bottom"), _cut_exit_deg(analysis, "top")
    incidence = float(geometry.incidence_deg)
    if (middle is None or high is None or high >= incidence or not _on_yoneda(analysis, low or 0.0, high)
            or middle > highest_critical(float(geometry.wavelength_angstrom))):
        return None
    k, delta = geometry.wavevector_inv_angstrom, max(2.0 * float(incidence_error_deg or 0.0), FITTED_INCIDENCE_DEG)
    least, band = math.radians(incidence - delta), math.radians(incidence + middle)
    lower = k * math.sqrt(max(math.sin(least) ** 2 - math.sin(band - least) ** 2, 0.0))
    upper = k * math.sin(math.radians(incidence + delta))
    rings = ring_structure_fitted(found, lower, upper)
    if rings is None:
        return None
    critical = float(geometry.critical_angle_deg) if geometry.refraction else 0.0
    from_band = not 0.0 < critical < incidence
    return RingLattice(rings.structure, float(middle) if from_band else critical, False, rings.qz, rings.qz_err,
                       math.nan, incident_only=True, fitted=True, drawn_from_band=from_band)


def seen_rings(analysis, found, record: dict) -> Optional[tuple[tuple[float, ...], float]]:
    """The |q| of the cut's maxima, sorted, and the α_c their q′_z was taken at (as ``ring_lattice`` takes it), when
    no rod continues above the rings but the maxima index no lattice: the rings seen still cross the vertical cut.
    None without such rings."""
    if not record or record.get("verdict") != "not_rod" or found is None or found.structure is not None:
        return None
    geometry = analysis.geometry
    critical = float(geometry.critical_angle_deg) if geometry.refraction else 0.0
    taken = _film_qz(analysis, critical)[:3] if 0.0 < critical < float(geometry.incidence_deg) else None
    if taken is None:
        critical, taken = _cut_exit_deg(analysis), _band_qz(analysis)
    if taken is None or not math.isfinite(taken[0]):
        return None
    first = first_reflection(found)
    if first is None:
        return None
    low = max(float(found.q_min), first[0] - 0.5 * max(first[1], float(found.step or 0.0)))  # (from the first on)
    radii = sorted(math.hypot(abs(float(peak.q)), taken[0]) for peak in found.peaks if abs(peak.q) >= low)
    return (tuple(radii), float(critical)) if len(radii) >= 2 else None


def _rings_at(analysis, found, critical: float) -> Optional[RingLattice]:
    """The rings at the film's α_c set (``_film_qz``)."""
    qz, half, at, incident_only = _film_qz(analysis, critical)
    rings = _indexed(analysis, found, qz, half, critical, False, at)
    return replace(rings, incident_only=incident_only) if rings is not None else None


def _film_qz(analysis, critical: float):
    """``(q′_z, error, q′_z at an α_c, K_i alone)`` of the cut at the film's α_c set: K_i + K_f averaged over the
    band's rows, with half their spread as the error; when the cut lies on the frame's Yoneda band and that α_c within
    or above its rows, K_i alone, since the band's maximum, at α_c where K_f = 0, makes the maxima (the spread of K_f
    over the rows stays in the error)."""
    geometry = analysis.geometry
    qz, _incident_film, half = _cut_qz(analysis, critical)

    def at(angle):
        return _cut_qz(analysis, angle)[0]
    low, high = _cut_exit_deg(analysis, "bottom") or 0.0, _cut_exit_deg(analysis, "top")
    if high is not None and critical >= low - YONEDA_REACH_DEG and _on_yoneda(analysis, low, high):
        def incident(angle):
            return _incident(geometry, angle)
        return incident(critical), half, incident, True
    return qz, half, at, False


def _suggested(analysis, found) -> Optional[RingLattice]:
    """The rings at α_c = the exit angle of the middle of the cut's band (``_band_qz``)."""
    taken = _band_qz(analysis)
    if taken is None:
        return None
    qz, half, at = taken
    rings = _indexed(analysis, found, qz, half, _cut_exit_deg(analysis), True, at)
    return replace(rings, incident_only=True) if rings is not None else None


def _band_qz(analysis):
    """``(q′_z, error, q′_z at an α_c)`` at α_c = the exit angle of the middle of the cut's band (a cut on the film's
    Yoneda band, below α_i and the densest material's α_c), where the film's Yoneda band puts it; absorption puts the
    band a little below α_c, so K_f = 0 over the band and q′_z = K_i. The error joins the spread of K_f at that α_c
    and of K_i over the band. None for a cut elsewhere."""
    geometry = analysis.geometry
    critical = _cut_exit_deg(analysis)
    low, high = _cut_exit_deg(analysis, "bottom"), _cut_exit_deg(analysis, "top")
    if (critical is None or high is None or high >= float(geometry.incidence_deg)
            or not _on_yoneda(analysis, low or 0.0, high)
            or critical > highest_critical(float(geometry.wavelength_angstrom))):
        return None
    half = math.hypot(_cut_qz(analysis, critical)[2],
                      0.5 * (_incident(geometry, low or 0.0) - _incident(geometry, high)))

    def at(angle):
        return _incident(geometry, angle)
    return _incident(geometry, critical), half, at


def _indexed(analysis, found, qz: float, half: float, critical: float, tentative: bool, at) -> Optional[RingLattice]:
    """The lattice the maxima index at q′_z = ``qz`` ± ``half``, its q₁ error joined with that of the band, and the
    change of d₁ for an α_c ``CRITICAL_STEP_DEG`` higher (``at``: q′_z at an α_c); None when they index none."""
    incidence = float(analysis.geometry.incidence_deg)
    lattice = ring_structure(found, qz) if math.isfinite(qz) else None
    if lattice is None:
        return None
    band = 0.5 * abs(ring_q1(lattice, qz, qz + half) - ring_q1(lattice, qz, max(qz - half, 0.0)))
    lattice = replace(lattice, q1_err=math.hypot(lattice.q1_err, band))
    step = CRITICAL_STEP_DEG if critical + CRITICAL_STEP_DEG < incidence else -min(CRITICAL_STEP_DEG, critical)
    shifted = ring_q1(lattice, qz, at(critical + step)) if step else math.nan  # (down, at most to α_c = 0)
    shift = (2.0 * math.pi / shifted - lattice.d1) / 10.0 * (CRITICAL_STEP_DEG / step) if shifted > 0 else math.nan
    return RingLattice(lattice, critical, tentative, qz, half, shift)


YONEDA_REACH_DEG = 0.005
"""The cut lies on the frame's Yoneda band when the band's exit angle is within this of the cut's rows."""


def _on_yoneda(analysis, low: float, high: float) -> bool:
    """Whether the frame's Yoneda band (its brightest diffuse row) lies within the cut's exit angles ``low``–``high``:
    only then is the film's α_c the exit angle of the cut."""
    estimate = (getattr(analysis.reduction, "markers", None) or {}).get("yoneda")
    angle = getattr(estimate, "alpha_f_deg", None)
    return angle is not None and low - YONEDA_REACH_DEG <= float(angle) <= high + YONEDA_REACH_DEG


__all__ = ["CRITICAL_STEP_DEG", "RingLattice", "ring_lattice", "rod_ring_of", "seen_rings"]
