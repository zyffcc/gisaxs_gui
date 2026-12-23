"""Rods or rings: whether the first in-plane reflection of an ordered GISAXS film continues up the frame at constant
q_y, as a Bragg rod (Physics and Methods 8.4).

A horizontal cut gives the q_y of a reflection only. Domains that stand on the substrate with every rotation about
its normal (a fibre texture: standing cylinders or lamellae) scatter into Bragg rods, lines of constant q_y; domains
of every orientation scatter into rings of constant |q|, and for them the spacing is 2π/|q|, not 2π/q_y. The first
reflection of the cut, at q₁ on a cut at q_z,cut, lies on both: the rod q_y = q₁ and the ring
|q| = Q = √(q₁² + q_z,cut²). In the film the ring appears four times (the distorted-wave Born approximation): with
q_z = K_f + K_i, and, through the wave reflected at the substrate, with q_z = K_f − K_i, K the normal wave-vector
components in the film. That second branch crosses q_y = q₁ again at K_f + K_i = 3 K_i and ends at K_f + K_i =
Q + 2 K_i. Above that, with a margin of two widths, no ring through the reflection reaches, and the rod alone can hold
intensity at |q_y| = q₁. Each row there (one q_z: the film's fringes and the transmission function along q_z do not
enter) and each side of the specular rod is fitted against |q_y| by least squares with a quadratic background, which
takes up the smooth scattering under the rod (the particles' form factor), and a Gaussian of the reflection's FWHM
at q₁; the error of its amplitude is scaled by the fit's reduced χ² when that exceeds 1. The amplitudes are averaged
with their weights. A rod is four standard errors or more above zero, two or more in at least two of three equal
parts of the q_z range (a spot is not a rod) and on each side of the specular rod that is measured (a streak on one
side is not a rod). Below two standard errors there is none — a ring, arcs, or the rod fading in the film's form
factor — when the frame there is bright enough to show it: the rod's contrast against the background under it
(amplitude over background) is below a quarter of that of the maximum on the cut itself, two standard errors
included; otherwise a rod too faint to see is not told from none.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from src.gimap.shared.rod_ring_text import (NO_REFERENCE, NOT_REACHED, ONE_PLACE, TOO_CLOSE, TOO_FAINT, TOO_FEW_ROWS,
                                            WEAK)

RODS, NOT_ROD, UNDETERMINED = "rods", "not_rod", "undetermined"
PRESENT_Z, ABSENT_Z, PART_Z = 4.0, 2.0, 2.0
"""Standard errors above zero of the average amplitude for a rod (``PART_Z`` in each part and on each side); below
``ABSENT_Z``, none."""
MARGIN = 2.0
"""Rows start this many widths (FWHM) above the top of the rings, q_z = Q + 2 K_i."""
SPAN, SPAN_MAX, SPAN_WIDTHS = 0.03, 0.06, 10.0
"""The q_z range of the rows (Å⁻¹): the larger of ``SPAN``, ``SPAN_WIDTHS`` widths and, for a film of known
thickness d, one period 2π/d of its fringes up to ``SPAN_MAX``, so that a fringe minimum of the rod does not fill it."""
HALF_REGION = 2.5
"""Half the |q_y| range fitted about q₁, in the reflection's FWHM."""
MIN_ROWS = 5
PARTS = 3
FAINT = 0.25
"""For no rod, its contrast (amplitude over the background under it) is below this share of the cut's maximum's."""


@dataclass(frozen=True)
class RodRing:
    verdict: str
    q1: float
    """|q_y| of the reflection on the cut (Å⁻¹)."""
    radius: float = math.nan
    """|q| of the ring through it, Q (Å⁻¹)."""
    qz_range: tuple[float, float] = (math.nan, math.nan)
    """q_z (Å⁻¹) of the rows looked at."""
    rod_z: float = math.nan
    """Standard errors above zero of the average rod amplitude."""
    parts_z: tuple = ()
    """The same in each of ``PARTS`` equal parts of ``qz_range``, from the bottom (NaN: no row there)."""
    sides_z: tuple = ()
    """The same on the side q_y < 0 and on the side q_y > 0 (NaN: too few rows there)."""
    contrast: tuple = (math.nan, math.nan)
    """The rod's amplitude over the background under it, and its standard error."""
    reference: float = math.nan
    """The same of the maximum on the cut (NaN: not given)."""
    rows: int = 0
    reason: str = ""
    reason_values: dict = field(default_factory=dict)

    @property
    def ring_spacing_nm(self) -> float:
        """2π/Q in nm: the spacing if the reflection is a ring."""
        return 2.0 * math.pi / self.radius / 10.0 if self.radius > 0 else math.nan

    def record(self) -> dict:
        return {"verdict": self.verdict, "q1_inv_A": self.q1, "ring_radius_inv_A": self.radius,
                "qz_range_inv_A": list(self.qz_range), "rod_z": self.rod_z, "parts_z": list(self.parts_z),
                "sides_z": list(self.sides_z), "contrast": list(self.contrast), "reference_contrast": self.reference,
                "rows": self.rows, "ring_spacing_nm": self.ring_spacing_nm,
                "reason": self.reason.format(**self.reason_values) if self.reason else "",
                "reason_template": self.reason, "reason_values": dict(self.reason_values)}


def _amplitude(q, value, centre, width, counts: bool) -> tuple[float, float, float]:
    """Amplitude of a Gaussian of FWHM ``width`` at ``centre`` above a quadratic background, its standard error (scaled
    by the reduced χ² when it exceeds 1) and the background at ``centre``; NaN when the range is not covered on both
    sides and at its middle."""
    t = (q - centre) / width
    inside = np.abs(t) <= HALF_REGION
    t, value = t[inside], value[inside]
    if np.count_nonzero(np.abs(t) <= 0.5) < 1 or np.count_nonzero(t < -1.0) < 2 or np.count_nonzero(t > 1.0) < 2:
        return math.nan, math.nan, math.nan
    design = np.column_stack([np.ones_like(t), t, t * t, np.exp(-4.0 * math.log(2.0) * t * t)])
    free = design.shape[0] - design.shape[1]
    if free < 3:
        return math.nan, math.nan, math.nan
    try:
        beta, *_ = np.linalg.lstsq(design, value, rcond=None)
        weight = 1.0 / np.maximum(design @ beta, 1.0) if counts else np.ones_like(value)  # Poisson: one reweighting
        normal = design.T @ (design * weight[:, None])
        beta = np.linalg.solve(normal, design.T @ (value * weight))
        residual = value - design @ beta
        reduced = float(np.sum(weight * residual * residual)) / free
        covariance = np.linalg.inv(normal) * (max(reduced, 1.0) if counts else reduced)
    except np.linalg.LinAlgError:
        return math.nan, math.nan, math.nan
    return float(beta[3]), math.sqrt(max(float(covariance[3, 3]), 0.0)), float(beta[0])


def _z(pairs) -> float:
    """Standard errors above zero of the weighted average of ``(amplitude, error)`` pairs; NaN without any."""
    if not pairs:
        return math.nan
    weights = np.array([1.0 / error ** 2 for _value, error in pairs])
    values = np.array([value for value, _error in pairs])
    return float(np.sum(weights * values) / math.sqrt(float(np.sum(weights))))


def _fits(image, usable, qy, qz, q1: float, width: float, counts: bool) -> list:
    """``(row, q_z, side, amplitude, error, background)`` of each row and side of ``usable`` that covers the
    reflection."""
    found = []
    for row in np.flatnonzero(usable.any(axis=1)):
        for side in (-1.0, 1.0):
            chosen = usable[row] & (np.sign(qy[row]) == side)
            if np.count_nonzero(chosen) < 8:
                continue
            value, error, level = _amplitude(np.abs(qy[row, chosen]), image[row, chosen], q1, width, counts)
            if math.isfinite(value) and math.isfinite(error) and error > 0:
                found.append((int(row), float(np.median(qz[row, chosen])), side, value, error, level))
    return found


def _contrast(found) -> tuple[float, float]:
    """The weighted average of amplitude over background, and its standard error; NaN without a positive background."""
    pairs = [(value / level, error / level) for _r, _h, _s, value, error, level in found if level > 0]
    if not pairs:
        return math.nan, math.nan
    weights = np.array([1.0 / error ** 2 for _value, error in pairs])
    mean = float(np.sum(weights * np.array([value for value, _error in pairs])) / np.sum(weights))
    return mean, 1.0 / math.sqrt(float(np.sum(weights)))


def reflection_contrast(image, valid, qy, rows: tuple[int, int], q1: float, width: float, *,
                        counts: bool = True) -> float:
    """The contrast (amplitude over the background under it) of the maximum at |q_y| = ``q1`` in the detector rows
    ``rows`` (start, stop) of the horizontal cut; NaN when it cannot be fitted there."""
    image, qy = np.asarray(image, dtype=np.float64), np.asarray(qy, dtype=np.float64)
    usable = np.zeros(image.shape, dtype=bool)
    start, stop = max(int(rows[0]), 0), min(int(math.ceil(rows[1])), image.shape[0])
    usable[start:stop] = True
    usable &= np.asarray(valid, dtype=bool) & np.isfinite(image) & np.isfinite(qy)
    usable &= np.abs(np.abs(qy) - q1) <= HALF_REGION * width
    return _contrast(_fits(image, usable, qy, qy, q1, width, counts))[0]


def film_qz(k: float, incidence_deg: float, critical_deg: float, alpha_f_deg, samples: int = 41) -> tuple[float, float]:
    """``(mean, half span)`` in Å⁻¹ of q′_z = K_i + K_f over a band of exit angles ``alpha_f_deg`` (low, high), with
    K_i = k(sin²α_i − sin²α_c)^½ and K_f = k(sin²α_f − sin²α_c)^½, 0 for α_f ≤ α_c where the exit wave runs along the
    surface (α_c = 0: the vacuum q_z). The band's rows weigh alike."""
    floor = math.sin(math.radians(max(critical_deg, 0.0))) ** 2
    incident = k * math.sqrt(max(math.sin(math.radians(incidence_deg)) ** 2 - floor, 0.0))
    angles = np.radians(np.linspace(min(alpha_f_deg), max(alpha_f_deg), samples))
    values = incident + k * np.sqrt(np.maximum(np.sin(angles) ** 2 - floor, 0.0))
    return float(np.mean(values)), 0.5 * float(np.max(values) - np.min(values))


def span_of(width: float, thickness_nm: Optional[float] = None) -> float:
    """The q_z range (Å⁻¹) of the rows for a reflection of FWHM ``width``, a film of ``thickness_nm`` if known."""
    period = 2.0 * math.pi / (10.0 * float(thickness_nm)) if thickness_nm and thickness_nm > 0 else 0.0
    return max(SPAN, SPAN_WIDTHS * float(width), min(SPAN_MAX, period))


def rod_or_ring(image, valid, qy, qz, q1: float, width: float, qz_cut: float, incident: float, *,
                counts: bool = True, thickness_nm: Optional[float] = None,
                reference: Optional[float] = None) -> RodRing:
    """Whether the reflection at |q_y| = ``q1`` of the horizontal cut at ``qz_cut`` (Å⁻¹) continues as a Bragg rod
    above the top of every ring through it, from the frame ``image`` with its ``valid`` pixels and their ``qy``,
    ``qz`` (Å⁻¹, as ``qz_cut``). ``width``: the reflection's FWHM along q_y; ``incident``: K_i, the incident beam's
    normal wave-vector component in the film (Å⁻¹; k sin α_i without refraction); ``counts``: the pixels hold counts
    (Poisson errors), else the fits' scatter is used; ``thickness_nm``: the film's, when known; ``reference``: the
    contrast of the maximum on the cut (``reflection_contrast``), without which a rod too faint to see counts as
    none."""
    q1, width, qz_cut, incident = float(q1), float(width), float(qz_cut), max(float(incident), 0.0)
    radius = math.hypot(q1, qz_cut)
    if not (q1 > 0 and width > 0 and math.isfinite(radius)) or q1 < (HALF_REGION + 1.0) * width:
        return RodRing(UNDETERMINED, q1, radius, reason=TOO_CLOSE, reason_values={"limit": f"{HALF_REGION + 1:g}"})
    start = radius + 2.0 * incident + MARGIN * width
    stop = start + span_of(width, thickness_nm)
    image = np.asarray(image, dtype=np.float64)
    qy, qz = np.asarray(qy, dtype=np.float64), np.asarray(qz, dtype=np.float64)
    usable = np.asarray(valid, dtype=bool) & np.isfinite(image) & np.isfinite(qy) & np.isfinite(qz)
    usable &= np.abs(np.abs(qy) - q1) <= HALF_REGION * width
    reach = float(np.max(qz[usable])) if usable.any() else math.nan
    usable &= (qz >= start) & (qz <= stop)
    found = _fits(image, usable, qy, qz, q1, width, counts)
    common = {"q1": q1, "radius": radius, "reference": math.nan if reference is None else float(reference)}
    where = {"qz": f"{start:.3g}"}
    if not found:
        reason = NOT_REACHED if not reach > start else TOO_FEW_ROWS
        return RodRing(UNDETERMINED, reason=reason, reason_values=where, **common)
    heights = [height for _row, height, *_rest in found]
    low, high = min(heights), max(heights)
    rows = len({row for row, *_rest in found})  # (detector rows: the two sides of a rolled sample differ in q_z)
    common.update(qz_range=(low, high), rows=rows)
    if rows < MIN_ROWS:
        return RodRing(UNDETERMINED, reason=TOO_FEW_ROWS, reason_values=where, **common)
    rod_z = _z([(value, error) for _r, _h, _s, value, error, _b in found])
    edges = np.linspace(low, high, PARTS + 1)
    part_of = [min(int(np.searchsorted(edges, height, side="right")) - 1, PARTS - 1) for _r, height, *_x in found]
    parts = tuple(_z([(item[3], item[4]) for item, place in zip(found, part_of) if place == part])
                  for part in range(PARTS))
    sides = tuple(_z([(v, e) for _r, v, e in chosen]) if len({r for r, _v, _e in chosen}) >= MIN_ROWS else math.nan
                  for chosen in ([(r, v, e) for r, _h, s, v, e, _b in found if s == side] for side in (-1.0, 1.0)))
    contrast = _contrast(found)
    common.update(rod_z=rod_z, parts_z=parts, sides_z=sides, contrast=contrast)
    if rod_z < ABSENT_Z:
        if not (reference is not None and math.isfinite(float(reference)) and float(reference) > 0):
            return RodRing(UNDETERMINED, reason=NO_REFERENCE, reason_values=where, **common)
        if not contrast[0] + 2.0 * contrast[1] < FAINT * float(reference):
            return RodRing(UNDETERMINED, reason=TOO_FAINT, reason_values=where, **common)
        return RodRing(NOT_ROD, **common)
    if rod_z < PRESENT_Z:
        return RodRing(UNDETERMINED, reason=WEAK, reason_values={**where, "z": f"{rod_z:.1f}"}, **common)
    spread = sum(1 for value in parts if value >= PART_Z) >= 2
    both = all(not math.isfinite(value) or value >= PART_Z for value in sides)
    if not (spread and both):
        return RodRing(UNDETERMINED, reason=ONE_PLACE, reason_values=where, **common)
    return RodRing(RODS, **common)


__all__ = ["ABSENT_Z", "FAINT", "NOT_ROD", "PRESENT_Z", "RODS", "RodRing", "UNDETERMINED", "film_qz",
           "reflection_contrast", "rod_or_ring", "span_of"]
