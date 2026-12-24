"""Analyze ▸ Lattice: where the reflections of an ordered mesophase in a GISAXS film appear (Physics and Methods 8.9).

The lattice (``domain/mesophase_lattice``) gives each reflection's q_∥ and q_z inside the film. Each spot and Bragg
sheet is seen in two DWBA channels (``crystal.fibre``): T, scattered from the incident wave, and R, scattered from
the wave the substrate reflected, which leaves higher by about 2 k_z,i. Both are refracted at the film surface with
the film's critical angle: the one given here, else that of Mask & corrections ▸ Refraction in the film, else none.
A Bragg rod is a line along q_z and has no channels. Domains of every orientation give each reflection as a ring of
radius |q| in the film, (q_∥, q_z) = |q| (cos θ, sin θ); T sees the part with q_z ≥ k_z,i, R the part with
q_z ≥ −k_z,i, so for |q| < k_z,i only R is seen, as a closed loop. The positions are drawn on the detector image and on
the q_y–q_z map; the intensities, which depend on the particles' form factor, are not computed."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from src.gimap.shared.cut_spacing import cut_spacing
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.q_inverse import exit_sine_of_qz, positions_of_q, q_of_positions

from ..domain.crystal import REFLECTED, TRANSMITTED, exit_sine, incident_kz, observed_qz
from ..domain.mesophase_lattice import (BCC_110, BY_KEY, CYLINDERS_STANDING, LAMELLAE_STANDING, RING, RINGS, ROD,
                                        SHEET, SPOT, Feature, lattice_features, lattice_length)
from .indexing import detector_positions, map_critical_angle, q_y_of

LINE_POINTS = 241
"""Points along a drawn rod or sheet."""
RING_POINTS = 721
"""Points around a drawn ring (every half degree)."""
Q_MARGIN = 1.5
"""Reflections are listed up to this × the largest |q| of the map (refraction moves them)."""
CUT_REACH = 0.05
"""A spot counts as inside the vertical cut within this × q₁ of its q_y range: about the half-width of a spot of a film
of ten or more periods, less than half the gap between neighbouring columns of spots."""
NO_GEOMETRY = "Open a GISAXS frame with a geometry first."
NO_INCIDENCE = "The T and R positions need αi: enter αi first."
POSITIONS_ONLY = ("Positions only: the intensities depend on the particles' form factor and are not computed; a "
                  "reflection can be missing where the form factor has a minimum.")
VACUUM = ("αc = 0 (vacuum): give the film's αc here, or tick Mask & corrections ▸ Refraction in the film, to include "
          "refraction.")
NONE_ON_FRAME = "None of these reflections lies on the frame: check d₁ (in nm) and the structure."
FROM_CUT = ("Set from the horizontal cut of this frame, taking the standing orientation (compare the rods with the "
            "image): {structure}, d₁ = 2π/q₁ = {d} nm.")
FROM_CUT_MAXIMUM = ("The horizontal cut of this frame names no structure: d₁ = 2π/q* = {d} nm from its maximum. "
                    "Choose the structure: its reflections are then drawn on the image and the cuts.")
STANDING = {"hexagonal": CYLINDERS_STANDING, "lamellae": LAMELLAE_STANDING}
"""The structures an in-plane (horizontal) cut names alone, as they stand on the substrate: the cut holds the
reflections normal to it. Cubic reflections in that cut depend on the plane parallel to the substrate, which the cut
does not tell."""
FROM_RINGS = ("Set from the rings indexed on this frame (Results ▸ Rod or ring): {structure}, d₁ = {d} nm, with the "
              "film's αc = {critical}°.")
FROM_RINGS_TENTATIVE = ("Set from the rings suggested on this frame: {structure}, d₁ = {d} nm, taking αc = {critical}° "
                        "(the film's critical angle is not set): compare the drawn rings with the image.")
FROM_RINGS_TENTATIVE_SET = ("Set from the rings suggested on this frame: {structure}, d₁ = {d} nm, taking αc = "
                            "{critical}°, at which they index (not the film's αc of {set}°): compare the drawn rings "
                            "with the image.")
FROM_RINGS_FITTED = ("Set from the rings indexed on this frame (Results ▸ Rod or ring): {structure}, d₁ = {d} nm "
                     "(independent of αi and αc); drawn at the film's αc = {critical}°. Rings drawn away from those "
                     "in the image point to an αi or αc that is off.")
FROM_RINGS_FITTED_BAND = ("Set from the rings indexed on this frame (Results ▸ Rod or ring): {structure}, d₁ = {d} nm "
                          "(independent of αi and αc); drawn at αc = {critical}°, the exit angle of the cut's "
                          "band (the film's critical angle is not set). Rings drawn away from those in the image "
                          "point to an αi or αc that is off.")
RINGS_TABLE = ("Each reflection is a ring of radius |q| in the film, T solid and R dashed; the table gives the top of "
               "each ring (q∥ = 0, qz in the film = |q|).")
NO_CHANNEL = "Tick T or R to draw the reflections."
EVANESCENT = ("αi ≤ αc of the film: the incident wave does not enter the film (evanescent), and T and R coincide.")
CRITICAL_GIVEN, CRITICAL_ANALYZE, CRITICAL_NONE = "given here", "Mask & corrections ▸ Refraction in the film", "none"


@dataclass(frozen=True)
class LatticeSetup:
    """The structure, its first spacing d₁ (nm), the spacing normal to the substrate over that in the plane, the
    channels drawn and the film's αc (0: Analyze's)."""

    structure: str = BCC_110
    d1_nm: float = 20.0
    vertical_scale: float = 1.0
    transmitted: bool = True
    reflected: bool = True
    critical_angle_deg: float = 0.0

    def channels(self) -> tuple[str, ...]:
        return tuple(channel for channel, shown in ((TRANSMITTED, self.transmitted), (REFLECTED, self.reflected))
                     if shown)


@dataclass(frozen=True)
class LatticeSpot:
    feature: int
    channel: str
    q_parallel: float
    """Signed: the side of the beam."""
    qz: float
    """On the map."""
    qy: float
    x_px: float
    y_px: float
    wedge: float = 0.0
    """How far the spot lies inside the missing wedge (Å⁻¹; 0 outside): k |cos α_f − cos α_i| − q_∥, 8 × 10⁻⁴ Å⁻¹
    at α_f = 1° (λ = 1 Å, α_i = 0.4°) and growing as α_f². Such a spot is drawn at q_y = 0 and listed: the width of
    a spot bridges a narrow wedge, and its tooltip gives the number to compare."""


@dataclass(frozen=True)
class LatticeLine:
    feature: int
    channel: str
    """``""`` for a rod."""
    qy: np.ndarray
    qz: np.ndarray
    x_px: np.ndarray
    y_px: np.ndarray


@dataclass(frozen=True)
class LatticeRow:
    """A reflection as the table lists it: q_∥ and q_z inside the film, and where T and R fall on the map (q_z, Å⁻¹)
    and in exit angle (°); NaN where a channel is not seen or does not apply."""

    label: str
    kind: str
    q_parallel: float
    qz: float
    qz_t: float = math.nan
    qz_r: float = math.nan
    alpha_t: float = math.nan
    alpha_r: float = math.nan


@dataclass(frozen=True)
class LatticeOverlay:
    setup: LatticeSetup
    features: tuple[Feature, ...] = ()
    spots: tuple[LatticeSpot, ...] = ()
    lines: tuple[LatticeLine, ...] = ()
    rows: tuple[LatticeRow, ...] = ()
    a_nm: float = math.nan
    critical_deg: float = 0.0
    critical_source: str = CRITICAL_NONE
    incidence_deg: float = 0.0
    notes: tuple[str, ...] = ()
    reason: str = ""
    """Why nothing is drawn (``""`` when the overlay is drawn)."""
    extra: dict = field(default_factory=dict)

    def record(self) -> dict:
        """What the analysis record keeps of the overlay."""
        setup = self.setup
        return {
            "structure": setup.structure, "structure_name": BY_KEY[setup.structure].name, "d1_nm": setup.d1_nm,
            "lattice_length_nm": self.a_nm, "lattice_length_is": BY_KEY[setup.structure].lattice.length,
            "vertical_scale": setup.vertical_scale if BY_KEY[setup.structure].scaled else None,
            "channels": list(setup.channels()), "film_critical_angle_deg": self.critical_deg,
            "film_critical_angle_from": self.critical_source, "incidence_deg": self.incidence_deg,
            "positions_only": True,
        }


def _film_critical(setup: LatticeSetup, geometry: DetectorGeometry) -> tuple[float, str]:
    if setup.critical_angle_deg > 0:
        return float(setup.critical_angle_deg), CRITICAL_GIVEN
    critical = map_critical_angle(geometry)
    return (critical, CRITICAL_ANALYZE) if critical > 0 else (0.0, CRITICAL_NONE)


def _spot_q_y(geometry: DetectorGeometry, q_parallel: float, qz: float) -> float:
    """q_y of a spot, or 0 for one inside the missing wedge (above the horizon): the nearest point the detector
    reaches, 2θ_f = 0, at most the wedge's width (about 10⁻³ Å⁻¹) from it."""
    qy = float(q_y_of(geometry, np.array([q_parallel]), np.array([qz]))[0])
    if math.isnan(qy) and math.isfinite(float(exit_sine_of_qz(geometry, np.array([qz]))[0])):
        return 0.0
    return qy


def _exit_deg(sine) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        return np.degrees(np.arcsin(np.clip(np.asarray(sine, dtype=float), -1.0, 1.0)))


def _ring_angles(radius: float, k_in: float, channel: str) -> np.ndarray:
    """The angles θ at which a ring of ``radius`` is drawn in ``channel``: every half degree, and the two ends of the
    branch, where k_z,f = 0 (q_z = k_z,i in T, −k_z,i in R), just inside it, so that it reaches the Yoneda line."""
    theta = np.linspace(0.0, 2.0 * math.pi, RING_POINTS)
    if not 0.0 < k_in < radius:
        return theta
    end, inside = math.asin(k_in / radius), 1e-6  # (k_z,f ≈ 10⁻⁸ Å⁻¹: inverted on the map without rounding)
    ends = ((end + inside, math.pi - end - inside) if channel == TRANSMITTED
            else (math.pi + end - inside, 2.0 * math.pi - end + inside))
    return np.sort(np.concatenate([theta, ends]))


def lattice_overlay(setup: LatticeSetup, geometry: Optional[DetectorGeometry],
                    map_range: Optional[tuple[tuple[float, float], tuple[float, float]]]) -> LatticeOverlay:
    """The reflections of ``setup`` on a GISAXS frame of ``geometry`` whose q map spans ``map_range``
    (``((qy_min, qy_max), (qz_min, qz_max))``, Å⁻¹). ValueError for a spacing or scale that is not positive."""
    if setup.structure not in BY_KEY:
        raise ValueError(f"Unknown structure {setup.structure!r}.")
    d1_A = float(setup.d1_nm) * 10.0
    a_nm = lattice_length(setup.structure, d1_A) / 10.0
    if geometry is None or map_range is None:
        return LatticeOverlay(setup, a_nm=a_nm, reason=NO_GEOMETRY)
    if not geometry.incidence_deg > 0:
        return LatticeOverlay(setup, a_nm=a_nm, reason=NO_INCIDENCE)
    (qy0, qy1), (qz0, qz1) = (sorted(map(float, pair)) for pair in map_range)
    widest = max(abs(qy0), abs(qy1))
    q_max = Q_MARGIN * math.hypot(widest, max(abs(qz0), abs(qz1)))
    critical, source = _film_critical(setup, geometry)
    k, incidence = geometry.wavevector_inv_angstrom, float(geometry.incidence_deg)
    k_in = incident_kz(k, incidence, critical)  # spots below −k_z,i leave in neither channel
    features = lattice_features(setup.structure, d1_A, q_max=q_max, vertical_scale=setup.vertical_scale,
                                qz_min=-k_in)
    if not setup.channels() and any(feature.kind != ROD for feature in features):
        return LatticeOverlay(setup, features, a_nm=a_nm, critical_deg=critical, critical_source=source,
                              incidence_deg=incidence, reason=NO_CHANNEL)
    map_critical = map_critical_angle(geometry)
    notes = [POSITIONS_ONLY, *([RINGS_TABLE] if any(feature.kind == RING for feature in features) else [])]
    if critical <= 0:
        notes.append(VACUUM)
    elif incidence <= critical:
        notes.append(EVANESCENT)

    def shown(qz: np.ndarray, channel: str) -> tuple[np.ndarray, np.ndarray]:
        """The map q_z and the vacuum exit sine of true ``qz`` in ``channel``."""
        return (observed_qz(qz, k, incidence, critical, map_critical, channel),
                exit_sine(qz, k, incidence, critical, channel))

    spots, lines, rows = [], [], []
    for index, feature in enumerate(features):
        if feature.kind == RING:  # (the top of the ring in the table; every point of it in each channel drawn)
            values = {}
            for channel in (TRANSMITTED, REFLECTED):
                on_map, sine = shown(np.array([feature.q_parallel]), channel)
                values[channel] = (float(on_map[0]), float(_exit_deg(sine)[0]))
            rows.append(LatticeRow(feature.label, RING, 0.0, feature.q_parallel, values[TRANSMITTED][0],
                                   values[REFLECTED][0], values[TRANSMITTED][1], values[REFLECTED][1]))
            for channel in setup.channels():
                theta = _ring_angles(feature.q_parallel, k_in, channel)
                q_parallel = feature.q_parallel * np.cos(theta)
                qz = shown(feature.q_parallel * np.sin(theta), channel)[0]
                if np.isfinite(qz).any():
                    x, y = detector_positions(geometry, q_parallel, qz)
                    lines.append(LatticeLine(index, channel, q_y_of(geometry, q_parallel, qz), qz, x, y))
            continue
        if feature.kind == ROD:
            rows.append(LatticeRow(feature.label, ROD, feature.q_parallel, math.nan))
            qz = np.linspace(max(qz0, 0.0), qz1, LINE_POINTS)
            for sign in (1.0, -1.0):
                q_parallel = np.full(qz.shape, sign * feature.q_parallel)
                x, y = detector_positions(geometry, q_parallel, qz)
                lines.append(LatticeLine(index, "", q_y_of(geometry, q_parallel, qz), qz, x, y))
            continue
        values = {}
        for channel in (TRANSMITTED, REFLECTED):
            on_map, sine = shown(np.array([feature.qz]), channel)
            values[channel] = (float(on_map[0]), float(_exit_deg(sine)[0]))
        visible = [channel for channel in setup.channels() if math.isfinite(values[channel][0])]
        if feature.kind == SHEET:
            rows.append(LatticeRow(feature.label, SHEET, math.nan, feature.qz, values[TRANSMITTED][0],
                                   values[REFLECTED][0], values[TRANSMITTED][1], values[REFLECTED][1]))
            q_parallel = np.linspace(-widest, widest, LINE_POINTS)
            for channel in visible:
                qz = np.full(q_parallel.shape, values[channel][0])
                x, y = detector_positions(geometry, q_parallel, qz)
                lines.append(LatticeLine(index, channel, q_y_of(geometry, q_parallel, qz), qz, x, y))
            continue
        for channel in visible:
            qz = values[channel][0]
            sine = float(exit_sine_of_qz(geometry, np.array([qz]))[0])
            gap = k * abs(math.sqrt(max(1.0 - sine * sine, 0.0)) - math.cos(math.radians(incidence)))
            for sign in ((1.0, -1.0) if feature.q_parallel > 1e-9 else (1.0,)):
                qy = _spot_q_y(geometry, sign * feature.q_parallel, qz)
                x, y = positions_of_q(geometry, np.array([qy]), np.array([qz]))
                spots.append(LatticeSpot(index, channel, sign * feature.q_parallel, qz, qy, float(x[0]),
                                         float(y[0]), max(gap - feature.q_parallel, 0.0)))
        if visible:  # (one with q_z < 0 in the film is seen in R only: the +q_z one scattered down, then reflected)
            rows.append(LatticeRow(feature.label, SPOT, feature.q_parallel, feature.qz, values[TRANSMITTED][0],
                                   values[REFLECTED][0], values[TRANSMITTED][1], values[REFLECTED][1]))
    if not rows:  # (nothing drawn and nothing recorded)
        return LatticeOverlay(setup, features, a_nm=a_nm, critical_deg=critical, critical_source=source,
                              incidence_deg=incidence, reason=NONE_ON_FRAME)
    return LatticeOverlay(setup, features, tuple(spots), tuple(lines), tuple(rows), a_nm, critical, source,
                          incidence, tuple(notes))


def cut_spans(analysis) -> tuple[Optional[tuple[float, float]], Optional[tuple[float, float]]]:
    """The q_z the horizontal cut spans on the beam column and the q_y the vertical cut spans at the horizon (Å⁻¹,
    signed), from the rows and columns of a GISAXS reduction (``None`` where a cut has no band). On a map refracted
    with α_c, rows above the horizon but below α_c take the q_z of α_f = α_c, where the map holds them (k_z,i)."""
    geometry, reduction = getattr(analysis, "geometry", None), getattr(analysis, "reduction", None)
    if geometry is None or reduction is None:
        return None, None
    markers = reduction.markers
    horizontal = vertical = None
    rows = markers.get("horizontal_band")
    if rows is not None:
        rows = np.asarray(rows, dtype=float)
        _, qz = q_of_positions(geometry, geometry.beam_center_x_px, rows)
        critical = map_critical_angle(geometry)
        if critical > 0 and not np.all(np.isfinite(qz)):
            _, vacuum = q_of_positions(geometry.with_critical_angle(0.0), geometry.beam_center_x_px, rows)
            above = vacuum > geometry.wavevector_inv_angstrom * math.sin(math.radians(geometry.incidence_deg))
            floor = incident_kz(geometry.wavevector_inv_angstrom, float(geometry.incidence_deg), critical)
            qz = np.where(np.isfinite(qz) | ~above, qz, floor)
        if np.all(np.isfinite(qz)):
            horizontal = (float(np.min(qz)), float(np.max(qz)))
    columns = markers.get("vertical_band")
    if columns is not None:
        horizon = geometry.horizon_row()
        row = horizon if math.isfinite(horizon) else geometry.beam_center_y_px
        qy, _ = q_of_positions(geometry, np.asarray(columns, dtype=float), np.full(2, row))
        if np.all(np.isfinite(qy)):
            vertical = (float(np.min(qy)), float(np.max(qy)))
    return horizontal, vertical


def _add(marks: dict, x: float, label: str) -> None:
    """A mark at ``x``; reflections that fall on the same place share it."""
    labels = marks.setdefault(round(float(x), 9), [])
    if label not in labels:
        labels.append(label)


def _crossings(along, values, level: float) -> list[float]:
    """``values`` where ``along`` passes ``level`` between neighbouring finite points (linear between them)."""
    along, values = np.asarray(along, dtype=float), np.asarray(values, dtype=float)
    found = []
    for i in range(len(along) - 1):
        a, b = along[i] - level, along[i + 1] - level
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(values[i]) and math.isfinite(values[i + 1])):
            continue
        if a == 0.0 or a * b < 0.0:
            found.append(float(values[i] + (values[i + 1] - values[i]) * (a / (a - b) if a != b else 0.0)))
    return found


def cut_marks(overlay: LatticeOverlay, horizontal_qz: Optional[tuple[float, float]],
              vertical_qy: Optional[tuple[float, float]]) -> tuple[list[tuple[float, str]], list[tuple[float, str]]]:
    """Where the reflections fall on the cut plots, ``(x, label)``: on I(q_y) every rod and every column of spots (one
    in-plane q_∥, labelled by its spot nearest the horizontal cut, since a thin film stretches its spots along q_z);
    on I(q_z) every Bragg sheet and the spots of the columns the vertical cut takes in (``CUT_REACH``). A ring is
    marked where each channel crosses the middle of the cut's band."""
    top, bottom, columns = {}, {}, {}
    reach = CUT_REACH * 2.0 * math.pi / (overlay.setup.d1_nm * 10.0)
    centre = 0.5 * (horizontal_qz[0] + horizontal_qz[1]) if horizontal_qz is not None else 0.0
    for line in overlay.lines:
        feature = overlay.features[line.feature]
        if feature.kind == ROD:
            finite = np.flatnonzero(np.isfinite(line.qy))
            if finite.size:
                _add(top, line.qy[finite[0]], feature.label)
        elif feature.kind == RING:
            label = f"{feature.label} {line.channel}"
            if horizontal_qz is not None:
                crossings = _crossings(line.qz, line.qy, centre)
                lowest = float(np.nanmin(line.qz))
                if not crossings and horizontal_qz[0] - 1e-7 <= lowest <= horizontal_qz[1] + 1e-7:
                    # (a band on the Yoneda line: the branch ends there, at k_z,f = 0, on both sides)
                    end = round(float(np.abs(line.qy[int(np.nanargmin(line.qz))])), 6)  # (T and R end together)
                    crossings = [end, -end] if math.isfinite(end) else []
                for qy in crossings:
                    _add(top, qy, label)
            if vertical_qy is not None:
                for qz in _crossings(line.qy, line.qz, 0.5 * (vertical_qy[0] + vertical_qy[1])):
                    _add(bottom, qz, label)
        elif line.channel:
            _add(bottom, line.qz[0], f"{feature.label} {line.channel}")
    for spot in overlay.spots:
        feature = overlay.features[spot.feature]
        if feature.q_parallel > 1e-9 and math.isfinite(spot.qy):
            side = round(math.copysign(feature.q_parallel, spot.q_parallel), 6)
            distance = abs(spot.qz - centre)
            if side not in columns or distance < columns[side][0]:
                columns[side] = (distance, spot.qy, feature.label)
        if (vertical_qy is not None and math.isfinite(spot.qz)
                and vertical_qy[0] - reach <= spot.q_parallel <= vertical_qy[1] + reach):
            _add(bottom, spot.qz, f"{feature.label} {spot.channel}")
    for _distance, qy, label in columns.values():
        _add(top, qy, label)
    return ([(x, ", ".join(labels)) for x, labels in sorted(top.items())],
            [(x, ", ".join(labels)) for x, labels in sorted(bottom.items())])



def setup_from_cut(curve, setup: LatticeSetup) -> Optional[tuple[LatticeSetup, dict]]:
    """``setup`` with the structure and d₁ the frame's horizontal cut ``curve`` names (``STANDING``) and the values of
    ``FROM_CUT``; ``None`` when the cut names no such structure."""
    if curve is None or curve.is_empty:
        return None
    try:
        found = cut_spacing(curve.x, curve.intensity, curve.sigma, curve.pixels)
    except ValueError:
        return None
    lattice = found.structure.lattice if found.structure is not None else None
    if lattice is None or lattice.key not in STANDING or not (math.isfinite(found.structure.q1)
                                                               and found.structure.q1 > 0):
        return None
    d1 = 2.0 * math.pi / found.structure.q1 / 10.0
    started = LatticeSetup(STANDING[lattice.key], round(d1, 3), setup.vertical_scale, setup.transmitted,
                           setup.reflected, setup.critical_angle_deg)
    return started, {"structure": BY_KEY[started.structure].name, "d": f"{d1:.4g}"}

def setup_from_maximum(curve, setup: LatticeSetup) -> Optional[tuple[LatticeSetup, dict]]:
    """``setup`` with d₁ = 2π/q* of the resolved maximum of the frame's horizontal cut ``curve`` (its structure kept:
    one maximum does not name one) and the values of ``FROM_CUT_MAXIMUM``; ``None`` without such a maximum."""
    if curve is None or curve.is_empty:
        return None
    try:
        spacing = cut_spacing(curve.x, curve.intensity, curve.sigma, curve.pixels).spacing
    except ValueError:
        return None
    if spacing is None or spacing.kind != "maximum" or not (math.isfinite(spacing.q) and spacing.q > 0):
        return None
    d1 = 2.0 * math.pi / spacing.q / 10.0
    return replace(setup, d1_nm=round(d1, 3)), {"d": f"{d1:.4g}"}


def setup_from_rings(rings: Optional[dict], setup: LatticeSetup) -> Optional[tuple[LatticeSetup, dict, str]]:
    """``setup`` with the rings of the frame's Results (``rod_ring["rings"]`` of the GISAXS report): their structure
    in every orientation, d₁ = 2π/q₁ and the αc they were indexed at, the values of the banner and the banner
    (``FROM_RINGS``, or ``FROM_RINGS_TENTATIVE`` when that αc is the cut's exit angle; ``FROM_RINGS_FITTED`` and
    ``FROM_RINGS_FITTED_BAND`` for rings with q′_z fitted, drawn at the film's αc or the band's); ``None`` without
    rings."""
    if not rings:
        return None
    key = RINGS.get(str(rings.get("structure") or ""))
    q1, critical = float(rings.get("q1_inv_A") or math.nan), float(rings.get("critical_deg") or 0.0)
    if key is None or not (math.isfinite(q1) and q1 > 0 and math.isfinite(critical) and critical >= 0):
        return None
    d1 = 2.0 * math.pi / q1 / 10.0
    started = LatticeSetup(key, round(d1, 3), setup.vertical_scale, setup.transmitted, setup.reflected,
                           round(critical, 3))
    values = {"structure": BY_KEY[key].name, "d": f"{d1:.4g}", "critical": f"{critical:.3f}"}
    if rings.get("qz_cut") == "fitted":
        return started, values, FROM_RINGS_FITTED_BAND if rings.get("critical_from") == "band" else FROM_RINGS_FITTED
    if rings.get("critical_set_deg") is not None:
        return started, {**values, "set": f"{float(rings['critical_set_deg']):.3g}"}, FROM_RINGS_TENTATIVE_SET
    return started, values, FROM_RINGS_TENTATIVE if rings.get("tentative") else FROM_RINGS


__all__ = [
    "CRITICAL_ANALYZE", "CRITICAL_GIVEN", "CRITICAL_NONE", "EVANESCENT", "LatticeLine", "LatticeOverlay", "LatticeRow",
    "LatticeSetup", "LatticeSpot", "NO_CHANNEL", "NONE_ON_FRAME", "NO_GEOMETRY", "NO_INCIDENCE", "POSITIONS_ONLY",
    "SHEET", "SPOT", "ROD",
    "VACUUM",
    "FROM_CUT", "FROM_RINGS", "FROM_RINGS_TENTATIVE", "FROM_RINGS_TENTATIVE_SET", "RING", "RINGS_TABLE", "cut_marks",
    "FROM_RINGS_FITTED", "FROM_RINGS_FITTED_BAND",
    "cut_spans",
    "lattice_overlay", "setup_from_cut", "setup_from_maximum", "setup_from_rings", "FROM_CUT_MAXIMUM",
]
