"""Analyze ▸ Lattice ▸ Refine from the Frame: d₁, the vertical scale s and, if asked, the film's αc from the
positions of the spots on a GISAXS frame (Physics and Methods 8.9).

Each spot the window draws (``lattice_overlay``) is looked for on the frame within 0.4 × the distance to the nearest
other spot drawn, its T or R partner included, so that no maximum can be taken for its neighbour's; two spots that
claim one maximum are both left out. A maximum counts when it lies inside that circle, stands 5 noise levels above the
ring around it and 3 above the frame on its left and right at the same height, which a horizontal band (the Yoneda
band, a Bragg sheet) does not; the noise is that of neighbouring pixels, so a smooth band does not raise it. Spots on
the specular rod (q_∥ = 0, in the missing wedge) are not used: the specular beam and its fringes lie there. Spots of
q_z = 0 in the film (T on the Yoneda band, drawn out along it) give only their side position. The parameters are fitted to the positions found by least squares in pixels; the spots
are looked for again around the new positions until the same ones are found. The errors are the scatter of the
positions about the fit (√(χ²_r (JᵀJ)⁻¹)); distance, wavelength, αi and a fixed αc count as exact."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, uniform_filter
from scipy.spatial import cKDTree
from scipy.optimize import least_squares

from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.q_inverse import exit_sine_of_qz, positions_of_q, q_of_positions

from ..domain.crystal import observed_qz
from ..domain.mesophase_lattice import (BY_KEY, CYLINDERS_LYING, CYLINDERS_STANDING, LAMELLAE_PARALLEL,
                                        LAMELLAE_STANDING)
from .indexing import map_critical_angle, q_y_of
from .lattice_overlay import LatticeOverlay, LatticeSetup, lattice_overlay

REACH = 0.4
"""A spot is looked for within this × the distance to the nearest other spot drawn."""
LEAST_REACH_PX, MOST_REACH_PX = 2.0, 25.0
RING_PX = 4
STANDS, ABOVE_SIDES = 5.0, 3.0
"""A maximum stands this many noise levels above its ring, and this many above the frame on its left and right."""
SMOOTH_NOISE = 0.282
"""Noise of a pixel after the Gaussian of σ = 1 pixel that finds the maxima, over that of a raw pixel (1/(2√π))."""
LEAST_SPOTS = 3
LOWEST = 6
"""The spots of lowest |q| drawn: at least half of them must be found."""
WORST_RMS = 0.15
"""The fit is refused when its RMS residual exceeds this × the median distance between neighbouring spots."""
MOST_CORRELATION = 0.95
LEFT_RIGHT_PX = 2.0
ROUNDS = 6
CRITICAL_BELOW = 0.99
"""A fitted αc stays below this × αi: at αi ≤ αc the incident wave does not enter the film and T and R coincide."""
SEARCH_SPAN, SEARCH_STEP = 0.15, 0.0025
"""The search before the matching: q∥ and q_z scaled by up to ± this part of the start, in these steps."""
SEARCH_SMOOTH, SEARCH_AROUND = 2.0, 17
"""The frame is smoothed over this many pixels and compared with its mean over this square for the search; each spot
counts with log(1 + contrast), so that a few strong spots do not decide alone and a strong spot still has a peak."""
LEAST_UNEXPLAINED, UNEXPLAINED_SHARE, MOST_CANDIDATES = 3, 0.1, 400
"""Spots of the frame away from every spot drawn are named from this many, or this part of the spots used."""
LEAST_ROW, ROW_OFF_PX, ROW_OFF_ERRORS, ROW_FLOOR_PX = 3, 1.0, 8.0, 0.05
"""A row of spots offset from the fit by more than these pixels and these standard errors refuses it."""
SEEN_LEVEL, SEEN_SHARE, BLEND_PX = 0.8, 0.3, 4.0
"""A channel is seen when log(1 + contrast) at its lowest spots averages this much, and this part of the other
channel's (noise alone gives about 0.3); spots within ``BLEND_PX`` of the other channel's are not counted."""
WEAKEST_PERCENT = 25.0
"""An unexplained spot is as strong as this percentile of the spots used, at least: noise is not a structure."""
SPECULAR_REACH = 0.3
"""Maxima within this × q₁ of q_y = 0 (the specular beam and rod) are not counted as unexplained."""
FAR, LEAST_FAR_PX = 4.0, 1.0
"""A spot farther than this many robust standard deviations of the residuals (and this many pixels) from the fitted
position is left out and the fit repeated."""
CRITICAL_STEP = 0.01
"""αc step (°) for the change of s that a fixed αc carries."""
BOTH, SIDE = "both", "side"

NEEDS_SPOTS = ("Refine from the Frame needs spots: for standing lamellae and standing cylinders take d₁ from q* in "
               "Results, for lamellae parallel to the substrate from the peaks of the vertical cut.")
TOO_FEW = ("Found {found} of the {drawn} spots drawn, {needed} needed: move the drawn spots onto the bright ones with "
           "d₁ and s first, then refine again.")
LOWEST_MISSING = ("Of the lowest spots drawn ({labels}) fewer than half are on maxima of the frame: check the "
                  "structure, d₁ and s, or αi in Geometry.")
POOR_FIT = ("The spots found lie {rms} px from the fitted lattice on average, {share} % of the spacing between spots: "
            "the film may have another structure, a spacing far from the one set, or another αc (tick Also fit αc).")
ROW_OFF = ("The spots of the row of {label} lie {offset} px {way} than the fit puts them: either neighbouring spots "
           "were taken for them (bring the drawn spots nearer with d₁ and s), or the film's αc is off (set it, or "
           "tick Also fit αc); then refine again.")
SCALE_KEPT = "s kept at {scale}: the spots found lie in fewer than two rows."
CRITICAL_KEPT = "αc kept at {critical}°: it moves the spots as s does (correlation {correlation})."
CRITICAL_UNSETTLED = "αc kept at {critical}°: its fit ran to the edge of 0–αi or is not fixed by these spots."
UNSETTLED = ("The fit did not settle ({names} at the edge of the range or not fixed by these spots): bring the drawn "
             "spots nearer with d₁ and s, then refine again.")
PARAMETER_WORDS = {"d1": "d₁", "scale": "s", "critical": "αc"}
CRITICAL_NEEDS = "αc kept at {critical}°: fitting it needs T spots of two rows and three R spots at least."
LEFT_RIGHT = ("The spots on the left of the beam lie {offset} px {way} than their partners on the right: check the "
              "beam centre and the sample roll in Geometry.")
MOSTLY_UNEXPLAINED = ("At least as many spots of the frame lie away from the spots drawn ({count}, one at x = {x}, "
                      "y = {y} px) as on them ({used}): the film has another structure, or the spacing is far from "
                      "the one set.")
MOSTLY_UNEXPLAINED_CYLINDERS = ("At least as many spots of the frame lie away from the spots drawn ({count}, one at "
                                "x = {x}, y = {y} px) as on them ({used}): BCC (110) gives every spot of lying "
                                "cylinders and more; try it.")
LEFT_RIGHT_OFF = ("The spots on the left of the beam lie {offset} px {way} than their partners on the right, so no "
                  "lattice fits both sides: check the beam centre and the sample roll in Geometry, then refine again.")
UNEXPLAINED = ("{count} spots of the frame lie away from every spot drawn (one at x = {x}, y = {y} px): a structure "
               "with more spots, a second one, or another αc of the film (which moves R more than T) may explain "
               "them.")
UNEXPLAINED_CYLINDERS = ("{count} spots of the frame lie away from every spot drawn (one at x = {x}, y = {y} px): BCC "
                         "(110) gives every spot of lying cylinders and more; try it.")
UNSEEN = {"T": "No T spots stand out on the frame: only R spots were used.",
          "R": "No R spots stand out on the frame (the substrate reflects little at this αi): only T spots were used."}
BLENDED = {"T": "The T spots fall on or next to R spots on this frame: only R spots were used.",
           "R": "The R spots fall on or next to T spots on this frame: only T spots were used."}
ERRORS_ARE = ("± from the scatter of the spot positions only: distance, wavelength, αi and a fixed αc are taken as "
              "exact. d₁ grows with the distance and the wavelength (1 % in either, about 1 % in d₁); s hardly "
              "changes with them.")
CRITICAL_CAN = "These spots can fix αc as well: tick Also fit αc and refine again."


@dataclass(frozen=True)
class FoundSpot:
    label: str
    channel: str
    side: float
    """+1 or −1: the side of the beam (q_∥ sign); +1 on the specular rod."""
    q_parallel: float
    qz: float
    """In the film, at the start values."""
    x_px: float
    y_px: float
    uses: str
    """``BOTH`` or ``SIDE`` (x only)."""
    height: float = math.nan
    """Above the ring around it (the frame's units, smoothed over one pixel)."""


@dataclass(frozen=True)
class LatticeFit:
    start: LatticeSetup
    setup: LatticeSetup
    """The start with the refined values (unchanged where refused)."""
    d1_error: float = math.nan
    scale_error: float = math.nan
    """NaN: s not fitted."""
    critical_error: float = math.nan
    """NaN: αc not fitted."""
    critical_deg: float = 0.0
    """The αc used (fitted, given or Analyze's)."""
    scale_per_critical: float = math.nan
    """Change of s per +0.01° of a fixed αc."""
    normal_error: float = math.nan
    """Error of the spacing normal to the substrate s·d₁ (nm), with the correlation of d₁ and s; NaN: s not fitted."""
    scale_per_incidence: float = math.nan
    """Change of s per +0.01° of αi."""
    spots: tuple[FoundSpot, ...] = ()
    drawn: int = 0
    rms_px: float = math.nan
    notes: tuple[str, ...] = ()
    reason: str = ""
    """Why nothing was fitted (``""`` when fitted)."""
    values: dict = None
    """Values for the reason's or notes' placeholders."""

    @property
    def fitted(self) -> bool:
        return not self.reason

    def record(self) -> dict:
        setup = self.setup
        return {
            "d1_nm": setup.d1_nm, "d1_error_nm": self.d1_error,
            "vertical_scale": setup.vertical_scale if math.isfinite(self.scale_error) else None,
            "vertical_scale_error": self.scale_error if math.isfinite(self.scale_error) else None,
            "film_critical_angle_deg": self.critical_deg,
            "film_critical_angle_error_deg": self.critical_error if math.isfinite(self.critical_error) else None,
            "vertical_scale_per_0.01deg_critical": (self.scale_per_critical if math.isfinite(self.scale_per_critical)
                                                    else None),
            "normal_spacing_nm": setup.vertical_scale * setup.d1_nm if math.isfinite(self.scale_error) else None,
            "normal_spacing_error_nm": self.normal_error if math.isfinite(self.normal_error) else None,
            "vertical_scale_per_0.01deg_incidence": (self.scale_per_incidence if math.isfinite(self.scale_per_incidence)
                                                     else None),
            "spots_used": len(self.spots), "spots_drawn": self.drawn,
            "spots_left_out": int((self.values or {}).get("left_out", 0)),
            "spots_t": sum(spot.channel == "T" for spot in self.spots),
            "spots_r": sum(spot.channel == "R" for spot in self.spots),
            "rms_px": self.rms_px, "errors_are": ERRORS_ARE,
        }


def _noise(box: np.ndarray, ok: np.ndarray) -> float:
    """The noise of one smoothed pixel, from the differences of raw neighbours (a smooth band adds nothing)."""
    pairs = ok[:, 1:] & ok[:, :-1]
    steps = np.abs(np.diff(box, axis=1))[pairs]
    if steps.size < 8:
        return math.nan
    spread = 1.4826 * float(np.median(steps)) / math.sqrt(2.0)
    if not spread > 0:
        spread = float(np.std(steps)) / math.sqrt(2.0)
    return SMOOTH_NOISE * spread


def find_maximum(data: np.ndarray, valid: np.ndarray, x: float, y: float, reach: float,
                 uses: str = BOTH, counts: bool = False) -> Optional[tuple[float, float]]:
    """The maximum near the pixel position (``x``, ``y``) within ``reach`` pixels, sub-pixel (pixel corners on
    integers), or ``None`` (none, on the edge of the circle, too weak, or a horizontal band). ``counts``: the frame
    holds photon counts, whose noise at the maximum is at least √counts."""
    peak = _peak(data, valid, x, y, reach, uses, counts)
    return None if peak is None else peak[:2]


def _peak(data, valid, x, y, reach, uses=BOTH, counts=False) -> Optional[tuple[float, float, float]]:
    """``find_maximum`` with the height of the maximum above its ring: (x, y, height)."""
    rows, columns = data.shape
    outer = int(math.ceil(reach)) + RING_PX + 1
    row, column = int(math.floor(y)), int(math.floor(x))
    top, left = max(row - outer, 0), max(column - outer, 0)
    bottom, right = min(row + outer + 1, rows), min(column + outer + 1, columns)
    if bottom - top < 5 or right - left < 5:
        return None
    raw = np.asarray(data[top:bottom, left:right], dtype=float)
    ok = np.asarray(valid[top:bottom, left:right], dtype=bool) & np.isfinite(raw)
    if ok.sum() < 12:
        return None
    filled = np.where(ok, raw, 0.0)
    weight = gaussian_filter(ok.astype(float), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        smooth = np.where(ok & (weight > 0.3), gaussian_filter(filled, 1.0) / weight, np.nan)
    yy, xx = np.indices(smooth.shape)
    distance = np.hypot(xx + left + 0.5 - x, yy + top + 0.5 - y)
    inner = (distance <= reach) & np.isfinite(smooth)
    ring = (distance > reach) & (distance <= reach + RING_PX) & np.isfinite(smooth)
    if inner.sum() < 3 or ring.sum() < 6:
        return None
    peak = int(np.nanargmax(np.where(inner, smooth, -np.inf)))
    py, px = divmod(peak, smooth.shape[1])
    if distance[py, px] > reach - 0.75:
        return None  # (on the edge: the maximum lies outside, or the frame rises across the circle)
    height, background, noise = smooth[py, px], float(np.median(smooth[ring])), _noise(raw, ok)
    if counts:
        noise = max(noise, SMOOTH_NOISE * math.sqrt(max(height, 1.0)))
    if not (math.isfinite(noise) and noise > 0) or height - background < STANDS * noise:
        return None
    side = int(math.ceil(reach))
    left_level = smooth[py, max(px - side - 2, 0):max(px - side + 1, 0)]
    right_level = smooth[py, px + side:px + side + 3]
    levels = [float(np.nanmedian(level)) for level in (left_level, right_level) if np.isfinite(level).any()]
    if not levels or height - max(levels) < ABOVE_SIDES * noise:
        return None  # (a band along q_y)
    near = slice(max(py - 2, 0), py + 3), slice(max(px - 2, 0), px + 3)
    box = smooth[near]
    edge = np.concatenate([box[0], box[-1], box[1:-1, 0], box[1:-1, -1]]) if min(box.shape) > 2 else box.ravel()
    floor = max(background, float(np.nanmedian(edge))) if np.isfinite(edge).any() else background
    mass = np.clip(np.nan_to_num(box - floor, nan=0.0), 0.0, None)  # (above the local floor: a sloped band stays out)
    if not mass.sum() > 0:
        return None
    total = float(mass.sum())
    found_y = float((mass * (yy[near] + 0.5)).sum() / total) + top
    found_x = float((mass * (xx[near] + 0.5)).sum() / total) + left
    return found_x, found_y, float(height - background)


def _drawn_spots(overlay: LatticeOverlay, valid: np.ndarray) -> list:
    """The spots of the overlay on valid pixels of the frame outside the missing wedge and off the specular rod, with
    their distance to the nearest other spot drawn (pixels): (spot, nearest)."""
    rows, columns = valid.shape
    every = [spot for spot in overlay.spots if math.isfinite(spot.x_px) and math.isfinite(spot.y_px)]
    if not every:
        return []
    points = np.array([(spot.x_px, spot.y_px) for spot in every])
    kept = []
    for index, spot in enumerate(every):
        if spot.wedge > 0 or not (0 <= spot.x_px < columns and 0 <= spot.y_px < rows):
            continue
        if overlay.features[spot.feature].q_parallel <= 1e-9:
            continue  # (the specular rod: the specular beam and its fringes)
        if not valid[int(spot.y_px), int(spot.x_px)]:
            continue
        others = np.delete(points, index, axis=0)
        nearest = float(np.min(np.hypot(*(others - points[index]).T))) if len(others) else math.inf
        kept.append((spot, nearest))
    return kept


def _lowest_q(overlay: LatticeOverlay, valid: np.ndarray) -> float:
    """|q| of the ``LOWEST``-th lowest reflection drawn on the frame: the first round looks for these only, which move
    least for a spacing that is a few per cent off (a spot moves by its order × the error, the reach is 0.4 spacing)."""
    q = sorted({round(overlay.features[spot.feature].q, 9) for spot, _nearest in _drawn_spots(overlay, valid)})
    return q[min(LOWEST, len(q)) - 1] if q else math.inf


def _uses(feature, spot) -> str:
    if abs(feature.qz) <= 1e-9:
        return SIDE
    return BOTH


def find_spots(data: np.ndarray, valid: np.ndarray, overlay: LatticeOverlay, q_limit: float = math.inf,
               counts: bool = False) -> tuple[list[FoundSpot], int, list]:
    """The spots of ``overlay`` up to |q| = ``q_limit`` found on the frame, the number drawn on it and the drawn ones
    with their distance to the nearest other spot."""
    drawn = _drawn_spots(overlay, valid)
    found, claimed = [], []
    for spot, nearest in drawn:
        if overlay.features[spot.feature].q > q_limit * (1 + 1e-9):
            continue
        reach = min(REACH * nearest, MOST_REACH_PX)
        if reach < LEAST_REACH_PX:
            continue
        feature = overlay.features[spot.feature]
        uses = _uses(feature, spot)
        maximum = _peak(data, valid, spot.x_px, spot.y_px, reach, uses, counts)
        if maximum is None:
            continue
        side = 1.0 if spot.q_parallel >= 0 else -1.0
        found.append(FoundSpot(feature.label, spot.channel, side, feature.q_parallel, feature.qz, maximum[0],
                               maximum[1], uses, maximum[2]))
        claimed.append(maximum[:2])
    if claimed:  # two spots on one maximum: neither
        points = np.array(claimed)
        crowded = {index for index in range(len(points)) for other in range(len(points))
                   if index != other and math.hypot(*(points[index] - points[other])) < 1.5}
        found = [spot for index, spot in enumerate(found) if index not in crowded]
    return found, len(drawn), drawn


def _positions(geometry: DetectorGeometry, spots: list[FoundSpot], start: LatticeSetup, d1_nm: float, scale: float,
               critical: float, map_critical: float) -> tuple[np.ndarray, np.ndarray]:
    """Pixel positions of ``spots`` for the given d₁, s and αc (q scaled from the start values)."""
    scaled = BY_KEY[start.structure].scaled
    ratio = start.d1_nm / d1_nm
    vertical = ratio * (start.vertical_scale / scale if scaled else 1.0)
    q_parallel = np.array([spot.side * spot.q_parallel * ratio for spot in spots])
    film_qz = np.array([spot.qz * vertical for spot in spots])
    channels = np.array([spot.channel for spot in spots])
    return _pixels(geometry, q_parallel, film_qz, channels, critical, map_critical)


def _pixels(geometry: DetectorGeometry, q_parallel: np.ndarray, film_qz: np.ndarray, channels: np.ndarray,
            critical: float, map_critical: float) -> tuple[np.ndarray, np.ndarray]:
    """Pixel positions of spots at signed ``q_parallel`` and ``film_qz`` in the film (arrays of one shape) seen in
    ``channels`` (same shape, ``"T"`` or ``"R"``)."""
    k, incidence = geometry.wavevector_inv_angstrom, float(geometry.incidence_deg)
    shape = np.shape(q_parallel)
    q_parallel, film_qz, channels = (np.ravel(np.asarray(value)) for value in (q_parallel, film_qz, channels))
    qz = np.full(film_qz.shape, np.nan)
    for channel in ("T", "R"):
        chosen = channels == channel
        if chosen.any():
            qz[chosen] = observed_qz(film_qz[chosen], k, incidence, critical, map_critical, channel)
    qy = q_y_of(geometry, q_parallel, qz)
    with np.errstate(invalid="ignore"):
        above = np.isfinite(exit_sine_of_qz(geometry, qz))
    qy = np.where(np.isnan(qy) & above, 0.0, qy)  # (in the wedge: at q_y = 0, as drawn)
    x, y = positions_of_q(geometry, qy, qz)
    return np.asarray(x, dtype=float).reshape(shape), np.asarray(y, dtype=float).reshape(shape)


def _contrast(data: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The frame smoothed over 2 pixels above its surroundings (17 pixels), in noise levels; NaN where not valid."""
    ok = valid & np.isfinite(data)
    filled = np.where(ok, data, 0.0)
    weight = gaussian_filter(ok.astype(float), SEARCH_SMOOTH)
    with np.errstate(invalid="ignore", divide="ignore"):
        smooth = gaussian_filter(filled, SEARCH_SMOOTH) / weight
        around = uniform_filter(np.where(ok, smooth, 0.0), SEARCH_AROUND) / uniform_filter(ok.astype(float),
                                                                                         SEARCH_AROUND)
    noise = _noise(np.asarray(data, dtype=float), ok) / SMOOTH_NOISE / (2.0 * math.sqrt(math.pi) * SEARCH_SMOOTH)
    if not (math.isfinite(noise) and noise > 0):
        return np.full(data.shape, np.nan)
    return np.where(ok & (weight > 0.3), (smooth - around) / noise, np.nan)


def _sample(image: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``image`` interpolated bilinearly between pixel centres at pixel positions (``x``, ``y``); NaN outside or next
    to a pixel that is not valid."""
    rows, columns = image.shape
    with np.errstate(invalid="ignore"):
        u, v = np.asarray(x, dtype=float) - 0.5, np.asarray(y, dtype=float) - 0.5
        inside = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < columns - 1) & (v >= 0) & (v < rows - 1)
    out = np.full(u.shape, np.nan)
    j, i = np.floor(u[inside]).astype(int), np.floor(v[inside]).astype(int)
    fu, fv = u[inside] - j, v[inside] - i
    out[inside] = ((1 - fu) * (1 - fv) * image[i, j] + fu * (1 - fv) * image[i, j + 1]
                   + (1 - fu) * fv * image[i + 1, j] + fu * fv * image[i + 1, j + 1])
    return out


def _aligned(setup: LatticeSetup, overlay: LatticeOverlay, geometry: DetectorGeometry, contrast: np.ndarray,
             map_critical: float) -> LatticeSetup:
    """The d₁ and s within ``SEARCH_SPAN`` of the start that put the spots drawn on the most contrast of the frame: the
    start of the matching, which reaches only a few per cent. Each grid point scores the mean log(1 + contrast) at
    its T spots plus that at its R spots up to the T one: a step scores only where its T spots lie on spots of the
    frame, so the R spots of one s cannot stand in for the T spots of another, nor the other way round."""
    spots = [spot for spot in overlay.spots if spot.wedge <= 0 and math.isfinite(spot.x_px)]
    if len(spots) < LEAST_SPOTS:
        return setup
    features = [overlay.features[spot.feature] for spot in spots]
    q_parallel = np.array([math.copysign(feature.q_parallel, spot.q_parallel) for feature, spot in zip(features, spots)])
    film_qz = np.array([feature.qz for feature in features])
    channels = np.array([spot.channel for spot in spots])
    scaled = BY_KEY[setup.structure].scaled
    factors = np.arange(1.0 - SEARCH_SPAN, 1.0 + SEARCH_SPAN + 1e-9, SEARCH_STEP)
    across, up = np.meshgrid(factors, factors if scaled else np.ones(1), indexing="ij")
    across, up = across.ravel(), up.ravel()  # (q∥ × across; q_z × across × up)
    x, y = _pixels(geometry, q_parallel[None, :] * across[:, None], film_qz[None, :] * (across * up)[:, None],
                   np.broadcast_to(channels, (across.size, channels.size)), overlay.critical_deg, map_critical)
    values = np.log1p(np.clip(_sample(contrast, x, y), 0.0, None))
    means = {}
    for channel in ("T", "R"):
        mine = channels == channel
        if mine.any():
            counted = np.isfinite(values[:, mine]).sum(axis=1)
            with np.errstate(invalid="ignore"):
                means[channel] = np.where(counted >= max(LEAST_SPOTS, 0.3 * int(mine.sum())),
                                          np.nansum(values[:, mine], axis=1) / np.maximum(counted, 1), np.nan)
    if "T" in means and "R" in means:  # (R counts up to T's level: |r_i| < |t_i| above the critical angle)
        score = means["T"] + np.fmin(np.nan_to_num(means["R"], nan=0.0), means["T"])
    else:
        score = next(iter(means.values()))
    score = np.where(np.isfinite(score), score, -np.inf)
    if not np.isfinite(score).any():
        return setup
    best = int(np.argmax(score))
    edge = 1.0 - SEARCH_SPAN + 0.5 * SEARCH_STEP, 1.0 + SEARCH_SPAN - 0.5 * SEARCH_STEP
    if any(not edge[0] < factor < edge[1] for factor in (across[best], up[best] if scaled else 1.0)):
        return setup  # (the best on the edge of the search: nothing found inside it)
    return replace(setup, d1_nm=setup.d1_nm / across[best],
                   vertical_scale=setup.vertical_scale / up[best] if scaled else setup.vertical_scale)


def _unexplained(data, valid, contrast, overlay: LatticeOverlay, geometry: DetectorGeometry, counts: bool,
                 weakest: float) -> list:
    """Spots of the frame (maxima that ``find_maximum`` accepts) inside the region of the spots drawn, away from every
    one of them and from the specular rod, as strong as ``weakest`` at least: a structure with more spots, or a second
    one (pixel positions, the strongest first)."""
    drawn = [(spot.x_px, spot.y_px) for spot in overlay.spots if math.isfinite(spot.x_px) and math.isfinite(spot.y_px)]
    if len(drawn) < 2:
        return []
    points = np.array(drawn)
    tree = cKDTree(points)
    spacing = float(np.median(tree.query(points, k=2)[0][:, 1]))
    reach = min(max(REACH * spacing, LEAST_REACH_PX + 1.0), MOST_REACH_PX)
    rows, columns = contrast.shape
    left, right = int(max(points[:, 0].min(), 0)), int(min(points[:, 0].max() + 1, columns))
    top, bottom = int(max(points[:, 1].min(), 0)), int(min(points[:, 1].max() + 1, rows))  # (no farther: the
    # overlay lists the lowest reflections only, and a higher one of the same lattice is no other structure)
    if right - left < 5 or bottom - top < 5:
        return []
    region = np.nan_to_num(contrast[top:bottom, left:right], nan=-np.inf)
    size = 2 * int(math.ceil(reach)) + 1
    peaks = np.argwhere((region == maximum_filter(region, size=size)) & (region >= STANDS))
    if not peaks.size:
        return []
    y, x = peaks[:, 0] + top + 0.5, peaks[:, 1] + left + 0.5
    far = tree.query(np.column_stack([x, y]))[0] > max(reach, 3.0)
    q_first = 2.0 * math.pi / (overlay.setup.d1_nm * 10.0)
    qy, _qz = q_of_positions(geometry, x, y)
    with np.errstate(invalid="ignore"):
        far &= np.abs(qy) > SPECULAR_REACH * q_first
    order = np.argsort(-region[peaks[:, 0], peaks[:, 1]])
    found = []
    for index in order[:MOST_CANDIDATES]:
        if not far[index]:
            continue
        peak = _peak(data, valid, x[index], y[index], reach, BOTH, counts)
        if peak is not None and peak[2] >= weakest:
            found.append((float(x[index]), float(y[index])))
    return found


def _seen(overlay: LatticeOverlay, contrast: np.ndarray) -> tuple[set, set]:
    """The channels whose spots the frame shows: those whose lowest spots (the ``2 × LOWEST`` lowest reflections,
    away from spots of the other channel) stand ``SEEN_LEVEL`` above the frame on average, and at least
    ``SEEN_SHARE`` of the other channel. R is faint where the substrate reflects little (α_i well above its α_c).
    Returns the channels seen and those that could be judged (enough spots away from the other channel's)."""
    spots = [spot for spot in overlay.spots if spot.wedge <= 0 and math.isfinite(spot.x_px)]
    if not spots:
        return set(), set()
    points = np.array([(spot.x_px, spot.y_px) for spot in spots])
    channels = np.array([spot.channel for spot in spots])
    q = np.array([overlay.features[spot.feature].q for spot in spots])
    levels = {}
    for channel in ("T", "R"):
        mine, other = channels == channel, channels != channel
        if not mine.any():
            continue
        apart = np.ones(int(mine.sum()), dtype=bool)
        if other.any():
            apart = cKDTree(points[other]).query(points[mine])[0] > BLEND_PX
        lowest = np.sort(np.unique(np.round(q[mine], 9)))[:2 * LOWEST]
        chosen = apart & (np.round(q[mine], 9) <= (lowest[-1] if lowest.size else -1.0))
        values = _sample(contrast, points[mine][chosen, 0], points[mine][chosen, 1])
        values = values[np.isfinite(values)]
        if values.size >= LEAST_SPOTS:
            levels[channel] = float(np.mean(np.log1p(np.clip(values, 0.0, None))))
    if not levels:
        return set(), set()
    best = max(levels.values())
    return ({channel for channel, level in levels.items() if level >= SEEN_LEVEL and level >= SEEN_SHARE * best},
            set(levels))


def _residuals(geometry, spots, start, values, fitted, map_critical):
    d1, scale, critical = values

    def residuals(parameters):
        current = dict(zip(fitted, parameters))
        x, y = _positions(geometry, spots, start, current.get("d1", d1), current.get("scale", scale),
                          current.get("critical", critical), map_critical)
        parts = []
        for index, spot in enumerate(spots):
            parts.append(x[index] - spot.x_px)
            if spot.uses != SIDE:
                parts.append(y[index] - spot.y_px)
        return np.nan_to_num(np.array(parts), nan=1e3)
    return residuals


def _fit(geometry, spots, start, values, fitted, map_critical):
    """(values, errors, correlation matrix, rms, unsettled) of a least-squares fit of ``fitted`` (names) from
    ``values``; ``unsettled`` names the parameters at the edge of their range or without a finite error (all of them
    when the solver did not converge). αc stays below 0.99 αi, where T and R part."""
    residuals = _residuals(geometry, spots, start, values, fitted, map_critical)
    names = ("d1", "scale", "critical")
    first = [values[names.index(name)] for name in fitted]
    top_critical = min(2.0, CRITICAL_BELOW * float(geometry.incidence_deg))
    low = [{"d1": 0.2 * values[0], "scale": 0.3, "critical": 0.0}[name] for name in fitted]
    high = [{"d1": 5.0 * values[0], "scale": 2.0, "critical": top_critical}[name] for name in fitted]
    first = [min(max(value, lo + 1e-9), hi - 1e-9) for value, lo, hi in zip(first, low, high)]
    result = least_squares(residuals, first, bounds=(low, high), x_scale="jac")
    count = result.fun.size
    rms = float(math.sqrt(np.mean(result.fun ** 2))) if count else math.nan
    free = count - len(fitted)
    errors = np.full(len(fitted), math.nan)
    correlation = np.eye(len(fitted))
    if free > 0:
        try:
            covariance = np.linalg.inv(result.jac.T @ result.jac) * float(np.sum(result.fun ** 2)) / free
            errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
            with np.errstate(invalid="ignore", divide="ignore"):
                correlation = covariance / np.outer(errors, errors)
        except np.linalg.LinAlgError:
            pass
    out = list(values)
    for name, value in zip(fitted, result.x):
        out[names.index(name)] = float(value)
    unsettled = [name for name, value, lo, hi, error in zip(fitted, result.x, low, high, errors)
                 if not math.isfinite(error) or min(value - lo, hi - value) <= 1e-6 * (hi - lo)]
    if not result.success:
        unsettled = list(fitted)
    return tuple(out), dict(zip(fitted, errors)), correlation, rms, unsettled


def _choose(spots: list[FoundSpot], scaled: bool, fit_critical: bool) -> tuple[list[str], list[str]]:
    """The parameters these spots can fix and the notes on those kept: s needs two rows, αc T spots of two rows and
    three R spots."""
    names, notes = ["d1"], []
    if scaled:
        if _rows(spots) >= 2:
            names.append("scale")
        else:
            notes.append(SCALE_KEPT)
    if fit_critical:
        rows_t = {round(s.qz, 6) for s in spots if s.channel == "T" and s.uses != SIDE and abs(s.qz) > 1e-9}
        heights_r = [s for s in spots if s.channel == "R" and s.uses != SIDE]
        if len(rows_t) >= 2 and len(heights_r) >= LEAST_SPOTS:
            names.append("critical")
        else:
            notes.append(CRITICAL_NEEDS)
    return names, notes


def _far(geometry, spots, base, result, map_critical) -> np.ndarray:
    """The spots farther from the fitted positions than ``FAR`` robust standard deviations (at least ``LEAST_FAR_PX``)."""
    x, y = _positions(geometry, spots, base, *result, map_critical)
    dx = np.array([x[i] - spot.x_px for i, spot in enumerate(spots)])
    dy = np.array([y[i] - spot.y_px if spot.uses != SIDE else 0.0 for i, spot in enumerate(spots)])
    distance = np.nan_to_num(np.hypot(dx, dy), nan=np.inf)
    spread = 1.4826 * float(np.median(distance[np.isfinite(distance)])) if np.isfinite(distance).any() else 0.0
    return distance > max(FAR * spread, LEAST_FAR_PX)


def _left_right(geometry, spots, base, result, map_critical) -> Optional[float]:
    """The mean height residual of the spots left of the beam minus that of their partners on the right (model minus
    frame: positive where the left spots lie higher), when it exceeds ``LEFT_RIGHT_PX`` over two pairs at least."""
    _x, y = _positions(geometry, spots, base, *result, map_critical)
    pairs: dict = {}
    for index, spot in enumerate(spots):
        if spot.uses == BOTH and math.isfinite(y[index]):
            pairs.setdefault((spot.label, spot.channel), []).append((spot.x_px, y[index] - spot.y_px))
    offsets = [min(pair)[1] - max(pair)[1] for pair in pairs.values() if len(pair) == 2]
    if len(offsets) < 2 or not abs(float(np.mean(offsets))) > LEFT_RIGHT_PX:
        return None
    return float(np.mean(offsets))


def _row_off(geometry, spots, base, result, map_critical) -> Optional[tuple[str, float]]:
    """A row of spots (one q_z in the film and channel, ``LEAST_ROW`` spots at least) whose mean height residual is
    more than ``ROW_OFF_PX`` and ``ROW_OFF_ERRORS`` of its standard errors: the fit took neighbouring spots for these
    (its label and the offset, model minus frame: positive where the frame's spots lie higher)."""
    _x, y = _positions(geometry, spots, base, *result, map_critical)
    rows: dict = {}
    for index, spot in enumerate(spots):
        if spot.uses != SIDE and math.isfinite(y[index]):
            rows.setdefault((round(spot.qz, 6), spot.channel), []).append((y[index] - spot.y_px, spot.label))
    worst = None
    for (_qz, channel), entries in rows.items():
        if len(entries) < LEAST_ROW:
            continue
        residuals = np.array([entry[0] for entry in entries])
        mean = float(residuals.mean())
        error = float(residuals.std(ddof=1)) / math.sqrt(len(residuals)) + ROW_FLOOR_PX
        if abs(mean) > ROW_OFF_PX and abs(mean) > ROW_OFF_ERRORS * error:
            if worst is None or abs(mean) > abs(worst[1]):
                worst = (f"{entries[0][1]} {channel}", mean)
    return worst


def _rows(spots: list[FoundSpot]) -> int:
    return len({round(spot.qz, 6) for spot in spots if spot.uses != SIDE and abs(spot.qz) > 1e-9})


def refine_lattice(setup: LatticeSetup, geometry: Optional[DetectorGeometry], map_range, data: np.ndarray,
                   valid: np.ndarray, *, fit_critical: bool = False) -> LatticeFit:
    """d₁, s (lattices with spots in rows) and, with ``fit_critical``, the film's αc from the spots of ``setup`` found
    on the frame ``data`` (``valid``: the pixels to use)."""
    if setup.structure in (LAMELLAE_STANDING, CYLINDERS_STANDING, LAMELLAE_PARALLEL):
        return LatticeFit(setup, setup, reason=NEEDS_SPOTS, values={})
    overlay = lattice_overlay(setup, geometry, map_range)
    if overlay.reason:
        return LatticeFit(setup, setup, reason=overlay.reason, values={})
    data = np.asarray(data, dtype=float)
    valid = np.ones(data.shape, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    map_critical = map_critical_angle(geometry)
    scaled = BY_KEY[setup.structure].scaled
    contrast = _contrast(data, valid)
    shown = data[valid & np.isfinite(data)]
    counts = bool(shown.size) and bool(np.all(shown >= 0)) and bool(np.all(shown == np.floor(shown)))
    aligned = replace(_aligned(setup, lattice_overlay(setup, geometry, map_range), geometry, contrast, map_critical),
                      transmitted=True, reflected=True)
    seen, judged = _seen(lattice_overlay(aligned, geometry, map_range), contrast)
    current = replace(aligned, transmitted=setup.transmitted and ("T" in seen or not seen),
                      reflected=setup.reflected and ("R" in seen or not seen))
    if not current.channels():
        current = replace(aligned, transmitted=setup.transmitted, reflected=setup.reflected)
    unseen = [channel for channel, ticked in (("T", setup.transmitted), ("R", setup.reflected))
              if ticked and channel not in current.channels()]
    user_critical = lattice_overlay(setup, geometry, map_range).critical_deg
    previous, notes, values = None, [], {}
    for round_ in range(ROUNDS):
        overlay = lattice_overlay(current, geometry, map_range)
        if overlay.reason:
            return LatticeFit(setup, setup, reason=overlay.reason, values={})
        q_limit = _lowest_q(overlay, valid) if round_ == 0 else math.inf
        spots, drawn, listed = find_spots(data, valid, overlay, q_limit, counts)
        if round_ == 0 and len(spots) < LEAST_SPOTS:
            spots, drawn, listed = find_spots(data, valid, overlay, counts=counts)
        if len(spots) < LEAST_SPOTS:
            return LatticeFit(setup, setup, spots=tuple(spots), drawn=drawn, reason=TOO_FEW,
                              values={"found": len(spots), "drawn": drawn, "needed": LEAST_SPOTS})
        key = sorted((spot.label, spot.channel, spot.side) for spot in spots)
        names, chosen = _choose(spots, scaled, fit_critical)
        values = {"scale": f"{current.vertical_scale:.3f}", "critical": f"{user_critical:.3f}"}

        def start_values():  # (αc as set, unless it is fitted)
            return current.d1_nm, current.vertical_scale, overlay.critical_deg if "critical" in names else user_critical

        result, errors, correlation, rms, unsettled = _fit(geometry, spots, current, start_values(), names,
                                                            map_critical)
        found = len(spots)
        for _again in range(3):  # (a maximum far from the fitted lattice is another one's, or noise)
            far = _far(geometry, spots, current, result, map_critical)
            if not far.any() or len(spots) - int(far.sum()) < LEAST_SPOTS:
                break
            spots = [spot for spot, out in zip(spots, far) if not out]
            names, chosen = _choose(spots, scaled, fit_critical)  # (what is left may fix fewer parameters)
            result, errors, correlation, rms, unsettled = _fit(geometry, spots, current, start_values(), names,
                                                                map_critical)
        kept = []
        if "critical" in names and "scale" in names:
            value = abs(float(correlation[names.index("scale"), names.index("critical")]))
            if not value <= MOST_CORRELATION:
                kept, values["correlation"] = [CRITICAL_KEPT], f"{value:.2f}"
        if "critical" in names and ("critical" in unsettled or kept):
            kept = kept or [CRITICAL_UNSETTLED]
            names.remove("critical")
            result, errors, correlation, rms, unsettled = _fit(geometry, spots, current, start_values(), names,
                                                                map_critical)
        if unsettled:
            return LatticeFit(setup, setup, spots=tuple(spots), drawn=drawn, rms_px=rms, reason=UNSETTLED,
                              values={"names": ", ".join(PARAMETER_WORDS[name] for name in unsettled)})
        notes = [(UNSEEN if channel in judged else BLENDED)[channel] for channel in unseen] + chosen + kept
        values["left_out"] = found - len(spots)
        refined = replace(current, d1_nm=result[0], vertical_scale=result[1] if scaled else current.vertical_scale,
                          critical_angle_deg=result[2] if "critical" in names else setup.critical_angle_deg,
                          transmitted=setup.transmitted, reflected=setup.reflected)
        base_spots, base = spots, current
        current = replace(refined, transmitted=current.transmitted, reflected=current.reflected)
        if key == previous and round_ > 0:
            break
        previous = key if round_ > 0 else None
    # -- checks on the last fit ----------------------------------------------------------
    lowest = sorted(listed, key=lambda item: overlay.features[item[0].feature].q)
    labels = []
    for spot, _nearest in lowest:
        label = overlay.features[spot.feature].label
        if label not in labels:
            labels.append(label)
        if len(labels) >= LOWEST:
            break
    found_labels = {spot.label for spot in base_spots}
    if labels and sum(label in found_labels for label in labels) * 2 < len(labels):
        return LatticeFit(setup, setup, spots=tuple(base_spots), drawn=drawn, reason=LOWEST_MISSING,
                          values={"labels": ", ".join(labels)})
    spacing = float(np.median([nearest for _spot, nearest in listed])) if listed else math.inf
    tilt = _left_right(geometry, base_spots, base, result, map_critical)
    if rms > WORST_RMS * spacing and tilt is not None:
        return LatticeFit(setup, setup, spots=tuple(base_spots), drawn=drawn, rms_px=rms, reason=LEFT_RIGHT_OFF,
                          values={"offset": f"{abs(tilt):.1f}", "way": "higher" if tilt > 0 else "lower"})
    if rms > WORST_RMS * spacing:
        return LatticeFit(setup, setup, spots=tuple(base_spots), drawn=drawn, rms_px=rms, reason=POOR_FIT,
                          values={"rms": f"{rms:.1f}", "share": f"{100 * rms / spacing:.0f}"})
    off = _row_off(geometry, base_spots, base, result, map_critical)
    if off is not None:
        label, offset = off
        return LatticeFit(setup, setup, spots=tuple(base_spots), drawn=drawn, rms_px=rms, reason=ROW_OFF,
                          values={"label": label, "offset": f"{abs(offset):.1f}",
                                  "way": "higher" if offset > 0 else "lower"})
    per_critical = math.nan
    if "scale" in names and "critical" not in names and result[2] + CRITICAL_STEP < geometry.incidence_deg:
        shifted, *_ = _fit(geometry, base_spots, base, (result[0], result[1], result[2] + CRITICAL_STEP),
                           ["d1", "scale"], map_critical)
        per_critical = shifted[1] - result[1]
    per_incidence, normal_error = math.nan, math.nan
    if "scale" in names:
        tilted = replace(geometry, incidence_deg=geometry.incidence_deg + CRITICAL_STEP)
        shifted, *_ = _fit(tilted, base_spots, base, result, names, map_critical_angle(tilted))
        per_incidence = shifted[1] - result[1]
        d, scale = result[0], result[1]
        sd, ss = errors.get("d1", math.nan), errors.get("scale", math.nan)
        covariance = float(correlation[names.index("d1"), names.index("scale")]) * sd * ss
        normal_error = math.sqrt(max((scale * sd) ** 2 + (d * ss) ** 2 + 2 * scale * d * covariance, 0.0))
    if not fit_critical and "critical" in _choose(base_spots, scaled, True)[0]:
        notes.append(CRITICAL_CAN)
    values["share"] = f"{100 * rms / spacing:.2g}"
    if tilt is not None:
        notes.append(LEFT_RIGHT)
        values.update(offset=f"{abs(tilt):.1f}", way="higher" if tilt > 0 else "lower")
    weakest = float(np.percentile([spot.height for spot in base_spots], WEAKEST_PERCENT))
    unexplained = _unexplained(data, valid, contrast, lattice_overlay(
        replace(refined, transmitted="T" in seen or not seen, reflected="R" in seen or not seen), geometry, map_range),
        geometry, counts, weakest)
    if len(unexplained) >= max(LEAST_UNEXPLAINED, len(base_spots)):
        x, y = unexplained[0]
        return LatticeFit(setup, setup, spots=tuple(base_spots), drawn=drawn, rms_px=rms,
                          reason=MOSTLY_UNEXPLAINED_CYLINDERS if setup.structure == CYLINDERS_LYING
                          else MOSTLY_UNEXPLAINED,
                          values={"count": len(unexplained), "used": len(base_spots), "x": f"{x:.0f}", "y": f"{y:.0f}"})
    if len(unexplained) >= max(LEAST_UNEXPLAINED, UNEXPLAINED_SHARE * len(base_spots)):
        x, y = unexplained[0]
        notes.append(UNEXPLAINED_CYLINDERS if setup.structure == CYLINDERS_LYING else UNEXPLAINED)
        values.update(count=len(unexplained), x=f"{x:.0f}", y=f"{y:.0f}")
    return LatticeFit(setup, refined, d1_error=errors.get("d1", math.nan), scale_error=errors.get("scale", math.nan),
                      critical_error=errors.get("critical", math.nan), critical_deg=result[2],
                      scale_per_critical=per_critical, normal_error=normal_error, scale_per_incidence=per_incidence,
                      spots=tuple(base_spots), drawn=drawn, rms_px=rms, notes=tuple(notes), values=values)


__all__ = [
    "BOTH", "CRITICAL_CAN", "CRITICAL_KEPT", "UNEXPLAINED", "UNEXPLAINED_CYLINDERS", "CRITICAL_NEEDS", "ERRORS_ARE", "FoundSpot", "LEFT_RIGHT", "LOWEST_MISSING",
    "LatticeFit", "NEEDS_SPOTS", "POOR_FIT", "ROW_OFF", "SCALE_KEPT", "SIDE", "TOO_FEW", "UNSETTLED", "CRITICAL_UNSETTLED", "UNSEEN", "BLENDED", "MOSTLY_UNEXPLAINED", "LEFT_RIGHT_OFF", "find_maximum", "find_spots",
    "refine_lattice",
]
