"""Does a frame show complete, sharp rings about the direct beam?

A powder calibrant measured in transmission (silver behenate, LaB6) gives sharp rings concentric with the beam that
run through every direction the detector covers, also below the beam. A grazing-incidence frame does not: the sample
shadows what lies below its horizon, and its features are rods, a Yoneda band and broad maxima. The automatic
analysis uses this to tell a calibrant frame from a GISAXS frame when no incidence angle is known; nothing is
reduced from it.

A sample in transmission without sharp rings (particles in solution, a polymer) scatters as strongly below the beam
as above it; at grazing incidence the sample shadows everything below its horizon (``below_beam_ratio``)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

SECTORS = 24
"""Azimuthal sectors (15° each) a ring is looked for in."""
MIN_RINGS = 3
"""Complete rings a frame must show to count as a ring frame."""
MIN_PRESENT = 0.8
"""Share of the sectors the detector covers at a ring's radius in which the ring must stand out."""
MIN_COVERED_DEG = 90.0
"""Azimuth the detector must cover at a ring's radius: a short arc is no ring."""
MAX_WIDTH_PX = 25.0
"""Widest ring (FWHM, pixels) that still counts as sharp."""
POWDER_WIDTH = 0.08
"""Widest ring relative to its radius (FWHM / radius, ≈ Δq/q at small angles) that counts as a powder or calibrant
ring."""
POWDER_SEPARATION = 0.25
"""Widest ring relative to the gap to the nearest other complete ring that counts as a powder or calibrant ring. The
maxima of the form factor of particles of one size are also complete rings, but each is 0.32–0.40 as wide as the period
of the oscillation; Bragg rings of crystals and ordered phases are narrower than the gaps between them (the orders √3
and 2 of hexagonally packed cylinders are 0.27 r₁ apart)."""
_BACKGROUND_WINDOW = 61
_MIN_PIXELS = 8
SHADOW_SECTOR_DEG = 45.0
"""Half-width of the sectors straight above and straight below the beam that ``below_beam_ratio`` compares."""
SIGNAL_SHARE = 0.05
"""A radius carries scattering when its median above the beam reaches this share of the 95th percentile over the
radii (and ``SIGNAL_NOISE`` times the pixel noise): the beam stop and the flat far field are left out."""
SIGNAL_NOISE = 5.0
MIN_SIGNAL_RADII = 12
"""Radii that must carry scattering on both sides for ``below_beam_ratio`` to give a ratio."""
SYMMETRIC = (0.5, 2.0)
"""Range that the middle half of the ratios below / above the beam (quartiles over the radii) of a frame measured in
transmission lies in."""
SHADOWED = 0.35
"""Below this median ratio the lower half is shadowed: grazing incidence."""


@dataclass(frozen=True)
class RingFrame:
    rings: tuple[dict, ...]
    """Every sharp maximum of the azimuthal mean: ``radius_px``, ``fwhm_px``, ``covered_deg``, ``present`` (share of
    the covered sectors that show it), ``complete``."""

    @property
    def complete_rings(self) -> int:
        return sum(1 for ring in self.rings if ring["complete"])

    @property
    def is_ring_frame(self) -> bool:
        return self.complete_rings >= MIN_RINGS

    @property
    def powder_rings(self) -> int:
        """Complete rings narrow for their radius and for the gap to the next ring (``POWDER_WIDTH``,
        ``POWDER_SEPARATION``): the Bragg rings of a powder or calibrant, not the maxima of a form factor."""
        radii = [ring["radius_px"] for ring in self.rings if ring["complete"]]  # (not an arc of noise beside one)
        count = 0
        for ring in self.rings:
            gap = min((abs(other - ring["radius_px"]) for other in radii if other != ring["radius_px"]), default=math.inf)
            count += bool(ring["complete"] and ring["fwhm_px"] <= POWDER_WIDTH * ring["radius_px"]
                          and ring["fwhm_px"] <= POWDER_SEPARATION * gap)
        return count

    def to_dict(self) -> dict:
        return {"complete_rings": self.complete_rings, "is_ring_frame": self.is_ring_frame,
                "powder_rings": self.powder_rings, "rings": [dict(ring) for ring in self.rings]}


def _rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    padded = np.pad(values, half, mode="edge")
    stacked = np.lib.stride_tricks.sliding_window_view(padded, window)
    return np.nanmedian(stacked, axis=1)


def rings_about_beam(image: np.ndarray, valid: np.ndarray, center_x: float, center_y: float) -> RingFrame:
    """The sharp rings concentric with ``(center_x, center_y)`` (canonical pixels) and how completely each runs
    through the directions the detector covers."""
    image, valid = np.asarray(image, dtype=np.float64), np.asarray(valid, dtype=bool)
    rows, columns = np.indices(image.shape, dtype=np.float32)
    dx, dy = columns + 0.5 - float(center_x), rows + 0.5 - float(center_y)
    radius = np.hypot(dx, dy)
    sector = np.floor((np.arctan2(dy, dx) + math.pi) / (2 * math.pi) * SECTORS).astype(np.int64) % SECTORS
    ring = radius.astype(np.int64)
    size = int(ring.max()) + 1
    flat = (sector * size + ring)[valid]
    counts = np.bincount(flat, minlength=SECTORS * size).reshape(SECTORS, size).astype(np.float64)
    sums = np.bincount(flat, weights=image[valid], minlength=SECTORS * size).reshape(SECTORS, size)
    total = counts.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        profile = np.where(total >= 3 * _MIN_PIXELS, sums.sum(axis=0) / total, np.nan)
        by_sector = np.where(counts >= _MIN_PIXELS, sums / counts, np.nan)
    if np.isfinite(profile).sum() < 3 * _BACKGROUND_WINDOW:
        return RingFrame(())
    background = _rolling_median(profile, _BACKGROUND_WINDOW)
    excess = profile - background
    noise = 1.4826 * np.nanmedian(np.abs(excess - np.nanmedian(excess)))
    found = []
    for index in range(5, size - 5):
        height = excess[index]
        window = excess[index - 3:index + 4]
        if not np.isfinite(height) or not np.isfinite(window).all() or height < np.nanmax(window):
            continue
        if height < max(6.0 * noise, 0.3 * abs(background[index])):
            continue
        above = excess >= 0.5 * height  # full width at half maximum, in pixels
        left = index
        while left > 0 and above[left - 1]:
            left -= 1
        right = index
        while right < size - 1 and above[right + 1]:
            right += 1
        if right - left + 1 > MAX_WIDTH_PX:
            continue
        found.append({**_ring(index, float(height), by_sector, size), "fwhm_px": float(right - left + 1)})
    return RingFrame(tuple(found))


def _medians(radius: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    """Median of ``values`` at every integer radius with at least ``_MIN_PIXELS`` pixels (NaN elsewhere)."""
    order = np.lexsort((values, radius))
    radius, values = radius[order], values[order]
    counts = np.bincount(radius, minlength=size)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    found = counts >= _MIN_PIXELS
    medians = np.full(size, np.nan)
    low, high = starts[found] + (counts[found] - 1) // 2, starts[found] + counts[found] // 2
    medians[found] = 0.5 * (values[low] + values[high])
    return medians


def below_beam_ratio(image: np.ndarray, valid: np.ndarray, center_x: float, center_y: float,
                     ) -> Optional[tuple[float, float, float]]:
    """Quartiles (25th, 50th, 75th percentile) over the radii that carry scattering of (pixel median straight below
    the beam) / (straight above), each above the frame's darkest level (its 1st percentile). Near 1 in transmission,
    near 0 at grazing incidence. ``None`` when fewer than ``MIN_SIGNAL_RADII`` radii carry scattering with pixels on
    both sides."""
    image = np.asarray(image, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(image)
    if valid.sum() < 100:
        return None
    values = image[valid]
    level = float(np.percentile(values, 1))
    dark = values[values <= np.percentile(values, 25)]
    noise = 1.4826 * float(np.median(np.abs(dark - np.median(dark))))
    rows, columns = np.indices(image.shape, dtype=np.float32)
    dx, dy = columns + 0.5 - float(center_x), rows + 0.5 - float(center_y)
    radius = np.hypot(dx, dy).astype(np.int64)
    away = np.degrees(np.arctan2(np.abs(dx), -dy))  # 0° straight up (row 0 is at the top), 180° straight down
    up_pixels = valid & (away <= SHADOW_SECTOR_DEG)
    down_pixels = valid & (away >= 180.0 - SHADOW_SECTOR_DEG)
    if not (up_pixels.any() and down_pixels.any()):
        return None
    size = int(max(radius[up_pixels].max(), radius[down_pixels].max())) + 1
    up = _medians(radius[up_pixels], image[up_pixels], size) - level
    down = _medians(radius[down_pixels], image[down_pixels], size) - level
    both = np.isfinite(up) & np.isfinite(down)
    if not both.any():
        return None
    peak = float(np.percentile(up[both], 95))
    if not peak > 0:
        return None
    signal = both & (up > 0) & (up >= max(SIGNAL_SHARE * peak, SIGNAL_NOISE * noise))
    if signal.sum() < MIN_SIGNAL_RADII:
        return None
    low, middle, high = np.percentile(down[signal] / up[signal], [25, 50, 75])
    return float(low), float(middle), float(high)


def _ring(index: int, height: float, by_sector: np.ndarray, size: int) -> dict:
    """One ring: in how many of the sectors that hold its radius and both sides of it does it stand out?"""
    covered = present = 0
    for values in by_sector:
        peak = values[max(0, index - 2):index + 3]
        sides = np.r_[values[max(0, index - 14):max(0, index - 7)], values[index + 8:min(size, index + 15)]]
        if np.isfinite(peak).sum() < 3 or np.isfinite(sides).sum() < 6:
            continue
        covered += 1
        present += int(np.nanmax(peak) - np.nanmedian(sides) > 0.3 * height)
    covered_deg = covered * 360.0 / SECTORS
    share = present / covered if covered else 0.0
    return {"radius_px": float(index) + 0.5, "covered_deg": covered_deg, "present": share,
            "complete": bool(covered_deg >= MIN_COVERED_DEG and share >= MIN_PRESENT)}


__all__ = ["MIN_COVERED_DEG", "MIN_PRESENT", "MIN_RINGS", "SHADOWED", "SYMMETRIC", "RingFrame", "below_beam_ratio",
           "rings_about_beam"]
