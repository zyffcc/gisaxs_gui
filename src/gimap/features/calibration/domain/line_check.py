"""How well a geometry puts a standard's powder lines at their q: the quality that matters.

The ring-fit residual in pixels depends on how many rings are fitted and on
what the flat detector model cannot describe (a tilt): on a wide-angle
detector a fit with more rings can have a larger residual and still give the
better q calibration.  This check integrates the calibration image with the
geometry and measures where each line of the standard actually lands.
"""

from __future__ import annotations

import math
import warnings
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit

from src.gimap.shared.geometry import DetectorGeometry, lab_rays, pixel_center_displacements, transmission_map
from src.gimap.shared.geometry.q_mapping import transmission_q

BIN_WIDTH = 0.0015
WINDOW = 0.025
MIN_PIXELS_PER_BIN = 20
MIN_SIGNIFICANCE = 5.0
NARROWEST = 0.0008
"""Å⁻¹: the narrowest Gaussian σ of a line with ``BIN_WIDTH`` bins (scaled with finer bins)."""


def line_bin(q_lines: Sequence[float], distance_mm: float, pixel_m: float, wavelength_angstrom: float) -> float:
    """``BIN_WIDTH``, or one pixel in q at the lowest line if finer: dq = (4π/λ) cos θ · ½ cos² 2θ · p / D."""
    lines = [float(q) for q in q_lines if 0.0 < float(q) * wavelength_angstrom / (4.0 * math.pi) < 0.7]
    if not lines or not (distance_mm > 0 and pixel_m > 0 and wavelength_angstrom > 0):
        return BIN_WIDTH
    theta = math.asin(min(lines) * wavelength_angstrom / (4.0 * math.pi))
    step = (4.0 * math.pi / wavelength_angstrom) * math.cos(theta) * 0.5 * math.cos(2.0 * theta) ** 2 * pixel_m / (
        distance_mm * 1e-3)
    return min(BIN_WIDTH, step)


def _gaussian_line(x, amplitude, center, width, offset, slope):
    return amplitude * np.exp(-0.5 * ((x - center) / width) ** 2) + offset + slope * (x - center)


def check_lines(
    data: np.ndarray,
    valid: np.ndarray,
    *,
    center_x_px: float,
    center_y_px: float,
    distance_mm: float,
    pixel_size_x_m: float,
    pixel_size_y_m: float,
    wavelength_angstrom: float,
    q_lines: Sequence[float],
    bin_width: Optional[float] = None,
    window: float = WINDOW,
    rotations_deg: Sequence[float] = (0.0, 0.0, 0.0),
) -> dict:
    """Measured minus expected q of every line visible on the image (canonical centre, flat detector; tilted by
    pyFAI's ``rotations_deg`` when they are not 0, through GIMaP's pixel→q mapping). ``bin_width`` (Å⁻¹): by default
    ``BIN_WIDTH``, or one pixel in q at the lowest line when that is finer (a calibrant far from the detector)."""
    if bin_width is None:
        bin_width = line_bin(q_lines, distance_mm, 0.5 * (pixel_size_x_m + pixel_size_y_m), wavelength_angstrom)
    narrowest = NARROWEST * min(1.0, bin_width / BIN_WIDTH)  # a line narrower than the bins cannot be placed
    rows, columns = data.shape[:2]
    if any(float(angle) for angle in rotations_deg):
        geometry = DetectorGeometry(pixel_size_x_m, pixel_size_y_m, distance_mm * 1e-3, center_x_px, center_y_px,
                                    wavelength_angstrom, rot1_rad=math.radians(rotations_deg[0]),
                                    rot2_rad=math.radians(rotations_deg[1]), rot3_rad=math.radians(rotations_deg[2]))
        q = transmission_map((rows, columns), geometry).q
    else:
        x = ((np.arange(columns, dtype=np.float32) + 0.5 - np.float32(center_x_px)) * np.float32(pixel_size_x_m)) ** 2
        y = ((np.arange(rows, dtype=np.float32) + 0.5 - np.float32(center_y_px)) * np.float32(pixel_size_y_m)) ** 2
        radius = np.sqrt(y[:, None] + x[None, :])
        q = (4.0 * math.pi / wavelength_angstrom) * np.sin(0.5 * np.arctan2(radius, np.float32(distance_mm * 1e-3)))
    keep = valid & np.isfinite(data)
    q_values, intensity = q[keep], np.asarray(data, dtype=np.float64)[keep]
    if q_values.size == 0:
        return {"lines_checked": 0, "lines": []}
    edges = np.arange(float(q_values.min()), float(q_values.max()) + bin_width, bin_width)
    counts, _ = np.histogram(q_values, edges)
    sums, _ = np.histogram(q_values, edges, weights=intensity)
    centers = 0.5 * (edges[1:] + edges[:-1])
    profile = np.where(counts >= MIN_PIXELS_PER_BIN, sums / np.maximum(counts, 1), np.nan)
    measured = []
    for line in q_lines:
        inside = np.isfinite(profile) & (np.abs(centers - line) < window)
        if inside.sum() < 12:
            continue
        xs, ys = centers[inside], profile[inside]
        start = (float(ys.max() - np.median(ys)), float(xs[np.argmax(ys)]), min(0.004, 3.0 * bin_width),
                 float(np.median(ys)), 0.0)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)  # only the parameters are used, not their errors
                params, _ = curve_fit(_gaussian_line, xs, ys, p0=start, maxfev=4000)
        except (RuntimeError, ValueError):
            continue
        amplitude, center, width = params[0], params[1], abs(params[2])
        outside = np.abs(xs - center) > 3 * width
        noise = float(np.std(ys[outside])) if outside.sum() > 4 else float(np.std(ys))
        if amplitude > MIN_SIGNIFICANCE * noise and abs(center - line) < 0.8 * window and narrowest < width < 0.015:
            measured.append((float(line), float(center - line)))
    if not measured:
        return {"lines_checked": 0, "lines": []}
    errors = np.array([abs(delta) for _line, delta in measured])
    relative = np.array([abs(delta) / line for line, delta in measured])
    return {
        "lines_checked": len(measured),
        "mean_abs_dq": float(errors.mean()),
        "max_abs_dq": float(errors.max()),
        "mean_relative": float(relative.mean()),
        "max_relative": float(relative.max()),
        "bin_width": float(bin_width),
        "lines": [{"q": line, "dq": delta} for line, delta in measured],
    }


RING_PROMINENCE = 0.05
"""Prominence of a maximum of the log-scaled azimuthal mean (log1p above its minimum: about the relative contrast)
from which ``ring_positions`` fits it as a ring; a significance of ``MIN_SIGNIFICANCE`` times the noise is asked of
the fit as well (the rings of a calibrant stand out by 10 % and more)."""
MAX_RINGS = 24


def ring_positions(data: np.ndarray, valid: np.ndarray, geometry: DetectorGeometry,
                   q_lines: Sequence[float]) -> list[float]:
    """q (Å⁻¹) of the clear rings of an image with ``geometry``, wherever they are: the maxima of the azimuthal mean
    (bins as ``check_lines`` takes them for these lines), each fitted with a Gaussian on a sloping background within
    half the gap to its neighbours (at most ``WINDOW``) and kept when it stands out as ``check_lines`` asks."""
    bin_width = line_bin(q_lines, geometry.distance_m * 1e3,
                         0.5 * (geometry.pixel_size_x_m + geometry.pixel_size_y_m), geometry.wavelength_angstrom)
    if not (bin_width > 0 and math.isfinite(bin_width)):
        return []
    narrowest = NARROWEST * min(1.0, bin_width / BIN_WIDTH)
    q = transmission_map(data.shape[:2], geometry).q
    keep = valid & np.isfinite(data) & np.isfinite(q)
    if not keep.any():
        return []
    q_values, intensity = q[keep], np.asarray(data, dtype=np.float64)[keep]
    edges = np.arange(float(q_values.min()), float(q_values.max()) + bin_width, bin_width)
    counts, _ = np.histogram(q_values, edges)
    sums, _ = np.histogram(q_values, edges, weights=intensity)
    centers = 0.5 * (edges[1:] + edges[:-1])
    finite = counts >= MIN_PIXELS_PER_BIN
    if finite.sum() < 12:
        return []
    profile = np.where(finite, sums / np.maximum(counts, 1), np.nan)
    scaled = np.log1p(np.where(finite, profile, np.nanmin(profile)) - np.nanmin(profile))
    from scipy.signal import find_peaks

    found, properties = find_peaks(scaled, prominence=RING_PROMINENCE, distance=3)
    found = np.sort(found[np.argsort(properties["prominences"])[::-1][:MAX_RINGS]])
    positions = []
    for number, index in enumerate(found):
        gaps = [abs(centers[index] - centers[other]) for other in (found[number - 1:number].tolist()
                                                                   + found[number + 1:number + 2].tolist())]
        half = max(6 * bin_width, min([WINDOW, *(0.5 * gap for gap in gaps)]))
        inside = finite & (np.abs(centers - centers[index]) < half)
        if inside.sum() < 8:
            continue
        xs, ys = centers[inside], profile[inside]
        start = (float(ys.max() - np.median(ys)), float(centers[index]), min(0.004, 3.0 * bin_width),
                 float(np.median(ys)), 0.0)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", OptimizeWarning)
                params, _ = curve_fit(_gaussian_line, xs, ys, p0=start, maxfev=4000)
        except (RuntimeError, ValueError):
            continue
        amplitude, center, width = params[0], params[1], abs(params[2])
        outside = np.abs(xs - center) > 3 * width
        noise = float(np.std(ys[outside])) if outside.sum() > 4 else float(np.std(ys))
        if amplitude > MIN_SIGNIFICANCE * noise and abs(center - centers[index]) < 0.5 * half \
                and narrowest < width < 0.015:
            positions.append(float(center))
    return positions


def best_by_lines(checks: Sequence[Optional[dict]], minimum_lines: int = 3, *,
                  compare_reference_lines: Optional[Sequence[bool]] = None) -> Optional[int]:
    """Choose the smallest relative error, comparing the same indexed lines for a confirmed guided fit."""
    reference = set()
    if compare_reference_lines is not None and checks and checks[0]:
        reference = {line["q"] for line in checks[0]["lines"]}
    usable = []
    for index, check in enumerate(checks):
        if not check or check.get("lines_checked", 0) < minimum_lines:
            continue
        error = check["mean_relative"]
        if reference and len(reference) >= minimum_lines and compare_reference_lines[index]:
            # A harmonic alias can have a small q error on a different set of orders.
            # Compare all reflections that independently confirm the first indexing.
            errors = {line["q"]: abs(line["dq"]) / line["q"] for line in check["lines"]}
            if not reference <= errors.keys():
                continue
            error = sum(errors[q] for q in sorted(reference)) / len(reference)
        usable.append((error, index))
    return min(usable)[1] if usable else None


def tilt_effect(shape: Sequence[int], *, center_x_px: float, center_y_px: float, distance_mm: float,
                pixel_size_x_m: float, pixel_size_y_m: float, wavelength_angstrom: float,
                rotations_deg: Sequence[float], q_from: float = 0.0, valid: Optional[np.ndarray] = None,
                step: int = 2) -> Optional[float]:
    """The largest |Δq/q| between the detector tilted by pyFAI's ``rotations_deg`` and the same detector untilted, at
    the same direct-beam centre (canonical) and sample–direct-beam distance, over the pixels at q ≥ ``q_from`` (every
    ``step``-th pixel in each direction: the difference is smooth); ``None`` without tilt or without such pixels."""
    if not any(float(angle) for angle in rotations_deg[:2]):
        return None
    common = (pixel_size_x_m, pixel_size_y_m, distance_mm * 1e-3, center_x_px, center_y_px, wavelength_angstrom)
    tilted = DetectorGeometry(*common, rot1_rad=math.radians(rotations_deg[0]),
                              rot2_rad=math.radians(rotations_deg[1]), rot3_rad=math.radians(rotations_deg[2]))
    flat = DetectorGeometry(*common)
    x, y = pixel_center_displacements(tuple(int(n) for n in shape[:2]), flat)
    keep = (slice(None, None, step), slice(None, None, step))
    x, y = x[keep], y[keep]
    q_flat = transmission_q(*lab_rays(flat, x, y), flat.wavevector_inv_angstrom)[0]
    q_tilted = transmission_q(*lab_rays(tilted, x, y), tilted.wavevector_inv_angstrom)[0]
    use = (q_flat >= max(q_from, 1e-6)) & np.isfinite(q_tilted)
    if valid is not None:
        use &= np.asarray(valid, dtype=bool)[keep]
    if not use.any():
        return None
    return float(np.max(np.abs(q_tilted[use] / q_flat[use] - 1.0)))


__all__ = ["best_by_lines", "check_lines", "line_bin", "tilt_effect"]
