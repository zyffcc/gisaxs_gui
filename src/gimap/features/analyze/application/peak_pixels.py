"""The pixel checks of the peaks of a GIWAXS or transmission frame's I(q) (``domain/peak_pixels.py``): ring coverage,
a gap or beamstop edge across the peak, saturated pixels in it, and in how many directions the ring stands out. The automatic analysis asks for them through
``AnalyzeAutomation.peak_pixel_checks``.

``saturated_bins`` says where any curve of a frame averages saturated pixels, for Fit Peaks in a Window, its batch
fit and the peak traces of a Series map."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from ..domain.gisaxs import gisaxs_maps
from ..domain.giwaxs import giwaxs_maps, q_from_two_theta
from ..domain.models import GISAXS, GIWAXS, TRANSMISSION
from ..domain.peak_pixels import full_scale, peak_pixels, saturated_mask
from ..domain.sources import curve_source_mask
from ..domain.transmission import transmission_maps
from .models import FrameAnalysis


def saturation_level(analysis: FrameAnalysis) -> Optional[float]:
    """The raw value from which a pixel is saturated: the valid range's maximum when one is set, else the counter's
    full scale when the frame reaches it (a single frame: a sum's top value says nothing of one frame's counter)."""
    level = analysis.corrections.maximum
    if level is None and not analysis.summed_frames:
        level = full_scale(np.asarray(analysis.raw_data if analysis.raw_data is not None else analysis.data))
    return None if level is None else float(level)


def peak_pixel_checks(analysis: Optional[FrameAnalysis], peaks: Iterable[tuple[float, float]]) -> list[dict]:
    """One record per ``(q, fwhm)`` in Å⁻¹ (``PeakPixels.record``, with ``ring_presence``); empty without a GIWAXS or
    transmission frame and geometry."""
    peaks = [(float(q), float(fwhm)) for q, fwhm in peaks if q and fwhm and fwhm > 0]
    if analysis is None or analysis.geometry is None or analysis.kind not in (GIWAXS, TRANSMISSION) or not peaks:
        return []
    maps = (transmission_maps if analysis.kind == TRANSMISSION else giwaxs_maps)(analysis.shape, analysis.geometry)
    valid = np.asarray(analysis.valid, dtype=bool)
    if analysis.filled_pixels is not None:
        valid = valid & ~analysis.filled_pixels
    raw = np.asarray(analysis.raw_data if analysis.raw_data is not None else analysis.data)
    level = saturation_level(analysis)
    saturated = None if level is None else saturated_mask(raw, level)
    q = maps.q.astype(np.float64)
    image = np.asarray(analysis.data, dtype=np.float64)
    return [peak_pixels(q, maps.chi_deg, maps.above_horizon, valid, centre, fwhm, saturated, level, image).record()
            for centre, fwhm in peaks]


def _pixel_x(analysis: FrameAnalysis, label: str, shape):
    """The maps of the frame and each pixel's value on a curve's x axis (``None`` for an axis not in q)."""
    geometry, kind = analysis.geometry, analysis.reduction.kind
    if kind == GISAXS:
        maps = gisaxs_maps(shape, geometry)
        if label.startswith("qy ("):
            return maps, maps.qy
        if label.startswith("qz ("):
            return maps, maps.qz
        return maps, (np.hypot(maps.qy, maps.qz) if label.startswith("q (") else None)
    maps = transmission_maps(shape, geometry) if kind == TRANSMISSION else giwaxs_maps(shape, geometry)
    if label.startswith(("q (", "2θ")):
        return maps, maps.q
    if label.startswith("qz ("):
        return maps, maps.qz
    return maps, (maps.q_parallel if label.startswith("q∥ (") else None)


def saturated_bins(analysis: Optional[FrameAnalysis], key: str) -> tuple[tuple[float, int], ...]:
    """Where curve ``key`` averages saturated pixels (``domain.peak_pixels.saturated_mask``): ``(x, pixels)`` for each
    bin of the curve that has any, x on the curve's axis (q in Å⁻¹ for a curve in 2θ). Empty when no level is known,
    nothing is saturated, or the curve's axis is not one of q (an I(χ) profile)."""
    if analysis is None or analysis.geometry is None or analysis.reduction is None:
        return ()
    curve = analysis.reduction.curve(key)
    if curve is None or curve.is_empty or key == "azimuthal" or np.asarray(curve.x).size < 2:
        return ()
    level = saturation_level(analysis)
    raw = np.asarray(analysis.raw_data if analysis.raw_data is not None else analysis.data)
    if level is None or raw.ndim != 2 or not np.any(raw >= level):
        return ()
    saturated = saturated_mask(raw, level)
    if not saturated.any():
        return ()
    label = str(curve.x_label)
    maps, x_map = _pixel_x(analysis, label, raw.shape)
    if x_map is None:
        return ()
    valid = np.asarray(analysis.valid, dtype=bool)
    if analysis.filled_pixels is not None:  # (mirror-filled pixels are copies, not measured ones)
        valid = valid & ~analysis.filled_pixels
    try:
        inside = curve_source_mask(curve, valid, maps)
    except (KeyError, ValueError):
        return ()
    x = np.asarray(x_map, dtype=float)[inside & saturated]
    centres = np.asarray(curve.x, dtype=float)
    if label.startswith("2θ"):
        centres = q_from_two_theta(centres, analysis.geometry.wavelength_angstrom)
    centres = np.sort(centres[np.isfinite(centres)])
    if x.size == 0 or centres.size < 2:
        return ()
    edges = np.concatenate(([1.5 * centres[0] - 0.5 * centres[1]], 0.5 * (centres[1:] + centres[:-1]),
                            [1.5 * centres[-1] - 0.5 * centres[-2]]))
    x = x[(x >= edges[0]) & (x <= edges[-1])]  # (pixels of the curve's region beyond its q range)
    counts = np.bincount(np.clip(np.searchsorted(edges, x, side="right") - 1, 0, centres.size - 1),
                         minlength=centres.size)
    return tuple((float(centres[index]), int(counts[index])) for index in np.flatnonzero(counts))


def saturated_in_ring(analysis: Optional[FrameAnalysis], window) -> int:
    """The valid pixels at the saturation level whose q lies in the ring band ``window`` (Å⁻¹, every χ): the pixels
    that make the I(χ) ring too low there. 0 when no level is known or the frame has no q map."""
    if analysis is None or analysis.geometry is None or analysis.reduction is None:
        return 0
    level = saturation_level(analysis)
    raw = np.asarray(analysis.raw_data if analysis.raw_data is not None else analysis.data)
    if level is None or raw.ndim != 2 or not np.any(raw >= level):
        return 0
    _maps, q = _pixel_x(analysis, "q (Å⁻¹)", raw.shape)
    if q is None:
        return 0
    valid = np.asarray(analysis.valid, dtype=bool)
    if analysis.filled_pixels is not None:  # (mirror-filled pixels are copies, not measured ones)
        valid = valid & ~analysis.filled_pixels
    low, high = sorted(float(value) for value in window)
    q = np.asarray(q, dtype=float)
    return int(np.count_nonzero(saturated_mask(raw, level) & valid & (q >= low) & (q <= high)))


__all__ = ["peak_pixel_checks", "saturated_bins", "saturated_in_ring", "saturation_level"]
