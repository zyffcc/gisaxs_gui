"""The pixel checks of the peaks of a GIWAXS frame's I(q) (``domain/peak_pixels.py``): ring coverage, a gap or
beamstop edge across the peak, saturated pixels in it. The automatic analysis asks for them through
``AnalyzeAutomation.peak_pixel_checks``."""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from ..domain.giwaxs import giwaxs_maps
from ..domain.models import GIWAXS
from ..domain.peak_pixels import full_scale, peak_pixels, saturated_mask
from .models import FrameAnalysis


def peak_pixel_checks(analysis: Optional[FrameAnalysis], peaks: Iterable[tuple[float, float]]) -> list[dict]:
    """One record per ``(q, fwhm)`` in Å⁻¹ (``PeakPixels.record``); empty without a GIWAXS frame and geometry."""
    peaks = [(float(q), float(fwhm)) for q, fwhm in peaks if q and fwhm and fwhm > 0]
    if analysis is None or analysis.geometry is None or analysis.kind != GIWAXS or not peaks:
        return []
    maps = giwaxs_maps(analysis.shape, analysis.geometry)
    valid = np.asarray(analysis.valid, dtype=bool)
    if analysis.filled_pixels is not None:
        valid = valid & ~analysis.filled_pixels
    raw = np.asarray(analysis.raw_data if analysis.raw_data is not None else analysis.data)
    level = analysis.corrections.maximum
    if level is None and not analysis.summed_frames:  # a sum's top value says nothing of one frame's counter
        level = full_scale(raw)
    saturated = None if level is None else saturated_mask(raw, float(level))
    q = maps.q.astype(np.float64)
    return [peak_pixels(q, maps.chi_deg, maps.above_horizon, valid, centre, fwhm, saturated, level).record()
            for centre, fwhm in peaks]


__all__ = ["peak_pixel_checks"]
