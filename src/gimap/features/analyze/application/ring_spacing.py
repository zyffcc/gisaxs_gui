"""Use case: d of one peak of Fit Peaks in a Window along its ring (GIWAXS), and how far the geometry moves it.

The frame's pixels in the window are binned into sectors of signed χ on the bins of the window as the reduction bins the
full ring (its image, error model and Lorentz sum; the pixels valid, above the horizon, not filled from the mirror
side) and handed to
``domain/ring_spacing.py``. Two geometry shifts are computed on the pixels of the peak in each sector (within half
its FWHM of its centre), to first order: the beam centre 1 pixel lower (a vertical beam-centre or sample-height
error moves q by about cos χ, as an in-plane stress does), and refraction in the film: α_c and α_i each raised by 0.01°
when q_z is corrected for it, or, when it is not, α_c at the largest of common films at the wavelength (the bias of
leaving it out; without the correction |q| does not depend on α_i).
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np

from ....shared.refraction_notes import assumed_critical
from ....shared.version import SOFTWARE
from ..domain.binning import BinnedMean
from ..domain.curve_errors import pixel_errors
from ..domain.giwaxs import giwaxs_maps
from ..domain.models import GIWAXS
from ..domain.ring_spacing import SECTOR_DEG, SIDES, RingSpacing, along_ring, fit_sector, sectors_of_chi
from .models import FrameAnalysis
from .ports import CurveWriter
from .reduction_errors import reduction_errors

BEAM_Y = "beam_y"
BEAM_X = "beam_x"
CRITICAL = "critical"
INCIDENCE = "incidence"
REFRACTION = "refraction"
CRITICAL_STEP = 0.01
"""The step of α_c and of α_i (degrees) whose effect is given."""
REFRACTION_MATTERS = 0.001
"""Leaving refraction out matters when it moves the relative difference by more than this, or by half of it."""
NEEDS_GIWAXS = "d along the ring needs a GIWAXS frame with a geometry and a fit of the full ring I(q)"
NEEDS_PEAK = "choose a peak of the fit"
NEEDS_INCIDENCE = ("enter the measured incidence angle in the αi field above the image first: without it the sample "
                   "horizon and χ are wrong")


def _moved_q(analysis: FrameAnalysis, geometry, mask: np.ndarray, base: np.ndarray) -> np.ndarray:
    """The change of q of the pixels ``mask`` for ``geometry``; NaN where a pixel is not usable there (below the horizon
    or the critical angle), so that it does not enter the mean."""
    maps = giwaxs_maps(analysis.shape, geometry)
    moved = maps.q[mask].astype(np.float64) - base
    moved[~maps.above_horizon[mask]] = np.nan
    return moved


def _number(value: float) -> Optional[float]:
    return float(value) if math.isfinite(value) else None


def _mean_shift(delta: np.ndarray) -> float:
    finite = delta[np.isfinite(delta)]
    return float(np.mean(finite)) if finite.size else math.nan


def ring_spacing(analysis: Optional[FrameAnalysis], fit, index: int, width: float = SECTOR_DEG) -> RingSpacing:
    """d of peak ``index`` (0-based) of ``fit`` (the window's fit of the full ring) against sin²ψ."""
    if (analysis is None or analysis.geometry is None or analysis.kind != GIWAXS or fit is None or not fit.ok
            or not fit.shapes):
        raise ValueError(NEEDS_GIWAXS)
    if analysis.incidence_preview or not math.isfinite(float(analysis.geometry.incidence_deg)):
        raise ValueError(NEEDS_INCIDENCE)
    if not 0 <= index < len(fit.peaks):
        raise ValueError(NEEDS_PEAK)
    geometry = analysis.geometry
    maps = giwaxs_maps(analysis.shape, geometry)
    usable = np.asarray(analysis.valid, dtype=bool) & maps.above_horizon
    if analysis.filled_pixels is not None:
        usable &= ~np.asarray(analysis.filled_pixels, dtype=bool)
    low, high = (float(value) for value in fit.window)
    inside = usable & (maps.q >= low) & (maps.q <= high)
    image = np.asarray(analysis.data, dtype=np.float64)
    errors = pixel_errors(reduction_errors(analysis.corrections, vars(analysis)))
    bins = max(8, int(np.count_nonzero((np.asarray(fit.x) >= low) & (np.asarray(fit.x) <= high))))
    peak = fit.peaks[index]
    on_peak = inside & (np.abs(maps.q - peak.center) <= 0.5 * peak.fwhm)
    chi = maps.chi_deg
    lorentz = bool(getattr(analysis.corrections, "lorentz", False))
    shifted = {BEAM_Y: replace(geometry, beam_center_y_px=geometry.beam_center_y_px + 1.0),
               BEAM_X: replace(geometry, beam_center_x_px=geometry.beam_center_x_px + 1.0)}
    if geometry.refraction:
        shifted[CRITICAL] = replace(geometry, critical_angle_deg=geometry.critical_angle_deg + CRITICAL_STEP)
        shifted[INCIDENCE] = replace(geometry, incidence_deg=geometry.incidence_deg + CRITICAL_STEP)
        critical = geometry.critical_angle_deg
    else:
        critical = assumed_critical(geometry.wavelength_angstrom)
        shifted[REFRACTION] = replace(geometry, critical_angle_deg=critical)
    base_q = maps.q[on_peak].astype(np.float64)
    moved = {name: _moved_q(analysis, other, on_peak, base_q) for name, other in shifted.items()}
    chi_on_peak = chi[on_peak]
    sectors, shifts = [], {name: [] for name in moved}
    for chi_low, chi_high in sectors_of_chi(width):
        mask = inside & (chi >= chi_low) & (chi < chi_high)
        accumulator = BinnedMean.linear(low, high, bins)
        accumulator.add(maps.q[mask], image[mask], errors=errors.subset(mask))
        x, mean, sigma, pixels = accumulator.result(counts=errors.subset(mask), merge=not lorentz)
        if lorentz:  # as the full ring's I(q): the sum of the Lorentz-weighted pixels
            mean, sigma = mean * pixels, sigma * pixels
        ring = (chi_on_peak >= chi_low) & (chi_on_peak < chi_high)
        sin2 = float(np.mean(np.sin(np.radians(chi_on_peak[ring])) ** 2)) if ring.any() else math.nan
        sectors.append(fit_sector(fit, index, (chi_low, chi_high), x, mean, sigma, sin2))
        for name, delta in moved.items():
            shifts[name].append(_mean_shift(delta[ring]) if ring.any() else math.nan)
    result = along_ring(index, sectors, shifts)
    return replace(result, values={**result.values, "critical": f"{critical:.3f}"})


def pixels(shift: float) -> str:
    """A signed number of pixels: +1.5, +12, +130 (no exponent)."""
    return f"{shift:+.0f}" if abs(shift) >= 10 else f"{shift:+.2g}"


def beam_x_correction(result: RingSpacing) -> float:
    """The change of Beam centre x (pixels) that would bring the two sides of the beam together, to first order (a
    sample roll moves them apart too); NaN without a difference of the sides or its change."""
    per_pixel = result.side_changes.get(BEAM_X, math.nan)
    if not (math.isfinite(result.sides) and math.isfinite(per_pixel) and abs(per_pixel) > 1e-12):
        return math.nan
    return -result.sides / per_pixel


def refraction_matters(result: RingSpacing) -> bool:
    """Whether leaving the film's refraction out (α_c not set) moves the relative difference by more than
    ``REFRACTION_MATTERS`` or half of it."""
    change = result.changes.get(REFRACTION, math.nan)
    if not math.isfinite(change) or not math.isfinite(result.relative):
        return False
    return abs(change) > max(REFRACTION_MATTERS, 0.5 * abs(result.relative))


COLUMNS = ("chi from (deg)", "chi to (deg)", "sin2 psi", "q (1/A)", "q err", "d (A)", "d err", "FWHM (1/A)",
           "chi2_red", "points", "left out")
"""The columns of the table: one row per sector of χ."""


def ring_spacing_comments(result: RingSpacing, window, geometry) -> list[str]:
    """The ``#`` lines of the table: what was fitted, from which frame, and the line through the sectors."""
    setup, peak = window.setup, window.fit.peaks[result.peak]
    lines = [
        "GIMaP Analyze: d of one peak along its ring (sin^2 psi)", f"software: {SOFTWARE}", f"source: {window.source}",
        f"window: q = {setup.window[0]:.6g} to {setup.window[1]:.6g} 1/A; peak {result.peak + 1} of the full ring's fit "
        f"at q = {peak.center:.6g} 1/A",
        f"sectors: {SECTOR_DEG:g} deg of signed chi; in each, the full ring's peaks and halo with their shape (eta, "
        "the halo's form) fixed, the centres, FWHM (0.5-2 x the ring's), areas, the halo's amplitude and the straight "
        "background free",
        "line: d(psi) = d_perp + (d_par - d_perp) sin^2 psi, weighted, through the sectors; the two sides of each |chi| "
        "averaged; errors scaled by sqrt(chi2_red) when it is above 1",
        f"geometry: beam centre ({geometry.beam_center_x_px:.6g}, {geometry.beam_center_y_px:.6g}) px, "
        f"incidence {geometry.incidence_deg:.4g} deg, critical angle "
        + (f"{geometry.critical_angle_deg:.4g} deg (q_z inside the film)" if geometry.refraction
           else "not set (q_z in vacuum)"),
    ]
    record = result.record()
    if result.determined:
        lines.append(f"d_perp = {result.d_perp:.6g} +- {result.d_perp_err:.2g} A, d_par = {result.d_par:.6g} +- "
                     f"{result.d_par_err:.2g} A, (d_par - d_perp)/d_perp = {100 * result.relative:.4g} +- "
                     f"{100 * result.relative_err:.2g} %, line chi2_red = {result.chi2_red:.3g}, "
                     f"{result.used} directions")
    else:
        lines.append(f"not determined: {record['not_determined']}")
    lines.extend(record["notes"])
    if math.isfinite(result.sides):
        lines.append(f"two sides: d(+chi)/d(-chi) - 1 = {100 * result.sides:.3g} +- {100 * result.sides_err:.2g} %"
                     + (f"; Beam centre x {pixels(beam_x_correction(result))} px would bring them together (or a "
                        "sample roll)" if math.isfinite(beam_x_correction(result)) else ""))
    for name, words in ((BEAM_Y, "beam centre 1 px lower"), (CRITICAL, f"critical angle +{CRITICAL_STEP:g} deg"),
                        (INCIDENCE, f"incidence +{CRITICAL_STEP:g} deg"),
                        (REFRACTION, f"critical angle {result.values.get('critical', '')} deg instead of none")):
        if name in result.changes and math.isfinite(result.changes[name]):
            lines.append(f"(d_par - d_perp)/d_perp moves by {100 * result.changes[name]:+.3g} percentage points "
                         f"with the {words}")
    if REFRACTION in result.changes and refraction_matters(result):
        lines.append("CHECK: (d_par - d_perp)/d_perp is not settled until the film's critical angle is set: it lies "
                     f"between {100 * result.relative:.3g} % and "
                     f"{100 * (result.relative + result.changes[REFRACTION]):.3g} %")
    lines.append(record["errors_are"])
    return lines


def write_ring_spacing(writer: CurveWriter, result: RingSpacing, window, geometry, path: Path) -> Path:
    """The sectors as a table at ``path`` (``ring_spacing_comments`` above them) and ``<name>.json`` beside it."""
    path = Path(path)
    comments = [*ring_spacing_comments(result, window, geometry),
                f"record with the settings: {path.with_suffix('.json').name}"]
    rows = []
    for sector in result.sectors:
        row = sector.record()
        rows.append([row["chi_low_deg"], row["chi_high_deg"], *(math.nan if row[key] is None else row[key] for key in (
            "sin2_psi", "q_inv_A", "q_err_inv_A", "d_A", "d_err_A", "fwhm_inv_A", "chi2_reduced")),
            row["points"], row.get("left_out", "")])
    written = writer.write_table(path, comments, list(COLUMNS), rows)
    writer.write_record(path.with_suffix(".json"), ring_spacing_record(result, window, geometry))
    return written


def ring_spacing_record(result: RingSpacing, window, geometry) -> dict:
    """The record of a d along the ring (the JSON beside its table, and what its Methods paragraph is made from)."""
    return {"software": SOFTWARE, "source": window.source, "kind": "d along the ring",
            "window_q_inv_A": list(window.setup.window), "peak_q_inv_A": window.fit.peaks[result.peak].center,
            "halo": window.fit.halo is not None, "sides_apart": SIDES in result.notes,
            "incidence_deg": geometry.incidence_deg,
            "critical_angle_deg": geometry.critical_angle_deg if geometry.refraction else None,
            "beam_center_px": [geometry.beam_center_x_px, geometry.beam_center_y_px],
            "beam_center_x_change_to_join_sides_px": _number(beam_x_correction(result)), **result.record()}


__all__ = ["BEAM_X", "BEAM_Y", "COLUMNS", "beam_x_correction", "pixels", "CRITICAL", "INCIDENCE", "NEEDS_GIWAXS", "NEEDS_INCIDENCE", "NEEDS_PEAK", "REFRACTION", "refraction_matters",
           "ring_spacing", "ring_spacing_comments", "ring_spacing_record", "write_ring_spacing"]
