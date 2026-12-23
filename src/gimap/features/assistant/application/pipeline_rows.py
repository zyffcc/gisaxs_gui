"""The rows of the pipeline's report: the peaks (with how each was fitted), the peak search, the rings."""

from __future__ import annotations

from typing import Optional

from src.gimap.shared.geometry.header_check import header_placeholder
from src.gimap.shared.orientation_notes import two_shares

from ..domain import caveat
from .peak_status import search_record
from .tools import clean

FULL = 15
"""Significant digits kept for the values the report prints (q, d, FWHM, SNR, size; f, σ_f, f_iso, f − f_iso): each
printed number is rounded once, from the value itself (four significant digits first made a size of 29.348 nm
29.35 in the record and '29.4' in the table, next to the 29.3 of the step)."""


def peak_rows(results) -> list[dict]:
    search = results.peak_searches.get("radial")
    if search is None:
        return []
    rows = []
    reference = (results.status or {}).get("calibration_reference_q")
    nearest = min(search.peaks, key=lambda peak: abs(peak.q - reference), default=None) if reference else None
    for peak in search.peaks:
        sector = min(results.sector_rows, key=lambda row: abs(row.q - peak.q), default=None)
        if sector is not None and abs(sector.q - peak.q) > 0.5 * peak.fwhm:
            sector = None
        size = min(results.sizes, key=lambda item: abs(item.q - peak.q), default=None)
        if size is not None and abs(size.q - peak.q) > 0.5 * peak.fwhm:
            size = None
        row = {
            "q": peak.q, "d_A": peak.d, "fwhm": peak.fwhm, "snr": peak.snr, "flags": list(peak.flags),
            "caveat": caveat(peak),
            "orientation": None if sector is None else sector.preference,
            "ratio_out_in": None if sector is None else sector.ratio,
            "ratio_out_in_err": None if sector is None else sector.ratio_err,
            "size_nm": None if size is None or size.size is None else size.size / 10.0,
            "size_err_nm": None if size is None or size.size_err is None else size.size_err / 10.0,
            "size_is_lower_bound": None if size is None else size.lower_bound,
            "size_note": None if size is None else size.reason,
        }
        rings = getattr(results, "rings", ())
        ring = next((item for item in rings if min(item.q_window) <= peak.q <= max(item.q_window)), None)
        shares = two_shares((ring.pole_figure or {}).get("systematics")) if ring is not None else ""
        if shares:  # (the peak table defers to the ring's answer: its sectors compare intensity per pixel)
            row["two_directions"] = shares
        if getattr(peak, "joint_with", ()):  # fitted together with these neighbours (radial_peaks._fit_neighbours_together)
            row["fitted_with"] = [float(q) for q in peak.joint_with]
        pixels = min(results.peak_pixels, key=lambda item: abs(item["q"] - peak.q), default=None)
        if pixels is not None and abs(pixels["q"] - peak.q) <= 0.5 * peak.fwhm:
            row.update({key: pixels.get(key) for key in ("ring_coverage", "low_ring_coverage", "gap_edge",
                                                         "saturated_pixels", "saturation_level")})
        if peak is nearest and abs(peak.q - reference) <= max(0.5 * peak.fwhm, 1e-3 * reference):
            row["calibration_reference"] = True  # the distance was set so that this peak lies at its known spacing
        row = clean(row, digits=FULL)
        fit = peak_fit(search, peak)
        if fit is not None:
            row["fit"] = fit
        rows.append(row)
    return rows


JOINT_MODEL = "Gaussians of neighbouring peaks fitted together on one local linear background"
PSEUDO_VOIGT_MODEL = "pseudo-Voigt on a local linear background (the Gaussian missed its tails)"


def peak_fit(search, peak) -> Optional[dict]:
    """How one peak was fitted and the points it was fitted to (the Results' fit details; not for the AI)."""
    if not peak.window or search.data_y.size == 0:
        return None
    low, high = peak.window
    inside = (search.baseline_x >= low) & (search.baseline_x <= high)
    # A peak fitted with its neighbours: their Gaussians are part of the model drawn over its window.
    neighbours = [{"q": other.q, "height": other.height, "fwhm": other.fwhm}
                  for other in search.peaks if other is not peak and other.q in getattr(peak, "joint_with", ())]
    record = clean({
        "model": (JOINT_MODEL if neighbours else PSEUDO_VOIGT_MODEL if peak.eta is not None
                  else "Gaussian on a local linear background"),
        "eta": peak.eta, "eta_err": peak.eta_err if peak.eta is not None else None,
        "gaussian_reduced_chi2": peak.gaussian_chi2,
        "window": [low, high], "points": int(inside.sum()),
        "height": peak.height, "background": peak.background, "slope": peak.slope, "area": peak.area,
        "area_err": peak.area_err,
        "q_err": peak.q_err, "d_err_A": peak.d_err, "fwhm_err": peak.fwhm_err, "reduced_chi2": peak.reduced_chi2,
    }, digits=FULL)
    if neighbours:
        record["neighbours"] = clean(neighbours, digits=FULL)
    record.update(x=search.baseline_x[inside].tolist(), y=search.data_y[inside].tolist(),
                  sigma=search.data_sigma[inside].tolist())
    return record


def peak_search(results) -> Optional[dict]:
    search = results.peak_searches.get("radial")
    if search is None:
        return None
    # ``points``: the I(q) points searched (not bins: sparse bins are joined into one point); ``radial_bins``: the
    # bins of the reduction, as <stem>_analysis.json gives them (``binning``), when the status says.
    record = {"q_range": list(search.x_range), **search_record(search), "bin_width": search.step,
              "background_window": search.background_window, "min_snr": search.min_snr,
              "min_relative_height": search.min_relative_height,
              "candidates": search.candidates, "max_peaks": search.max_peaks, "truncated": search.truncated}
    bins = ((getattr(results, "status", None) or {}).get("binning") or {}).get("radial_bins")
    if bins:
        record = {**record, "radial_bins": bins}
    return clean(record)


def ring_row(ring) -> dict:
    low, high = ring.q_window
    row = clean({
        "q": 0.5 * (low + high), "q_window": ring.q_window, "coverage": ring.coverage,
        "weighted_coverage": ring.weighted_coverage, "herman": ring.herman, "herman_err": ring.herman_err,
        "herman_isotropic": ring.herman_isotropic, "herman_excess": ring.herman_excess,
        "texture_margin": ring.texture_margin, "herman_thick_film": ring.herman_thick_film,
        "texture": ring.texture, "reason": ring.reason,
        "maxima": ring.maxima, "notes": ring.notes, "missing": ring.missing, "shadowed": ring.shadowed,
    })
    row.update(clean({"q_window": ring.q_window, "q": (low + high) / 2,
                      "herman": ring.herman, "herman_err": ring.herman_err, "herman_isotropic": ring.herman_isotropic,
                      "herman_excess": ring.herman_excess}, digits=FULL))
    if ring.orientation_settings:
        row["orientation_settings"] = clean(ring.orientation_settings, digits=FULL)
    if ring.pole_figure:
        row["pole_figure"] = clean(ring.pole_figure, digits=FULL)
        row["herman_systematic_range"] = (row["pole_figure"].get("systematics") or {}).get("range")
    return row


def header_values(header: Optional[dict]) -> dict:
    """The detector distance (mm) and wavelength (Å) the frame's header states, as the report records them to compare
    with the geometry used. An unset detector server's 1.0 m and 1.0 Å (``header_check.header_placeholder``) state
    none: both are then ``None`` and ``header_placeholder`` says why."""
    header = header or {}
    distance, wavelength = header.get("distance_mm"), header.get("wavelength_angstrom")
    try:
        metres = float(distance) / 1e3
    except (TypeError, ValueError):
        metres = None
    if header_placeholder(metres, wavelength):
        return {"header_distance_mm": None, "header_wavelength_A": None, "header_placeholder": True}
    return {"header_distance_mm": distance, "header_wavelength_A": wavelength}


__all__ = ["header_values", "peak_fit", "peak_rows", "peak_search", "ring_row"]
