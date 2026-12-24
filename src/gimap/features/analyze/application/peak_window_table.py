"""The table that a saved window fit writes (``write_window_table``): the columns of every peak, their values, and
the ``#`` lines on the window, the model, the errors, χ²ᵣ and the Scherrer size.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.gimap.shared.version import SOFTWARE
from ....shared.mesophase_text import IN_PLANE, structure_text
from ..domain.peak_window import AT_EDGE, HALO_REFERENCE, not_determined, POSITION_FIELDS
from .peak_window import (
    AXIS_ASCII, AXIS_NAMES, BOX_CURVE, COMBINED_ERRORS, HALO_WORDS, L_ALONG, no_peak_note, PeakRow, SATURATED_PEAK,
    SHAPE_WORDS, SPACING_IS, WindowResult, WindowSetup, XC_MEANING,
)
from .peak_window_footprint import SENSITIVITY
from .peak_window_narrow import narrow_comment
from .peak_window_provenance import cut_line, frame_lines
from .ports import CurveWriter
from .window_reflections import reflection_comments


TABLE_COLUMNS = ("peak", "q (1/A)", "q err (1/A)", "q window spread (1/A)", "d (A)", "d err (A)", "FWHM (1/A)",
                 "FWHM err (1/A)", "area", "area err", "area (% of largest)", "area in window", "height", "L (nm)",
                 "L err (nm)", "L is", "note")
AXIS_COLUMNS = {"q (1/A)": "{axis} (1/A)", "q err (1/A)": "{axis} err (1/A)",
                "q window spread (1/A)": "{axis} window spread (1/A)", "d (A)": "2pi/|{axis}| (A)",
                "d err (A)": "2pi/|{axis}| err (A)", "L (nm)": "L along {axis} (nm)",
                "L err (nm)": "L along {axis} err (nm)"}


NM_COLUMNS = {"d (A)": "2pi/q (nm)", "d err (A)": "2pi/q err (nm)"}
"""The spacing columns of a fit on a GISAXS frame (``WindowResult.small_angle``): 2π/q in nm."""


def table_columns(result: "WindowResult") -> list[str]:
    """``TABLE_COLUMNS``; of a cut of a q box along q_z or q∥, its q, d and L named by the axis (``qz (1/A)``,
    ``2pi/|qz| (A)``, ``L along qz (nm)``); of a GISAXS frame, 2π/q in nm (``NM_COLUMNS``)."""
    if not result.axis:
        return [NM_COLUMNS.get(column, column) if result.small_angle else column for column in TABLE_COLUMNS]
    name = AXIS_ASCII[result.axis]
    return [AXIS_COLUMNS[column].format(axis=name) if column in AXIS_COLUMNS else column for column in TABLE_COLUMNS]


RELATIVE_AREA = ("area (% of largest): each peak's area relative to the largest in the window, the strongest peak "
                 "(100); intensities as reduced, so the corrections of Mask & corrections change them; the areas of "
                 "two phases' peaks are not their amounts (structure factor, multiplicity, texture and absorption "
                 "differ)")


def with_saturation(result: Optional["WindowResult"], bins, q) -> Optional["WindowResult"]:
    """``result`` with a note on every peak that has saturated pixels within half its FWHM on the detector (its own
    width and the footprint's, as fitted) and half a step of the curve ``q`` — ``bins``: ``peak_pixels.saturated_bins``
    of the curve fitted."""
    if result is None or not bins or not result.rows:
        return result
    where = np.array([position for position, _count in bins], dtype=float)
    pixels = np.array([count for _position, count in bins], dtype=int)
    steps = np.diff(np.sort(np.asarray(q, dtype=float)))
    half_step = 0.5 * float(np.median(steps[steps > 0])) if np.any(steps > 0) else 0.0
    rows = []
    for row in result.rows:
        width = math.hypot(row.fwhm, row.broadening) if math.isfinite(row.fwhm) and row.fwhm > 0 else 0.0
        half = 0.5 * width
        count = int(pixels[np.abs(where - row.q) <= half + half_step].sum()) if math.isfinite(row.q) else 0
        note = SATURATED_PEAK.format(n=count) if count else ""
        rows.append(replace(row, note="; ".join(part for part in (row.note, note) if part), saturated=count))
    return replace(result, rows=tuple(rows))


def saturated_pixels(result: Optional["WindowResult"]) -> int:
    """Saturated pixels under the peaks of a fit (``with_saturation``)."""
    return sum(row.saturated for row in result.rows) if result is not None else 0


def relative_areas(rows) -> list[Optional[float]]:
    """Each peak's area in % of the largest (the strongest peak: 100); ``None`` for an area that is not a positive
    number or of a peak whose centre stopped at an edge of the window (the tail of something outside it, not a peak
    to compare with), and for all when none is, or one of several (nothing to compare it with)."""
    areas = [row.area if row.area is not None and math.isfinite(row.area) and row.area > 0
             and AT_EDGE not in row.note.split("; ") else None for row in rows]
    areas = areas if len(rows) < 2 or sum(area is not None for area in areas) >= 2 else [None] * len(rows)
    largest = max((area for area in areas if area is not None), default=None)
    return [None if area is None or largest is None else 100.0 * area / largest for area in areas]


def table_rows(result: WindowResult) -> list[list[Any]]:
    """One row per peak (``TABLE_COLUMNS``); NaN or None: no value."""
    rows = []
    shares = relative_areas(result.rows)
    for row, share in zip(result.rows, shares):
        kind = "" if row.size_nm is None else ("lower bound" if row.size_lower_bound else "value")
        q, q_err, d, d_err, fwhm, fwhm_err = undetermined_empty(row)
        if result.small_angle and not result.axis:  # (2π/q in nm)
            d, d_err = d / 10.0, d_err / 10.0
        spread = row.window_spread if row.window_spread is not None and math.isfinite(q) else math.nan
        rows.append([row.number, q, q_err, spread, d, d_err, fwhm, fwhm_err, row.area, row.area_err,
                     math.nan if share is None else share, row.area_window, row.height,
                     row.size_nm if row.size_nm is not None else math.nan,
                     row.size_err_nm if row.size_err_nm is not None else math.nan, kind,
                     "; ".join(part for part in (row.note, where_stopped(row), row.size_note if row.size_nm is None
                                                 else "") if part)])
    return rows


def undetermined_empty(row: PeakRow) -> tuple[float, ...]:
    """q, q err, d, d err, FWHM and FWHM err of ``row``, NaN (no value) where its fit does not determine them
    (``not_determined``: a centre at the window's edge, a width at its limit)."""
    missing = not_determined(row.note)
    return tuple(math.nan if name in missing or getattr(row, name) is None else float(getattr(row, name))
                 for name in POSITION_FIELDS)


def where_stopped(row: PeakRow) -> str:
    """Where the fit stopped for a value it does not determine (the note beside an empty cell); "" otherwise."""
    missing = not_determined(row.note)
    if "q" in missing and row.q is not None and math.isfinite(row.q):
        if AT_EDGE in row.note.split("; "):
            return f"centre stopped at q = {row.q:.5g} 1/A"
        return f"no significant peak: the fit ended at q = {row.q:.5g} 1/A"
    if "fwhm" in missing and row.fwhm is not None and math.isfinite(row.fwhm):
        return f"FWHM at its limit, {row.fwhm:.4g} 1/A"
    return ""


STATISTICAL = ("the ± of q and d combine the fit's statistical error with how far each peak moves with the window's "
               "edges, the other ± are statistical; none includes the calibration, which moves q and d too: its "
               "distance and λ every peak alike, its beam centre and tilt each ring differently (on the standard, as "
               "much as its line check finds)")
BOUND_ERROR = ("L err of a lower bound: the statistical error of the bound itself, not a range the size lies in "
               "(the size can be any length above L)")
"""What the errors of a window fit include, and what they leave out."""
SCATTERED_CHI2 = 10.0
"""χ²ᵣ above which the scatter about the fit, not the σ of the points, makes the errors (``SCATTERED``)."""
SCATTERED = ("χ²ᵣ = {chi2}: the points scatter about the fit far more than their σ (another peak shape, a missing "
             "peak, a sloping background; for a strong peak the σ of its counts are small); the ± are scaled by "
             "√χ²ᵣ and include how far each peak moves with the window's edges")
TIGHT_CHI2 = 0.2
"""χ²ᵣ below which the points scatter about the fit much less than their σ (``TIGHT``)."""
TIGHT = ("χ²ᵣ = {chi2}: the points scatter about the fit much less than their σ (neighbouring bins share pixels, "
         "or the σ of a summed or smoothed curve are too large); the ± keep the σ of the points and are larger than "
         "the scatter alone would give")


def chi2_note(chi2_red: float) -> str:
    """The note on the errors for a χ²ᵣ far from 1 (``SCATTERED`` above 10, ``TIGHT`` below 0.2), else ""."""
    if not math.isfinite(chi2_red):
        return ""
    template = SCATTERED if chi2_red > SCATTERED_CHI2 else TIGHT if chi2_red < TIGHT_CHI2 else ""
    return template.format(chi2=f"{chi2_red:.3g}") if template else ""


def table_comments(result: WindowResult) -> list[str]:
    fit, setup = result.fit, result.setup
    axis = AXIS_ASCII.get(result.axis, "q")
    lines = [
        "GIMaP Analyze: peaks fitted in a q window", f"software: {SOFTWARE}", f"source: {result.source}",
        *([box_line(result.box)] if result.box else []),
        *([cut_line(result.cut)] if result.cut and cut_line(result.cut) else []),
        f"window: {axis} = {setup.window[0]:.6g} to {setup.window[1]:.6g} 1/A ({fit.points} points)",
        f"model: {SHAPE_WORDS.get(setup.profile, setup.profile)} peaks + halo: {HALO_WORDS[setup.halo]} + straight "
        + ("background; weighted least squares, errors scaled by sqrt(chi2_red) when it is above 1" if fit.weighted
           else "background; unweighted least squares (the curve has no sigma), errors scaled by sqrt(chi2_red), "
           "the residual variance"),
        f"chi2_red: {fit.chi2_red:.4g}",
        STATISTICAL,
        COMBINED_ERRORS,
        *(template.format(**values) for template, values in result.calibration_lines),
        RELATIVE_AREA,
        AREA_UNITS.format(x=axis),
        scherrer_line(setup, result),
    ]
    if fit.weighted and chi2_note(fit.chi2_red):
        lines.append(chi2_note(fit.chi2_red))
    narrowed = narrow_comment(result.narrow, fit.chi2_red, axis)
    if narrowed:
        lines.append(narrowed)
    if any(row.size_nm is not None and row.size_lower_bound for row in result.rows):
        lines.append(BOUND_ERROR)
    if result.axis:
        lines.append(SPACING_IS.format(axis=AXIS_NAMES[result.axis]))
        if result.across_deg is None:  # (across |q| no L is given: ACROSS_NOTE says so)
            lines.append(L_ALONG.format(axis=AXIS_NAMES[result.axis]))
    if result.refraction_note:
        lines.append(result.refraction_note)
    elif result.refraction:
        lines.append("q_z: in vacuum (not corrected for refraction in the film)")
    if result.split_note:
        lines.append(result.split_note)
    if setup.halo == HALO_REFERENCE and setup.amorphous is not None:
        lines.append(f"amorphous curve: {setup.amorphous.source}")
    if fit.halo is not None:
        if math.isfinite(fit.crystallinity):
            lines.append(f"Xc = {fit.crystallinity:.4f} +- {fit.crystallinity_err:.4f}: {XC_MEANING}")
            if result.substrate_note:
                lines.append(result.substrate_note)
            if no_peak_note(fit):
                lines.append(no_peak_note(fit))
        else:
            lines.append(f"Xc not determined: {fit.crystallinity_note}")
    if result.structure.ok:
        lines.append(f"peak positions: {structure_text(result.structure)}")
        if result.in_plane:
            lines.append(IN_PLANE)
    if result.lateral:
        lines.append("L (nm): the lateral coherence length 2πK/FWHM along qy")
    return lines + reflection_comments(result.reflections)


def write_window_table(writer: CurveWriter, result: WindowResult, path: Path,
                       frame: Optional[dict] = None) -> Path:
    """The table of the peaks at ``path`` (``#`` lines: source, window, model, Xc) and ``<name>.json`` beside it;
    with the ``frame``'s record (``peak_window_provenance.window_frame_record``) also its inputs with their SHA-256,
    its geometry and corrections, as every curve export has them."""
    path = Path(path)
    said = table_comments(result)
    comments = [*said[:3], *frame_lines(frame), *said[3:],
                f"record with the settings: {path.with_suffix('.json').name}"]
    written = writer.write_table(path, comments, table_columns(result), table_rows(result))
    record = result.record()
    if frame:
        record["frame_record"] = frame
    writer.write_record(path.with_suffix(".json"), record)
    return written


def box_line(box: dict) -> str:
    """``BOX_CURVE`` of a q box."""
    (par_low, par_high), (z_low, z_high) = box["q_parallel"], box["qz"]
    return BOX_CURVE.format(par_low=f"{par_low:.4g}", par_high=f"{par_high:.4g}", z_low=f"{z_low:.4g}",
                            z_high=f"{z_high:.4g}")


def scherrer_line(setup: WindowSetup, result: Optional[WindowResult]) -> str:
    """How L was made: K, the instrument's width and the footprint (removed by convolution, or why not)."""
    footprint = setup.footprint
    line = f"Scherrer: L = 2 pi K / FWHM, K = {setup.shape_factor:g}"
    if result is not None and result.across_note:
        return f"{line}; {result.across_note}"
    if footprint.given and (result is None or not result.footprint_note):
        parts = [f"beam height {footprint.beam_height_mm:g} mm" if footprint.beam_height_mm else "",
                 f"sample length {footprint.sample_length_mm:g} mm" if footprint.sample_length_mm else ""]
        line += ("; footprint (" + ", ".join(part for part in parts if part) + ", at the frame's incidence angle)"
                 + (f" and instrument FWHM {setup.instrument_fwhm:g} 1/A{_instrument_source(setup)}"
                    if setup.instrument_fwhm > 0 else "")
                 + " removed by fitting each peak convolved with them: FWHM is the peak's own; L is also given for "
                 f"the footprint {SENSITIVITY:.0%} shorter and longer when it moves by more than 5 %")
        if setup.instrument_fwhm <= 0:
            line += "; the instrument's width is not given: every L is a lower bound"
        return line
    if result is not None and result.footprint_note:
        line += f"; {result.footprint_note}"
    return line + (f", instrument FWHM {setup.instrument_fwhm:g} 1/A{_instrument_source(setup)} removed in quadrature"
                   if setup.instrument_fwhm > 0 else "; the instrument's width is not given: every L is a lower bound")


def _instrument_source(setup: WindowSetup) -> str:
    """`` (from the rings of LaB6_0001.tif, interpolated at q = 1.2 1/A)`` when it came from a calibrant."""
    source = setup.instrument_from or {}
    if not source or not setup.instrument_fwhm:
        return ""
    rings = ", ".join(f"{q:.4g}" for q in source.get("calibrant_rings_used_q_A^-1") or ())
    how = (f"interpolated at q = {source.get('at_q_A^-1', 0.0):.4g} 1/A between its rings at {rings} 1/A"
           if source.get("how") == "interpolated" and "," in rings
           else f"its ring at q = {rings} 1/A, the nearest to q = {source.get('at_q_A^-1', 0.0):.4g} 1/A")
    return f" (from the rings of the calibrant {source.get('calibrant_file')}: {how})"


AREA_UNITS = ("area: the integral of a peak over {x}, in the curve's intensity times 1/A; height: its maximum, in the "
              "curve's intensity (as reduced, after the corrections of Mask & corrections)")


__all__ = [
    "AREA_UNITS", "AXIS_COLUMNS", "BOUND_ERROR", "NM_COLUMNS", "RELATIVE_AREA", "SCATTERED", "SCATTERED_CHI2",
    "STATISTICAL", "TABLE_COLUMNS", "TIGHT", "TIGHT_CHI2", "box_line", "chi2_note", "relative_areas",
    "saturated_pixels", "scherrer_line", "table_columns", "table_comments", "table_rows", "undetermined_empty",
    "where_stopped", "with_saturation", "write_window_table",
]
