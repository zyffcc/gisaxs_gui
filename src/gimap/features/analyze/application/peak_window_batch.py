"""The window fit in a batch: one row per frame with the same columns for every frame (``window_row``), its ``#``
lines (``window_comments``), the first frame in which each peak stands out, and the fitted curve of a frame.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from ....shared.mesophase_text import IN_PLANE, structure_text
from ..domain.peak_fit import PSEUDO_VOIGT, SIGNIFICANCE
from ..domain.peak_window import HALO_GAUSSIAN, HALO_NONE, HALO_REFERENCE, not_determined, NOT_SIGNIFICANT
from ..domain.peak_window_sectors import IN_PLANE as IN_PLANE_SECTOR, OUT_OF_PLANE
from ..domain import GIWAXS
from .models import FrameAnalysis
from .peak_window import (
    ACROSS_NOTE, ACROSS_SIZE_START, AXIS_ASCII, AXIS_NAMES, BOX_AXES, COMBINED_ERRORS, HALO_WORDS, no_peak_note,
    SHAPE_WORDS, SPACING_IS, window_curves, WindowCurve, WindowResult, WindowSetup, XC_MEANING, XC_SATURATED,
    XC_SUBSTRATE,
)
from .peak_window_table import saturated_pixels, scherrer_line, where_stopped
from .peak_window_texture import texture_change_line, texture_columns, TEXTURE_COMMENT, texture_note


def curve_named(curves: Sequence[WindowCurve], key: str) -> Optional[WindowCurve]:
    return next((curve for curve in curves if curve.key == key), None)


NO_WINDOW_CURVE = "This frame has no curve {curve}."
WINDOW_KEY = "window"
"""The key of the window fit among the batch's starting values and in the names of its files."""


def window_curve_of(analysis: Optional[FrameAnalysis], key: str) -> Optional[WindowCurve]:
    """The frame's I(q) curve ``key`` (q in Å⁻¹), or ``None``."""
    return curve_named(window_curves(analysis), key)


def window_sectors(analysis: Optional[FrameAnalysis], key: str) -> dict:
    """The out-of-plane and in-plane sector curves of a GIWAXS frame whose full ring ``key`` is fitted (``{}``
    otherwise): Xc of each with the shapes of the ring's fit (``peak_window_texture``)."""
    if key != "radial" or analysis is None or analysis.reduction is None or analysis.reduction.kind != GIWAXS:
        return {}
    curves = window_curves(analysis)
    found = {OUT_OF_PLANE: curve_named(curves, "out_of_plane"), IN_PLANE_SECTOR: curve_named(curves, "in_plane")}
    return found if all(curve is not None for curve in found.values()) else {}


BATCH_A, BATCH_NM = ("d (A)", "d err"), ("2pi/q (nm)", "2pi/q err")
"""The spacing columns of a batch window fit (``peak k …``): d in Å, or of GISAXS frames 2π/q in nm."""


def window_row(label: str, setup: WindowSetup, result: Optional[WindowResult], reason: str = "",
               small_angle: bool = False) -> dict[str, Any]:
    """One row of a batch table: ``Xc`` and ``Xc err`` (with a halo; the Gaussian halo's q and FWHM), then
    ``peak k`` q, d, FWHM, area and Scherrer L of every starting peak, η, χ²ᵣ and a ``note``. Every frame has the
    same columns; NaN where a value was not determined, the reason in the note."""
    fit = None if result is None else result.fit
    ok = fit is not None and fit.ok
    nan = math.nan
    row: dict[str, Any] = {"frame": label}
    if setup.halo != HALO_NONE:
        determined = ok and math.isfinite(fit.crystallinity)
        row["Xc"] = fit.crystallinity if determined else nan
        row["Xc err"] = fit.crystallinity_err if determined else nan
        halo = fit.halo if ok else None
        if setup.halo == HALO_GAUSSIAN:
            row["halo q (1/A)"] = halo.center if halo is not None else nan
            row["halo q err"] = halo.center_err if halo is not None else nan
            row["halo FWHM (1/A)"] = halo.fwhm if halo is not None else nan
            row["halo FWHM err"] = halo.fwhm_err if halo is not None else nan
        row["halo area in window"] = halo.area_window if halo is not None else nan
    rows = result.rows if ok else ()
    notes = [reason or ("" if fit is None else fit.message)]  # (why not, or the seeds fitted as one)
    if ok and fit.halo is not None and not math.isfinite(fit.crystallinity):
        notes.append(f"Xc not determined: {fit.crystallinity_note}")
    if ok:
        notes.append(no_peak_note(fit))
    for number in range(1, len(setup.seeds) + 1):
        peak = rows[number - 1] if number <= len(rows) else None
        spacing = BATCH_NM if small_angle else BATCH_A  # (of a GISAXS frame 2π/q in nm, every frame alike)
        values = (("q (1/A)", "q"), ("q err", "q_err"), ("q window spread", "window_spread"), (spacing[0], "d"),
                  (spacing[1], "d_err"),
                  ("FWHM (1/A)", "fwhm"), ("FWHM err", "fwhm_err"), ("area", "area"), ("area err", "area_err"),
                  ("L (nm)", "size_nm"))
        missing = () if peak is None else not_determined(peak.note)
        for column, field_name in values:
            undetermined = field_name in missing or (field_name == "window_spread" and "q" in missing)
            value = None if peak is None or undetermined else getattr(peak, field_name)
            scale = 0.1 if small_angle and field_name in ("d", "d_err") else 1.0
            row[f"peak {number} {column}"] = nan if value is None else scale * float(value)
        if peak is not None and peak.note:
            notes.append(f"peak {number}: " + "; ".join(part for part in (peak.note, where_stopped(peak)) if part))
        said = "; ".join(part for part in (peak.size_note.split("; ") if peak is not None else ())
                         if part and not part.startswith(ACROSS_SIZE_START))  # (across |q|: said once, below)
        if peak is not None and setup.footprint.given and said:
            notes.append(f"peak {number} L: {said}")
    if ok and result.footprint_note and not result.across_note:
        notes.append(result.footprint_note)
    if ok and result.across_note:
        notes.append(result.across_note)
    if ok and result.refraction_note:
        notes.append(result.refraction_note)
    if ok and result.split_note:
        notes.append(result.split_note)
    if ok and setup.halo != HALO_NONE and saturated_pixels(result):
        notes.append(XC_SATURATED)
    if ok and result.structure.ok:
        notes.append(structure_text(result.structure) + (f" ({IN_PLANE})" if result.in_plane else ""))
    if setup.sectors and setup.halo != HALO_NONE:
        texture = result.texture if ok else None
        row.update(texture_columns(texture))
        notes.append(texture_note(texture))
    row["eta"] = (round(fit.eta, 12) + 0.0) if ok and setup.profile == PSEUDO_VOIGT else nan  # (3e-19: 0, a Gaussian)
    row["chi2 red"] = fit.chi2_red if ok else nan
    row["note"] = "; ".join(note for note in notes if note)
    return row


AXIS_BATCH = ("this curve is a cut of a q box along {axis}: the columns q, d and L of each peak are its {axis}, "
              "2π/|{axis}| and its coherence length along {axis}")
AREA_COMMENT = ("area: the integral of a peak over q (halo area in window: of the halo inside the window), in the "
                "curve's intensity times 1/A (the intensity as the README's Units say)")


def window_comments(setup: WindowSetup, start: str, frames: Sequence[dict] = ()) -> list[str]:
    """The ``#`` lines of a batch table of window fits: what was fitted, how to read Xc and L, and whether the
    texture changes across ``frames`` (the batch's, each with its ``texture`` summary)."""
    axis = BOX_AXES.get(setup.curve, "")
    x = AXIS_ASCII.get(axis, "q")
    lines = [
        f"curve: {setup.curve_title or setup.curve} ({setup.curve}); window: {x} = {setup.window[0]:.6g} to "
        f"{setup.window[1]:.6g} 1/A; starting peaks at {x} = {', '.join(f'{seed:.6g}' for seed in setup.seeds)} 1/A",
        f"model: {SHAPE_WORDS.get(setup.profile, setup.profile)} peaks + halo: {HALO_WORDS[setup.halo]} + straight "
        f"background; start values: {start}",
        "L (nm): " + scherrer_line(setup, None),
        AREA_COMMENT,
        COMBINED_ERRORS,
    ]
    across = next((frame["across"] for frame in frames if frame.get("across") is not None), None)
    if across is not None:  # (the box is the same in every frame, and so is the window)
        lines[2] = (f"L (nm): Scherrer: L = 2 pi K / FWHM, K = {setup.shape_factor:g}; "
                    + ACROSS_NOTE.format(angle=f"{across:.0f}", axis=AXIS_NAMES.get(axis, "q")))
    if axis:
        lines.append(AXIS_BATCH.format(axis=AXIS_NAMES[axis]) + "; " + SPACING_IS.format(axis=AXIS_NAMES[axis]))
    if any(setup.labels):
        lines.append("peaks, as Fit Peaks in a Window assigned them on the frame it fitted: " + ", ".join(
            f"peak {number} = {label}" for number, label in enumerate(setup.labels, 1) if label))
    if setup.halo != HALO_NONE:
        lines.append(f"Xc = C / (C + H), C and H the peaks' and the halo's areas inside the window: {XC_MEANING}; "
                     "NaN: not determined, the note says why")
    if setup.halo != HALO_NONE and any(frame.get("substrate") for frame in frames):
        lines.append(XC_SUBSTRATE)
    if setup.halo == HALO_REFERENCE and setup.amorphous is not None:
        lines.append(f"amorphous curve: {setup.amorphous.source}")
    onsets = first_seen(frames)
    if onsets:
        lines.append(SEEN_LINE.format(times=SIGNIFICANCE, peaks="; ".join(
            f"{name}: {frame or NEVER_SEEN}" for name, frame, _first in onsets)))
    if setup.sectors and setup.halo != HALO_NONE:
        lines.append(TEXTURE_COMMENT)
        check = texture_change_line([frame.get("texture") for frame in frames])
        if check:
            lines.append(check)
    return lines


SEEN_LINE = "first frame in which each peak stands out (area at least {times:g} x its error): {peaks}"
NEVER_SEEN = "never"


def peak_names(setup: WindowSetup) -> list[str]:
    """The name of each peak of a window fit: the phase and hkl Fit Peaks gave it (``setup.labels``), else
    ``peak k``."""
    labels = setup.labels
    names = [labels[index] if index < len(labels) and labels[index] else f"peak {index + 1}"
             for index in range(len(setup.seeds))]
    twice = {name for name in names if names.count(name) > 1}  # (two peaks given one reflection: told apart)
    return [f"{name} (peak {index})" if name in twice else name for index, name in enumerate(names, 1)]


def seen_peaks(result: Optional[WindowResult]) -> list[str]:
    """The names of the peaks that stand out in one frame's fit (no ``NOT_SIGNIFICANT`` note: area at least
    ``SIGNIFICANCE`` × its error); none when the fit failed."""
    if result is None or not result.ok:
        return []
    names = peak_names(result.setup)
    return [names[index] for index, peak in enumerate(result.fit.peaks[:len(names)])
            if NOT_SIGNIFICANT not in peak.note and math.isfinite(peak.area) and math.isfinite(peak.area_err)
            and 0 < SIGNIFICANCE * peak.area_err <= peak.area]


def first_seen(frames: Sequence[dict]) -> list[tuple[str, Optional[str], bool]]:
    """Each peak of a batch's window fits (``frames`` in order, each with the ``peaks`` it fitted and those ``seen``)
    with the first frame it stands out in (``None``: never) and whether that is the first frame fitted."""
    fitted = [frame for frame in frames if frame.get("state", "ok") == "ok" and frame.get("peaks")]
    names = list(dict.fromkeys(name for frame in fitted for name in frame["peaks"]))
    found = []
    for name in names:
        first = next((frame for frame in fitted if name in (frame.get("seen") or ())), None)
        found.append((name, None if first is None else str(first.get("frame", "")), first is fitted[0]))
    return found


def window_fit_curve(label: str, result: WindowResult) -> tuple[list[str], list[str], list[list[float]]]:
    """``(comments, columns, rows)`` of one frame's fitted window: q, the data, σ, the fit and each part."""
    fit = result.fit
    names = [name for name in fit.parts if name.startswith("peak")] + [
        name for name in ("halo", "background") if name in fit.parts]
    columns = ["q (1/A)", "I", "fit", *names]
    body = [[float(fit.x[i]), float(fit.y[i]), float(fit.fitted[i]), *(float(fit.parts[name][i]) for name in names)]
            for i in range(fit.x.size)]
    comments = [f"{label}: peaks in the window q = {result.setup.window[0]:.6g} to {result.setup.window[1]:.6g} 1/A of "
                f"{result.setup.curve_title or result.setup.curve}; each part without the background, except "
                "background"]
    return comments, columns, body


__all__ = [
    "AREA_COMMENT", "AXIS_BATCH", "BATCH_A", "BATCH_NM", "NEVER_SEEN", "NO_WINDOW_CURVE", "SEEN_LINE", "WINDOW_KEY",
    "curve_named", "first_seen", "peak_names", "seen_peaks", "window_comments", "window_curve_of", "window_fit_curve",
    "window_row", "window_sectors",
]
