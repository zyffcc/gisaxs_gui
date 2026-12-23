"""Batch Export ▸ Numbers without a model: the numbers of every GISAXS frame's cuts that need no particle model,
one row per frame (``gisaxs_model_free``, Physics and Methods 8.8) — the same three numbers the Results tab gives
for the frame on screen, each frame on its own cuts.

A row (``numbers_row``, computed where the frame is reduced) holds, with NaN (an empty cell of the CSV) where a number
is not determined and the reason in ``note``, the same columns in every frame and every batch:

- ``alpha_i (deg)``: the frame's αi (NaN when it was unknown and 0° previewed);
- ``d_perp (nm)`` and ``d_perp err``: the thickness or height from evenly spaced fringes along the vertical cut,
  with the film's critical angle (``film ac (deg)``), and ``d_perp drop per +0.01 deg ac (nm)``: how much it falls
  for an αc 0.01° higher (the error leaves out αc's own);
- without the film's αc a range instead: ``d_perp high (nm)`` at αc = 0 and ``d_perp low (nm)`` at
  ``ac for d_perp low (deg)`` (the exit angle of the Yoneda band, or the largest αc of common films), each with its
  ``err``; ``fringes``: the maxima used (0 when the cut shows none);
- ``2pi/q* (nm)``, ``2pi/q* err`` (a resolved maximum only), ``q* (1/A)`` and ``2pi/q* kind`` (``maximum``,
  ``broad_maximum``, ``shoulder``, the structure of an ordered film, or ``none``);
- ``Yoneda alpha_f (deg)`` and its ``err`` (the pixel); with αi measured on the frame also ``Yoneda ac (deg)`` and
  ``electron density (e/A^3)``, each with its ``err``. A brightest row at or below the sample horizon gives none of
  them: its note says that αi or the beam centre is likely off, and the frame is to be checked
  (``below_horizon``).

Every text here is English: the table, its header and the record are data.
"""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

from ..domain.film_fringes import NO_FRINGES
from .batch_fit import FitTable
from .batch_preview import FitCurvePreview, FrameFitPreview, outcome_ref
from .gisaxs_model_free import gisaxs_model_free_report
from .model_free import OK, PARTIAL, row_text

NOT_GISAXS = "not a GISAXS frame: the numbers without a model are of the GISAXS cuts"
BELOW_HORIZON = ("Yoneda: not given, the brightest diffuse row lies at alpha_f = {angle} deg, at or below the sample "
                 "horizon: alpha_i or the beam centre is likely off; check them (Geometry) and export again")
NUMBERS_TITLE = ("the numbers without a model of the GISAXS cuts of every frame: thickness or height d_perp, in-plane "
                 "length 2pi/q*, Yoneda band")
NUMBER_KEYS = ("alpha_i (deg)", "film ac (deg)", "d_perp (nm)", "d_perp err", "d_perp drop per +0.01 deg ac (nm)",
               "d_perp low (nm)", "d_perp low err", "d_perp high (nm)", "d_perp high err", "ac for d_perp low (deg)",
               "fringes", "2pi/q* (nm)", "2pi/q* err", "q* (1/A)", "2pi/q* kind", "Yoneda alpha_f (deg)",
               "Yoneda alpha_f err", "Yoneda ac (deg)", "Yoneda ac err", "electron density (e/A^3)",
               "electron density err")
"""The columns every row has (NaN or empty where there is no value), in this order after ``frame``: the same in
every batch, so that one import template reads them all."""
FOUND_KEYS = ("d_perp (nm)", "d_perp high (nm)", "2pi/q* (nm)", "Yoneda alpha_f (deg)")
"""A frame with none of these has no number (Series ▸ Results: *No numbers*)."""
METHOD_LINES = (
    "each frame on its own cuts, as Analyze > Results > Without a model gives them for one frame (Physics and "
    "Methods 8.8); no particle model; an empty cell (nan in a space-separated table): not determined, the note says "
    "why; an err column is 1 sigma in the unit of the column before it",
    "d_perp: thickness or height from evenly spaced fringes along the vertical cut (delta k'z = 2pi/d_perp); with the "
    "film's critical angle one value with the error of the fringe positions and how much it falls for an ac 0.01 deg "
    "higher (add drop x the error of ac in units of 0.01 deg for the error of ac); without it a range, d_perp high at "
    "ac = 0 and d_perp low at the ac in its column (the exit angle of the Yoneda band, which absorption puts slightly "
    "below the film's ac: d_perp can lie just under d_perp low, within its error; further when the brightest band is "
    "that of a substrate with a smaller ac than the film's, so set the film's ac); without ac the fringes are not "
    "evenly spaced in k'z, so the errors of the two ends are larger than the error of one value; fringes 0: no fringes, "
    "a result (no layer of one thickness), not a failure",
    "2pi/q*: the side maximum of the horizontal cut (the strongest resolved peak, or the cut's innermost maximum when "
    "that lies farther in), a length scale, not necessarily the distance between particles; an error only for a "
    "resolved maximum (a broad maximum or a shoulder: a model fit gives the distance)",
    "Yoneda alpha_f: the exit angle of the brightest diffuse row between the horizon and 1.5 deg, at the critical "
    "angle of the film or the substrate; read as ac and the electron density only where alpha_i was measured on the "
    "frame from the specular reflection or the sample horizon",
)


def _nan(value) -> float:
    return math.nan if value is None or not math.isfinite(float(value)) else float(value)


def _thickness(fringes, critical: Optional[float]) -> tuple[dict[str, Any], str]:
    """The d⊥ columns of one frame and the state of d⊥ (``value``, ``range``, ``none`` or ``not determined``)."""
    if fringes is None or not fringes.ok:
        if fringes is not None and fringes.reason == NO_FRINGES:
            return {"fringes": 0}, "none"
        return {}, "not determined"
    maxima = sum(1 for extremum in fringes.extrema if extremum.kind == "max")
    if fringes.is_range:
        (high, high_err), (low, low_err) = fringes.thickness, fringes.lower
        return {"d_perp low (nm)": _nan(low), "d_perp low err": _nan(low_err), "d_perp high (nm)": _nan(high),
                "d_perp high err": _nan(high_err), "ac for d_perp low (deg)": _nan(fringes.critical_high_deg),
                "fringes": maxima}, "range"
    value, error = fringes.thickness
    return {"d_perp (nm)": _nan(value), "d_perp err": _nan(error),
            "d_perp drop per +0.01 deg ac (nm)": _nan(fringes.critical_shift_nm),
            "film ac (deg)": _nan(fringes.critical_deg if fringes.critical_deg is not None else critical),
            "fringes": maxima}, "value"


def _in_plane(found) -> tuple[dict[str, Any], str]:
    spacing = found.spacing if found is not None else None
    structure = found.structure if found is not None else None
    if spacing is None and structure is None and getattr(found, "rise", None) is not None:
        # a peak beyond the end of the cut: a bound, in the note; never a value in the column a trend plots
        return {"2pi/q* kind": "beyond_end"}, "beyond_end"
    if spacing is None and structure is None:
        return {"2pi/q* kind": "none"}, "none"
    if structure is not None and structure.ok:  # 2π/q₁ of the first reflection of an ordered film
        return {"2pi/q* (nm)": _nan(structure.d1 / 10.0), "2pi/q* err": _nan(structure.d1_err / 10.0),
                "q* (1/A)": _nan(structure.q1), "2pi/q* kind": f"structure: {structure.lattice.name}"}, "structure"
    if spacing is None:
        return {"2pi/q* kind": "none"}, "none"
    columns = {"2pi/q* (nm)": _nan(spacing.distance_nm), "q* (1/A)": _nan(spacing.q), "2pi/q* kind": spacing.kind}
    if spacing.kind == "maximum":
        columns["2pi/q* err"] = _nan(spacing.distance_err_nm)
    return columns, spacing.kind


def _yoneda(record: dict) -> dict[str, Any]:
    if not record.get("found") or record.get("alpha_f_deg") is None or not float(record["alpha_f_deg"]) > 0:
        return {}  # (a row at or below the horizon is no Yoneda band: the note says what it is)
    columns = {"Yoneda alpha_f (deg)": _nan(record["alpha_f_deg"]),
               "Yoneda alpha_f err": _nan(record.get("alpha_f_error_deg"))}
    if record.get("critical_angle_deg") is not None:
        columns.update({"Yoneda ac (deg)": _nan(record["critical_angle_deg"]),
                        "Yoneda ac err": _nan(record.get("critical_angle_error_deg")),
                        "electron density (e/A^3)": _nan(record.get("electron_density_e_per_A3")),
                        "electron density err": _nan(record.get("electron_density_error"))})
    return columns


def numbers_row(analysis, label: str) -> dict[str, Any]:
    """One frame: ``row`` (the table's), ``summary`` (its entry in the batch record), ``vertical`` (αf in degrees
    and I of its vertical cut) and ``rows`` (the three rows of Results ▸ Without a model), the last two for
    Series ▸ Results. Small enough to cross processes."""
    report = gisaxs_model_free_report(analysis)
    if report is None:
        return {"row": {"frame": label, "note": NOT_GISAXS},
                "summary": {"frame": label, "state": "failed", "reason": NOT_GISAXS}}
    inputs = report.inputs
    row: dict[str, Any] = {"frame": label, **dict.fromkeys(NUMBER_KEYS, math.nan), "2pi/q* kind": ""}
    row["alpha_i (deg)"] = math.nan if inputs.get("incidence_missing") else _nan(inputs.get("incidence_deg"))
    if inputs.get("film_critical_angle_deg"):
        row["film ac (deg)"] = _nan(inputs["film_critical_angle_deg"])
    thickness, d_state = _thickness(report.fringes, inputs.get("film_critical_angle_deg"))
    in_plane, q_state = _in_plane(report.spacing)
    row.update(thickness)
    row.update(in_plane)
    row.update(_yoneda(report.yoneda))
    notes = [f"{key}: {row_text(found)}" for key, found in zip(("d_perp", "2pi/q*", "Yoneda"), report.rows)
             if found.mark != OK]
    angle = _nan(report.yoneda.get("alpha_f_deg")) if report.yoneda.get("found") else math.nan
    below = math.isfinite(angle) and angle <= 0
    if below:
        notes = [note for note in notes if not note.startswith("Yoneda: ")]
        notes.append(BELOW_HORIZON.format(angle=f"{angle:.3g}"))
    row["note"] = "; ".join(notes)
    record = report.record()
    fringes = record.get("fringes")
    if fringes:  # the extrema of a long series would swell the record; their number stays
        fringes = {**fringes, "extrema": len(fringes.get("extrema") or ())}
    summary = {"frame": label, "state": "ok", "reason": "", "d_perp": d_state, "in_plane": q_state,
               "yoneda": math.isfinite(row["Yoneda alpha_f (deg)"]), "below_horizon": below, "inputs": dict(inputs),
               "fringes": fringes,
               "in_plane_length": record.get("in_plane_length"), "yoneda_band": record.get("yoneda")}
    vertical = ()
    if report.vertical:
        angles, intensity = np.asarray(report.vertical[0], dtype=float), np.asarray(report.vertical[1], dtype=float)
        vertical = (angles.tolist(), intensity.tolist())
    return {"row": row, "summary": summary, "vertical": vertical, "rows": tuple(report.rows)}


def numbers_preview(outcome, values: dict) -> FrameFitPreview:
    """A frame's vertical cut against αf (degrees) for Series ▸ Results: the curve d⊥ was read from."""
    found = getattr(outcome, "gisaxs_numbers", None) or {}
    vertical = found.get("vertical") or ()
    curves = ()
    if len(vertical) == 2 and len(vertical[0]) and len(vertical[0]) == len(vertical[1]):
        angles = np.asarray(vertical[0], dtype=float)
        curves = (FitCurvePreview("I(αf), vertical cut", angles, np.asarray(vertical[1], dtype=float),
                                  np.full(angles.shape, np.nan)),)
    summary = found.get("summary") or {}
    ok = summary.get("state") == "ok"
    band = summary.get("yoneda_band") or {}
    brightest = band.get("alpha_f_deg") if band.get("found") else None  # (also at or below the horizon)
    return FrameFitPreview(outcome.label, outcome.number, outcome_ref(outcome), ok,
                           {**values, "below_horizon": bool(summary.get("below_horizon")),
                            "brightest_row_deg": math.nan if brightest is None else float(brightest)}, curves,
                           str(values.get("note") or ""))


def row_lines(rows: Sequence, translate=lambda text: text) -> list[str]:
    """The rows of Results ▸ Without a model as lines, as the card says them: name, ≈ before a range or a broad
    peak, the value, and the next step of a row that needs one."""
    lines = []
    for row in rows:
        line = f"{translate(row.name)}: {'≈ ' if row.mark == PARTIAL else ''}{row_text(row, translate)}"
        if row.mark not in (OK, PARTIAL) and row.next:
            step = translate(row.next)
            line += ("。" if any(char >= "\u2e80" for char in step) else ". ") + step  # (Chinese: a full-width stop)
        lines.append(line)
    return lines


def _same(rows: Sequence[dict], key: str) -> Optional[float]:
    values = {round(float(row[key]), 6) for row in rows if isinstance(row.get(key), float) and math.isfinite(row[key])}
    return next(iter(values)) if len(values) == 1 else None


def numbers_comments(rows: Sequence[dict], frames: Sequence[dict] = ()) -> list[str]:
    """The ``#`` lines of the table after its title: how to read it, then αi (with where it came from) and the film's
    αc of the frames, and how many frames to check (``frames``: their summaries)."""
    lines = list(METHOD_LINES)
    incidence = _same(rows, "alpha_i (deg)")
    known = [row for row in rows if isinstance(row.get("alpha_i (deg)"), float) and math.isfinite(row["alpha_i (deg)"])]
    sources = {str((frame.get("inputs") or {}).get("incidence_source") or "") for frame in frames
               if frame.get("state") == "ok"} - {""}
    source = f" ({next(iter(sources))})" if len(sources) == 1 else ""
    if incidence is not None and len(known) == len(rows):
        lines.append(f"alpha_i: {incidence:g} deg in every frame{source}")
    else:
        lines.append("alpha_i: per frame, in the column alpha_i (deg); NaN: unknown, the exit angles were previewed at "
                     "0 deg and nothing that needs them is given")
    critical = _same(rows, "film ac (deg)")
    if critical is not None:
        lines.append(f"film ac: {critical:g} deg (Mask & corrections > Corrections > Refraction in the film)")
    elif any(isinstance(row.get("film ac (deg)"), float) and math.isfinite(row["film ac (deg)"]) for row in rows):
        lines.append("film ac: per frame, in the column film ac (deg)")
    else:
        lines.append("film ac: not given (Mask & corrections > Corrections > Refraction in the film), so d_perp is a "
                     "range: d_perp low to d_perp high")
    below = sum(bool(frame.get("below_horizon")) for frame in frames)
    if below:
        lines.append(f"CHECK: in {below} of {len(frames)} frames the brightest diffuse row lies at or below the sample "
                     f"horizon, where no Yoneda band can be: alpha_i or the beam centre is likely off, so every exit "
                     f"angle and d_perp of those frames is in doubt; check them (Geometry > Measure from frame) and "
                     f"export again")
    return lines


MIN_SPAN = 0.1
"""The least span of the 2π/q* axis without error bars, as a fraction of its values (±5 %): the scatter of a broad
peak's position, a fraction of a per cent, does not look like a trend."""


PANEL_WORDS = {
    "d⊥ (nm)": "d_perp", "d⊥ range (nm)": "both ends of the d_perp range", "2π/q* (nm)": "2pi/q*",
    "≈ 2π/q* (nm), no error": "2pi/q* (without an error)", "Yoneda αf (°)": "the Yoneda band's exit angle",
}
"""The README's words for the panels of ``numbers_panels`` (by their labels)."""
_QUANTITIES = (("d_perp", ("d⊥ (nm)", "d⊥ range (nm)")), ("2pi/q*", ("2π/q* (nm)", "≈ 2π/q* (nm), no error")),
               ("the Yoneda band's exit angle", ("Yoneda αf (°)",)))


def numbers_plot_text(labels: Sequence[str]) -> str:
    """The README's line on the trend figure: the panels drawn (their ``numbers_panels`` labels) and the quantities
    no frame gave a value of, which have no panel."""
    drawn = [PANEL_WORDS.get(label, label) for label in labels]
    missing = [word for word, keys in _QUANTITIES if not any(key in labels for key in keys)]
    text = f"{_listed(drawn, 'and')} against frame"
    if any(label != "≈ 2π/q* (nm), no error" for label in labels):
        text += ", with 1 sigma bars where they have them"
    if missing:
        text += f"; no panel for {_listed(missing, 'or')}: no frame gave a value"
    return text


YONEDA_MOVED = ("Yoneda band: alpha_f {first} deg in frame {first_frame}, {last} deg in frame {last_frame} (from "
                "{low} to {high} deg): it moved by more than 3 times its error. A change of the film's critical "
                "angle, of the size of the particles (as they grow, their form factor pulls the band's brightest row "
                "below the critical angle) or of alpha_i moves it (Physics and Methods 11.17); Measure from frame "
                "(Geometry) on a first and a late frame tells the last apart by the reflected beam or the shadow "
                "edge, not by the band.")
YONEDA_STEADY = "Yoneda band: alpha_f {low} to {high} deg in the frames that have it, within 3 times its error."


def yoneda_lines(table: FitTable) -> list[str]:
    """The README's line on the Yoneda band along the frames: where it moved, by more than 3 times the median of its
    errors between its lowest and highest exit angle (``YONEDA_MOVED``), or that it stayed (``YONEDA_STEADY``);
    nothing with fewer than two frames that have it or without errors."""
    found = []
    for number, row in zip(table.frame_numbers(), table.rows):
        value, error = row.get("Yoneda alpha_f (deg)"), row.get("Yoneda alpha_f err")
        if isinstance(value, (int, float)) and math.isfinite(value):
            found.append((int(number), float(value), float(error) if isinstance(error, (int, float)) else math.nan))
    errors = [error for _number, _value, error in found if math.isfinite(error) and error > 0]
    if len(found) < 2 or not errors:
        return []
    values = [value for _number, value, _error in found]
    low, high = min(values), max(values)
    words = {"low": f"{low:.3g}", "high": f"{high:.3g}"}
    if high - low <= 3.0 * float(np.median(errors)):
        return [YONEDA_STEADY.format(**words)]
    (first_frame, first, _), (last_frame, last, _) = found[0], found[-1]
    return [YONEDA_MOVED.format(first=f"{first:.3g}", first_frame=first_frame, last=f"{last:.3g}",
                                last_frame=last_frame, **words)]


def _listed(words: Sequence[str], last: str) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} {last} {words[-1]}"


def numbers_panels(table: FitTable) -> list:
    """The trend figure: d⊥ (one value; without the film's αc the two ends of the range, each with its bars), 2π/q*
    and the Yoneda band's exit angle against frame, each with its 1σ bars where it has them. A panel may carry its
    drawing options as a third item (``min_span``)."""
    panels = []
    value = table.trend("d_perp (nm)", "d_perp err")
    if value:
        panels.append(("d⊥ (nm)", [("d⊥",) + value[0][1:]]))
    high, low = table.trend("d_perp high (nm)", "d_perp high err"), table.trend("d_perp low (nm)", "d_perp low err")
    if high and low:
        panels.append(("d⊥ range (nm)", [("d⊥ at αc = 0 (upper end)",) + high[0][1:],
                                         ("d⊥ at the αc in the table (lower end)",) + low[0][1:]]))
    found = table.trend("2pi/q* (nm)", "2pi/q* err")
    if found:
        errors = found[0][3]
        bars = errors is not None and np.isfinite(np.asarray(errors, dtype=float)).any()
        label = "2π/q* (nm)" if bars else "≈ 2π/q* (nm), no error"
        panels.append((label, [("2π/q*",) + found[0][1:]], {} if bars else {"min_span": MIN_SPAN}))
    found = table.trend("Yoneda alpha_f (deg)", "Yoneda alpha_f err")
    if found:
        panels.append(("Yoneda αf (°)", [("Yoneda αf",) + found[0][1:]]))
    return panels


def numbers_state(values: dict) -> str:
    """A frame's state in Series ▸ Results (English): *Check geometry* first (its brightest row below the horizon
    puts every exit angle in doubt, whatever else it gave), then *Done* or *No numbers*."""
    if values.get("below_horizon"):
        return "Check geometry"
    return "Done" if found_numbers(values) else "No numbers"


def found_numbers(row: dict) -> bool:
    """Whether a frame's row holds any of d⊥, 2π/q* and the Yoneda band."""
    return any(isinstance(row.get(key), float) and math.isfinite(row[key]) for key in FOUND_KEYS)


def numbers_end_text_values(frames: Sequence[dict]) -> dict[str, int]:
    """How many frames gave each number: ``frames``, ``d_perp`` (a value or a range), ``in_plane``, ``yoneda``;
    ``no_fringes`` (no fringes: a result) and ``below`` (the brightest row below the horizon: to check)."""
    done = [frame for frame in frames if frame.get("state") == "ok"]
    return {"frames": len(frames), "d_perp": sum(frame.get("d_perp") in ("value", "range") for frame in done),
            "in_plane": sum(frame.get("in_plane") not in (None, "none", "beyond_end") for frame in done),
            "yoneda": sum(bool(frame.get("yoneda")) for frame in done),
            "no_fringes": sum(frame.get("d_perp") == "none" for frame in done),
            "below": sum(bool(frame.get("below_horizon")) for frame in done)}


def numbers_record(frames: Sequence[dict]) -> dict[str, Any]:
    """``gisaxs_numbers`` of the batch record: what the table is, and every frame's summary."""
    return {"kind": "numbers without a model of the GISAXS cuts (Physics and Methods 8.8)", "method": list(METHOD_LINES),
            "frames": [dict(frame) for frame in frames]}


__all__ = ["FOUND_KEYS", "METHOD_LINES", "MIN_SPAN", "NOT_GISAXS", "NUMBERS_TITLE", "NUMBER_KEYS", "found_numbers",
           "numbers_comments", "numbers_end_text_values", "numbers_panels", "numbers_plot_text", "numbers_preview", "numbers_record",
           "numbers_row", "numbers_state", "row_lines", "yoneda_lines"]
