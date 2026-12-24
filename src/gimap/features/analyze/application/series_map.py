"""A series as one image: the same curve of every frame, stacked (intensity against frame and x).

What a row is travels with its name (``RowLabel``: the file, the frame in it, the frames summed, its time),
so the frame axis, the marks of a short last sum and every export say the same. Every series export
starts with the same lines (``series_header``): which curve and halves it holds, which list it was built
from, the cut of the series, and — for the map — a JSON record with the settings next to it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from src.gimap.shared.version import SOFTWARE as RELEASE

from ..domain import GISAXS, GIWAXS, SeriesMap, q_from_two_theta, series_map
from ..domain.normalisation import header_values
from ..domain.series_map import VIEW_BOTH, VIEW_FOLDED, VIEW_MEAN, VIEW_NEGATIVE, VIEW_POSITIVE, RowFacts
from .batch_names import with_suffix
from .incidence_record import nominal_incidence
from .geometry_checks import check_record, conflict_lines, geometry_checks
from .models import FrameAnalysis
from .peak_pixels import saturated_bins
from .ports import FRAME_OF, CurveWriter, source_name
from .series_drift import specular_rows, yoneda_drift
from .series_frame_incidence import estimate_of, frame_estimate, incidence_offsets
from .series_reproduction import series_recipe
from .series_times import series_times
from .use_cases import SOFTWARE

SERIES_TITLE = "GIMaP Analyze series map: rows = frames or sums in list order, columns = x; mean intensity per bin, blank = no data"
FRAMES_OF = "frames {first}–{last} of {n}"
"""The frames of a multi-frame source summed into one row, counted from 1 (``frame_text``)."""
ALSO_SUMMED = " (+{n} summed)"
"""After the name of a row that sums further frames (as the tables of a Batch Export name their columns)."""
VIEW_WORDS = {
    VIEW_BOTH: "both halves, on the signed {axis}",
    VIEW_POSITIVE: "the {axis} > 0 half",
    VIEW_NEGATIVE: "the {axis} < 0 half, on |{axis}|",
    VIEW_FOLDED: "both halves on |{axis}| (every measured point)",
    VIEW_MEAN: "mean of both halves on |{axis}| (a point of one half alone where the other has none)",
}
"""What the rows of a map of a signed cut hold, for its exports (``{axis}``: qy)."""
STEPPED_TIME = "the time comes from the constant time step given; the frames carry no clock"


def _stepped(series) -> bool:
    """The time axis is a constant step the person gave (Time Step…), and the frames have no clock of their own."""
    log = (series.built_with or {}).get("log") or {}
    return log.get("clock") == "frame" and str(log.get("column", "")).startswith("time") and series.times is None


def clock_note(series):
    """What can safely be claimed about a row interval, for the axis and its exports."""
    if series.rows < 2:
        return ""
    if series.times is None:
        return "No reliable time intervals. Use frame numbers and check the acquisition log before calculating rates."
    if series.time_from == "file_times":
        return "Estimated from file modification times. Check the original times before calculating rates."
    if series.time_from == "timestamps" and np.any(np.diff(series.times) == 0):
        return "Some frames share a timestamp. Their individual time intervals are unknown."
    return ""


TIME_WORDS = {
    "timestamps": "seconds since the first row, from the time stamps of the frames",
    "frame_period": "seconds since the first row, frame number x the frame period the file states (exposure + "
                    "read-out; no time stamp per frame in the file)",
    "start_frame_period": "seconds since the first row, start time of each file + frame number x the frame period "
                          "the files state (no time stamp per frame in the files)",
    "exposure": "seconds since the first row, frame number x exposure time (no time stamp per frame in the file)",
    "start_exposure": "seconds since the first row, start time of each file + frame number x exposure time (no "
                      "time stamp per frame in the files)",
    "file_times": "seconds since the first row, from the files' modification times (finer than the whole-second time "
                  "stamps of their headers, estimated)",
}
WIDTH_NOTE = (
    "fwhm is the moment width: 2.355 x the standard deviation of the intensity above the background inside the "
    "window. It is the FWHM of a Gaussian peak well inside the window and grows with the window; a fitted FWHM "
    "with its error, and the position with its error: Fit Peak... (Batch Export > Fit > Peaks in a window)"
)
"""Said with the peak table and at the trace (``track_peak``)."""
_FACTS = ("name", "source", "frame_index", "frame_count", "summed", "timestamp", "exposure_s", "frame_time_s",
          "frame_period_s", "incidence_deg", "file_time", "header_checks", "saturated", "yoneda", "held_rows",
          "specular",
          "incidence_estimate", "monitors")


class RowLabel(str):
    """What a row of a series is called (“scan_00007 frame 4 of 12 (+4 summed)”), with the facts of its frame as
    attributes. It is a string wherever a name is wanted — table columns, records, titles — and comes
    back whole from a worker process."""

    name: str = ""
    """The source without its frame (``ports.source_name``)."""
    source: str = ""
    frame_index: int = 0
    frame_count: int = 1
    summed: int = 1
    """Frames summed into the row, this one included."""
    timestamp: str = ""
    exposure_s: Optional[float] = None
    frame_time_s: Optional[float] = None
    frame_period_s: Optional[float] = None
    """The time from one frame to the next that the file states (``series_times``)."""
    incidence_deg: Optional[float] = None
    """The nominal αi of a grazing-incidence frame (``series_angles``: one map per angle)."""
    header_checks: tuple = ()
    file_time: str = ""
    """When the frame's file was last written (``series_times`` uses it when it agrees with the header)."""
    saturated: tuple = ()
    """Where the row's curve averages saturated pixels (``peak_pixels.saturated_bins``)."""
    yoneda: Optional[tuple] = None
    """``(row, exit angle in °)`` of the frame's Yoneda band, GISAXS (``series_drift``), or ``None``."""
    held_rows: Optional[tuple] = None
    """The edges of the horizontal cut held for every frame of the series (``markers["series_cut"]``), or ``None``."""
    specular: Optional[tuple] = None
    """``(αi in °, detector row)`` of the specular reflection in the frame's horizontal cut, or ``None``."""
    incidence_estimate: Optional[tuple] = None
    """``(αi in °, error, feature)`` measured in the frame, not applied (``series_frame_incidence``), or ``None``."""
    monitors: tuple = ()
    """``(name, value)`` of each monitor the frame's header offers (``header_values``; none for a sum of frames)."""

    def __new__(cls, text: str = "", **facts):
        label = super().__new__(cls, text)
        for key, value in facts.items():
            if key not in _FACTS:
                raise TypeError(f"RowLabel has no fact {key!r}")
            setattr(label, key, value)
        return label


def frame_text(frame_index: int, frame_count: int, summed: int = 1) -> str:
    """“frame 4 of 12”, “frames 6–10 of 12” for a sum, nothing for the one frame of a single-frame file."""
    if int(frame_count) <= 1:
        return ""
    first = int(frame_index) + 1
    if int(summed) <= 1:
        return FRAME_OF.format(i=first, n=int(frame_count))
    return FRAMES_OF.format(first=first, last=min(first + int(summed) - 1, int(frame_count)), n=int(frame_count))


def series_row(analysis: FrameAnalysis, key: str) -> tuple[np.ndarray, np.ndarray, str]:
    """``(x, intensity, x_label)`` of one curve of a frame; 2θ is converted to q (Å⁻¹)."""
    reduction = analysis.reduction
    curve = reduction.curve(key) if reduction is not None else None
    if curve is None or curve.is_empty:
        raise ValueError(f"{Path(analysis.path).name} has no '{key}' curve (it needs a geometry and this reduction).")
    x, label = np.asarray(curve.x, dtype=float), curve.x_label
    if label.startswith("2θ") and analysis.geometry is not None:
        x, label = q_from_two_theta(x, analysis.geometry.wavelength_angstrom), "q (Å⁻¹)"
    return x, np.asarray(curve.intensity, dtype=float), label


def row_label(analysis: FrameAnalysis, key: str = "") -> RowLabel:
    """What a frame is called as a row of the map: its file — a set of module files by its scan, without
    “_m01” —, the frame of a multi-frame source counted from 1 (“frame 4 of 12”), and how many further
    frames were summed with it. The same words as the columns of a Batch Export's tables. ``key``: the map's
    curve, whose saturated pixels the row keeps; with it a grazing-incidence row also keeps αi measured in its frame
    when αi was entered or comes from the profile (``series_frame_incidence``)."""
    metadata = analysis.metadata or {}
    name = with_suffix(source_name(analysis.path, metadata), analysis.path, metadata,
                       getattr(analysis, "batch_suffix", ""), stem=False)
    count = int(analysis.frame_count or 1)
    summed = 1 + len(analysis.summed_frames or ())
    text = name + (" " + frame_text(analysis.frame_index, count) if count > 1 else "")
    text += ALSO_SUMMED.format(n=summed - 1) if summed > 1 else ""
    grazing = getattr(analysis, "kind", None) in (GISAXS, GIWAXS) and getattr(analysis, "resolution", None) is not None
    return RowLabel(
        text, name=name, header_checks=geometry_checks(analysis), source=str(analysis.path), frame_index=int(analysis.frame_index), frame_count=count,
        summed=summed, timestamp=str(metadata.get("timestamp") or ""), exposure_s=_number(metadata.get("exposure_time_s")),
        frame_time_s=_number(metadata.get("frame_time_s")), frame_period_s=_number(metadata.get("frame_period_s")),
        incidence_deg=_number(nominal_incidence(analysis)[0]) if grazing else None,
        file_time=str(metadata.get("file_time") or "") if not summed > 1 else "",
        saturated=saturated_bins(analysis, key) if key else (), **_band_facts(analysis),
        incidence_estimate=frame_estimate(analysis) if key and grazing else None,
        monitors=() if summed > 1 else tuple(sorted(header_values(metadata)["monitors"].items())),
    )


def _band_facts(analysis: FrameAnalysis) -> dict:
    """Where a GISAXS frame's Yoneda band lay, and the rows of a horizontal cut held for the series."""
    markers = getattr(getattr(analysis, "reduction", None), "markers", None) or {}
    facts = {}
    yoneda = markers.get("yoneda")
    found = _pair((getattr(yoneda, "row", None), getattr(yoneda, "alpha_f_deg", None)))
    if found is not None:
        facts["yoneda"] = found
    held = _pair((markers.get("series_cut") or {}).get("horizontal_rows"))
    if held is not None:
        facts["held_rows"] = held
    specular = markers.get("specular_in_cut") or {}
    crossed = _pair((specular.get("alpha_i_deg"), specular.get("y_px")))
    if crossed is not None:
        facts["specular"] = crossed
    return facts


def _pair(value) -> Optional[tuple]:
    """Two finite numbers (``None``: not two, or not numbers)."""
    try:
        first, second = (float(item) for item in value)
    except (TypeError, ValueError):
        return None
    return (first, second) if math.isfinite(first) and math.isfinite(second) else None


def _number(value) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def frame_key(path, frame_index: int) -> tuple[str, int]:
    """How a frame is looked up among the listed ones (the path whatever the case of its letters)."""
    return str(path).casefold(), int(frame_index)


SHARED_X = 4
"""How many different x a live map keeps to share (``share_x``): one per incidence angle of a run, as a rule."""


def share_x(row: tuple, known: list) -> tuple:
    """``row`` (``(x, intensity, …)``) with its x replaced by an equal x of a row before (``known``: those x, the
    newest last; at most ``SHARED_X`` are kept). Frames reduced alike give the same x, each its own copy: a long
    live map then holds it once instead of once per row (20 000 rows of 1 000 points: 160 MB), and stacking finds
    rows on the same points at once. The values are the same; no x of a row is changed in place."""
    x = row[0]
    for other in reversed(known):
        if other is x:
            return row
        if other.shape == x.shape and other.dtype == x.dtype and np.array_equal(other, x):
            return (other, *row[1:])
    known.append(x)
    del known[:-SHARED_X]
    return row


_NO_NUMBER = object()


def row_facts(rows: Sequence[tuple], *, numbers: Optional[Mapping] = None, group: int = 1,
              start: int = 0, unnumbered: Optional[list] = None) -> tuple[RowFacts, ...]:
    """``RowFacts`` of ``rows`` (``(x, intensity, x_label, label, ref)``): from each label (``RowLabel``) and
    ref. ``numbers``: ``frame_key`` → the frame's number in the list, from 1 (the row when it is not there);
    ``group``: the Sum N in force, so a row summing fewer frames is known as incomplete; ``start``: the row of the
    map the first of ``rows`` is (the rows that arrive for a live map: ``series_growing``); ``unnumbered``: given,
    the rows whose frame ``numbers`` has not are added to it."""
    facts, lookup = [], numbers or {}
    for row, (_x, _y, _x_label, label, ref) in enumerate(rows, start):
        path, index = (ref[0], int(ref[1])) if ref else (getattr(label, "source", ""), int(getattr(label, "frame_index", 0)))
        summed = int(getattr(label, "summed", group if not isinstance(label, RowLabel) else 1))
        number = lookup.get(frame_key(path, index), _NO_NUMBER)
        if number is _NO_NUMBER:
            number = row + 1
            if unnumbered is not None:
                unnumbered.append(row)
        facts.append(RowFacts(
            number=int(number), source=str(path), frame_index=index,
            frame_count=int(getattr(label, "frame_count", 1)), summed=summed, group=max(1, int(group)),
            timestamp=str(getattr(label, "timestamp", "") or ""), exposure_s=getattr(label, "exposure_s", None),
            frame_time_s=getattr(label, "frame_time_s", None), frame_period_s=getattr(label, "frame_period_s", None),
            incidence_deg=getattr(label, "incidence_deg", None),
            file_time=str(getattr(label, "file_time", "") or ""),
            header_checks=tuple(tuple(check) for check in getattr(label, "header_checks", ())),
            saturated=tuple(getattr(label, "saturated", ()) or ()),
            yoneda=_pair(getattr(label, "yoneda", None)), held_rows=_pair(getattr(label, "held_rows", None)),
            specular=_pair(getattr(label, "specular", None)),
            incidence_estimate=estimate_of(getattr(label, "incidence_estimate", None)),
        ))
    return tuple(facts)


def build_series_map(
    rows: Sequence[tuple[np.ndarray, np.ndarray, str, str, tuple]], curve: str, *, view: str = VIEW_BOTH,
    title: str = "", numbers: Optional[Mapping] = None, group: int = 1, built_with: Optional[Mapping] = None,
) -> SeriesMap:
    """``rows``: ``(x, intensity, x_label, label, ref)`` in frame order. ``view``: the halves of a signed cut
    (``domain.series_map.VIEWS``); ``title``: the curve's English title; ``numbers`` and ``group``: see
    ``row_facts``; ``built_with``: what the exports say the map was built with."""
    if not rows:
        raise ValueError("No frame gave the curve.")
    facts = row_facts(rows, numbers=numbers, group=group)
    times, time_from = series_times(facts)
    return series_map(
        [(x, y) for x, y, _label, _name, _ref in rows], [name for *_rest, name, _ref in rows],
        x_label=rows[0][2], curve=curve, refs=[ref for *_rest, ref in rows], view=view, title=title, facts=facts,
        times=times, time_from=time_from, built_with=dict(built_with or {}),
    )


# -- what every export of a series says ---------------------------------------------------------------------------------


HALVES_CURVE = "horizontal"
"""The curve with halves: the horizontal GISAXS cut, I(qy) on both sides of the beam (I(χ) runs from −90° to 90°
and has none)."""


def axis_name(series: SeriesMap) -> str:
    """The x of a map in words for its records: “q (Å⁻¹)” → “q”, “|qy| (Å⁻¹)” → “qy”, “χ (°)” → “χ”."""
    return series.x_label.split(" (")[0].split(" or ")[0].strip().strip("|") or "x"


def _unit(series: SeriesMap) -> str:
    return series.x_label[series.x_label.find("("):] if "(" in series.x_label else ""


def view_words(series: SeriesMap) -> str:
    """The halves the rows hold, in words (English; nothing for a curve without halves)."""
    if series.curve != HALVES_CURVE:
        return ""
    signed = series.view != VIEW_BOTH or (series.x.size > 1 and float(np.nanmin(series.x)) < 0 < float(np.nanmax(series.x)))
    return VIEW_WORDS[series.view].format(axis=axis_name(series)) if signed else ""


def row_words(series: SeriesMap, row: int) -> str:
    """One row for a ``#`` line: its number, the file with its folder, the frame in it, the sum, the time."""
    label = series.labels[row]
    if len(series.facts) != series.rows:
        return f"frame {row + 1}: {label}"
    fact = series.facts[row]
    parts = [fact.source or str(label)]
    frames = frame_text(fact.frame_index, fact.frame_count, fact.summed)
    if frames:
        parts.append(frames)
    if fact.group > 1 or fact.summed > 1:
        parts.append(f"sum of {fact.summed} of {fact.group} (incomplete)" if fact.incomplete else f"sum of {fact.summed}")
    if series.times is not None:
        parts.append(f"t = {float(series.times[row]):.6g} s")
    return f"frame {fact.number}: " + " | ".join(parts)


@dataclass(frozen=True)
class FrameAxis:
    """The frame axis of a Series map at its frames (a quantity of the file names or of a log, αi or Λ of a scan,
    or the time): a batch fit table gets it as a column, and its trend plot is drawn against it."""

    column: str
    """The column's header (its unit in brackets)."""
    line: str
    """Where its values come from, for the table's header."""
    values: dict
    """``{(path as text, frame index): value}`` of every row of the map."""
    of_map: bool = True
    """The Series map's axis (``False``: one the batch found itself, such as the αi of a depth scan)."""


AXIS_SOURCES = ("time", "depth_axis", "name_axis", "log")
"""What a map's frame axis counts besides frames: the time, or the quantity of one record of ``built_with``."""


def frame_axis(series: SeriesMap, values, *, source: str) -> Optional[FrameAxis]:
    """``values``, the map's frame axis at each of its rows, by the frame of each row; ``source`` says what the axis
    counts (``AXIS_SOURCES``: the time, or the record of the quantity on it). ``None``: no row has a value."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if source not in AXIS_SOURCES or not series.refs or values.size != len(series.refs) or not np.isfinite(values).any():
        return None
    if source == "time":
        column, said = "time (s)", str(TIME_WORDS.get(series.time_from, series.time_from))
    else:
        record = series.built_with.get(source) or {}
        if not record.get("column"):
            return None
        column, unit = str(record["column"]), str(record.get("unit") or "")
        if unit and f"({unit})" not in column:
            column = f"{column} ({unit})"
        if source == "name_axis":
            said = f"from the file names, {record.get('named', '?')} of {record.get('rows', '?')} rows"
        elif source == "depth_axis":
            said = f"from {record.get('from', 'the incidence angle of each frame')}"
        else:
            said = (f"logged in {record.get('file', 'the log')}, {record.get('matched', '?')} of "
                    f"{record.get('rows', '?')} rows")
    by_frame = {frame_key(path, index): float(value) for (path, index), value in zip(series.refs, values)}
    return FrameAxis(column, said, by_frame)


def series_header(series: SeriesMap) -> list[str]:
    """The lines every export of a series starts with, after its own first line."""
    built = series.built_with
    lines = [f"software: {SOFTWARE}", f"software_version: {RELEASE}",
             f"curve: {series.curve}" + (f" - {series.title}" if series.title else "")]
    lines.extend(conflict_lines((fact.number, fact.header_checks) for fact in series.facts))
    first_frame = built.get("first_frame") or {}
    unit = first_frame.get("output_intensity_unit")
    if not unit:  # a map built from live rows may have only the set-up captured at its start
        corrections = (built.get("settings") or {}).get("corrections") or {}
        standard = (corrections.get("normalisation") or {}).get("standard_calibration")
        if standard:
            unit = standard["intensity_unit"]
    if unit:
        lines.append(f"curve intensity: {unit}")
    halves = view_words(series)
    if halves:
        lines.append(f"halves: {halves}")
    if built.get("name"):
        listed = f"; {series.rows} of {built['listed']} listed frames" if built.get("listed") else ""
        every = f", every {built['every']}. frame" if int(built.get("every") or 1) > 1 else ""
        grouped = len(series.facts) == series.rows and any(fact.group > 1 for fact in series.facts)
        if grouped:
            used = sum(fact.summed for fact in series.facts)
            total = f" of {built['listed']} listed" if built.get("listed") else ""
            listed = f"; {series.rows} rows from {used}{total} frames"
            every = f", kept 1 in {built['every']} groups" if every else ""
        lines.append(f"series: {built['name']}{listed}{every}")
        lines.append(f"sampling step: {int(built.get('every') or 1)} ({'sums' if grouped else 'frames'}; 1: every one)")
        preview = built.get("preview")
        if isinstance(preview, dict):
            lines.append(f"preview: 1 in {preview['every']} {'sums' if grouped else 'frames'} of a long run kept "
                         f"({preview['rows']} of {preview['of']}), not every one")
    if built.get("settings") is not None:  # a frame subtracted from every frame before the curves were made
        corrections = (built["settings"] or {}).get("corrections") or {}
        background = corrections.get("background_path")
        scale = ("each frame's dose ratio (exposure or monitor; "
                 f"{float(corrections.get('background_scale', 1.0)):g} where the headers give none)"
                 if corrections.get("background_scale_auto") else f"{float(corrections.get('background_scale', 1.0)):g}")
        lines.append(f"background frame: {Path(background).name} subtracted, scale {scale}" if background else
                     "background frame: none subtracted")
        norm = corrections.get("normalisation") or {}
        if norm.get("monitor") == "log":
            lines.append(f"monitor: each frame divided by {norm['monitor_log']} over its median "
                         f"{float(norm['monitor_median']):.6g}")
    if built.get("cut_text"):
        lines.append(f"cut of the series: {built['cut_text']}")
    drift = yoneda_drift(series)
    if drift is not None:
        lines.append(f"yoneda band: {drift.line()}")
    crossed = specular_rows(series)
    if crossed is not None:
        lines.append(f"specular reflection: {crossed.line()}")
    offsets = incidence_offsets(series)
    if offsets is not None:
        lines.append(f"incidence measured in the frames: {offsets.line()}")
    if built.get("incidence"):
        lines.append(f"incidence: {built['incidence']}")
    events = (built.get("events") or {}).get("events") or []
    if events:
        marked = [f"{event['label']} at frame {event['row']}" for event in events if event["row"] is not None]
        lines.append(f"events: {len(marked)} of {len(events)} from {Path(built['events']['file']).name}"
                     + (f" ({'; '.join(marked)})" if marked else ""))
    log = built.get("log") or {}
    if log:
        lines.append(f"logged quantity: {log['column']} from {log['file']}, {log['matched']} of {log['rows']} rows "
                     f"({log['interpolation']}; clock offset {float(log['clock_offset_s']):g} s)")
    named = built.get("name_axis") or {}
    if named:
        lines.append(f"frame axis: {named['column']} from the file names, {named['named']} of {named['rows']} rows "
                     f"(e.g. {named['example']}; {named['rule']})")
    depth = built.get("depth_axis") or {}
    if depth:
        film = depth.get("film") or {}
        lines.append(f"frame axis: {depth['column']} from {depth['from']}" + (
            f" (film delta {film['delta']:.4g}, beta {film['beta']:.4g}"
            f"{', beta assumed' if film.get('beta_assumed') else ''}; wavelength {depth['wavelength_nm']:.6g} nm)"
            if film else ""))
    groups = {fact.group for fact in series.facts}
    if groups - {1}:
        short = [fact.number for fact in series.facts if fact.incomplete]
        lines.append(f"sum: each row sums up to {max(groups)} frames (intensities are sums, not means)" + (
            f"; incomplete: frame {', '.join(str(number) for number in short)}" if short else ""))
        lines.append("group start: the first column identifies the first frame in each sum")
    lines.append("frame: the number of the frame in the listed series, counted from 1 (for one file: the frame in the file)")
    if series.times is not None:
        lines.append(f"time: {TIME_WORDS.get(series.time_from, series.time_from)}")
    if _stepped(series):  # (Time Step…: the time is the person's interval, not a missing clock)
        lines.append(f"time check: {STEPPED_TIME}")
    elif note := clock_note(series):  # (of the frames' own clock: a logged quantity on the axis has its own line)
        whose = " of the frames' own clock" if log or named or depth else ""
        lines.append(f"time check{whose}: {note}")
    return lines


def series_record(series: SeriesMap) -> dict[str, Any]:
    """The JSON record written next to a series export: what the map holds and what it was built with."""
    built = series.built_with
    times = None if series.times is None else [float(value) for value in series.times]
    return {
        "software": SOFTWARE, "software_version": RELEASE, "title": "Series map", "curve": series.curve,
        "curve_title": series.title,
        "x_label": series.x_label, "halves": series.view, "halves_in_words": view_words(series),
        "series": built.get("name"), "listed_frames": built.get("listed"), "every": built.get("every"),
        "cut_of_the_series": built.get("cut"), "cut_in_words": built.get("cut_text"),
        "time_check": (STEPPED_TIME if _stepped(series) else clock_note(series)) or None,  # (as the CSV says it)
        "time_from": series.time_from or None, "incidence": built.get("incidence") or None,
        "events": built.get("events") or None,
        "logged_quantity": built.get("log") or None,
        "depth_axis": built.get("depth_axis") or None,
        "name_axis": built.get("name_axis") or None,
        "preview": built.get("preview") or None,
        "specular_reflection": crossed.record() if (crossed := specular_rows(series)) is not None else None,
        "incidence_measured_in_frames": offsets.record() if (offsets := incidence_offsets(series)) is not None else None,
        "rows": [
            {"frame": fact.number, "label": str(series.labels[row]), "file": fact.source,
             "frame_index": fact.frame_index, "frame_count": fact.frame_count, "summed_frames": fact.summed,
             "sum_of": fact.group, "incomplete_sum": fact.incomplete,
             "time_s": None if times is None else times[row], "timestamp": fact.timestamp or None,
             "header_checks": check_record(fact.header_checks),
             **({"saturated_pixels_in_curve": sum(count for _x, count in fact.saturated)} if fact.saturated else {}),
             "incidence_deg": fact.incidence_deg, "file_time": fact.file_time or None,
             "incidence_measured": None if fact.incidence_estimate is None else dict(zip(
                 ("deg", "error_deg", "from"), fact.incidence_estimate))}
            for row, fact in enumerate(series.facts)
        ],
        "settings": built.get("settings"),
        "settings_of_first_frame": built.get("first_frame"),
    }


def _with_record(writer: CurveWriter, series: SeriesMap, path: Path, comments: list, header: list, rows: list,
                 **more) -> Path:
    """The table at ``path`` and, next to it, ``<name>.json``: what the map holds and the settings it was built
    with (``series_record``; ``more``: what this table adds). Every table of a series says where its numbers
    come from and how they were made."""
    path = Path(path)
    comments = [*comments, f"record with the settings: {path.with_suffix('.json').name}"]
    written = writer.write_table(path, comments, header, rows)
    writer.write_record(path.with_suffix(".json"), {**series_record(series), **more})
    return written


def _peak_settings(track) -> dict:
    return dict(window=list(track.window), minimum_points=track.MIN_POINTS,
                valid_points=track.valid_points.tolist(), edge_points=track.edge_points,
                background="line through the means of the first and last edge_points finite points",
                missing="too few finite points or no signal above background")


def logged_column(series: SeriesMap) -> tuple[list[str], list[list[float]]]:
    """The column of the logged quantity on the frame axis, if any (``built_with["log"]``): its header and its cell
    of every row (NaN: no value at that row)."""
    built = series.built_with
    log = built.get("log") or built.get("depth_axis") or built.get("name_axis") or {}
    values = log.get("values")
    if not values or len(values) != series.rows:
        return [], [[] for _ in range(series.rows)]
    return [str(log["column"])], [[float("nan") if value is None else float(value)] for value in values]


NO_PEAK_NOTE = ("position and fwhm blank in a frame whose window holds no peak while others' do, and in a frame "
                "without beam, as in the trace: the centroid of noise is no position; area and height are kept")


def export_series_track(writer: CurveWriter, series: SeriesMap, track, path: Path, *,
                        no_peak: Sequence[int] = ()) -> Path:
    """The peak followed through the series (``track_peak``) as a CSV table, one row per frame. ``no_peak``: the rows
    whose position and width the trace leaves out (no peak, no beam)."""
    unit = _unit(series)
    blank = {int(row) for row in no_peak}
    low, high = track.window
    comments = [
        "GIMaP Analyze series: the peak in one window of every frame (centroid and width above a straight background)",
        *series_header(series),
        f"window: {low:.6g} - {high:.6g} {unit}",
        f"position and fwhm in {unit.strip('()') or 'the unit of x'}; area: intensity x {unit.strip('()') or 'x'} "
        "(integrated over x); height: intensity above the background",
        WIDTH_NOTE,
        f"blank = fewer than {track.MIN_POINTS} finite points or no intensity above the straight background",
        *([NO_PEAK_NOTE] if blank else []),
    ]
    logged, cells = logged_column(series)
    timed = series.times is not None
    rows = [
        [series.number(index), *([float(series.times[index])] if timed else []), label,
         math.nan if index in blank else float(track.position[index]),
         math.nan if index in blank else float(track.fwhm[index]), float(track.area[index]),
         float(track.height[index]), *cells[index]]
        for index, label in enumerate(series.labels)
    ]
    return _with_record(writer, series, Path(path), comments,
                        ["frame", *(["time (s)"] if timed else []), "file", "position", "fwhm", "area", "height",
                         *logged],
                        rows, table="peak in a window", width=WIDTH_NOTE,
                        no_peak_frames=[series.number(row) for row in sorted(blank)], **_peak_settings(track))


def export_series_map(writer: CurveWriter, series: SeriesMap, path: Path) -> Path:
    """CSV: the x of the map in the first row (as measured, not the picture's even grid), the frame number in
    the first column, a ``#`` line per frame; next to it ``<name>.json`` with the settings (``series_record``)."""
    comments = [SERIES_TITLE, *series_header(series), *(row_words(series, row) for row in range(series.rows)),
                f"rows: frame (first column); columns: {series.x_label} (first row)"]
    header = [f"frame \\ {series.x_label}", *(f"{value:.8g}" for value in series.x)]
    rows = [[series.number(row), *(float(value) for value in series.image[row])] for row in range(series.rows)]
    recipe = series_recipe(series)
    return _with_record(writer, series, Path(path), comments, header, rows, table="map",
                        **({"reproduction": recipe} if recipe else {}))


def export_series_curve(writer: CurveWriter, series: SeriesMap, row: int, path: Path) -> Path:
    """The curve of one row as a table (x, intensity), as it is in the map."""
    row = int(np.clip(row, 0, series.rows - 1))
    comments = ["GIMaP Analyze series: the curve of one frame, as it is in the map (blank = no data)",
                *series_header(series), row_words(series, row)]
    values = series.profile(row)
    rows = [[float(x), float(value)] for x, value in zip(series.x, values)]
    recipe = series_recipe(series, row)
    return _with_record(writer, series, Path(path), comments, [series.x_label, "intensity"], rows,
                        table="curve of one frame", frame=series.number(row), **({"reproduction": recipe} if recipe else {}))


def export_series_curves(writer: CurveWriter, series: SeriesMap, rows, path: Path) -> Path:
    """The curves of several rows as one table, as they are in the map (no offset): x and a column of intensity for
    each row, in row order; the ``#`` lines name each row's frame and file."""
    rows = sorted({int(np.clip(row, 0, series.rows - 1)) for row in rows})
    comments = ["GIMaP Analyze series: the curves of several frames, as they are in the map (blank = no data)",
                *series_header(series), *(row_words(series, row) for row in rows)]
    columns = [series.profile(row) for row in rows]
    table = [[float(x), *(float(column[index]) for column in columns)] for index, x in enumerate(series.x)]
    header = [series.x_label, *(f"intensity frame {series.number(row)}" for row in rows)]
    return _with_record(writer, series, Path(path), comments, header, table, table="curves of several frames",
                        frames=[series.number(row) for row in rows])


def export_series_trace(writer: CurveWriter, series: SeriesMap, name: str, values, path: Path, *, what: str, track=None) -> Path:
    """One value per frame (the trace under the map) as a table: frame, file, the value (``name``).
    ``what``: one English line saying how the value was made (the window, the kind)."""
    comments = ["GIMaP Analyze series: one value per frame (the trace of the map)", *series_header(series), what]
    logged, logged_cells = logged_column(series)
    header = ["frame", "file", name] + (["time_s"] if series.times is not None else []) + logged
    rows = []
    for row, label in enumerate(series.labels):
        cells = [series.number(row), label, float(values[row])]
        rows.append(cells + ([float(series.times[row])] if series.times is not None else []) + logged_cells[row])
    return _with_record(writer, series, Path(path), comments, header, rows, table="one value per frame", value=name,
                        what=what, **(_peak_settings(track) if track is not None else {}))


__all__ = [
    "ALSO_SUMMED", "FRAMES_OF", "HALVES_CURVE", "NO_PEAK_NOTE", "RowLabel", "SERIES_TITLE", "TIME_WORDS",
    "VIEW_WORDS", "WIDTH_NOTE",
    "axis_name", "build_series_map",
    "export_series_curve", "export_series_curves", "export_series_map", "export_series_trace", "export_series_track", "frame_key",
    "frame_text", "row_facts", "row_label", "row_words", "series_header", "series_record", "series_row",
    "series_times", "SHARED_X", "share_x", "view_words",
]
