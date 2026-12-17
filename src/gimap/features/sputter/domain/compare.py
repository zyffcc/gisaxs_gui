"""Several Analyze results side by side (pure Python): Compare Scans of the Sputter page.

A *compared scan* is one result of the analysis package (``client.ClientResult``) with the name the user gives it
(by default its scan and substrate), the user's choice of solution per window, and the model-free readings of the
package's report (``report.csv``: the film thickness from the fringes along the exit angle, the grain height from the
grain fringe, the optical density of the metal from its Yoneda peak, the lateral scale from the knee of the
horizontal cut; only the values the package marks as read from the data, not its estimates).

Every curve is a quantity against the nominal deposit of each window (nm: rate x time, the package's value) or the
time since the onset of the deposition: two scans sputtered at different rates are compared at the same amount of
metal. The growth table says first how each result was analysed (metal, substrate, model family, mode), then lists the
package's growth descriptors of each scan (``process.DESCRIPTORS``) and the metal amount at which each stage starts. GIMaP computes none of these values: it reads them and places them side by side.
"""

from __future__ import annotations

import csv
import io
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Optional

from .client import ClientResult, number
from .process import DESCRIPTORS, STAGE_NAMES

READ = "reading"
"""The source the report gives a value read from the data (not ``estimate``)."""
CURVES = (("R_nm", "Radius R", "nm", "model"), ("H_nm", "Height H", "nm", "model"),
          ("D_nm", "Distance D", "nm", "model"), ("gap_nm", "Gap", "nm", "model"),
          ("coverage", "Coverage", "", "model"), ("base_nm", "Continuous layer t_b", "nm", "model"),
          ("d_film_nm", "Film thickness (fringes)", "nm", READ),
          ("h_grain_nm", "Grain height (its fringe)", "nm", READ),
          ("yoneda_rel", "Optical density (α/α_c)²", "", READ),
          ("L_lateral_nm", "Lateral scale 2π/q", "nm", READ))
"""(key, name, unit, source) of the curves: ``model`` the solution shown of each window, ``reading`` the report."""
CURVE_NAMES = {key: name for key, name, _unit, _source in CURVES}
AXES = (("nominal", "Nominal deposit (nm)"), ("time", "Time since the onset (s)"))
"""(key, label) of the horizontal axis."""
STAGE_ROW = "{stage} starts at (metal amount, nm)"
"""A row of the growth table: the metal amount of the first window of a stage."""
NO_SCAN = "Tick at least one result to compare."
COMPARE_TEMPLATES = (STAGE_ROW, NO_SCAN)


@dataclass(frozen=True)
class ComparedScan:
    name: str
    result: ClientResult
    readings: dict = field(default_factory=dict)
    """Key -> ((time s, nominal nm, value), …) read from the report."""
    choices: dict = field(default_factory=dict)
    """The user's choice of solution per window (``ClientResult`` keys), as on the main screen."""

    report_unmatched: bool = False
    poor_windows: int = 0

    @property
    def extra_times(self) -> tuple:
        return tuple(w.time_s for w in self.result.windows if w.on_demand)

    @property
    def has_deposition_time(self) -> bool:
        solved = [w for w in self.result.windows if w.labels() and not w.on_demand]
        if not solved or any(w.since_onset_s is None for w in solved):
            return False
        # The package rounds each relative time to milliseconds.
        starts = [w.time_s - w.since_onset_s for w in solved]
        return max(starts) - min(starts) <= .001 + 1e-9

    @property
    def folder(self):
        return self.result.folder


def default_name(result: ClientResult) -> str:
    """The scan and the substrate (``scan · PEO``), or the folder's name."""
    scan = result.scan.removeprefix("gui_") or result.folder.parent.name or result.folder.name
    return f"{scan} · {result.substrate}" if result.substrate else scan


def distinct_names(scans) -> list:
    """Keep distinct labels and qualify duplicate labels by result folder, then position if necessary."""
    scans = list(scans)
    labels = [s.name.strip() or default_name(s.result) for s in scans]
    counts = Counter(name.casefold() for name in labels)
    used = set(counts)
    result = []
    for scan, label in zip(scans, labels):
        if counts[label.casefold()] > 1:
            folder = scan.folder
            origin = folder.parent.name if folder.name.startswith("iampred-") else folder.name
            base = label = f"{origin} · {label}"
            number = 1
            while label.casefold() in used:
                number += 1
                label = f"{base} ({number})"
            used.add(label.casefold())
        result.append(replace(scan, name=label) if label != scan.name else scan)
    return result


def report_readings(text: str) -> dict:
    """Key -> ((time s, nominal nm, value), …) of the model-free readings in the text of ``report.csv`` (the
    package's ``report.write_csv``): only values whose source is ``reading``. {} for an empty or foreign text."""
    try:
        rows = list(csv.DictReader(io.StringIO(text or "")))
    except csv.Error:
        return {}
    out: dict = {}
    for row in rows:
        time_s, nominal = number(row.get("t")), number(row.get("h_nom"))
        if time_s is None:
            continue
        for key, _name, _unit, source in CURVES:
            if source != READ or (row.get(f"{key}_source") or "").strip() != READ:
                continue
            value = number(row.get(key))
            if value is not None:
                out.setdefault(key, []).append((time_s, nominal, value))
    return {key: tuple(sorted(points)) for key, points in out.items()}


def _x(window, axis: str) -> Optional[float]:
    if axis == "time":
        return window.since_onset_s
    return window.nominal_nm


def series(scan: ComparedScan, key: str, axis: str = "nominal") -> tuple:
    """(x, values) of one quantity of one scan, in time order; a window without the quantity is left out."""
    xs, ys = [], []
    if axis == "time" and not scan.has_deposition_time:
        return xs, ys
    if dict((k, s) for k, _n, _u, s in CURVES).get(key) == READ:
        relative = {w.time_s: w.since_onset_s for w in scan.result.windows if not w.on_demand}
        for time_s, nominal, value in scan.readings.get(key, ()):
            x = nominal if axis == "nominal" else relative.get(time_s)
            if x is not None:
                xs.append(x)
                ys.append(value)
        return xs, ys
    if not scan.result.shows(key):
        return xs, ys
    for window in scan.result.windows:
        entry = window.chosen(scan.choices)
        value = entry.value(key) if entry is not None else None
        x = _x(window, axis)
        if value is not None and x is not None and not window.on_demand:
            xs.append(x)
            ys.append(value)
    return xs, ys


def curves(scans) -> list:
    """(key, name, unit, source) of the curves at least one scan has, in the order of ``CURVES``."""
    return [item for item in CURVES if any(series(scan, item[0])[0] or series(scan, item[0], "time")[0]
                                           for scan in scans)]


INFO_ROWS = (("Metal", "metal"), ("Substrate", "substrate"), ("Model family", "family"), ("Mode", "mode"))
"""(name, ClientResult field) of the text rows above the growth table: results analysed with another network family
or mode are compared with that in view."""


def info_rows(scans) -> list:
    """(name, (text per scan)) of the rows that say how each result was analysed."""
    return [(name, tuple(str(getattr(scan.result, key) or "") for scan in scans)) for name, key in INFO_ROWS]


def growth_rows(scans) -> list:
    """(name, fields, unit, (value or None per scan)) of the growth table: the descriptors at least one scan has, then
    the metal amount at which each stage starts (name ``STAGE_ROW`` with ``fields`` {stage: the stage's name}; the
    name of a descriptor has no fields)."""
    rows = []
    for key, name, unit in DESCRIPTORS:
        values = tuple((scan.result.process.descriptors.get(key) if scan.result.process is not None else None)
                       for scan in scans)
        if any(value is not None for value in values):
            rows.append((name, {}, unit, values))
    stages = []
    for scan in scans:
        for stage in (scan.result.process.stages if scan.result.process is not None else ()):
            if stage.stage not in stages and stage.stage != "after":
                stages.append(stage.stage)
    for stage in stages:
        values = []
        for scan in scans:
            found = next((item for item in (scan.result.process.stages if scan.result.process is not None else ())
                          if item.stage == stage), None)
            values.append(found.h_start if found is not None else None)
        rows.append((STAGE_ROW, {"stage": STAGE_NAMES.get(stage, stage)}, "nm", tuple(values)))
    return rows


def _warnings(scans, axis=None) -> str:
    lines = []
    for scan in scans:
        if times := scan.extra_times:
            seconds = ", ".join(str(t) for t in times)
            lines.append(f"# {scan.name}: excluded {len(times)} on-demand windows (scan time in s: {seconds}). "
                         "See on_demand.csv in the individual scan export.\n")
        if axis == "time" and not scan.has_deposition_time:
            lines.append(f"# {scan.name}: missing or inconsistent deposition times, time curves omitted. "
                         "Check the nominal deposit separately.\n")
        if scan.report_unmatched:
            lines.append(f"# {scan.name}: unmatched original report, direct readings omitted.\n")
        if scan.poor_windows:
            lines.append(f"# {scan.name}: poor fits in {scan.poor_windows} original windows. "
                         "Manual choices have not been reassessed.\n")
    return "".join(lines)


def compare_csv(scans, axis: str = "nominal") -> str:
    """Every curve of every scan as rows (scan, quantity, unit, source, x, value), after ``#`` lines that say where
    each scan's values come from."""
    scans = distinct_names(scans)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    out.write("# GIMaP Sputter ▸ Compare Scans: values of the analysis package side by side; GIMaP computes none.\n")
    for scan in scans:
        result = scan.result
        out.write(f"# {scan.name}: folder {result.folder}; scan {result.scan}; metal {result.metal}; "
                  f"substrate {result.substrate}; model family {result.family}; mode {result.mode}\n")
    out.write("# model: the solution shown of each window (the user's choice, else the default); reading: the "
              "package's report.csv, values read from the data\n")
    out.write(_warnings(scans, axis))
    label = dict(AXES)[axis]
    writer.writerow(["scan", "quantity", "unit", "source", label, "value"])
    for scan in scans:
        for key, name, unit, source in CURVES:
            for x, value in zip(*series(scan, key, axis)):
                writer.writerow([scan.name, name, unit, source, _plain(x), _plain(value)])
    return out.getvalue()


def growth_csv(scans) -> str:
    scans = distinct_names(scans)
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    out.write("# GIMaP Sputter ▸ Compare Scans: growth descriptors of the analysis package (process analysis of each "
              "result); metal amounts in nm as the package gives them\n")
    for scan in scans:
        out.write(f"# {scan.name}: folder {scan.folder}\n")
    out.write(_warnings(scans))
    writer.writerow(["quantity", "unit", *(scan.name for scan in scans)])
    for name, texts in info_rows(scans):
        writer.writerow([name, "", *texts])
    for name, fields, unit, values in growth_rows(scans):
        writer.writerow([name.format(**fields), unit, *("" if value is None else _plain(value) for value in values)])
    return out.getvalue()


def _plain(value) -> str:
    return "" if value is None or not math.isfinite(float(value)) else f"{float(value):.6g}"


__all__ = ["AXES", "COMPARE_TEMPLATES", "CURVES", "CURVE_NAMES", "ComparedScan", "INFO_ROWS", "NO_SCAN", "READ",
           "STAGE_ROW", "compare_csv", "curves", "default_name", "distinct_names", "growth_csv", "growth_rows", "info_rows", "report_readings",
           "series"]
