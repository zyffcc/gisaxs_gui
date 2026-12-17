"""The times analysed on demand, written beside the package's export of a scan as ``on_demand.csv``.

The package's export (``iampred.export``) covers the windows of the original analysis and is left as it writes it.
The times analysed on demand (``main/at_time.json``) are not part of it: GIMaP writes them into a table of their own,
one row per solution, with the interpolation and refinement the package recorded and the SHA-256 of the two records.
A time whose refinement was stopped (only the interpolated solution is saved) is marked ``incomplete``.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Optional

from ..domain import MAIN_FOLDER
from .window_records import AT_TIME_FILE

ON_DEMAND_FILE = "on_demand.csv"
COMPLETE, INCOMPLETE = "refined", "incomplete: refinement stopped, interpolation only"
"""``window_status`` of a time analysed on demand."""
QUANTITIES = ("R_nm", "H_nm", "base_nm", "D_nm", "gap_nm", "width", "coverage", "amount_nm", "f_islands",
              "cap_share", "depth_nm", "xi_nm", "film_share")


def incomplete(window) -> bool:
    """An on-demand time with its interpolated solution only: the refinement was stopped or did not finish."""
    return bool(window.on_demand and window.entries and window.entry("refined") is None)


def _records(result_folder: Path) -> tuple:
    """({time: record}, SHA-256 of main.json named in the record, SHA-256 of at_time.json) — empty when unreadable."""
    try:
        raw = (Path(result_folder) / MAIN_FOLDER / AT_TIME_FILE).read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return {}, "", ""
    if not isinstance(doc, dict):
        return {}, "", ""
    records = {float(w["t"]): w for w in doc.get("windows") or () if isinstance(w, dict) and "t" in w}
    return records, str(doc.get("main_sha256") or ""), hashlib.sha256(raw).hexdigest()


def write_on_demand(out: Path, result, shown: list) -> Optional[Path]:
    """Write ``on_demand.csv`` into ``out`` for the on-demand times of ``result`` that have a solution; ``shown``:
    [{"t": s, "label": entry}] — the solution shown per window. Returns the file, or None when there is no such time
    (an ``on_demand.csv`` of an earlier export of the same scan is then removed, so it is not taken for this one)."""
    target = Path(out) / ON_DEMAND_FILE
    extras = [w for w in result.windows if w.on_demand and w.entries]
    if not extras:
        target.unlink(missing_ok=True)
        return None
    records, main_digest, extra_digest = _records(Path(result.folder))
    chosen = {float(item["t"]): item["label"] for item in shown}
    keys = [key for key in QUANTITIES
            if result.shows(key) and any(e.value(key) is not None for w in extras for e in w.entries)]
    columns = ["t_s", "t_since_onset_s", "nominal_deposit_nm", "window_status", "solution", "shown", "fit_deviation",
               "before_s", "after_s", "axis", "weight", "nearest_source", "beyond", "refine_start", "refine_steps",
               "main_sha256", "at_time_sha256"]
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns + ["sigma_lnR" if key == "width" else key for key in keys])
        for window in extras:
            record = records.get(window.time_s) or {}
            how = record.get("at_time") if isinstance(record.get("at_time"), dict) else {}
            refine = record.get("refine") if isinstance(record.get("refine"), dict) else {}
            selection = chosen.get(window.time_s)
            if selection not in window.labels():
                selection = window.default_label()
            status = INCOMPLETE if incomplete(window) else COMPLETE
            for entry in window.entries:
                details = refine if entry.label == "refined" else {}
                writer.writerow([window.time_s, window.since_onset_s, window.nominal_nm, status, entry.label,
                                 "yes" if entry.label == selection else "", entry.fit_deviation,
                                 *(how.get(k) for k in ("before", "after", "axis", "weight", "source", "beyond")),
                                 details.get("start"), details.get("nfev"), main_digest, extra_digest,
                                 *(entry.value(key) for key in keys)])
    return target


__all__ = ["COMPLETE", "INCOMPLETE", "ON_DEMAND_FILE", "incomplete", "write_on_demand"]
