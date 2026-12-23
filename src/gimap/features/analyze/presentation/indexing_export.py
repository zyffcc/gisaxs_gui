"""The displayed pole figure as CSV and its analysis, phases and fitted models as JSON."""

import csv
import json
import math
from pathlib import Path

import numpy as np

from ..application.export_record import analysis_metadata, provenance_lines
from ..application.pole_figure import pole_figure_csv


def write_pole_export(path: Path, analysis, result, indexing: dict) -> list[Path]:
    """The pole figure as CSV at ``path`` and ``<stem>_indexing.json`` beside it (phases, reflections, fit)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    record = analysis_metadata(analysis)
    header = {"source": record.get("source") or str(analysis.path), "frame": record.get("frame"),
              "geometry": json.dumps(record.get("geometry"), ensure_ascii=False, default=str)}
    path.write_text(pole_figure_csv(result, header), encoding="utf-8")
    json_path = path.with_name(path.stem.replace("_pole_figure", "") + "_indexing.json")
    payload = {"kind": "GIMaP indexing and pole figure", "analysis": record, "indexing": indexing,
               "pole_figure": result.record()}
    json_path.write_text(json.dumps(_finite(payload), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return [path, json_path]


def _finite(value):
    if isinstance(value, dict):
        return {str(key): _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.ndarray):
        return _finite(value.tolist())
    return value


WRITTEN_BY = "Analyze, Phases, Pole Figure"


def write_crystal_export(path, analysis, indexing, records, phase, ring):
    """The selected ring's profile, joint fit and component curves as CSV at ``path`` — the release, inputs,
    geometry, mask, phase, q window and Fit up to χ in its ``#`` lines — and the phase results, settings and
    sources as JSON beside it."""
    record = analysis_metadata(analysis)
    path.parent.mkdir(parents=True, exist_ok=True)
    json_path = path.with_suffix(".json")
    if json_path == path:
        json_path = path.with_name(path.stem + "_record.json")
    payload = {"kind": "GIMaP crystal orientation", "analysis": record, "indexing": indexing,
               "crystal_orientation": records}
    with path.open("w", encoding="utf-8", newline="") as out:
        out.write(f"# source: {analysis.path}\n")
        out.writelines(f"# {line}\n" for line in provenance_lines(record, WRITTEN_BY, json_path.name))
        out.write(f"# phase: {phase['phase']}\n# q_window_A^-1: {ring['q_window']}\n")
        if phase.get("fitted_up_to_chi_deg") is not None:
            out.write(f"# fitted up to chi: {float(phase['fitted_up_to_chi_deg']):g} deg\n")
        writer = csv.writer(out)
        components = ring["components"]
        writer.writerow(["chi_deg", "observed_N", "sigma", "measured", "fit_mask", "fitted_N",
                         *(family["hkl"] for family in components)])
        writer.writerows(zip(ring["chi_deg"], ring["observed"], ring["sigma"], ring["measured"],
                                 ring.get("fit_mask", ring["measured"]), ring["fitted"],
                                 *(family["values"] for family in components)))
    json_path.write_text(json.dumps(_finite(payload), ensure_ascii=False, indent=1, default=str, allow_nan=False), encoding="utf-8")
    return [path, json_path]
