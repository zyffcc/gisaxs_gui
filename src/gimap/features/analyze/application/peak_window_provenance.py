"""Where a window fit's curve comes from, for its table and record (Fit Peaks in a Window ▸ Save Table…).

* **The cut** (``cut_of``): the q and χ range of a region or sector the curve averages, and whether the two sides
  of the surface normal are folded onto |χ|, from the curve's own record. The table says it in a ``cut:`` line
  and the record keeps it as ``cut``; a q box has its own ``q box:`` line.
* **The frame** (``window_frame_record``): the frame's record (``export_record.analysis_metadata``: the inputs
  with their SHA-256, the geometry, the corrections) with only the fitted curve. The table writes it as the
  lines every curve export has (``provenance_lines``), and the record keeps it as ``frame_record``. A table
  says this way which calibration, incidence angle and frame its q, d and L rest on, also without the JSON
  beside it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from .export_record import analysis_metadata, provenance_lines
from .models import FrameAnalysis

CUT_KEYS = ("cut_region", "sector", "q", "q_window", "chi_deg", "both_sides", "chi_convention", "qz_edges",
            "qy_edges")
"""What of a curve's region record says where the curve was cut (the rest is in the frame's record)."""
WRITTEN_BY = "Fit Peaks in a Window"


def cut_of(region: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """The part of a curve's region record that says where it was cut (``CUT_KEYS``); ``None`` without one."""
    cut = {key: region[key] for key in CUT_KEYS if region and region.get(key) is not None}
    if not cut or set(cut) <= {"cut_region"}:
        return None
    return {key: list(value) if isinstance(value, tuple) else value for key, value in cut.items()}


def _range(values, unit: str) -> str:
    low, high = (float(value) for value in values)
    return f"{low:.4g} to {high:.4g}{unit}"


def cut_line(cut: Mapping[str, Any]) -> str:
    """The ``cut:`` line of the table (ASCII, like the other ``#`` lines)."""
    parts = [f"region {cut['cut_region']}"] if cut.get("cut_region") else []
    chi = cut.get("chi_deg")
    if cut.get("sector") == "full":
        parts.append("the full ring")
    elif chi and len(chi) == 2:
        transmission = bool(cut.get("chi_convention"))
        if cut.get("both_sides") is False:
            side = "one side (detector azimuth)" if transmission else "one side of the surface normal, chi 0 = normal"
            parts.append(f"chi {_range(chi, ' deg')} on {side}")
        else:
            folded = ("upper and lower halves folded onto |chi|" if transmission
                      else "both sides of the surface normal folded onto |chi|, chi 0 = normal")
            parts.append(f"|chi| {_range(chi, ' deg')}, {folded}")
    for key, name in (("q", "q"), ("q_window", "q"), ("qz_edges", "q_z"), ("qy_edges", "q_y")):
        values = cut.get(key)
        if values and len(values) == 2:
            parts.append(f"{name} {_range(values, ' 1/A')}")
    return "cut: " + "; ".join(parts) if parts else ""


def window_source(analysis: FrameAnalysis) -> str:
    """The frame a window curve comes from, as its tables name it: the file, and the frame of a series."""
    return Path(str(analysis.path)).name + (
        f", frame {analysis.frame_index + 1} of {analysis.frame_count}" if analysis.frame_count > 1 else "")


def window_frame_record(analysis: Optional[FrameAnalysis], source: str, curve_key: str) -> Optional[dict]:
    """The record of the frame a fit of ``curve_key`` was made on, with only that curve (``None``: the frame
    shown is not the fit's, or has no curves)."""
    if analysis is None or analysis.reduction is None or not str(source).startswith(window_source(analysis) + ", "):
        return None
    record = analysis_metadata(analysis, with_reproduction=False)
    record["curves"] = [curve for curve in record.get("curves") or () if curve.get("key") == curve_key]
    return record


def frame_lines(record: Optional[Mapping[str, Any]]) -> list[str]:
    """The table's lines from the frame's record: each input with its SHA-256, the frame, the geometry and the
    intensity corrections (``provenance_lines`` without the release, which the table names already)."""
    return provenance_lines(record, WRITTEN_BY)[1:] if record else []


__all__ = ["CUT_KEYS", "cut_line", "cut_of", "frame_lines", "window_frame_record", "window_source"]
