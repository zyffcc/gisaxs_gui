"""Use case: the numbers of a SAXS frame's full-ring I(q) that need no particle model (Physics and Methods 6.12).

``model_free_report`` takes the radial curve of a frame reduced in transmission (2θ converted to q) and gives the
four answers of ``domain/model_free`` as rows — a name, a mark, the value, and for a value that is missing or needs a
look the reason and what to do next — plus a record for the export (``record``) with the source of the curve.
Every text is an English template; the interface translates it and fills its values (``trf``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import numpy as np

from ....shared.numbers import format_number
from ..domain import TRANSMISSION
from ..domain.ring_frame import rings_about_beam
from ..domain.giwaxs import q_from_two_theta
from ....shared.mesophase_text import NEXT_STRUCTURE, structure_values
from ....shared.model_free_words import INTENSITY_UNIT, row_words
from ....shared.mesophase import CUBIC_NEEDS_FOUR
from ..domain.model_free import (
    AT_BOUND,
    BACKGROUND,
    CURVED,
    ENDS_BEFORE_POROD,
    MAXIMUM_IN_RANGE,
    RISES,
    SLOPE_UNSTABLE,
    TOO_LARGE,
    ModelFree,
    model_free,
    power_words,
)

OK, CHECK, NONE, PARTIAL = "ok", "check", "none", "partial"
"""A row's mark: ✓ usable as it is, ! needs a look, — nothing applies, ≈ a range."""
SPHERE_FACTOR = math.sqrt(5.0 / 3.0)
"""R = √(5/3) R_g for a homogeneous sphere."""

RG = "Radius of gyration R_g"
POROD = "Porod exponent p"
SPACING = "Characteristic length 2π/q*"
INVARIANT = "Invariant Q (measured q)"

RG_VALUE = "{rg} nm"
RG_TIP = ("Guinier fit ln I = ln I₀ − q²R_g²/3 over q = {low}–{high} Å⁻¹ (q·R_g {qrg_low}–{qrg_high}, {points} points). "
          "For homogeneous spheres R = 1.29 R_g = {radius} nm.")
NOT_DETERMINED = "not determined: {reason}"
POROD_VALUE = "{p} — {meaning}"
POROD_RANGE = "{low}–{high}: the slope still changes between q = {q_low} and {q_high} Å⁻¹"
POROD_TIP = "I = A q^−p + B fitted over q = {low}–{high} Å⁻¹ ({points} points); p over its upper half: {upper}."
SPACING_VALUE = "{d} nm (peak of I at q* = {q} Å⁻¹)"
LONG_PERIOD_VALUE = "{d} nm (long period: peak of the Lorentz-corrected I·q² at {q} Å⁻¹)"
BOTH_VALUE = "{d} nm (peak of I at q* = {q} Å⁻¹); long period {long} nm from the peak of I·q²"
SPACING_TIP = ("2π/q* is a length the curve shows: a spacing when the peak comes from order between particles or "
               "layers. The Lorentz-corrected peak of I·q² gives the long period of stacked layers. The ± of one peak is "
               "half the bin width at q*; of several orders, their scatter about n·q₁.")
STRUCTURE_TIP = SPACING_TIP + " The maxima at {ratios}: q = {positions} Å⁻¹."
DOES_NOT_APPLY = "does not apply: the curve is made of the Bragg peaks of an ordered structure"
FORM_FACTOR = ("{d} nm at q* = {q} Å⁻¹, where q·R_g = {qrg}: a peak of the shape of particles of similar size, "
               "not a spacing")
NO_SPACING = "none: no peak in I or in I·q²"
NO_SPACING_PARTICLES = "none: no peak in I (the peak of I·q² belongs to the particles)"
INVARIANT_VALUE = ("{value} {unit}·Å⁻³ over the measured q = {low}–{high} Å⁻¹, not extrapolated: compare it only "
                   "between frames of the same set-up, thickness and corrections")
INVARIANT_TIP = ("∫ I q² dq over the measured q; the ± is from counting statistics. It changes with the volume "
                 "fraction and contrast of the structures, and with any part of the curve left unmasked (the "
                 "beam-stop edge, a shadow).")

NEXT_RISES = ("Check the beam-stop mask at low q. If the particles interfere, read the characteristic length, or use "
              "Send to Fitting and fit particles with a structure factor.")
NEXT_TOO_LARGE = ("A longer sample–detector distance or a smaller beam stop reaches the low q these sizes need; the "
                  "Porod exponent still describes their surfaces.")
NEXT_CURVED = "Use Send to Fitting and fit a size distribution."
NEXT_MODEL = "Use Send to Fitting and fit a model."
NEXT_BACKGROUND = "Subtract the background (Mask & corrections ▸ Background) and look again."
NEXT_HIGHER_Q = "A shorter sample–detector distance reaches the higher q of the Porod region."
NEXT_FORM_FACTOR = "Use Send to Fitting and fit spheres or another shape to measure the size."
NEXT_RANGE = "Report the range: no single power law describes the high-q points."
NEXT_MAXIMUM = ("A Porod exponent needs a high-q range without peaks or oscillations. For particles of one size, use "
                "Send to Fitting and fit spheres or another shape to measure the size; for a peak of order, read the "
                "characteristic length.")


@dataclass(frozen=True)
class Row:
    key: str
    name: str
    mark: str
    value: str
    values: dict = field(default_factory=dict)
    tip: str = ""
    tip_values: dict = field(default_factory=dict)
    next: str = ""
    """What to do next (a template without values), for a value that is missing or needs a look."""
    reason_values: dict = field(default_factory=dict)
    """Values of the domain's reason template inside ``value`` (``{reason}``)."""
    notes: tuple = ()
    """More to say after the value: (template, values) pairs, each translated on its own."""
    action: str = ""
    """The control ``next`` names, which the Results panel opens from a link (``critical_angle``: Refraction in the
    film, αc); empty: ``next`` is only said."""


@dataclass(frozen=True)
class ModelFreeReport:
    result: ModelFree
    rows: tuple[Row, ...]
    source: dict
    powder_rings: int = 0
    """Complete powder rings of the frame (``domain/ring_frame``; 0 below ``POWDER_MIN_RINGS``): Bragg rings of a
    powder, calibrant or ordered mesophase, which these numbers do not describe."""
    ordered: Optional[dict] = None
    """The record of the ordered structure Run Automatic Analysis named on the fitted rings, which the spacing row
    gives instead of its own estimate (``with_ordered_structure``)."""

    def record(self) -> dict:
        return {"kind": "model-free numbers of an isotropic SAXS curve (Physics and Methods 6.10)",
                "source": dict(self.source), **self.result.record(),
                **({"powder_rings": self.powder_rings} if self.powder_rings else {}),
                **({"spacing_from_fitted_rings": dict(self.ordered)} if self.ordered else {})}


FROM_FITTED_RINGS = "from the fitted ring peaks of Run Automatic Analysis"
FROM_FITTED_RINGS_REPLACING = ("from the fitted ring peaks of Run Automatic Analysis (the maxima of the curve gave "
                               "d = {d} nm)")
"""First among the row's notes, so that a changed number says at once why it changed."""
ORDERED_TIP = ("Run Automatic Analysis fitted a peak to every ring: the spacing is from the fitted positions of all "
               "the structure's orders (its report: Ordered structure). It replaces the estimate from the maxima of "
               "the curve, so that the frame has one spacing.")


def with_ordered_structure(report: ModelFreeReport, found: Optional[dict]) -> ModelFreeReport:
    """``report`` whose spacing row is the ordered structure Run Automatic Analysis named on the fitted rings
    (``found``: its ``powder.structure``, with ``template``, ``values``, ``notes`` and ``record``); unchanged without
    one."""
    if not found or not found.get("template"):
        return report
    before = next((item.values.get("d") for item in report.rows if item.key == "spacing" and item.values), None)
    source = (FROM_FITTED_RINGS_REPLACING, {"d": before}) if before else (FROM_FITTED_RINGS, {})
    notes = (source, *((str(note), dict(values)) for note, values in found.get("notes") or ()))
    row = Row("spacing", SPACING, OK, str(found["template"]), dict(found.get("values") or {}), ORDERED_TIP,
              notes=notes)
    return replace(report, rows=tuple(row if item.key == "spacing" else item for item in report.rows),
                   ordered=dict(found.get("record") or {}))


def _n(value, error=None) -> str:
    return format_number(value, error)


def _guinier_row(result: ModelFree) -> Row:
    found = result.guinier
    if found.ok:
        return Row("rg", RG, OK, RG_VALUE, {"rg": _n(found.rg / 10.0, found.rg_err / 10.0)}, RG_TIP, {
            "low": f"{found.q_low:.4g}", "high": f"{found.q_high:.4g}", "qrg_low": f"{found.q_low * found.rg:.2f}",
            "qrg_high": f"{found.q_high * found.rg:.2f}", "points": found.points,
            "radius": _n(SPHERE_FACTOR * found.rg / 10.0, SPHERE_FACTOR * found.rg_err / 10.0)})
    if result.peak.structure.ok:
        return Row("rg", RG, NONE, DOES_NOT_APPLY)
    step = {RISES: NEXT_RISES, TOO_LARGE: NEXT_TOO_LARGE, CURVED: NEXT_CURVED}.get(found.reason, NEXT_MODEL)
    return Row("rg", RG, NONE, NOT_DETERMINED, {"reason": found.reason}, next=step, reason_values=found.reason_values)


def _porod_row(result: ModelFree) -> Row:
    law = result.power_law
    tip_values = {"low": f"{law.q_low:.3g}", "high": f"{law.q_high:.3g}", "points": law.points,
                  "upper": _n(law.upper_exponent)}
    if not law.ok and result.peak.structure.ok:
        return Row("porod", POROD, NONE, DOES_NOT_APPLY)
    if not law.ok:
        step = {BACKGROUND: NEXT_BACKGROUND, ENDS_BEFORE_POROD: NEXT_HIGHER_Q, AT_BOUND: NEXT_MODEL,
                SLOPE_UNSTABLE: NEXT_MODEL, MAXIMUM_IN_RANGE: NEXT_MAXIMUM}.get(law.reason, "")
        return Row("porod", POROD, NONE, NOT_DETERMINED, {"reason": law.reason},
                   POROD_TIP if math.isfinite(law.exponent) else "", tip_values, step, law.reason_values)
    spread = law.exponent_range
    if spread is not None:
        return Row("porod", POROD, PARTIAL, POROD_RANGE, {
            "low": f"{spread[0]:.1f}", "high": f"{spread[1]:.1f}", "q_low": f"{law.q_low:.3g}",
            "q_high": f"{law.q_high:.3g}"}, POROD_TIP, tip_values, NEXT_RANGE)
    return Row("porod", POROD, OK, POROD_VALUE, {"p": _n(law.exponent, law.exponent_err),
                                                 "meaning": power_words(law.exponent)}, POROD_TIP, tip_values)


def _structure_row(ordered) -> Row:
    """The spacing of the ordered structure the maxima are consistent with: ✓, or ! when another fits as well; the
    tooltip gives the q of its maxima."""
    template, values, notes = structure_values(ordered)
    mark, step = (CHECK, NEXT_STRUCTURE) if ordered.also else (OK, "")
    positions = ", ".join(f"{q:.4g}" for q in ordered.positions)
    return Row("spacing", SPACING, mark, template, values, STRUCTURE_TIP, {"positions": positions,
                                                                          "ratios": ordered.ratios()},
               next=step, notes=notes)


def _spacing_row(result: ModelFree) -> Row:
    found = result.peak
    if not found.ok:
        text = NO_SPACING_PARTICLES if result.guinier.ok else NO_SPACING
        return Row("spacing", SPACING, NONE, text, tip=SPACING_TIP)
    d = _n(found.spacing / 10.0, found.spacing_err / 10.0)
    peak_q, long_q = found.q, found.q_lorentz
    ordered = found.structure
    if ordered.ok:
        return _structure_row(ordered)
    # Three maxima on a cubic structure: said after the single maximum's length, with what decides.
    notes = ((ordered.reason, dict(ordered.reason_values)),) if ordered.reason == CUBIC_NEEDS_FOUR else ()
    if found.form_factor:
        return Row("spacing", SPACING, CHECK, FORM_FACTOR, {
            "d": d, "q": f"{peak_q:.4g}", "qrg": f"{peak_q * result.guinier.rg:.2g}"}, SPACING_TIP,
            next=NEXT_FORM_FACTOR)
    if math.isfinite(peak_q) and math.isfinite(long_q) and abs(found.spacing - found.long_period) > 0.02 * found.spacing:
        return Row("spacing", SPACING, OK, BOTH_VALUE, {"d": d, "q": f"{peak_q:.4g}",
                                                        "long": _n(found.long_period / 10.0)}, SPACING_TIP, notes=notes)
    if math.isfinite(peak_q):
        return Row("spacing", SPACING, OK, SPACING_VALUE, {"d": d, "q": f"{peak_q:.4g}"}, SPACING_TIP, notes=notes)
    return Row("spacing", SPACING, OK, LONG_PERIOD_VALUE, {"d": _n(found.long_period / 10.0), "q": f"{long_q:.4g}"},
               SPACING_TIP)


def intensity_unit(y_label: str) -> str:
    """The unit in ``I (counts/pixel)``; ``INTENSITY_UNIT`` when the label names none."""
    label = str(y_label or "")
    if "(" in label and label.endswith(")"):
        return label[label.index("(") + 1:-1]
    return INTENSITY_UNIT


def _invariant_row(result: ModelFree, unit: str) -> Row:
    total = result.invariant
    if total is None:
        return Row("invariant", INVARIANT, NONE, NOT_DETERMINED, {"reason": "too few points"})
    return Row("invariant", INVARIANT, OK, INVARIANT_VALUE, {"value": _n(total.value, total.error), "unit": unit,
               "low": f"{total.q_low:.3g}", "high": f"{total.q_high:.3g}"}, INVARIANT_TIP)


def curve_in_q(curve, wavelength_angstrom: Optional[float]) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``(q in Å⁻¹, I, σ)`` of a reduced curve whose x is q or 2θ (``None`` without a wavelength for 2θ)."""
    if curve is None or curve.is_empty:
        return None
    x = np.asarray(curve.x, dtype=float)
    if str(curve.x_label).startswith("2θ"):
        if not wavelength_angstrom:
            return None
        x = q_from_two_theta(x, wavelength_angstrom)
    return x, np.asarray(curve.intensity, dtype=float), np.asarray(curve.sigma, dtype=float)


def model_free_report(analysis) -> Optional[ModelFreeReport]:
    """The model-free numbers of the frame's full-ring I(q) (transmission only; ``None`` otherwise)."""
    reduction = getattr(analysis, "reduction", None)
    if reduction is None or reduction.kind != TRANSMISSION:
        return None
    curve = reduction.curve("radial")
    geometry = getattr(analysis, "geometry", None)
    data = curve_in_q(curve, getattr(geometry, "wavelength_angstrom", None))
    if data is None:
        return None
    result = model_free(*data)
    if result.points < 10:
        return None
    region = dict(curve.region or {})
    source = {"file": str(getattr(analysis, "path", "")), "frame_index": int(getattr(analysis, "frame_index", 0)),
              "curve": curve.title, "y_label": curve.y_label,
              "azimuth_deg": region.get("chi_range") or region.get("azimuth_deg"),
              "q_range_inv_A": [float(np.nanmin(data[0])), float(np.nanmax(data[0]))]}
    rows = (_guinier_row(result), _porod_row(result), _spacing_row(result),
            _invariant_row(result, intensity_unit(curve.y_label)))
    return ModelFreeReport(result, rows, source, _powder_rings(analysis))


POWDER_MIN_RINGS = 3
"""Complete powder rings that make the numbers of a frame those of Bragg rings, not of particles."""


def _powder_rings(analysis) -> int:
    """The frame's complete powder rings about its beam centre, when there are at least ``POWDER_MIN_RINGS``."""
    geometry, data, valid = getattr(analysis, "geometry", None), getattr(analysis, "data", None), getattr(analysis, "valid", None)
    if geometry is None or data is None or valid is None:
        return 0
    found = rings_about_beam(data, valid, geometry.beam_center_x_px, geometry.beam_center_y_px)
    return found.powder_rings if found.is_ring_frame and found.powder_rings >= POWDER_MIN_RINGS else 0


def row_text(row: Row, translate=lambda text: text) -> str:
    """The value of ``row`` in words (``translate``: the interface's translation of a template)."""
    return row_words(row.value, row.values, translate, row.reason_values, row.notes)


def _short(row: Row) -> str:
    """The value alone (``6.47 ± 0.03 nm``, ``3.6–4.1``), or the first words of a row without one (``not
    determined``, ``none``, ``does not apply``): a table's cell, translated as it is."""
    values = row.values
    for key, unit in (("rg", " nm"), ("d", " nm"), ("p", ""), ("value", "")):
        if key in values:
            return f"{values[key]}{unit}"
    if "low" in values and "high" in values:
        return f"{values['low']}–{values['high']}"
    return row.value.split(":")[0]


def _parts(row: Row) -> dict:
    """What ``row_words`` needs to say ``row`` in another language."""
    return {"template": row.value, "values": {key: str(value) for key, value in row.values.items()},
            "reason_values": {key: str(value) for key, value in row.reason_values.items()},
            "notes": [[template, {key: str(value) for key, value in values.items()}] for template, values in row.notes]}


NOT_TRANSMISSION = "the frame is not reduced in transmission (SAXS)"
TOO_FEW_POINTS = "the full-ring I(q) has fewer than 10 points"


def model_free_summary(analysis) -> dict:
    """The rows of ``model_free_report`` in words (English) for a run of the automatic analysis: ``rows`` (each
    ``key``, ``name``, ``mark``, ``text``, ``short``, ``parts`` for ``row_words``, ``tip``, ``next``) and ``record``;
    no rows and ``why`` when there are none."""
    reduction = getattr(analysis, "reduction", None)
    if reduction is None or reduction.kind != TRANSMISSION:
        return {"rows": [], "why": NOT_TRANSMISSION}
    report = model_free_report(analysis)
    if report is None:
        return {"rows": [], "why": TOO_FEW_POINTS}
    rows = [{"key": row.key, "name": row.name, "mark": row.mark, "text": row_text(row), "short": _short(row),
             "parts": _parts(row), "tip": row.tip.format(**row.tip_values) if row.tip else "", "next": row.next}
            for row in report.rows]
    return {"rows": rows, "record": report.record()}


def write_model_free(report: ModelFreeReport, path: Path, header: Optional[dict] = None) -> Path:
    """The rows as CSV (``#`` lines: the source, the settings, the full record) at ``path`` (``.csv``)."""
    path = Path(path)
    lines = ["# GIMaP model-free numbers of a SAXS curve (Physics and Methods 6.10)"]
    lines += [f"# {key}: {value}" for key, value in (header or {}).items()]
    lines.append("# record: " + json.dumps(report.record(), ensure_ascii=False, sort_keys=True, default=str))
    lines.append("quantity,value,status")
    for row in report.rows:
        lines.append(",".join((row.name, '"' + row_text(row).replace('"', "'") + '"', row.mark)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


__all__ = ["CHECK", "ModelFreeReport", "NONE", "NOT_TRANSMISSION", "OK", "PARTIAL", "Row", "TOO_FEW_POINTS",
           "curve_in_q", "intensity_unit", "model_free_report", "model_free_summary", "row_text",
           "with_ordered_structure", "write_model_free"]
