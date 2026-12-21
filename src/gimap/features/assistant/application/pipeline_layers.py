"""The layer period of the automatic analysis: the orders q_h = h q₁ of one layer spacing among the reliable peaks
(``shared/layer_orders.find_orders``; Physics and Methods 7.4, "Layer period").

Peaks marked out of plane and peaks marked in plane by the sector comparison are never put into one series: the
search runs once without the in-plane peaks and once without the out-of-plane ones (peaks seen alike in both sectors,
or not compared, take part in both). A strict series is reported with D ± σ; a series whose orders lie further from
h q₁ than their errors allow only with four or more orders, as the range of 2π h/q_h. Peaks the phases given index
are left out: a crystal with a large cell (a superlattice, a framework) has orders of one spacing too.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from src.gimap.shared.layer_orders import find_orders
from src.gimap.shared.numbers import format_number
from src.gimap.shared.radial_peaks import SERIES_BELOW

from ..domain import caveat

LAYER_ITEM = "layer period"
LAYER_STRICT = "D = {period} nm from orders {orders} at q = {q} Å⁻¹{where}."
LAYER_RANGE = ("D between {low} and {high} nm from orders {orders} at q = {q} Å⁻¹{where}: they lie up to {deviation} % "
               "of q₁ from h q₁, further than their errors allow, so they are not one strict spacing.")
ALONG_NORMAL = " (out of plane: layers parallel to the substrate)"
IN_PLANE = " (in plane: layers perpendicular to the substrate)"
POOR_FIT = "The fit of the peak at q = {q} Å⁻¹ is poor; its position is used."
POOR_FITS = "The fits of the peaks at q = {q} Å⁻¹ are poor; their positions are used."
OFFSET = "Every order is shifted by {offset} Å⁻¹ ({why}), so D is from the slope of q_h against h."
OFFSET_REFRACTION = "the refraction of the incident beam, not removed here, or the beam centre"
OFFSET_CENTRE = "the beam centre or the geometry"
LAYER_RULE = ("orders q_h = h q₁ of one spacing among the reliable peaks (q₁ below 0.5 Å⁻¹), out-of-plane and in-plane "
              "peaks apart; D = 2π/q₁ with q₁ fitted through the origin; reported with ± when every order lies within "
              "2 % of q₁ (or 3σ) of h q₁, else as the range of 2π h/q_h when four or more orders lie within 5 %. D is "
              "the repeat distance of the stack (a layer and its spacer), not the thickness of one layer; the errors "
              "of the wavelength and the distance are not in the ±")
SIDES = {"mainly out-of-plane": "out", "out-of-plane only": "out", "mainly in-plane": "in", "in-plane only": "in"}
STRICT_ORDERS = 3
RANGE_ORDERS = 4
SAME_PEAK = 1e-3
"""Å⁻¹: the assignment and the sector comparison list the peaks of the same search, so one peak is at one q."""


def _orders_text(orders: Sequence[int]) -> str:
    contiguous = list(orders) == list(range(orders[0], orders[-1] + 1))
    return f"{orders[0]}–{orders[-1]}" if contiguous and len(orders) > 2 else ", ".join(str(o) for o in orders)


def layer_series(peaks: Sequence[dict], refraction_removed: bool = True, data_from: float = 0.0) -> list[dict]:
    """The layer periods of ``peaks`` (``{"q", "q_err", "side", "poor_fit"}``; side "out", "in" or ""), each a record
    with its sentence (``text``) and whether the orders form a strict series; ``data_from``: the q where the searched
    curve starts (a series without its first order needs q₁ below it)."""
    found: list[dict] = []
    seen: set[tuple[int, ...]] = set()
    for leave_out in ("in", "out"):
        group = [peak for peak in peaks if peak.get("side") != leave_out]
        series = find_orders([peak["q"] for peak in group], [peak.get("q_err") or 0.0 for peak in group],
                             below=SERIES_BELOW, data_from=data_from)
        if series is None or len(series.orders) < (STRICT_ORDERS if series.strict else RANGE_ORDERS):
            continue
        members = [group[index] for index in series.peaks]
        key = tuple(sorted(id(peak) for peak in members))
        if key in seen:
            continue
        seen.add(key)
        sides = {peak.get("side") for peak in members}
        orientation = next(iter(sides)) if len(sides) == 1 and sides <= {"out", "in"} else ""
        where = ALONG_NORMAL if orientation == "out" else IN_PLANE if orientation == "in" else ""
        q_text = ", ".join(f"{peak['q']:.4g}" for peak in members)
        values = {"orders": _orders_text(series.orders), "q": q_text, "where": where}
        if series.strict:
            period = series.period_A / 10.0
            error = series.period_err_A / 10.0
            text = LAYER_STRICT.format(period=format_number(period, error), **values)
        else:
            low, high = min(series.spacings_A) / 10.0, max(series.spacings_A) / 10.0
            text = LAYER_RANGE.format(low=f"{low:.3g}", high=f"{high:.3g}",
                                      deviation=f"{100.0 * series.deviation:.2g}", **values)
        poor = [f"{peak['q']:.4g}" for peak in members if peak.get("poor_fit")]
        if poor:
            text += " " + (POOR_FIT if len(poor) == 1 else POOR_FITS).format(q=", ".join(poor))
        if series.from_slope:
            refraction = orientation == "out" and series.offset > 0 and not refraction_removed
            text += " " + OFFSET.format(offset=format_number(series.offset, series.offset_err),
                                        why=OFFSET_REFRACTION if refraction else OFFSET_CENTRE)
        record = {**series.record(), "q_A^-1": [peak["q"] for peak in members], "orientation": orientation or None,
                  "poor_fit_q_A^-1": [peak["q"] for peak in members if peak.get("poor_fit")], "text": text}
        found.append(record)
    return found


class LayerStepsMixin:
    """Needs ``catalog`` and ``_decide`` (``StandardPipeline``)."""

    _layers: Optional[list] = None

    def _layer_periods(self, search) -> None:
        """The layer periods among the reliable peaks of ``search``, after the sector comparison."""
        self._layers = []
        results = self.catalog.results
        indexed = [float(item["q"]) for item in (getattr(self, "_assignment", None) or {}).get("assignments") or ()
                   if item.get("assigned") and item.get("q")]
        peaks = []
        for peak in search.peaks:
            if caveat(peak) or "at_edge" in peak.flags or not (math.isfinite(peak.q) and peak.q > 0):
                continue
            same = min(SAME_PEAK, 0.25 * peak.fwhm) if math.isfinite(peak.fwhm) and peak.fwhm > 0 else SAME_PEAK
            if any(abs(q - peak.q) <= same for q in indexed):  # (a reflection of a phase given)
                continue
            sector = min(results.sector_rows, key=lambda row: abs(row.q - peak.q), default=None)
            if sector is not None and not abs(sector.q - peak.q) <= same:
                sector = None
            peaks.append({"q": float(peak.q), "q_err": float(peak.q_err) if math.isfinite(peak.q_err) else 0.0,
                          "side": SIDES.get(getattr(sector, "preference", None) or "", ""),
                          "poor_fit": "poor_fit" in peak.flags})
        geometry = (results.status or {}).get("geometry") or {}
        removed = bool(geometry.get("critical_angle_deg")) or not geometry.get("incidence_deg")
        span = getattr(search, "x_range", None) or ()
        self._layers = layer_series(peaks, refraction_removed=removed, data_from=min(span) if span else 0.0)
        for layer in self._layers:
            self._decide(LAYER_ITEM, layer["text"], LAYER_RULE)


__all__ = ["ALONG_NORMAL", "IN_PLANE", "LAYER_ITEM", "LAYER_RANGE", "LAYER_RULE", "LAYER_STRICT", "LayerStepsMixin",
           "OFFSET", "OFFSET_CENTRE", "OFFSET_REFRACTION", "POOR_FIT", "POOR_FITS", "layer_series"]
