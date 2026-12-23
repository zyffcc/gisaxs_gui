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
from dataclasses import replace
from typing import Optional, Sequence

from src.gimap.shared.layer_orders import COARSE, find_orders
from src.gimap.shared.numbers import format_number
from src.gimap.shared.radial_peaks import SERIES_BELOW
from src.gimap.shared.refraction_notes import (CRITICAL_DEFAULT, assumed_critical, film_qz, refraction_matters,
                                               vacuum_qz)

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
LEFT_OUT = "The peak at q = {q} Å⁻¹ lies {off} % of q₁ from order {order} and is left out."
VACUUM_TOO = "With q_z in vacuum (no refraction) these peaks give {other_axis}."
CRYSTAL_CRITICAL = ("The αc of {critical}° is that of the crystal, from the density in its CIF: a film with pores or "
                    "ligands has a smaller αc, and its D lies between the two.")
FILM_TOO = ("Refraction is not removed: with q_z inside a film of αc = {critical}° (the largest of common films at "
            "this wavelength) these peaks give {other_axis}, and a film with a smaller αc lies between the two.")
FILM_AXIS = ("This D is with q_z inside a film of αc = {critical}° (the largest of common films at this wavelength): "
             "in vacuum q_z these peaks are no series of one spacing, as refraction moves the low orders most.")
FILM_NONE = ("Refraction is not removed: with q_z inside a film of αc = {critical}° (the largest of common films at "
             "this wavelength) these peaks are no series of one spacing, so D holds for a film of small αc only.")
CRYSTAL_ONLY = ("The αc of {critical}° is that of the crystal, from the density in its CIF: a film with pores or "
                "ligands has a smaller αc.")
DEFAULT_CRITICAL = "The αc of {critical}° is the field's starting value, not entered for this film."
GIVE_CRITICAL = ("Give the film's critical angle (Mask & corrections ▸ Corrections ▸ Refraction in the film, αc) "
                 "before reporting D.")
OTHER_STRICT = "D = {period} nm (orders {orders})"
OTHER_RANGE = "D between {low} and {high} nm (orders {orders})"
OTHER_NONE = "no series of one spacing"
SCALE_TOO = ("A common scale of d ({phase}: every one of its d {change} % {direction}) is a changed lattice or an "
             "error of the geometry; an error of the geometry moves D by the same share.")
CRYSTAL_SOURCE = "crystal density of a CIF"
"""Part of ``series_depth.composition_source`` for an αc computed from a CIF: the αc of a dense film."""
LAYER_RULE = ("orders q_h = h q₁ of one spacing among the reliable peaks (q₁ below 0.5 Å⁻¹), out-of-plane and in-plane "
              "peaks apart; D = 2π/q₁ with q₁ fitted through the origin; reported with ± when every order lies within "
              "2 % of q₁ (or 3σ) of h q₁, else as the range of 2π h/q_h when four or more orders lie within 5 %; out "
              "of plane also on the other q_z axis (in vacuum, or in a film of the largest common αc) when the two "
              "differ. D is the repeat distance of the stack (a layer and its spacer), not the thickness of one "
              "layer; the errors of the wavelength and the distance are not in the ±")
SIDES = {"mainly out-of-plane": "out", "out-of-plane only": "out", "mainly in-plane": "in", "in-plane only": "in"}
STRICT_ORDERS = 3
RANGE_ORDERS = 4
LEAST_REPORTED = 3
"""Orders of a series on the other q_z axis named beside D (``_other_axis``)."""
FILM_ORDERS = 4
"""Orders of a strict series found only on the q_z axis of an assumed film (αc not given): random peaks give one with
three orders in 0.6 % of sets of six, with four in 0.02 % (Physics and Methods 7.4)."""
SAME_PEAK = 1e-3
"""Å⁻¹: the assignment and the sector comparison list the peaks of the same search, so one peak is at one q."""


def _orders_text(orders: Sequence[int]) -> str:
    contiguous = list(orders) == list(range(orders[0], orders[-1] + 1))
    return f"{orders[0]}–{orders[-1]}" if contiguous and len(orders) > 2 else ", ".join(str(o) for o in orders)


def _series_text(series, template_strict: str, template_range: str, **values) -> str:
    orders = _orders_text(series.orders)
    if series.strict:
        return template_strict.format(period=format_number(series.period_A / 10.0, series.period_err_A / 10.0),
                                      orders=orders, **values)
    low, high = min(series.spacings_A) / 10.0, max(series.spacings_A) / 10.0
    return template_range.format(low=f"{low:.3g}", high=f"{high:.3g}", orders=orders, **values)


def _bounds_nm(series) -> tuple[float, float]:
    """D ± 2σ of a strict series, else the range of its spacings (nm)."""
    if series.strict:
        return ((series.period_A - 2.0 * series.period_err_A) / 10.0,
                (series.period_A + 2.0 * series.period_err_A) / 10.0)
    return min(series.spacings_A) / 10.0, max(series.spacings_A) / 10.0


def _other_axis(group: Sequence[dict], series, optics: Optional[dict], data_from: float) -> Optional[dict]:
    """The peaks of the group of an out-of-plane series (|q| ≈ q_z along the normal) on the other q_z axis: in vacuum
    when the film's αc was given, else inside a film of the largest common αc at the wavelength while refraction can
    matter (``shared/refraction_notes``; a peak below the exit angle αc there is left out); ``None`` when neither
    applies. ``peaks`` of the record index ``group``; ``depends``: D ± 2σ (or the ranges) of the two do not overlap."""
    if not optics:
        return None
    wavelength, incidence = optics.get("wavelength"), optics.get("incidence")
    critical = float(optics.get("critical") or 0.0)
    if not (wavelength and incidence and float(wavelength) > 0 and float(incidence) > 0):
        return None
    wavelength, incidence = float(wavelength), float(incidence)
    if critical > 0:
        other_critical = 0.0
        moved = [vacuum_qz(peak["q"], wavelength, incidence, critical) for peak in group]
        start = vacuum_qz(data_from, wavelength, incidence, critical) if data_from > 0 else data_from
    elif refraction_matters(wavelength, incidence, None):
        other_critical = assumed_critical(wavelength)
        moved = [film_qz(peak["q"], wavelength, incidence, other_critical) for peak in group]
        start = film_qz(data_from, wavelength, incidence, other_critical) if data_from > 0 else data_from
    else:
        return None
    usable = [index for index, value in enumerate(moved) if math.isfinite(value) and value > 0]
    other = find_orders([moved[index] for index in usable], [group[index].get("q_err") or 0.0 for index in usable],
                        below=SERIES_BELOW, data_from=start if math.isfinite(start) else data_from)
    record: dict = {"critical_angle_deg": other_critical, "depends": True, "peaks": ()}
    if other is None or len(other.orders) < LEAST_REPORTED:
        record["text"] = OTHER_NONE
        return record
    peaks = tuple(usable[index] for index in other.peaks)
    low, high = _bounds_nm(series)
    other_low, other_high = _bounds_nm(other)
    record.update(other.record(), text=_series_text(other, OTHER_STRICT, OTHER_RANGE), peaks=peaks,
                  depends=bool(other_low > high or other_high < low))
    record["q_A^-1"] = [moved[index] for index in peaks]
    return record


def _left_out(group: Sequence[dict], members: Sequence[dict], series, positions: Sequence[float],
              also: Sequence[int] = ()) -> list[str]:
    """Sentences for the peaks of the group (at ``positions``, the series' q axis) that the series leaves out: those
    within COARSE of h q₁ up to one order beyond the highest, and those at ``also`` (orders on the other q_z axis)."""
    unit = series.spacing[0]
    shift = series.offset if series.from_slope else 0.0
    taken = {id(peak) for peak in members}
    texts = []
    for index, (peak, position) in enumerate(zip(group, positions)):
        if id(peak) in taken or not math.isfinite(position):
            continue
        order = max(1, int(round((position - shift) / unit)))
        off = abs(position - shift - order * unit) / unit
        near = order <= max(series.orders) + 1 and order not in series.orders and off <= COARSE
        if near or index in also:
            texts.append(LEFT_OUT.format(q=f"{peak['q']:.4g}", order=order, off=f"{100.0 * off:.2g}"))
    return texts


def _assumed_film(optics: Optional[dict]) -> Optional[tuple[float, float, float]]:
    """(λ, αi, the largest common αc) when no αc was given and refraction can matter at αi, else ``None``."""
    if not optics or float(optics.get("critical") or 0.0) > 0:
        return None
    wavelength, incidence = optics.get("wavelength"), optics.get("incidence")
    if not (wavelength and incidence and refraction_matters(wavelength, incidence, None)):
        return None
    return float(wavelength), float(incidence), assumed_critical(float(wavelength))


def _reported(positions: Sequence[float], group: Sequence[dict], data_from: float, assumed: bool = False):
    """The series of ``positions`` (NaN: left out) that is reported: strict with STRICT_ORDERS, else RANGE_ORDERS;
    on an assumed q_z axis only a strict series of FILM_ORDERS; its ``peaks`` index ``group``."""
    usable = [index for index, value in enumerate(positions) if math.isfinite(value) and value > 0]
    series = find_orders([positions[index] for index in usable], [group[index].get("q_err") or 0.0 for index in usable],
                         below=SERIES_BELOW, data_from=data_from)
    if series is None or len(series.orders) < (STRICT_ORDERS if series.strict else RANGE_ORDERS):
        return None
    if assumed and not (series.strict and len(series.orders) >= FILM_ORDERS):
        return None
    return replace(series, peaks=tuple(usable[index] for index in series.peaks))


def layer_series(peaks: Sequence[dict], refraction_removed: bool = True, data_from: float = 0.0,
                 optics: Optional[dict] = None, scales: Sequence[dict] = ()) -> list[dict]:
    """The layer periods of ``peaks`` (``{"q", "q_err", "side", "poor_fit"}``; side "out", "in" or ""), each a record
    with its sentence (``text``) and whether the orders form a strict series; ``data_from``: the q where the searched
    curve starts (a series without its first order needs q₁ below it). ``optics`` (``wavelength``, ``incidence``,
    ``critical`` and its ``source``) gives an out-of-plane series its D on the other q_z axis (``_other_axis``);
    ``scales``: the phase-scale matches of the run (``PhaseStepsMixin._scales``), which D follows as every d does."""
    found: list[dict] = []
    seen: set[tuple[int, ...]] = set()
    film = _assumed_film(optics)
    for leave_out in ("in", "out"):
        group = [peak for peak in peaks if peak.get("side") != leave_out]
        positions = [peak["q"] for peak in group]
        series = _reported(positions, group, data_from)
        axis = None
        if series is None and leave_out == "in" and film is not None:  # (the out-of-plane group, αc not given)
            moved = [film_qz(q, film[0], film[1], film[2]) for q in positions]
            start = film_qz(data_from, film[0], film[1], film[2]) if data_from > 0 else data_from
            series = _reported(moved, group, start if math.isfinite(start) else data_from, assumed=True)
            if series is not None:
                axis, positions = film[2], moved
        if series is None:
            continue
        members = [group[index] for index in series.peaks]
        sides = {peak.get("side") for peak in members}
        normal = "out" in sides  # (refraction moves q_z: peaks the sectors put near the normal, none in plane)
        key = tuple(sorted(id(peak) for peak in members))
        if key in seen or (axis is not None and not normal):
            continue
        seen.add(key)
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
        other = _other_axis(group, series, optics, data_from) if normal and axis is None else None
        depends = bool(other and other.pop("depends"))
        also = other.pop("peaks") if other else ()
        for sentence in _left_out(group, members, series, positions, also if depends else ()):
            text += " " + sentence
        if series.from_slope:
            refraction = orientation == "out" and series.offset > 0 and not refraction_removed
            text += " " + OFFSET.format(offset=format_number(series.offset, series.offset_err),
                                        why=OFFSET_REFRACTION if refraction else OFFSET_CENTRE)
        record = {**series.record(), "q_A^-1": [peak["q"] for peak in members], "orientation": orientation or None,
                  "poor_fit_q_A^-1": [peak["q"] for peak in members if peak.get("poor_fit")]}
        check = False
        if axis is not None:
            text += " " + FILM_AXIS.format(critical=f"{axis:.3g}") + " " + GIVE_CRITICAL
            record["q_axis_critical_angle_deg"] = axis
            check = True
        critical = float((optics or {}).get("critical") or 0.0)
        if depends:
            crystal = critical > 0 and CRYSTAL_SOURCE in str((optics or {}).get("source") or "")
            found_too = bool(other.get("orders"))
            if critical > 0:
                text += " " + VACUUM_TOO.format(other_axis=other["text"])
                if crystal:
                    text += " " + (CRYSTAL_CRITICAL if found_too else CRYSTAL_ONLY).format(critical=f"{critical:.4g}")
            else:
                text += " " + (FILM_TOO if found_too else FILM_NONE).format(
                    critical=f"{other['critical_angle_deg']:.3g}", other_axis=other["text"])
                text += " " + GIVE_CRITICAL
            check = critical == 0 or crystal
            record["other_q_axis"] = other
        if normal and critical > 0 and (optics or {}).get("source") == CRITICAL_DEFAULT:
            text += " " + DEFAULT_CRITICAL.format(critical=f"{critical:.4g}") + " " + GIVE_CRITICAL
            check = True
            record["default_critical"] = True
        for match in scales:
            change = 100.0 * float(match.get("relative_d") or 0.0)
            text += " " + SCALE_TOO.format(phase=match.get("phase"), change=f"{abs(change):.1f}",
                                           direction="larger" if change > 0 else "smaller")
            check = True
            record["scale_note"] = True
        record.update(check=check, text=text)
        found.append(record)
    return found


def search_layers(search) -> list[dict]:
    """The layer periods of a peak search alone: its reliable peaks as one radial series, without the sector
    comparison or the phases the automatic analysis adds (``LayerStepsMixin._layer_periods``); for the tool
    find_peaks and its report, so that orders of one spacing follow one rule everywhere."""
    peaks = [{"q": float(peak.q), "q_err": float(peak.q_err) if math.isfinite(peak.q_err) else 0.0, "side": "",
              "poor_fit": "poor_fit" in peak.flags}
             for peak in search.peaks
             if not caveat(peak) and "at_edge" not in peak.flags and math.isfinite(peak.q) and peak.q > 0]
    span = getattr(search, "x_range", None) or ()
    return layer_series(peaks, data_from=min(span) if span else 0.0)


METHODS_STRICT = ("The layer period D = 2π/q₁ was obtained from the orders q_h = h q₁ (h = {orders}) of the peaks "
                  "{where}, with q₁ fitted to all of them through the origin.")
METHODS_SLOPE = ("The layer period D = 2π/q₁ was obtained from the orders q_h = h q₁ (h = {orders}) of the peaks "
                 "{where}, with q₁ the slope of q_h against h, as every order was shifted by the same amount.")
METHODS_RANGE = ("The orders q_h = h q₁ (h = {orders}) of the peaks {where} lie further from one spacing than their "
                 "errors allow; the range of 2π h/q_h is given for the layer period.")
METHODS_WHERE = {"out": "along the surface normal", "in": "in the plane of the substrate", "": "of the radial curve"}
METHODS_VACUUM = "It was also calculated with q_z in vacuum, as refraction moves the low orders most."
METHODS_FILM = ("It was also calculated with q_z inside a film of critical angle {critical}°, the largest of common "
                "films at this wavelength, as refraction moves the low orders most.")
METHODS_FILM_AXIS = ("q_z was taken inside a film of critical angle {critical}°, the largest of common films at this "
                     "wavelength, for these orders.")


def layer_methods_text(layers: Sequence[dict]) -> str:
    """Sentences for a paper's Methods on the layer periods of a run (``layer_series`` records): the method, not D."""
    sentences = []
    for layer in layers:
        values = {"orders": ", ".join(str(order) for order in layer.get("orders") or ()),
                  "where": METHODS_WHERE.get(layer.get("orientation") or "", METHODS_WHERE[""])}
        if not layer.get("strict"):
            sentences.append(METHODS_RANGE.format(**values))
        elif str(layer.get("period_from") or "").startswith("slope"):
            sentences.append(METHODS_SLOPE.format(**values))
        else:
            sentences.append(METHODS_STRICT.format(**values))
        if layer.get("q_axis_critical_angle_deg"):
            sentences.append(METHODS_FILM_AXIS.format(critical=f"{float(layer['q_axis_critical_angle_deg']):.3g}"))
        other = layer.get("other_q_axis") or {}
        if other:
            critical = float(other.get("critical_angle_deg") or 0.0)
            sentences.append(METHODS_FILM.format(critical=f"{critical:.3g}") if critical > 0 else METHODS_VACUUM)
    return " ".join(sentences)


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
        optics = {"wavelength": geometry.get("wavelength_A"), "incidence": geometry.get("incidence_deg"),
                  "critical": geometry.get("critical_angle_deg"), "source": geometry.get("critical_angle_source")}
        self._layers = layer_series(peaks, refraction_removed=removed, data_from=min(span) if span else 0.0,
                                    optics=optics, scales=getattr(self, "_scales", None) or ())
        for layer in self._layers:
            self._decide(LAYER_ITEM, layer["text"], LAYER_RULE)


__all__ = ["ALONG_NORMAL", "CRYSTAL_CRITICAL", "CRYSTAL_ONLY", "DEFAULT_CRITICAL", "FILM_AXIS", "FILM_NONE",
           "FILM_TOO", "GIVE_CRITICAL", "IN_PLANE", "LAYER_ITEM", "LAYER_RANGE", "LAYER_RULE", "LAYER_STRICT",
           "LEFT_OUT", "LayerStepsMixin", "OFFSET", "OFFSET_CENTRE", "OFFSET_REFRACTION", "OTHER_NONE", "OTHER_RANGE",
           "OTHER_STRICT", "POOR_FIT", "POOR_FITS", "SCALE_TOO", "VACUUM_TOO", "layer_methods_text", "layer_series",
           "search_layers"]
