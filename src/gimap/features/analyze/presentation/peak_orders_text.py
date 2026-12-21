"""The line of Fit Peaks in a Window on the widths of a series of orders (``application/peak_window_orders.py``), in
the interface language."""

from __future__ import annotations

import math

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.numbers import format_number

from ..application.peak_window_orders import (
    BOTH, ORDERS_LOWER, PARACRYSTAL, SCATTERED, SIZE_ONLY, WILLIAMSON_HALL, order_series, orders_footprint,
    orders_lower_bound, orders_why_both,
)

ORDERS_WH = ("Widths of orders {orders} (d = {d} nm) grow with q like strain (Williamson–Hall): L₀ = {size}, "
             "ε = {strain}")
ORDERS_PC = ("Widths of orders {orders} (d = {d} nm) grow with the square of the order (paracrystal): L₀ = {size}, "
             "g = {g}")
ORDERS_BOTH = ("Widths of orders {orders} (d = {d} nm) grow with the order; strain (Williamson–Hall: L₀ = {wh_size}, "
               "ε = {strain}) and a spread of the spacing (paracrystal: L₀ = {pc_size}, g = {g}) fit them alike: {why}")
ORDERS_SCATTERED = ("Widths of orders {orders} (d = {d} nm) scatter about both lines more than their errors allow, "
                    "so neither set of values is reliable (Williamson–Hall: L₀ = {wh_size}, ε = {strain}; paracrystal: "
                    "L₀ = {pc_size}, g = {g}): check the fit of each peak")
ORDERS_SIZE = ("Widths of orders {orders} (d = {d} nm) do not grow with the order beyond their errors: the size alone "
               "broadens them, L₀ = {size}")
NOT_DETERMINED = "not determined"
MEASURES = ("L₀ is from integral breadths (area ÷ height) with K = 1, the L column from each FWHM with K = 0.9: "
            "compare L₀ with L₀ only")
"""Why L₀ need not lie near the L of the peaks: another measure of the width and another constant."""


def _number(value: float, error: float, unit: str, scale: float = 1.0) -> str:
    """``value ± error unit``, or "not determined" (without a unit)."""
    if not math.isfinite(value):
        return tr(NOT_DETERMINED)
    return f"{format_number(scale * value, scale * error if math.isfinite(error) else None)} {unit}"


def orders_line(result) -> str:
    """The line under the table, or empty without three orders of one spacing among the usable peaks."""
    series = order_series(result)
    if not series.ok:
        return ""
    values = {"orders": ", ".join(str(order) for order in series.orders),
              "d": f"{2.0 * math.pi / series.q1 / 10.0:.3g}"}
    wh_size = _number(*series.size(series.williamson_hall), "nm")
    pc_size = _number(*series.size(series.paracrystal), "nm")
    strain = _number(*series.strain(), "%", scale=100.0)
    disorder = _number(*series.disorder(), "%", scale=100.0)
    if series.verdict == SIZE_ONLY:
        text = trf(ORDERS_SIZE, **values, size=_number(series.size_nm, series.size_err_nm, "nm"))
    elif series.verdict == WILLIAMSON_HALL:
        text = trf(ORDERS_WH, **values, size=wh_size, strain=strain)
    elif series.verdict == PARACRYSTAL:
        text = trf(ORDERS_PC, **values, size=pc_size, g=disorder)
    elif series.verdict == SCATTERED:
        text = trf(ORDERS_SCATTERED, **values, wh_size=wh_size, strain=strain, pc_size=pc_size, g=disorder)
    else:
        assert series.verdict == BOTH
        text = trf(ORDERS_BOTH, **values, wh_size=wh_size, strain=strain, pc_size=pc_size, g=disorder,
                   why=tr(orders_why_both(series)))
    sized = series.verdict != SCATTERED and any(math.isfinite(value) for value in (
        series.size_nm, series.size(series.williamson_hall)[0], series.size(series.paracrystal)[0]))
    notes = [tr(note) for note in (ORDERS_LOWER if orders_lower_bound(result) else "",
                                   orders_footprint(result, series), MEASURES if sized else "") if note]
    return text + "".join(" — " + note for note in notes)


__all__ = ["orders_line"]
