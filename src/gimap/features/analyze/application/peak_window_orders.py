"""The widths of a series of orders in Fit Peaks in a Window (``domain/peak_orders.py``): which peaks of a fit are
the orders of one spacing, their own widths, and what the two lines give.

A peak counts when its fit leaves it usable on its own (significant, resolved, not at a limit: no note but how far
the window moves it, ``peak_window.doubts``) and no
saturated pixel lies under it. Its own width is the fitted FWHM when the footprint (and the instrument) were removed
by convolution, else the FWHM with the instrument's width taken off in quadrature, as for its Scherrer size; without
the instrument's width L₀ is a lower bound. On a curve across the rings of a grazing-incidence frame the footprint
widens the peaks, the more the higher their q, like strain: unless it was removed, ε and g are upper bounds, and when
the widths do not grow L₀ is a lower bound.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..domain.peak_fit import GAUSSIAN, LORENTZIAN, PSEUDO_VOIGT
from ..domain.peak_orders import (
    BOTH, CHOOSE_ORDERS, PARACRYSTAL, SCATTERED, SIZE_ONLY, WILLIAMSON_HALL, OrderSeries, analyse_orders,
)

ORDERS_LOWER = "the instrument's width is not given: L₀ is a lower bound"
ORDERS_FOOTPRINT = ("the beam footprint is not removed: it widens the higher orders too, so ε and g are upper bounds "
                    "(give Beam height and Sample length to remove it)")
ORDERS_FOOTPRINT_KEPT = "the beam footprint is not removed: it widens the higher orders too, so ε and g are upper bounds"
ORDERS_FOOTPRINT_SIZE = ("the beam footprint is not removed: it widens every order, so L₀ is a lower bound (give Beam "
                         "height and Sample length to remove it)")
ORDERS_FOOTPRINT_SIZE_KEPT = "the beam footprint is not removed: it widens every order, so L₀ is a lower bound"
ORDERS_FEW = "three orders cannot tell them apart"
ORDERS_CLOSE = "their χ² differ by less than 4"
ORDERS_METHOD = ("integral breadth β = FWHM / [0.6366 η + 0.9394 (1 − η)] of the orders q_h = h q1; Williamson-Hall "
                 "β = 2π/L0 + 2ε q, paracrystal β = 2π/L0 + π² g² q1 h², weighted by 1/σ_β²; a slope within 2σ: size "
                 "only, L0 = 2π / mean β")


def _eta(result) -> float:
    profile = result.setup.profile
    if profile == GAUSSIAN:
        return 0.0
    if profile == LORENTZIAN:
        return 1.0
    eta = result.fit.eta if profile == PSEUDO_VOIGT else math.nan
    return float(eta) if math.isfinite(eta) else 0.5


def order_series(result) -> OrderSeries:
    """The orders among the usable peaks of a ``WindowResult`` and the lines through their breadths (``ok`` false
    when fewer than three are orders of one spacing). A cut of a q box far from |q| has none: the q of its peaks
    turn as they go along the cut, so they are no orders n·q₁ of one set of planes."""
    if result is None or not result.ok or getattr(result, "across_deg", None) is not None:
        return OrderSeries()
    from .peak_window import doubts  # (peak_window imports this module)

    convolved = getattr(result, "convolved", "")
    instrument = 0.0 if "instrument" in convolved else max(0.0, float(result.setup.instrument_fwhm or 0.0))
    usable = []
    for row in result.rows:
        if doubts(row.note) or getattr(row, "saturated", 0) or not (math.isfinite(row.fwhm) and row.fwhm > instrument):
            continue
        own = math.sqrt(row.fwhm ** 2 - instrument ** 2)
        error = row.fwhm * row.fwhm_err / own if math.isfinite(row.fwhm_err) else math.nan
        usable.append((row.q, row.q_err, own, error))
    if len(usable) < 3:
        return OrderSeries()
    centres, centre_errors, widths, width_errors = (np.array(column, dtype=float) for column in zip(*usable))
    return analyse_orders(centres, centre_errors, widths, width_errors, _eta(result))


def orders_lower_bound(result) -> bool:
    """Whether L₀ is a lower bound: the instrument's width neither convolved nor given."""
    return "instrument" not in getattr(result, "convolved", "") and not result.setup.instrument_fwhm > 0


def orders_footprint(result, series: OrderSeries) -> str:
    """What the footprint does to the result on a curve across the rings of a grazing-incidence frame whose footprint
    was not removed: ε and g are upper bounds, or, when the widths do not grow, L₀ a lower bound (empty otherwise)."""
    if (not getattr(result, "grazing", False) or result.lateral or "footprint" in getattr(result, "convolved", "")
            or not series.ok):
        return ""
    given = result.setup.footprint.given  # (given but not removed: the note under the table says why)
    if series.verdict == SIZE_ONLY:
        return ORDERS_FOOTPRINT_SIZE_KEPT if given else ORDERS_FOOTPRINT_SIZE
    return ORDERS_FOOTPRINT_KEPT if given else ORDERS_FOOTPRINT


def orders_why_both(series: OrderSeries) -> str:
    return ORDERS_FEW if len(series.orders) < CHOOSE_ORDERS else ORDERS_CLOSE


def orders_record(result) -> dict[str, Any]:
    """What a saved fit says of the orders (empty without three of them)."""
    series = order_series(result)
    if not series.ok:
        return {}
    record = {**series.record(), "d_nm": 2.0 * math.pi / series.q1 / 10.0, "method": ORDERS_METHOD,
              "L0_is": ("lateral coherence length (along qy)" if result.lateral
                        else "coherence length along q∥ (K = 1, integral breadth)"
                        if getattr(result, "axis", "") == "qpar"
                        else "volume-weighted thickness of the coherent stacks (K = 1, integral breadth)"),
              "strain_is": "apparent strain Δd/d of the Williamson-Hall form (rms ≈ 0.80 ε for a Gaussian spread)"}
    notes = [note for note in (ORDERS_LOWER if orders_lower_bound(result) else "", orders_footprint(result, series))
             if note]
    if notes:
        record["notes"] = notes
    return record


__all__ = ["BOTH", "ORDERS_CLOSE", "ORDERS_FEW", "ORDERS_FOOTPRINT", "ORDERS_FOOTPRINT_KEPT", "ORDERS_FOOTPRINT_SIZE",
           "ORDERS_FOOTPRINT_SIZE_KEPT", "ORDERS_LOWER",
           "PARACRYSTAL", "SCATTERED", "SIZE_ONLY", "WILLIAMSON_HALL", "order_series", "orders_footprint",
           "orders_lower_bound", "orders_record", "orders_why_both"]
