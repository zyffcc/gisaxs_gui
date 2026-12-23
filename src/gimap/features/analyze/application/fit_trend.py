"""The values of the Parameter trend of a batch fit, with their errors, and the change of a spacing along it.

The table of a batch fit has a column per fitted value and, beside most, its standard error (``<name> q err``,
``<name> FWHM err`` …). The trend draws a value with that error as a 1σ bar. Each spacing ``<name> d (A)`` of the
peak table also gives ``<name> Δd/d₀ (%)``: its change against the first fitted frame
(``domain/spacing_change.py``, Physics and Methods 11.20). A model can be fitted to the trend (``domain/trend_fit.py``,
Physics and Methods 11.21): a change is fitted with each row's own σ_d (the reference row included, whose change is
0 ± 0 by definition), d₀'s error entering only the scale of the result (``thermal_expansion``).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..domain.spacing_change import spacing_change, spacing_error
from ..domain.trend_fit import LINE, TrendFit, fit_trend

CHANGE_KEY = "change:"
"""Prefix of a trend key that is the change of the spacing column after it (``change:<name> d (A)``)."""
SPACING_SUFFIX = " d (A)"
NM_SUFFIX = " 2pi/q (nm)"
"""A spacing column of a fit on GISAXS frames: 2π/q in nm (``peak_window.BATCH_NM``)."""


def spacing_suffix(key: str) -> str:
    """The spacing suffix ``key`` (or its change key) ends with: ``SPACING_SUFFIX`` (d in Å), ``NM_SUFFIX`` (2π/q in
    nm) or ``""``."""
    return next((suffix for suffix in (SPACING_SUFFIX, NM_SUFFIX) if str(key).endswith(suffix)), "")


def is_spacing(key: str) -> bool:
    return bool(spacing_suffix(key)) and not is_change(key)


def spacing_unit(key: str) -> str:
    """``nm`` for a 2π/q column, else ``A`` (the unit of the ASCII tables)."""
    return "nm" if spacing_suffix(key) == NM_SUFFIX else "A"


def spacing_error_name(key: str) -> str:
    """The error column of the spacing ``key``: ``<name> d err`` or ``<name> 2pi/q err``."""
    return f"{peak_name(key)} {'2pi/q err' if spacing_suffix(key) == NM_SUFFIX else 'd err'}"


def change_key(column: str) -> str:
    return CHANGE_KEY + column


def is_change(key: str) -> bool:
    return str(key).startswith(CHANGE_KEY)


def peak_name(key: str) -> str:
    """``<name>`` of ``<name> d (A)``, of ``<name> 2pi/q (nm)`` or of their change key."""
    column = str(key).removeprefix(CHANGE_KEY)
    return column.removesuffix(spacing_suffix(column))


def trend_keys(columns: Sequence[str]) -> list[str]:
    """``columns`` with the change of each spacing column right after it."""
    keys = []
    for column in columns:
        keys.append(column)
        if is_spacing(column):
            keys.append(change_key(column))
    return keys


@dataclass(frozen=True)
class TrendValues:
    values: np.ndarray
    errors: Optional[np.ndarray]
    """1σ of every value (NaN where not known), or ``None`` when the fit gives none for this parameter."""
    error_column: str = ""
    """The column the errors came from (``""``: computed, as for the spacing and its change)."""
    reference: int = -1
    """For a change: the row of d₀ (−1: none)."""
    d0: float = math.nan
    d0_error: float = math.nan
    weak: Optional[np.ndarray] = None
    """Per row, the peak does not stand out (area < ``STANDS_OUT`` × its error): no bar, no reference, not fitted."""


STANDS_OUT = 3.0
"""A fitted peak stands out in a frame when its area is at least this many times its error (as the notes say)."""


def weak_rows(rows: Sequence[Optional[dict]], key: str) -> Optional[np.ndarray]:
    """Per row, whether the peak ``key`` belongs to (``<peak> q (1/A)``, ``<peak> d (A)``, its change …) does not
    stand out: area < ``STANDS_OUT`` × its error; ``None`` when the rows give no area of that peak."""
    column = str(key).removeprefix(CHANGE_KEY)
    names = {name.removesuffix(" area err") for row in rows if row for name in row if name.endswith(" area err")}
    found = sorted((name for name in names if column.startswith(name + " ")), key=len)
    if not found:
        return None
    area, error = _column(rows, f"{found[-1]} area"), _column(rows, f"{found[-1]} area err")
    with np.errstate(invalid="ignore"):
        return np.isfinite(area) & np.isfinite(error) & (area < STANDS_OUT * error)


def stands_out_in(row: Optional[dict]) -> Optional[bool]:
    """Whether some fitted peak of one frame's row stands out (area ≥ ``STANDS_OUT`` × its error); ``None`` when
    the row gives no area with an error."""
    known = [(_number(row, name.removesuffix(" err")), _number(row, name)) for name in (row or {})
             if name.endswith(" area err")]
    known = [(area, error) for area, error in known if math.isfinite(area) and math.isfinite(error)]
    return any(area >= STANDS_OUT * error for area, error in known) if known else None


def _number(row: Optional[dict], column: str) -> float:
    value = (row or {}).get(column, math.nan)
    return float(value) if isinstance(value, (int, float, np.number)) else math.nan


def _column(rows: Sequence[Optional[dict]], column: str) -> np.ndarray:
    return np.asarray([_number(row, column) for row in rows], dtype=float)


def _has(rows: Sequence[Optional[dict]], column: str) -> bool:
    return any(row is not None and column in row for row in rows)


def error_column(rows: Sequence[Optional[dict]], key: str) -> str:
    """The column of ``key``'s standard error in ``rows`` (``"q (1/A)"`` → ``"q err"``), or ``""``."""
    base = re.sub(r"\s*\([^)]*\)$", "", str(key))
    return next((name for name in (f"{key} err", f"{base} err") if _has(rows, name)), "")


def spacing_errors(rows: Sequence[Optional[dict]], column: str) -> Optional[np.ndarray]:
    """σ_d of the spacing ``column``: its own error column, else from the centre's (σ_d = d σ_q / q), in the
    column's unit."""
    name = peak_name(column)
    if _has(rows, spacing_error_name(column)):
        return _column(rows, spacing_error_name(column))
    if _has(rows, f"{name} q err") and _has(rows, f"{name} q (1/A)"):
        scale = 0.1 if spacing_unit(column) == "nm" else 1.0
        return scale * spacing_error(_column(rows, f"{name} q (1/A)"), _column(rows, f"{name} q err"))
    return None


def trend_values(rows: Sequence[Optional[dict]], key: str) -> TrendValues:
    """The values of ``key`` in ``rows`` (``None``: a frame not fitted) and their 1σ errors."""
    weak = weak_rows(rows, key)
    if is_change(key):
        column = str(key).removeprefix(CHANGE_KEY)
        change = spacing_change(_column(rows, column), spacing_errors(rows, column),
                                None if weak is None else ~weak)
        return TrendValues(change.percent, change.error, "", change.reference, change.d0, change.d0_error, weak)
    values = _column(rows, key)
    if is_spacing(key):
        return TrendValues(values, spacing_errors(rows, key), weak=weak)
    name = error_column(rows, key)
    return TrendValues(values, _column(rows, name) if name else None, name, weak=weak)


TEMPERATURE_UNITS = {"k", "°c", "c", "degc", "deg c", "celsius", "kelvin", "°k"}
"""Units of a logged quantity read as a temperature (the Series axis): a line through Δd/d₀ then gives α."""


def fit_values(rows: Sequence[Optional[dict]], key: str) -> TrendValues:
    """The values to fit for ``key``: as drawn, without the rows whose peak does not stand out (``weak``), except a
    change, whose errors are each row's own σ_d / d₀ (in %), the reference row's too (``trend_values`` gives it
    0 ± 0 and the others d₀'s error as well)."""
    found = trend_values(rows, key)
    values = found.values if found.weak is None else np.where(found.weak, math.nan, found.values)
    if not is_change(key) or found.reference < 0:
        return TrendValues(values, found.errors, found.error_column, found.reference, found.d0, found.d0_error,
                           found.weak)
    column = str(key).removeprefix(CHANGE_KEY)
    own = spacing_errors(rows, column)
    errors = None if own is None else 100.0 * own / found.d0
    return TrendValues(values, errors, "", found.reference, found.d0, found.d0_error, found.weak)


def fit_parameter_trend(rows: Sequence[Optional[dict]], key: str, x, model: str, *, x_from: float, x_to: float,
                        origin: Optional[float] = None) -> tuple[TrendFit, TrendValues]:
    """``model`` fitted to the trend of ``key`` against ``x`` (one per row) between ``x_from`` and ``x_to``, and
    the values it was fitted to."""
    values = fit_values(rows, key)
    return fit_trend(model, x, values.values, values.errors, x_from=x_from, x_to=x_to, origin=origin), values


TIME_UNITS = {"s", "sec", "second", "seconds", "ms", "min", "minute", "minutes", "h", "hr", "hour", "hours"}


def is_time(unit: str) -> bool:
    """A logged column in a unit of time (elapsed time from a beamline log): Avrami may be fitted against it."""
    return str(unit or "").strip().lower() in TIME_UNITS


def is_temperature(unit: str) -> bool:
    return str(unit or "").strip().lower() in TEMPERATURE_UNITS


def thermal_expansion(fit: TrendFit, values: TrendValues) -> tuple[float, float]:
    """α = b / 100 (per unit of x) of a line through Δd/d₀ (%), and its 1σ with d₀'s relative error added in
    quadrature; NaN when the fit is not a line through a change."""
    if fit.model != LINE or not fit.ok or values.reference < 0:
        return math.nan, math.nan
    slope, error = fit.value("b") / 100.0, fit.error("b") / 100.0
    relative = values.d0_error / values.d0 if math.isfinite(values.d0_error) and values.d0 else 0.0
    return slope, math.hypot(error, slope * relative)


__all__ = ["CHANGE_KEY", "STANDS_OUT", "TEMPERATURE_UNITS", "TrendValues", "stands_out_in", "weak_rows", "change_key",
           "fit_parameter_trend", "fit_values", "is_temperature", "is_time", "TIME_UNITS",
           "thermal_expansion", "error_column", "is_change", "peak_name", "spacing_errors", "NM_SUFFIX",
           "SPACING_SUFFIX", "is_spacing", "spacing_error_name", "spacing_suffix", "spacing_unit",
           "trend_keys", "trend_values"]
