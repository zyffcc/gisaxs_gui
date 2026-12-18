"""The values of the Parameter trend of a batch fit, with their errors, and the change of a spacing along it.

The table of a batch fit has a column per fitted value and, beside most, its standard error (``<name> q err``,
``<name> FWHM err`` …). The trend draws a value with that error as a 1σ bar. Each spacing ``<name> d (A)`` of the
peak table also gives ``<name> Δd/d₀ (%)``: its change against the first fitted frame
(``domain/spacing_change.py``, Physics and Methods 11.20).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..domain.spacing_change import spacing_change, spacing_error

CHANGE_KEY = "change:"
"""Prefix of a trend key that is the change of the spacing column after it (``change:<name> d (A)``)."""
SPACING_SUFFIX = " d (A)"


def change_key(column: str) -> str:
    return CHANGE_KEY + column


def is_change(key: str) -> bool:
    return str(key).startswith(CHANGE_KEY)


def peak_name(key: str) -> str:
    """``<name>`` of ``<name> d (A)`` or of its change key."""
    return str(key).removeprefix(CHANGE_KEY).removesuffix(SPACING_SUFFIX)


def trend_keys(columns: Sequence[str]) -> list[str]:
    """``columns`` with the change of each spacing column right after it."""
    keys = []
    for column in columns:
        keys.append(column)
        if str(column).endswith(SPACING_SUFFIX):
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
    """σ_d of the spacing ``column``: its own error column, else from the centre's (σ_d = d σ_q / q)."""
    name = peak_name(column)
    if _has(rows, f"{name} d err"):
        return _column(rows, f"{name} d err")
    if _has(rows, f"{name} q err") and _has(rows, f"{name} q (1/A)"):
        return spacing_error(_column(rows, f"{name} q (1/A)"), _column(rows, f"{name} q err"))
    return None


def trend_values(rows: Sequence[Optional[dict]], key: str) -> TrendValues:
    """The values of ``key`` in ``rows`` (``None``: a frame not fitted) and their 1σ errors."""
    if is_change(key):
        column = str(key).removeprefix(CHANGE_KEY)
        change = spacing_change(_column(rows, column), spacing_errors(rows, column))
        return TrendValues(change.percent, change.error, "", change.reference, change.d0, change.d0_error)
    values = _column(rows, key)
    if str(key).endswith(SPACING_SUFFIX):
        return TrendValues(values, spacing_errors(rows, key))
    name = error_column(rows, key)
    return TrendValues(values, _column(rows, name) if name else None, name)


__all__ = ["CHANGE_KEY", "TrendValues", "change_key", "error_column", "is_change", "peak_name", "spacing_errors",
           "trend_keys", "trend_values"]
