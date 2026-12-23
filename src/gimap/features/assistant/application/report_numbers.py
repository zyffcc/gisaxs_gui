"""Formatting measurement records for human-readable reports."""

from math import isfinite

from src.gimap.shared.numbers import format_number, significant


def gisaxs_chi2(value):
    """Keep the record's three decimal places. A second rounding can hide close solutions."""
    return format_number(value, digits=12)


def spacing_number(spacing) -> str:
    """2π/q* of a GISAXS spacing record in nm: with its standard error from the fit of a resolved maximum
    (``distance_err_nm``), three significant digits for a broad peak or a shoulder, whose position the form factor and
    the background move by more than a statistical error (they are said as such beside it)."""
    if spacing.get("kind") != "maximum":  # (13.0 nm, as precisely as 13.2)
        return significant(spacing["distance_nm"])
    return format_number(spacing["distance_nm"], spacing.get("distance_err_nm"))


def peak_value(peak, key, *, compact=False, value_only=False):
    errors = {"q": "q_err", "d_A": "d_err_A", "fwhm": "fwhm_err"}
    error = (peak.get("fit") or {}).get(errors[key])
    return format_number(peak.get(key), error, compact=compact, value_only=value_only)


def peak_shift(first, last):
    """Display the shift to the precision of the less precise q, in Å⁻¹ and percent of its initial q."""
    errors = [(peak.get("fit") or {}).get("q_err") for peak in (first, last)]
    precision = max(errors) if all(error is not None and isfinite(error) and error > 0 for error in errors) else None
    delta = last["q"] - first["q"]
    sign = "+" if delta >= 0 else "-"
    absolute = format_number(abs(delta), precision, value_only=True, digits=2)
    relative = abs(delta / first["q"])
    percent = (format_number(100 * relative, 100 * precision / first["q"], value_only=True)
               if precision is not None else f"{100 * relative:.1f}")
    return sign + absolute, sign + percent + "%"
