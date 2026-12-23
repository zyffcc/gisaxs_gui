"""Display numbers in reports and result widgets. Keep the original numbers for calculations and exports."""

from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation, localcontext
from typing import Optional


def _finite(value):
    if value is None:
        return None
    try:
        number = Decimal(str(value))
    except InvalidOperation:
        return None
    return number if number.is_finite() else None


def _exponent(number, error, place):
    """Use scientific notation for extreme magnitudes and for rounding to tens, hundreds, etc."""
    magnitude = (number or error).adjusted()
    return magnitude if magnitude < -4 or magnitude >= 7 or place > 0 else 0


def _text(number, exponent, suffix=""):
    mantissa = format(number.scaleb(-exponent), "f")
    return f"{mantissa}{suffix}e{exponent:+d}" if exponent else mantissa + suffix


def _two_digits(number):
    """A nonzero value to two significant digits, in the notation of ``_text`` (``3.0e+2``, ``0.0040``)."""
    place = number.adjusted() - 1
    rounded = number.quantize(Decimal(1).scaleb(place), rounding=ROUND_HALF_EVEN)
    if rounded.adjusted() - 1 > place:  # 9.96 rounds to 10
        place += 1
        rounded = number.quantize(Decimal(1).scaleb(place), rounding=ROUND_HALF_EVEN)
    return _text(rounded, _exponent(rounded, rounded, place))


def _significant(number, digits):
    if not number:
        return "0"
    with localcontext() as ctx:
        ctx.prec = digits
        ctx.rounding = ROUND_HALF_EVEN
        rounded = number.normalize()
        exponent = rounded.adjusted()
        if -4 <= exponent < digits:
            return format(rounded, "f")
        return f"{rounded.scaleb(-exponent):f}e{exponent:+03d}"


def significant(value, digits: int = 3) -> str:
    """``value`` to ``digits`` significant digits, keeping trailing zeros (13.0, not 13): a value without an error
    still says how precisely it is read; "—" when not finite."""
    number = _finite(value)
    if number is None:
        return "—"
    text = f"{float(number):#.{digits}g}"
    mantissa, sep, exponent = text.partition("e")
    return mantissa.rstrip(".") + (sep + exponent if sep else "")


def format_number(value, error=None, *, compact=False, value_only=False, digits=3) -> str:
    """Round a positive uncertainty to two significant digits, then the value to the same place.

    Decimal ties round to even. In compact notation the parenthesized digits count units of the
    last shown place. With value_only, repeated values and separate columns keep the pair's precision.
    Missing or invalid uncertainties use the ordinary significant-digit display. Zero is explicit. A nonzero value
    that would round to zero (an error larger than the value) keeps two significant digits: ``3.0e+2 ± 1.1e+4``, not
    ``0.0e+4``.
    """
    number = _finite(value)
    if number is None:
        return "—"
    sigma = _finite(error)
    if sigma is None or sigma <= 0:
        shown = _significant(number, digits)
        if sigma == 0 and not value_only:
            # Insert (0) before an exponent so that it refers to the mantissa's last place.
            mantissa, sep, exponent = shown.partition("e")
            return f"{mantissa}(0){sep}{exponent}" if compact else f"{shown} ± 0"
        return shown

    with localcontext() as ctx:
        place = sigma.adjusted() - 1
        # quantize needs enough coefficient digits even when the two magnitudes are far apart.
        ctx.prec = max(3, number.adjusted() - place + 2)
        quantum = Decimal(1).scaleb(place)
        sigma = sigma.quantize(quantum, rounding=ROUND_HALF_EVEN)
        if sigma.adjusted() - 1 > place:  # e.g. 0.0999 rounds to 0.10
            place += 1
            quantum = Decimal(1).scaleb(place)
            sigma = sigma.quantize(quantum)
        rounded = number.quantize(quantum, rounding=ROUND_HALF_EVEN)
        if not rounded:
            rounded = rounded.copy_abs()
        exponent = _exponent(rounded, sigma, place)
        if number and not rounded:  # the error exceeds the value: the value's own two digits, the error's beside them
            if value_only:
                return _two_digits(number)
            return f"{_two_digits(number)} ± {_text(sigma, _exponent(sigma, sigma, place))}"
        if value_only:
            return _text(rounded, exponent)
        if compact:
            return _text(rounded, exponent, f"({sigma.scaleb(-place):f})")
        return f"{_text(rounded, exponent)} ± {_text(sigma, _exponent(sigma, sigma, place))}"


def applied_angle(value, measurement=None):
    """Print an applied αi or ψ with the precision of the observation that supplied it."""
    record = measurement or {}
    measured, error = record.get("deg"), record.get("error_deg")
    if "decision" in record:  # αi can retain the nominal angle even when it equals the observation.
        used = record["decision"] in ("disagreement", "measured")
    elif record.get("origin") == "automatic":
        used = record.get("significant", False)
    elif record.get("origin") == "measured":  # Apply from the GUI can select a sub-threshold roll.
        used = True
    else:
        used = not record.get("origin") and value == measured  # older profiles have no origin
    if used and measured is not None and error is not None:
        # Some saved geometries already rounded an angle. A stale, different value must
        # not borrow its precision from the old measurement.
        shown = format_number(value, error, value_only=True)
        if shown == format_number(measured, error, value_only=True):
            return shown
    return format_number(value)


FACTOR = "a factor of {value}"


def change_text(change, format_text=str.format) -> str:
    """A change (largest over smallest, less 1) in words: ``72 %``, or ``a factor of 2.1`` from 100 % on;
    ``format_text``: the interface's ``trf``."""
    change = float(change)
    if change < 1.0:
        return f"{100.0 * change:.0f} %"
    return str(format_text(FACTOR, value=f"{1.0 + change:.1f}" if change < 9.0 else f"{1.0 + change:.0f}"))


def fraction_at_bound(value, error=None) -> Optional[float]:
    """The bound (0 or 1) a fitted fraction lies on, to within a millionth of its error or 10⁻⁹; ``None`` inside.
    A fit that stops on a bound returns the bound only to rounding (``1.4e-14``): shown so, the value reads as a
    measured trace rather than the bound."""
    number, sigma = _finite(value), _finite(error)
    if number is None:
        return None
    tolerance = max(1e-9, 1e-6 * float(sigma)) if sigma is not None and sigma > 0 else 1e-9
    for bound in (0.0, 1.0):
        if abs(float(number) - bound) <= tolerance:
            return bound
    return None


def fraction_text(value, error=None, *, scale: float = 1.0) -> str:
    """A fraction (times ``scale``, 100 for per cent) with its error; on a bound, the bound itself without ± (an
    error across a bound the fraction cannot pass is no interval): the caller says it is a bound and gives
    ``fraction_reach``."""
    bound = fraction_at_bound(value, error)
    if bound is not None:
        return f"{bound * scale:g}"
    number, sigma = _finite(value), _finite(error)
    return format_number(None if number is None else float(number) * scale,
                         None if sigma is None else float(sigma) * scale)


def fraction_reach(value, error=None, *, scale: float = 1.0) -> Optional[str]:
    """For a fraction on a bound, how far 1σ (the linearised error) reaches into the range: ``28`` for 0 ± 0.28 in
    per cent, ``72`` for 1 ± 0.28; ``None`` inside the range or without a finite error."""
    bound, sigma = fraction_at_bound(value, error), _finite(error)
    if bound is None or sigma is None or sigma <= 0:
        return None
    if sigma >= 1:
        return f"{(1.0 if bound == 0 else 0.0) * scale:g}"  # (1σ spans the whole range)
    reach = float(sigma) if bound == 0 else 1.0 - float(sigma)
    return format_number(reach * scale, float(sigma) * scale, value_only=True)


def size_text(value, error=None, lower_bound: bool = False, *, compact: bool = False) -> str:
    """A size, or ``≥`` its lower bound: a bound is given to the place of its error but without ±, since the bound,
    not the error, says how far the true value may lie (a Scherrer L without the instrument's width)."""
    if lower_bound and _finite(value) is not None:
        return "≥ " + format_number(value, error, value_only=True)
    return format_number(value, error, compact=compact)

