"""Per-ring selection notes for the pole window and the text and HTML reports."""

from .numbers import format_number


def _number(value):
    return f"{float(value):#.3g}".removesuffix(".").replace("-", "−")


def _limits_text(limits):
    return f"[{_number(limits[0])}, {_number(limits[1])}]"


OUTSIDE_RANGE = ("outside −0.5 to 1, where an orientation factor lies: the net intensity of the ring is near zero, "
                 "so this is no orientation")
"""Said after a measured f that lies outside [−½, 1] by more than twice its error (Physics and Methods 7.7)."""


def outside_physical_range(value, sigma=None) -> bool:
    """Whether a measured Hermans moment lies outside [−½, 1] by more than twice its statistical error: signed
    background-subtracted bins with a total near zero (Physics and Methods (7.25))."""
    margin = 2.0 * abs(float(sigma)) if sigma is not None else 0.0
    return value is not None and not -0.5 - margin <= float(value) <= 1.0 + margin


def measured_f_text(value, sigma=None, limits=None, *, stat_label="stat", isotropic=None, word=str):
    """Measured moment, statistical error, systematic limits and same-coverage reference. ``word``: the
    interface's translation of a sentence (``tr``)."""
    text = format_number(value, sigma).replace("-", "−")
    if " ± " in text:
        text += f" ({stat_label})"
    if limits is not None:
        text += " " + _limits_text(limits)
    if isotropic is not None:
        text += ", f_iso = " + _number(isotropic)
    if outside_physical_range(value, sigma):
        text += " — " + word(OUTSIDE_RANGE)
    return text


POLE_RESULT = "Pole f = {f}, oriented fraction = {fraction}. 1 − φ is conditional on the background b."
POLE_DIAGNOSTIC = "Diagnostic only, not a result: pole f = {f}, oriented fraction = {fraction}."
"""A pole fit that fails the quality criteria: its estimates are diagnostic (Physics and Methods 7.11)."""

COVERAGE_WARNING = "f lies between {low} and {high} (systematic range): the measured χ range does not fix it more closely."
"""Said of a ring whose systematic range of f (Physics and Methods 7.7) is wider than 0.05: f is given as that range."""
RANDOM_INCLUDED = "The range includes 0: a random orientation is not excluded."
"""Said after a range of f that crosses zero: it does not tell along the normal from in the plane."""
RANGE_WIDTH = 0.05
"""Systematic ranges of f wider than this give f as the range instead of a value (Physics and Methods 7.7)."""


def wide_range(systematics):
    """The systematic range of f when it is wider than ``RANGE_WIDTH`` (f is then given as this range), else ``None``."""
    limits = systematics.get("range")
    return (float(limits[0]), float(limits[1])) if limits and limits[1] > limits[0] + RANGE_WIDTH else None


def range_ends(limits):
    """The ends of a range of f to two decimals: the range comes from a scan of selections and fills, so a third digit
    would claim more than it gives."""
    return tuple(f"{round(float(value), 2) + 0.0:.2f}".replace("-", "−") for value in limits)


def coverage_warning(systematics, format_text=str.format):
    limits = wide_range(systematics)
    if not limits:
        return ""
    low, high = range_ends(limits)
    text = format_text(COVERAGE_WARNING, low=low, high=high)
    return text + (" " + format_text(RANDOM_INCLUDED) if limits[0] < 0.0 < limits[1] else "")


def orientation_notes(settings, systematics, format_text=str.format):
    lines = []
    bounds = settings.get("horizon_excluded_deg")
    if bounds:
        lines.append(format_text(
            "Excluded |χ| {low}–{high}° next to the exit-angle cut at {fraction} of the median net ring intensity.",
            low=f"{bounds[0]:g}", high=f"{bounds[1]:g}", fraction=f"{settings['horizon_fraction']:.0%}",
        ))
    sources = systematics.get("range_sources") or {}
    for end, template in (("min", "Lower limit from {scenario} (exit cut ×{cut}, horizon threshold {threshold}, b = {background})."),
                          ("max", "Upper limit from {scenario} (exit cut ×{cut}, horizon threshold {threshold}, b = {background}).")):
        source = sources.get(end)
        if source:
            lines.append(format_text(template, scenario=format_text(source["scenario"]),
                                     cut=f"{source['threshold_multiplier']:g}", threshold=f"{source['horizon_fraction']:.0%}",
                                     background=f"{source['background']:.5g}"))
    if "range_sources" not in systematics and systematics.get("model_fill_allowed") is False:
        lines.append(format_text(
            "The pole fit is undetermined. The systematic range uses measured ±χ partners only and leaves the missing wedge empty."
        ))
    return lines
