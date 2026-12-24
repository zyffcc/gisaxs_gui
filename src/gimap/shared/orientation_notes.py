"""Per-ring selection notes for the pole window and the text and HTML reports."""

import math

from .numbers import format_number


def _number(value):
    return f"{float(value):#.3g}".removesuffix(".").replace("-", "−")


def _limits_text(limits):
    return f"[{_number(limits[0])}, {_number(limits[1])}]"


TILT_SOLID_ANGLE = ("Tilted detector: the change of a pixel's solid angle around the ring is divided out, as for a "
                    "detector perpendicular to the beam.")
"""Said of a ring profile on a tilted detector (``orientation_reduction.measured_ring_profiles``)."""

POLARIZATION_REASONS = {
    "frame": "the frame's polarisation correction",
    "synchrotron": "horizontally polarised synchrotron beam assumed",
    "laboratory": "unpolarised laboratory source assumed: the wavelength is the {line} line",
}
"""Where the polarisation factor of a ring profile comes from (``orientation_reduction.measured_ring_profiles``)."""


def polarization_reason(settings, format_text=str.format) -> str:
    """Why the ring profile has its polarisation factor (empty when the settings do not say); ``format_text``:
    the interface's ``trf``."""
    template = POLARIZATION_REASONS.get(settings.get("polarization_source") or "")
    return "" if template is None else format_text(template, line=settings.get("polarization_line") or "Kα")


def polarization_text(settings, format_text=str.format, word=str) -> str:
    """The factor of a ring profile and why: ``0.99 (horizontally polarised synchrotron beam assumed)``; ``off``."""
    factor = settings.get("polarization")
    if factor is None:
        return word("off")
    reason = polarization_reason(settings, format_text)
    return format_text("{factor} ({why})", factor=f"{factor:g}", why=reason) if reason else f"{factor:g}"


OUTSIDE_RANGE = ("outside −0.5 to 1, where an orientation factor lies: the background subtracted exceeds the ring at "
                 "some χ (a background set too high there, or a ring too weak for it), so this is no orientation")
"""Said after a measured f that lies outside [−½, 1] by more than twice its error (Physics and Methods 7.7)."""


def outside_physical_range(value, sigma=None) -> bool:
    """Whether a measured Hermans moment lies outside [−½, 1] by more than twice its statistical error: signed
    background-subtracted bins, some below zero (Physics and Methods (7.25))."""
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
RANDOM_RESOLVED = ("The range includes 0, but the pole fit resolves an oriented part ({share} of the ring at "
                   "χ ≈ {chi}°): f averages all crystallites and does not show it.")
MAGIC_F = ("Crystallites whose planes are tilted about 55° from the substrate give f ≈ 0 however many are oriented "
           "(P₂(cos χ) = 0 at χ = 54.7°).")
"""Said instead of ``RANDOM_INCLUDED`` when the pole fit resolves an oriented part (Physics and Methods 7.7)."""
PART_SIGMAS = 3.0
BROADEST_PART = 100.0
"""A pole fit resolves an oriented part when it passes its tests, its oriented fraction is at least ``PART_SIGMAS``
times its error and its FWHM (°) is below ``BROADEST_PART``: a broader part is not told from a random one."""
RANDOM_MARGIN = 0.03
"""A ring is random only if |f − f_iso| is below max(``RANDOM_MARGIN``, 3σ_f); a broad but real texture lies further
from f_iso."""
MAGIC_ANGLE, MAGIC_WITHIN = 54.7356, 5.0
"""The tilt from the surface normal at which P₂(cos χ) = 0, and how close (°) a fitted χ0 must be to it (|P₂| ≤ 0.12
there; at 10° it is already 0.25)."""
NO_RING = "f not determined: rDoC is not above 3 times its error (no ring above the background in this frame)"
NO_RING_BELOW = ("f not determined: rDoC lies more than 3 times its error below zero (the background beside the ring "
                 "lies above it)")
"""No missing ring makes rDoC far below zero: the background was measured where it is higher (``background_above``)."""
NO_RING_GIVEN = ("f not determined: rDoC is not above 3 times its error (the ring does not stand above the background "
                 "you gave)")
NO_EXCESS = ("f not determined: I(q) in the window does not stand above I(q) beside it, in any {sector} deg of chi "
             "(no ring in this frame)")
"""Why a ring has rDoC and no f: no ring stands above the background of its frame (Physics and Methods 11.19).
Analyze writes them (Results ▸ Orientation, Batch Export); Run Automatic Analysis reports them as it receives them."""
RANGE_WIDTH = 0.05
FILLED_SHARE = 0.05
RING_STANDS = 3.0
"""A ring stands above the background of its frame when its rDoC is above this many times its error (and positive)."""
SHOWN_SHARE = 0.005
"""A fill below this share of rDoC is not mentioned beside the value."""
"""A relative crystallinity whose unmeasured part, filled by the pole fit, is at least this share of it is given as a
range (Physics and Methods 7.13)."""
"""Systematic ranges of f wider than this give f as the range instead of a value (Physics and Methods 7.7)."""


def wide_range(systematics):
    """The systematic range of f when it is wider than ``RANGE_WIDTH`` (f is then given as this range), else ``None``."""
    limits = systematics.get("range")
    return (float(limits[0]), float(limits[1])) if limits and limits[1] > limits[0] + RANGE_WIDTH else None


def range_ends(limits):
    """The ends of a range of f to two decimals: the range comes from a scan of selections and fills, so a third digit
    would claim more than it gives."""
    return tuple(f"{round(float(value), 2) + 0.0:.2f}".replace("-", "−") for value in limits)


TWO_DIRECTIONS = ("Two directions: {normal} of the crystallites lie with these planes parallel to the substrate "
                  "(χ ≈ 0°), {plane} with them perpendicular to it (χ ≈ 90°), {random} at random. f averages the two "
                  "and does not tell this mixture from a random or a weak orientation.")
"""Said of a ring that two directions and a random part describe (``pole_two_directions``; Physics and Methods 7.11)."""
TWO_DIRECTIONS_WHICH = ("Either the film holds crystallites of both orientations, or two reflections of one texture lie "
                        "in this ring (Phases tells which). For a conjugated polymer, parallel is edge-on and "
                        "perpendicular face-on on the lamellar (h00) ring, and the other way round on the π–π (010) "
                        "ring.")


SHARE_RANGES = ("A range is given where halving or doubling the exit-angle cut or moving the background by 1σ moves a "
                "share by more than its 1σ; it spans those fits with their 1σ.")
"""Said once after the shares of a ring with two directions when one of them is given as a range."""
SHARE_REFITS_FAILED = ("The two directions did not fit with {failed} of the {refits} other settings of the exit-angle "
                       "cut and background, so the shares were not checked against those.")
"""Said after the shares when refits of the systematic range failed (their range leaves those settings out)."""


def share_text(value, error, limits=None) -> str:
    """A share in % with its 1σ: whole percent when σ is 1 % or more, one decimal below; its systematic range
    instead when one is given (``limits``: ``given_share_ranges`` says which shares have one)."""
    if share_range(limits):
        low, high = (100.0 * float(value) for value in limits)
        return f"{low:.0f}–{high:.0f} %"
    value = 100.0 * float(value)
    error = 100.0 * float(error) if error is not None and math.isfinite(float(error)) else None
    if error is None:
        return f"{value:.0f} %"
    if error >= 1.0:
        return f"{value:.0f} ± {round(error):.0f} %"
    return f"{value:.1f} ± {max(error, 0.1):.1f} %"


SHARE_SHIFT = 0.01
"""Other settings that move a share by less than this (a point) leave it value ± σ, however small its σ: a range
narrower than a point would round to one number."""


def given_share_ranges(systematics) -> dict:
    """The shares of a ring with two directions given as their systematic range (``pole_systematics``): those whose
    value other settings move by more than its 1σ and ``SHARE_SHIFT`` (the systematic error is then the larger, and
    value ± σ would understate it). A share with a wide σ alone keeps its value ± σ."""
    systematics = systematics or {}
    ranges, shifts, errors = (systematics.get(key) or {} for key in ("share_ranges", "share_shifts", "share_errors"))
    given = {}
    for name, limits in ranges.items():
        shift, error = shifts.get(name), errors.get(name)
        error = float(error) if error is not None and math.isfinite(float(error)) else 0.0
        if shift is not None and math.isfinite(float(shift)) and float(shift) > max(error, SHARE_SHIFT):
            given[name] = limits
    return given


def refits_failed_text(two, format_text=str.format) -> str:
    """``SHARE_REFITS_FAILED`` when refits of the systematic range failed, else ""."""
    failed, refits = two.get("refits_failed") or 0, two.get("refits") or 0
    return format_text(SHARE_REFITS_FAILED, failed=failed, refits=refits) if failed and refits else ""


def share_range(limits) -> bool:
    """Whether a share has a systematic range to give in its place (the ranges handed on are only those that
    ``given_share_ranges`` gives)."""
    try:
        low, high = (float(value) for value in limits)
    except (TypeError, ValueError):
        return False
    return math.isfinite(low) and math.isfinite(high) and high > low


def _shares(two) -> dict:
    """The three shares of a ring with two directions in words, each its range when that is wide."""
    return {name: share_text(two[name], two.get(f"{name}_err"), two.get(f"{name}_range"))
            for name in ("along_normal", "in_plane", "random")}


def _ranged(two) -> bool:
    return any(share_range(two.get(f"{name}_range")) for name in ("along_normal", "in_plane", "random"))


TWO_SHARES = ("two directions: {normal} with these planes parallel to the substrate, {plane} perpendicular, "
              "{random} random")
"""The answer of a ring that two directions and a random part describe, in its texture and its Results row."""


def two_shares(systematics, format_text=str.format) -> str:
    """``TWO_SHARES`` of a ring whose two-direction fit is found and passes its tests, else ""."""
    two = (systematics or {}).get("two_directions") or {}
    if not two.get("found") or two.get("reasons"):
        return ""
    shares = _shares(two)
    return format_text(TWO_SHARES, normal=shares["along_normal"], plane=shares["in_plane"], random=shares["random"])


ONE_DIRECTION_FAILS = "One direction does not describe this ring ({reasons}); the two directions above do."
"""In place of "pole fit not determined" when the ring has two directions (reasons of the one-direction fit)."""
ONE_DIRECTION_WORSE = "One direction describes this ring less well than the two directions above."
"""In place of the one-direction estimates when the ring has two directions and the one-direction fit passes."""
TWO_FIT_LINE = ("Two directions and random: FWHM {normal}° along the normal, {plane}° in the plane; reduced χ² {chi2}; "
                "BIC {gain} lower than with one direction")
"""The fit of a ring with two directions, beside the shares (Physics and Methods 7.11)."""


def one_direction_text(reasons: str, format_text=str.format) -> str:
    """What the one-direction fit says beside a ring with two directions (``reasons``: why it fails, "" when not)."""
    return format_text(ONE_DIRECTION_FAILS, reasons=reasons) if reasons else format_text(ONE_DIRECTION_WORSE)


NOT_CONVERGED, CHI2_ABOVE, NOT_IDENTIFIABLE = ("fit did not converge", "reduced χ² exceeds 5",
                                             "fit parameters are not identifiable")
"""The reasons a pole fit fails (its ``quality_reasons``); the others say that a part of the model reached a bound or
broadened past 100°, which a ring without an oriented part also gives."""


def two_directions_found(systematics) -> bool:
    """Whether the ring has two directions (``systematics["two_directions"]``, Physics and Methods 7.11)."""
    return bool(((systematics or {}).get("two_directions") or {}).get("found"))


def two_fit_line(systematics, format_text=str.format) -> str:
    """``TWO_FIT_LINE`` of a ring with two directions, or ""."""
    two = (systematics or {}).get("two_directions") or {}
    if not two.get("found"):
        return ""

    def number(name):  # (σ to two significant digits: a width fitted to 0.03° is not "± 0.0")
        value, error = two.get(name), two.get(f"{name}_err")
        if value is None or not math.isfinite(value):
            return "—"
        if error is None or not math.isfinite(error) or error <= 0:
            return f"{value:.1f}"
        return format_number(value, error)

    chi2, gain = two.get("reduced_chi2"), two.get("bic_gain")
    return format_text(TWO_FIT_LINE, normal=number("fwhm_normal"), plane=number("fwhm_plane"),
                       chi2="—" if chi2 is None or not math.isfinite(chi2) else f"{chi2:.2f}",
                       gain="—" if gain is None or not math.isfinite(gain) else f"{gain:.0f}")


def two_directions_text(systematics, format_text=str.format) -> str:
    """The shares of a ring with two directions (``systematics["two_directions"]``), or "" when it has not."""
    two = (systematics or {}).get("two_directions") or {}
    if not two.get("found"):
        return ""
    shares = _shares(two)
    text = format_text(TWO_DIRECTIONS, normal=shares["along_normal"], plane=shares["in_plane"], random=shares["random"])
    if _ranged(two):
        text += " " + format_text(SHARE_RANGES)
    failed = refits_failed_text(two, format_text)
    return text + (" " + failed if failed else "") + " " + format_text(TWO_DIRECTIONS_WHICH)


def resolved_part(pole):
    """(share, error, χ0 in °) of the oriented part a pole fit resolves (``PART_SIGMAS``, ``BROADEST_PART``), or
    ``None``; ``pole`` maps oriented_fraction(_err), fwhm_deg, chi0_deg, ok, quality_reasons and systematics."""
    if not pole or not pole.get("ok") or pole.get("quality_reasons") or two_directions_found(pole.get("systematics")):
        return None
    values = [pole.get(key) for key in ("oriented_fraction", "oriented_fraction_err", "fwhm_deg", "chi0_deg")]
    if any(value is None or not math.isfinite(float(value)) for value in values):
        return None
    share, error, width, direction = (float(value) for value in values)
    if share < PART_SIGMAS * error or not width < BROADEST_PART:
        return None
    return share, error, direction


def _random_sentence(pole, format_text) -> str:
    """Whether a range of f crossing 0 leaves a random ring open: not when the pole fit resolves an oriented part
    (with ``MAGIC_F`` near 54.7°). (f against f_iso is no test here: its σ is statistical, and a background that slopes
    around the ring moves f by more.)"""
    part = resolved_part(pole)
    if not part:
        return format_text(RANDOM_INCLUDED)
    share, error, direction = part
    text = format_text(RANDOM_RESOLVED, share=share_text(share, error), chi=f"{abs(direction):.0f}")
    if abs(abs(direction) - MAGIC_ANGLE) <= MAGIC_WITHIN:
        text += " " + format_text(MAGIC_F)
    return text


def coverage_warning(systematics, format_text=str.format, pole=None):
    """What f does not say by itself: the systematic range when the measured χ leaves it wide (with whether a random
    ring is excluded when it crosses 0: ``pole`` the pole fit), and the two directions of a ring that has them."""
    two = two_directions_text(systematics, format_text)
    limits = wide_range(systematics)
    if not limits:
        return two
    low, high = range_ends(limits)
    text = format_text(COVERAGE_WARNING, low=low, high=high)
    if limits[0] < 0.0 < limits[1] and not two:
        text += " " + _random_sentence(pole, format_text)
    return text + (" " + two if two else "")


CRYSTALLINITY = "Relative crystallinity (rDoC) = {value} (counting statistics)"
"""∫ (I − b) sin χ dχ of the ring over 0–90° with the unmeasured χ filled by the pole fit (Physics and Methods 7.13)."""
CRYSTALLINITY_FILLED = ("Relative crystallinity (rDoC) = {value} (counting statistics; the pole fit fills {share} of it at "
                        "|χ| {missing}°, where nothing is measured)")
CRYSTALLINITY_RANGE = ("Relative crystallinity (rDoC) {low} from the measured χ — compare this value between frames of the "
                       "same αi. The pole fit, extrapolated into |χ| {missing}° where nothing is measured, makes it about "
                       "{high}, of which {share} depends on the model")
CRYSTALLINITY_LOWER = ("Relative crystallinity (rDoC) at least {low} from the measured χ — compare this value between "
                       "frames of the same αi: the pole fit is not determined, so |χ| {missing}° is not included")
CRYSTALLINITY_NONE = "Relative crystallinity (rDoC) not determined: {value} is not above 3 times its error ({why})"
"""A ring that does not stand above the background has no relative crystallinity to compare (Physics and Methods
7.13)."""
CRYSTALLINITY_NEGATIVE = "Relative crystallinity (rDoC) not determined: {value} ({why})"
"""The same without an error: the value is below zero."""
RDOC_NEGATIVE = ("below zero: the background lies above the intensity of the ring's q band, because no ring is at this "
                 "q or the background is set too high")
RDOC_BACKGROUND_ABOVE = ("far below zero: the background beside the ring lies above its q band. At low q the "
                         "background beside a ring (the specular rod, the beam-stop tail) or a peak next to it can be "
                         "higher than the background under it: type the background (Phases ▸ Pole Figure, untick "
                         "Automatic) or narrow the I(χ) band")
"""rDoC more than 3 errors below zero: no missing ring makes that; the background was measured where it is higher."""
RDOC_SMALL = "no ring stands above the background in this frame"
CRYSTALLINITY_NOTE = ("rDoC is the ring's background-subtracted intensity integrated over its q band and over χ "
                      "(intensity units × Å⁻¹ × rad). Divide it by the same reflection's rDoC in a reference frame (for "
                      "example the film before annealing) of the same film thickness, αi, exposure and corrections. "
                      "Intensity that moves into the unmeasured χ near the film normal is not in the measured value.")


def _missing_text(intervals) -> str:
    return ", ".join(f"{low:g}–{high:g}" for low, high in intervals or ()) or "—"


def _share_text(share: float) -> str:
    percent = 100.0 * share
    return f"{percent:.1f} %" if percent < 10 else f"{percent:.0f} %"


def background_above(record) -> bool:
    """rDoC more than 3 errors below zero (``RDOC_BACKGROUND_ABOVE``): the background beside the ring lies above it."""
    if not record or record.get("measured") is None:
        return False
    measured, error = record["measured"], record.get("measured_err")
    return error is not None and math.isfinite(error) and error > 0.0 and measured < -RING_STANDS * error


def crystallinity_text(record, format_text=str.format) -> str:
    """The relative crystallinity of a pole-figure record (``PoleFit.relative_crystallinity``) in one sentence: the
    value when the fit fills less than ``FILLED_SHARE`` of it (with that share), a range when more (the measured end
    to compare between frames), the measured part as a lower bound without a fit."""
    if not record or record.get("measured") is None:
        return ""
    measured, error, filled = record["measured"], record.get("measured_err"), record.get("filled")
    if error is not None and not math.isfinite(error):
        error = None  # no uncertainty: the value is given without ±
    if not (measured > 0.0 and (error is None or measured > RING_STANDS * error)):
        why = format_text(RDOC_BACKGROUND_ABOVE if background_above(record) else RDOC_NEGATIVE) if measured < 0.0 \
            else format_text(RDOC_SMALL)
        template = CRYSTALLINITY_NONE if error is not None else CRYSTALLINITY_NEGATIVE
        return format_text(template, value=format_number(measured, error), why=why)
    missing = _missing_text(record.get("unmeasured_deg"))
    if filled is None:
        if not record.get("unmeasured_deg"):
            return format_text(CRYSTALLINITY, value=format_number(measured, error))
        return format_text(CRYSTALLINITY_LOWER, low=format_number(measured), missing=missing)
    share = record.get("filled_share") or 0.0
    if share < FILLED_SHARE:
        if share < SHOWN_SHARE or not record.get("unmeasured_deg"):
            return format_text(CRYSTALLINITY, value=format_number(filled, error))
        return format_text(CRYSTALLINITY_FILLED, value=format_number(filled, error), share=_share_text(share),
                           missing=missing)
    return format_text(CRYSTALLINITY_RANGE, low=format_number(measured, error), high=format_number(filled),
                       share=_share_text(share), missing=missing)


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
