"""A Methods paragraph from a fit of peaks in a window (Fit Peaks in a Window ▸ Copy Methods Text; Physics and
Methods 7.8, 7.14).

Built like the frame's paragraph (``shared/methods_text``): English templates (``Phrase``) with their values, in a
fixed order with fixed digits, said only from what the fit's record (``WindowResult.record``) holds. It follows the
frame's paragraph, which says how the curve was made and names the software. File names (a calibrant's, an
amorphous curve's) are never written: they are in the record and the table's ``#`` lines.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional, Sequence

from src.gimap.shared.methods_text import SENTENCES, Listing, Phrase, render, value_range
from src.gimap.shared.radial_peaks import BROAD_RELATIVE_WIDTH

from .peak_window_follow import moved_windows

FITTED = ("The peaks in q = {low}–{high} Å⁻¹ of the curve {curve} were fitted by {method} with {profiles} on a "
          "straight-line background.")
FITTED_LATERAL = ("The peaks in q_y = {low}–{high} Å⁻¹ of the curve {curve} were fitted by {method} with {profiles} "
                  "on a straight-line background.")
FITTED_AXIS = ("The peaks in {axis} = {window} Å⁻¹ of a cut along {axis} through the q box q∥ = {par} Å⁻¹, "
               "q_z = {z} Å⁻¹ were fitted by {method} with {profiles} on a straight-line background; 2π/|{axis}| is "
               "the spacing of the reflecting planes measured along {axis}.")
LENGTH_LATERAL = ("2π/q_y of a broad peak is given as an in-plane length scale: it is not corrected for the form "
                  "factor of the particles, which, falling with q_y, moves so broad a peak to lower q_y, so it is "
                  "typically larger than their mean centre distance.")
CUT_FOLDED = "The curve averages |χ| = {low}–{high}° on both sides of the surface normal (χ = 0° along the normal)."
CUT_ONE_SIDE = "The curve averages χ = {chi}° on one side of the surface normal (χ = 0° along the normal)."
WEIGHTED = "weighted least squares (weights 1/σ² of the points)"
UNWEIGHTED = "unweighted least squares (the curve has no point uncertainties)"
PSEUDO_VOIGT, PSEUDO_VOIGT_ONE = "{n} pseudo-Voigt profiles sharing one mixing parameter η", "one pseudo-Voigt profile"
GAUSSIAN, GAUSSIAN_ONE = "{n} Gaussian profiles", "one Gaussian profile"
LORENTZIAN, LORENTZIAN_ONE = "{n} Lorentzian profiles", "one Lorentzian profile"
HALO_GAUSSIAN = ("An amorphous halo was fitted with them as a Gaussian at least {width} Å⁻¹ wide (FWHM), the "
                 "background kept non-negative.")
HALO_REFERENCE = ("An amorphous halo was fitted with them as a measured amorphous curve, scaled but not shifted, the "
                  "background kept non-negative.")
CRYSTALLINITY = ("The apparent crystallinity Xc = C / (C + H) is the share of the integrated intensity inside the "
                 "window that lies in the peaks (C) rather than in the halo (H): a one-dimensional area ratio, not "
                 "corrected for preferred orientation, structure factors or Debye–Waller factors, that compares "
                 "frames measured and cut alike.")
SUBSTRATE = ("No frame of the bare substrate was subtracted, so H also holds any scattering of an amorphous "
             "substrate.")
SECTORS = ("Xc was also determined in an out-of-plane and an in-plane sector with the peak and halo shapes of this "
           "fit held fixed.")
SIZE = ("Apparent crystallite sizes (coherence lengths, microstrain broadening neglected) were estimated with the "
        "Scherrer equation L = 2πK/β, K = {k}, from the FWHM in q after subtracting an instrumental FWHM of "
        "{instrument} Å⁻¹ in quadrature.")
SIZE_CALIBRANT = ("Apparent crystallite sizes (coherence lengths, microstrain broadening neglected) were estimated "
                  "with the Scherrer equation L = 2πK/β, K = {k}, from the FWHM in q after subtracting in quadrature "
                  "the instrumental FWHM of {instrument} Å⁻¹ measured on the rings of a calibrant.")
SIZE_LOWER = ("Crystallite sizes were estimated with the Scherrer equation L = 2πK/FWHM, K = {k}, without subtracting "
              "an instrumental width, so they are lower bounds.")
SIZE_LOWER_GRAZING = ("Crystallite sizes were estimated with the Scherrer equation L = 2πK/FWHM, K = {k}, without "
                      "subtracting an instrumental width or the broadening by the beam footprint on the sample at "
                      "grazing incidence, so they are lower bounds.")
SIZE_FOOTPRINT = ("Each peak was fitted as its own shape convolved with the beam footprint on the sample (lit length "
                  "{lit} mm at αi = {incidence}°) and with an instrumental Gaussian of FWHM {instrument} Å⁻¹; the "
                  "apparent crystallite size (coherence length, microstrain broadening neglected) is L = 2πK/w, "
                  "K = {k}, with w the peak's own FWHM.")
SIZE_FOOTPRINT_LOWER = ("Each peak was fitted as its own shape convolved with the beam footprint on the sample (lit "
                        "length {lit} mm at αi = {incidence}°), and the crystallite size is L = 2πK/w, K = {k}, with "
                        "w the peak's FWHM; the instrument's width was not included, so the sizes are lower bounds.")
SIZE_LATERAL = ("Lateral coherence lengths were estimated as L∥ = 2πK/β, K = {k}, from the FWHM in q_y after "
                "subtracting an instrumental FWHM of {instrument} Å⁻¹ in quadrature.")
SIZE_LATERAL_LOWER = ("Lateral coherence lengths were estimated as L∥ = 2πK/FWHM(q_y), K = {k}, without subtracting "
                      "an instrumental width, so they are lower bounds.")
SIZE_AXIS = ("Coherence lengths along {axis} were estimated as L = 2πK/β, K = {k}, from the FWHM along {axis} after "
             "subtracting an instrumental FWHM of {instrument} Å⁻¹ in quadrature.")
SIZE_AXIS_LOWER = ("Coherence lengths along {axis} were estimated as L = 2πK/FWHM, K = {k}, without subtracting an "
                   "instrumental width or the broadening by the beam footprint, so they are lower bounds.")
SIZE_ACROSS = ("No coherence lengths are given along {axis}: the cut runs up to {angle}° from |q|, across which the "
               "width of the arc of a ring is not a crystallite size.")
FOOTPRINT_KEPT = ("The broadening by the beam footprint on the sample at grazing incidence was not removed, so the "
                  "sizes are lower bounds.")
SLOPED = ("Where a peak is the arc of a ring, its slope across the box widens it along {axis} by up to {percent} % of "
          "its FWHM, so these lengths are lower bounds.")
SECOND_PEAKS = ("At this incidence angle the substrate reflects about {weight} % of the beam in the film, so each "
                "reflection can also appear up to 2k_z,i = {shift} Å⁻¹ higher in q_z.")
ASSIGNED = "Each peak was assigned to the nearest powder reflection of {phases} within max(3σ(q₀), FWHM/2)."
ASSIGNED_BY_Q = ("Each peak was assigned by |q| alone to the nearest powder reflection of {phases} within "
                 "max(3σ(q₀), FWHM/2).")
ERRORS = ("The uncertainties are statistical, from the covariance of the fit scaled by max(1, χ²ᵣ); those of the "
          "peak positions also include, in quadrature, the largest shift of each peak with one edge of the window "
          "moved by 5 % of its width. Calibration uncertainties of the distance and the wavelength are not included.")
ERRORS_UNWEIGHTED = ("The uncertainties are statistical, from the covariance of the fit scaled by the residual "
                     "variance; those of the peak positions also include, in quadrature, the largest shift of each "
                     "peak with one edge of the window moved by 5 % of its width. Calibration uncertainties of the "
                     "distance and the wavelength are not included.")
NO_FIT = "No methods text: fit the window first."


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _broad(peak: Mapping[str, Any]) -> bool:
    """A peak wider than ``BROAD_RELATIVE_WIDTH`` of its q (FWHM / q)."""
    q, fwhm = _number(peak.get("q")), _number(peak.get("fwhm"))
    return q is not None and fwhm is not None and q > 0 and fwhm > BROAD_RELATIVE_WIDTH * q


def _profiles(shape: str, count: int) -> Phrase:
    many, one = {"Gaussian": (GAUSSIAN, GAUSSIAN_ONE), "Lorentzian": (LORENTZIAN, LORENTZIAN_ONE)}.get(
        shape, (PSEUDO_VOIGT, PSEUDO_VOIGT_ONE))
    return Phrase(one) if count == 1 else Phrase(many, {"n": str(count)})


def _size(record: Mapping[str, Any], setup: Mapping[str, Any], lateral: bool) -> Optional[Phrase]:
    k = _number(setup.get("scherrer_K"))
    if k is None:
        return None
    instrument = _number(setup.get("instrument_fwhm_A^-1")) or 0.0
    values = {"k": f"{k:.3g}", "instrument": f"{instrument:.4g}"}
    if lateral:
        return Phrase(SIZE_LATERAL if instrument else SIZE_LATERAL_LOWER, values)
    axis, across = record.get("axis"), _number(record.get("across_q_deg"))
    if axis and across is not None:
        return Phrase(SIZE_ACROSS, {**values, "axis": str(axis), "angle": f"{across:.0f}"})
    footprint = record.get("footprint") or {}
    if axis and not footprint.get("removed"):
        return Phrase(SIZE_AXIS if instrument else SIZE_AXIS_LOWER, {**values, "axis": str(axis)})
    lit, incidence = _number(footprint.get("lit_length_fwhm_mm")), _number(footprint.get("incidence_deg"))
    if footprint.get("removed") and lit is not None and incidence is not None:
        values.update(lit=f"{lit:.3g}", incidence=f"{incidence:.3g}")
        return Phrase(SIZE_FOOTPRINT if instrument else SIZE_FOOTPRINT_LOWER, values)
    if not instrument:  # (at grazing incidence the footprint too: one sentence)
        return Phrase(SIZE_LOWER_GRAZING if record.get("grazing") and not footprint.get("removed") else SIZE_LOWER,
                      values)
    return Phrase(SIZE_CALIBRANT if setup.get("instrument_fwhm_from") else SIZE, values)


def window_methods_sentences(record: Mapping[str, Any]) -> list[Phrase]:
    """The sentences of the paragraph of a window fit's ``record``, in order (empty: no fit in the record)."""
    setup = (record or {}).get("setup") or {}
    window = [_number(value) for value in setup.get("window_q_A^-1") or ()]
    peaks = record.get("peaks") or [] if record else []
    if not record or not record.get("ok") or len(window) != 2 or None in window or not peaks:
        return []
    lateral = bool(record.get("size_is"))  # (only a cut along q_y has it)
    low, high = sorted(window)
    weighted = record.get("weighted", True) is not False
    curve = str(setup.get("curve_title") or setup.get("curve") or "I(q)")
    values = {"low": f"{low:.4g}", "high": f"{high:.4g}", "curve": curve,
              "method": Phrase(WEIGHTED if weighted else UNWEIGHTED),
              "profiles": _profiles(str(setup.get("peak_shape") or ""), len(peaks))}
    box = record.get("q_box_A^-1") or {}
    if record.get("axis") and len(box.get("q_parallel") or ()) == 2 and len(box.get("qz") or ()) == 2:
        values.update(axis=str(record["axis"]), window=value_range(low, high), par=value_range(*box["q_parallel"]),
                      z=value_range(*box["qz"]))
        for key in ("curve", "low", "high"):
            values.pop(key)
        sentences = [Phrase(FITTED_AXIS, values)]
    else:
        sentences = [Phrase(FITTED_LATERAL if lateral else FITTED, values)]
        cut = _cut_sentence(record.get("cut") or {})
        if cut is not None:
            sentences.append(cut)
        if lateral and any(_broad(peak) for peak in peaks):  # (a correlation peak: its 2π/q is not the distance)
            sentences.append(Phrase(LENGTH_LATERAL))
    if record.get("halo") is not None:
        width = _number(setup.get("halo_fwhm_at_least_A^-1"))
        sentences.append(Phrase(HALO_GAUSSIAN, {"width": f"{width:.3g}"}) if width is not None
                         else Phrase(HALO_REFERENCE))
        sentences.append(Phrase(CRYSTALLINITY))
        if (record.get("crystallinity") or {}).get("substrate"):
            sentences.append(Phrase(SUBSTRATE))
        if record.get("sectors"):
            sentences.append(Phrase(SECTORS))
    size = _size(record, setup, lateral)
    sized = (any(_number(peak.get("size_nm")) is not None for peak in peaks)
             or not any("size_nm" in peak for peak in peaks))  # (a record without sizes in it: as before)
    if size is not None and not sized and size.template != SIZE_ACROSS:
        size = None  # (no sentence on how sizes were made when the fit gave none)
    if size is not None:
        sentences.append(size)
        footprint = record.get("footprint") or {}
        axis, across = record.get("axis"), record.get("across_q_deg")
        instrument = _number(setup.get("instrument_fwhm_A^-1")) or 0.0
        if record.get("grazing") and not lateral and across is None and not footprint.get("removed") and \
                instrument:  # (SIZE_AXIS_LOWER and SIZE_LOWER_GRAZING say it already)
            sentences.append(Phrase(FOOTPRINT_KEPT))
        share = _number((record.get("ring_slope") or {}).get("largest_share_of_fwhm"))
        if axis and across is None and share is not None:
            sentences.append(Phrase(SLOPED, {"axis": str(axis), "percent": f"{100 * share:.0f}"}))
    reflections = record.get("reflections") or {}
    names = [str(phase.get("name")) for phase in reflections.get("phases") or () if phase.get("name")]
    if names and any(item and item.get("assigned") for item in reflections.get("peaks") or ()):
        by_q = str(reflections.get("matched_by") or "").startswith("matched by |q| only")  # (a χ sector)
        sentences.append(Phrase(ASSIGNED_BY_Q if by_q else ASSIGNED, {"phases": Listing(tuple(names))}))
    second = record.get("second_peaks") or {}
    weight, shift = _number(second.get("substrate_reflects")), _number(second.get("second_peak_higher_by_up_to_A^-1"))
    if weight is not None and shift is not None:
        sentences.append(Phrase(SECOND_PEAKS, {"weight": f"{100 * weight:.0f}" if weight >= 0.1 else
                                               f"{100 * weight:.1f}", "shift": f"{shift:.3g}"}))
    sentences.append(Phrase(ERRORS if weighted else ERRORS_UNWEIGHTED))
    return sentences


def _cut_sentence(cut: Mapping[str, Any]) -> Optional[Phrase]:
    """Which χ a region or sector of a GIWAXS frame averages (``peak_window_provenance.cut_of``); ``None`` for the
    full ring, a transmission frame or no χ range."""
    chi = [_number(value) for value in cut.get("chi_deg") or ()]
    if cut.get("sector") == "full" or cut.get("chi_convention") or len(chi) != 2 or None in chi:
        return None
    low, high = sorted(chi)
    if cut.get("both_sides") is False:
        return Phrase(CUT_ONE_SIDE, {"chi": value_range(low, high)})  # (“χ = −45 to −15°”)
    return Phrase(CUT_FOLDED, {"low": f"{low:.4g}", "high": f"{high:.4g}"})


def window_methods_text(record: Mapping[str, Any], translate: Callable[[str], str] = str) -> str:
    """The paragraph of a window fit's ``record`` (``""`` without a fit), every template through ``translate``."""
    text = ""
    for sentence in window_methods_sentences(record):
        said = render(sentence, translate)
        text = str(translate(SENTENCES)).format(a=text, b=said) if text else said
    return text


BATCH_PREVIOUS = ("The same fit was made in each of the {n} frames in turn: each started from the last fit before it "
                  "that kept every peak inside its limits (the first from the peaks set in the window), and was "
                  "fitted again from the peaks set in the window when its fit did not, the better of the two kept.")
BATCH_FIRST = ("The same fit was made in each of the {n} frames: each started from the first fit that kept every peak "
               "inside its limits (until then from the peaks set in the window), and was fitted again from the peaks "
               "set in the window when its fit did not, the better of the two kept.")
BATCH_FRESH = "The same fit was made in each of the {n} frames, each frame started from the peaks set in the window."
BATCH_STARTS = {"previous": BATCH_PREVIOUS, "first": BATCH_FIRST, "fresh": BATCH_FRESH}
BATCH_MOVED = ("In each frame the window was the one above scaled by q_k/q_1, with q_1 the position of the peak in "
               "the first frame it was fitted well in and q_k its position in the last earlier frame in which it "
               "stayed inside its limits, had an area of at least 3 times its error, moved by at most 25 % and changed "
               "its FWHM at most 2.5-fold; the window moved from {first} to {last} Å⁻¹.")
BATCH_FAILED = "It failed in {failed} of them (named in the table)."
BATCH_FAILED_ONE = "It failed in one of them (named in the table)."
BATCH_TIME_STEP = "Frame n was placed at (n − 1) × {step} s, a constant interval entered for the run."


def batch_window_text(first_fit: Optional[Mapping[str, Any]], frames: Sequence[Mapping[str, Any]], *, start: str,
                      time_step_s: Optional[float] = None, translate: Callable[[str], str] = str) -> str:
    """The paragraph of a window fitted in every frame of a batch (Batch Export ▸ Fitting ▸ Peaks in a window): the fit
    as made in the first frame fitted (``first_fit``, its record: the curve, cut, weighting and sizes are those of every
    frame), how each frame started, how many failed, and the time of a constant step; ``""`` when no frame was
    fitted."""
    sentences = window_methods_sentences(first_fit or {}) if frames else []
    failed = sum(1 for frame in frames if frame.get("state") != "ok")
    if not sentences or failed == len(frames):
        return ""
    first, last = moved_windows(frames)
    if len(frames) > 1:
        sentences.insert(1, Phrase(BATCH_STARTS.get(start, BATCH_PREVIOUS), {"n": len(frames)}))
        if first is not None:  # (one peak on GISAXS frames: the window moved with it)
            sentences.insert(2, Phrase(BATCH_MOVED, {"first": f"{first[0]:.4g}–{first[1]:.4g}",
                                                     "last": f"{last[0]:.4g}–{last[1]:.4g}"}))
    if failed:
        place = 3 if first is not None and len(frames) > 1 else 2
        sentences.insert(place, Phrase(BATCH_FAILED_ONE if failed == 1 else BATCH_FAILED, {"failed": failed}))
    step = _number(time_step_s)
    if step is not None and step > 0:
        sentences.append(Phrase(BATCH_TIME_STEP, {"step": f"{step:g}"}))
    text = ""
    for sentence in sentences:
        said = render(sentence, translate)
        text = str(translate(SENTENCES)).format(a=text, b=said) if text else said
    return text


TEMPLATES = tuple(dict.fromkeys(value for name, value in globals().items() if name.isupper()
                                and isinstance(value, str) and name != "SENTENCES"))
"""Every template a paragraph can use (each needs its translation)."""

__all__ = ["NO_FIT", "TEMPLATES", "batch_window_text", "window_methods_sentences", "window_methods_text"]
