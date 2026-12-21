"""A Methods paragraph from a fit of peaks in a window (Fit Peaks in a Window ▸ Copy Methods Text; Physics and
Methods 7.8, 7.14).

Built like the frame's paragraph (``shared/methods_text``): English templates (``Phrase``) with their values, in a
fixed order with fixed digits, said only from what the fit's record (``WindowResult.record``) holds. It follows the
frame's paragraph, which says how the curve was made and names the software. File names (a calibrant's, an
amorphous curve's) are never written: they are in the record and the table's ``#`` lines.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Mapping, Optional

from src.gimap.shared.methods_text import SENTENCES, Listing, Phrase, render

FITTED = ("The peaks in q = {low}–{high} Å⁻¹ of the curve {curve} were fitted by {method} with {profiles} on a "
          "straight-line background.")
FITTED_LATERAL = ("The peaks in q_y = {low}–{high} Å⁻¹ of the curve {curve} were fitted by {method} with {profiles} "
                  "on a straight-line background.")
FITTED_AXIS = ("The peaks in {axis} = {low}–{high} Å⁻¹ of a cut along {axis} through the q box "
               "q∥ = {par_low}–{par_high} Å⁻¹, q_z = {z_low}–{z_high} Å⁻¹ were fitted by {method} with {profiles} "
               "on a straight-line background; 2π/|{axis}| is the spacing of the reflecting planes measured along "
               "{axis}.")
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
                   "instrumental width, so they are lower bounds.")
SIZE_ACROSS = ("Coherence lengths along {axis} were estimated as L = 2πK/FWHM, K = {k}; the cut runs up to {angle}° "
               "from |q|, and neither the instrumental width (measured along |q|) nor the beam-footprint broadening "
               "(along |q|) was removed, so the lengths are lower bounds.")
SECOND_PEAKS = ("At this incidence angle the substrate reflects about {weight} % of the beam in the film, so each "
                "reflection can also appear up to 2k_z,i = {shift} Å⁻¹ higher in q_z.")
ASSIGNED = "Each peak was assigned to the nearest powder reflection of {phases} within max(3σ(q₀), FWHM/2)."
ASSIGNED_BY_Q = ("Each peak was assigned by |q| alone to the nearest powder reflection of {phases} within "
                 "max(3σ(q₀), FWHM/2).")
ERRORS = ("The uncertainties are statistical, from the covariance of the fit scaled by max(1, χ²ᵣ); calibration "
          "uncertainties of the distance and the wavelength are not included.")
ERRORS_UNWEIGHTED = ("The uncertainties are statistical, from the covariance of the fit scaled by the residual "
                     "variance; calibration uncertainties of the distance and the wavelength are not included.")
NO_FIT = "No methods text: fit the window first."


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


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
    if not instrument:
        return Phrase(SIZE_LOWER, values)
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
        (par_low, par_high), (z_low, z_high) = box["q_parallel"], box["qz"]
        values.update(axis=str(record["axis"]), par_low=f"{par_low:.4g}", par_high=f"{par_high:.4g}",
                      z_low=f"{z_low:.4g}", z_high=f"{z_high:.4g}")
        values.pop("curve")
        sentences = [Phrase(FITTED_AXIS, values)]
    else:
        sentences = [Phrase(FITTED_LATERAL if lateral else FITTED, values)]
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
    if size is not None:
        sentences.append(size)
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


def window_methods_text(record: Mapping[str, Any], translate: Callable[[str], str] = str) -> str:
    """The paragraph of a window fit's ``record`` (``""`` without a fit), every template through ``translate``."""
    text = ""
    for sentence in window_methods_sentences(record):
        said = render(sentence, translate)
        text = str(translate(SENTENCES)).format(a=text, b=said) if text else said
    return text


TEMPLATES = tuple(dict.fromkeys(value for name, value in globals().items() if name.isupper()
                                and isinstance(value, str) and name != "SENTENCES"))
"""Every template a paragraph can use (each needs its translation)."""

__all__ = ["NO_FIT", "TEMPLATES", "window_methods_sentences", "window_methods_text"]
