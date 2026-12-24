"""The Methods paragraph of a batch that measures the orientation of one ring in every frame (README.txt, English):
how I(χ) was formed and corrected, how f, its systematic range, the pole fit and rDoC were obtained (Physics and
Methods 7.7, 7.11). The reduction of the curves has its own paragraph (``methods_text``)."""

from __future__ import annotations

from typing import Any, Optional, Sequence

from ..domain.crystal.pole_figure import SYSTEMATIC_FLOOR

MODEL_WORDS = {"gaussian": "Gaussian in polar angle", "gaussian_mosaic": "spherical Gaussian",
               "maier_saupe": "Maier-Saupe"}


def orientation_methods(setup: Any, frames: Sequence[dict]) -> Optional[str]:
    """The paragraph for ``setup`` (``OrientationSetup``) over the frames of the batch (``fit_frames`` entries with
    the ``corrections`` of their ring and whether two directions describe it, ``two_directions``); ``None`` without a
    setup or a frame with a ring."""
    corrected = [frame.get("corrections") or {} for frame in frames if frame.get("corrections")]
    if setup is None or not corrected:
        return None
    first = corrected[0]
    low, high = sorted(float(value) for value in setup.window)
    sentences = []
    exit_deg, exit_source = first.get("min_exit_deg"), first.get("exit_angle_source")
    above = (f" above an exit angle of {float(exit_deg):g}° ({exit_source})" if exit_deg is not None and exit_source
             else f" above an exit angle of {float(exit_deg):g}°" if exit_deg is not None else "")
    pixels, curves = "", ""
    if first.get("polarization") is not None:
        source = first.get("polarization_source") or "frame"
        pixels = f", each pixel divided by the polarisation factor (P = {float(first['polarization']):g}, {source})"
        curves = "" if source == "frame" else " The exported curves are not divided by it."
        if float(first["polarization"]) == 0.0:  # (an unpolarised beam: (1 + cos² 2θ)/2, one value along a ring)
            curves += (" For an unpolarised beam this factor is the same all around a ring and changes neither the "
                       "shape of I(χ) nor f.")
    if first.get("tilt_solid_angle"):
        pixels += " and by the solid angle of the tilted detector"
    sentences.append(f"The orientation of the ring at q = {low:.4f}–{high:.4f} Å⁻¹ was measured in every frame from "
                     f"I(χ), the mean intensity of the pixels in this q window{above} in 1° bins of χ, the "
                     f"polar angle of the scattering vector from the surface normal{pixels}.{curves}")
    varying = sum(1 for item in corrected if item.get("background_chi"))
    sampled = sum(1 for item in corrected if item.get("radial_sampling"))
    background = ("The background under the ring (the baseline of a Gaussian or pseudo-Voigt line fitted to I(q) at "
                  "the ring, else the mean of I(q) beside the window) was subtracted")
    if varying:
        background += (f"; in {varying} of {len(corrected)} frames it changed around the ring and was subtracted at "
                       "each χ")
    if sampled:
        share = "" if sampled == len(corrected) else f" (in {sampled} of {len(corrected)} frames)"
        background += (", and each bin's net intensity was divided by the mean of the ring's fitted radial profile "
                       "over its pixels relative to its mean over the window, so that bins whose pixels sample the "
                       f"narrow ring unevenly compare{share}; this assumes the ring's centre and radial shape are the "
                       "same at every χ")
    sentences.append(background + ".")
    sentences.append("The Hermans orientation factor f = (3⟨cos²χ⟩ − 1)/2 was computed from the pole density "
                     "N(χ) = I(χ) sin|χ| of the measured bins (the missing wedge and the bins next to the "
                     "sample horizon not included) with its statistical error, a systematic range for the "
                     "background, the exit-angle cut and the unmeasured χ, and f_iso, the value of an isotropic "
                     "ring over the same bins.")
    direction = ("in a fitted direction" if setup.direction is None
                 else f"about χ = {float(setup.direction):g}°")
    model = MODEL_WORDS.get(str(setup.model), str(setup.model))
    sentences.append(f"The pole density was fitted with an oriented part ({model}) {direction} plus an isotropic "
                     f"part, up to |χ| = {float(setup.chi_max):g}°; a fit whose reduced χ², with "
                     f"{100 * SYSTEMATIC_FLOOR:g} % of each bin's intensity added to its error, exceeds 5 is not "
                     "given.")
    two = sum(1 for frame in frames if frame.get("two_directions"))
    if two:  # (the fraction columns come from this model, not from the one above)
        sentences.append(f"In {two} of {len(corrected)} frames the ring was described better by two oriented parts, "
                         "with these planes parallel (χ = 0°) and perpendicular (χ = 90°) to the substrate, each "
                         "Gaussian in polar angle with its own FWHM, plus an isotropic part (reduced χ² ≤ 5, each "
                         "part at least 10 % and three standard errors, and a BIC at least 10 lower than with one "
                         "direction); the fraction columns are the shares of these three parts.")
    sentences.append("rDoC, the integral of the pole density over χ and the ring's q band, compares frames of one run "
                     "measured alike.")
    return " ".join(sentences)


__all__ = ["MODEL_WORDS", "orientation_methods"]
