"""A Methods paragraph from a frame's record (``<stem>_analysis.json``; Physics and Methods 14.12).

Only what the record holds is said, in a fixed order with fixed digits: the same record gives the same text. An item
the record does not hold gives no sentence; a state that limits the numbers (an incidence angle not known, GIWAXS
intensity corrections left off, q_z in vacuum at a grazing angle near the film's critical angle) gives a plain one.
File names, folders and instrument-profile names are never written: they are in the record and the ``#`` lines.

The sentences are English templates (``Phrase``) with their values; ``methods_text`` joins them, and a translator
(the window's ``tr``) turns each template into another language (``zh_methods.py``). The command line and the
automatic analysis's report write English.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import PurePath
from typing import Any, Callable, Mapping, Optional, Sequence

from src.gimap.shared.mesophase_text import SUBSCRIPTS
from src.gimap.shared.numbers import format_number
from src.gimap.shared.refraction_notes import CRITICAL_DEFAULT, refraction_matters
from src.gimap.shared.version import REPOSITORY_URL, SOFTWARE

HC_KEV_A = 12.398419843320026
"""h·c in keV·Å: E = hc/λ."""
TILT_SAID_DEG = 0.01
"""A detector tilt or sample roll below this is not said."""
SPREAD_SAID = 0.10
"""The spread of the corrections left off from which it is said (``correction_spread.SPREAD_LIMIT``, which the record
names as ``limit``)."""


@dataclass(frozen=True)
class Phrase:
    """An English template and its values (strings, numbers already formatted, or other phrases)."""

    template: str
    values: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Listing:
    """Phrases joined as a list: ``a, b and c``."""

    items: tuple


PAIR, SEPARATOR, SENTENCES = "{a} and {b}", "{a}, {b}", "{a} {b}"
"""How a list and the sentences are joined (translated like the templates)."""
RANGE_TO = "{low} to {high}"
"""A range with a negative end (“−0.14 to −0.06”, not “−0.14–−0.06”); others are written “0.1–0.2”."""

GIWAXS_WORDS = "Grazing-incidence wide-angle X-ray scattering (GIWAXS)"
GISAXS_WORDS = "Grazing-incidence small-angle X-ray scattering (GISAXS)"
TRANSMISSION_WORDS = "Transmission X-ray scattering"
RECORDED_GRAZING = ("{technique} patterns were recorded on {detector} at a wavelength of {wavelength} Å ({energy} keV), "
                    "{distance} mm from the sample, at an incidence angle of {incidence}°.")
RECORDED = ("{technique} patterns were recorded on {detector} at a wavelength of {wavelength} Å ({energy} keV), "
            "{distance} mm from the sample.")
DETECTOR_NAMED = "a {name} detector ({width} × {height} pixels of {pixel} µm)"
DETECTOR_NAMED_AN = "an {name} detector ({width} × {height} pixels of {pixel} µm)"
DETECTOR = "an area detector ({width} × {height} pixels of {pixel} µm)"
DETECTOR_NAME_ONLY, DETECTOR_NAME_ONLY_AN = "a {name} detector", "an {name} detector"
DETECTOR_PLAIN = "an area detector"
"""Without the frame's size or its pixel size in the record."""
INCIDENCE_UNKNOWN = ("The incidence angle was not known: 0° was assumed, so q_z, the exit angles and the Yoneda band "
                     "are not to be used.")
INCIDENCE_ZERO = ("The incidence angle was recorded as 0°, so q_z, the exit angles and the Yoneda band are not to be "
                  "used.")
TILT = "The detector tilt of {tilt}° was included in the conversion to q."
CALIBRATED = ("The geometry was calibrated on {standard} ({rings} rings; ring-point RMS {rms} px): distance "
              "{distance} ± {sigma} mm, beam centre (x, y) = ({x}, {y}) px (1σ, {method}); the statistical "
              "uncertainty of the distance adds at most σ_D/D = {relative} % to the relative error of a d-spacing.")
CALIBRATED_PLAIN = "The geometry was calibrated on {standard} ({rings} rings)."
HEADER_GEOMETRY = {
    ("distance",): ("The sample–detector distance was taken from the file header and not checked against a "
                    "calibration standard."),
    ("centre",): "The beam centre was taken from the file header and not checked against a calibration standard.",
    ("distance", "centre"): ("The sample–detector distance and the beam centre were taken from the file header and "
                             "not checked against a calibration standard."),
}
PLACEHOLDER_GEOMETRY = {
    ("distance",): "The sample–detector distance is a placeholder, not measured: the q values are not to be used.",
    ("centre",): "The beam centre is a placeholder, not measured: the q values are not to be used.",
    ("distance", "centre"): ("The sample–detector distance and the beam centre are placeholders, not measured: the q "
                             "values are not to be used."),
}
TYPED_GEOMETRY = {
    ("distance",): "The sample–detector distance was entered by hand, not refined on a calibration standard in GIMaP.",
    ("centre",): "The beam centre was entered by hand, not refined on a calibration standard in GIMaP.",
    ("distance", "centre"): ("The sample–detector distance and the beam centre were entered by hand, not refined on a "
                             "calibration standard in GIMaP."),
}
"""When no fitted calibration is in use and the instrument profile's source names the frame's distance or beam centre
as the file header's, a placeholder or typed by hand (the Enter Geometry dialog's save,
``geometry_dialog.source_text``): the reader learns which values no standard checked here."""
WAVELENGTH_SOURCES = {"typed": "The wavelength was entered by hand.",
                      "header": "The wavelength was taken from the file header."}
"""``_unchecked`` for the wavelength of a profile saved from the Enter Geometry dialog, when the frame still has it."""
LINES_WITHIN = ("On the calibration image integrated with this geometry, the {lines} lines of the standard lie within "
                "{largest} % of their q (mean {mean} %). This bounds the error the calibration adds to absolute q "
                "values and d-spacings within the q range of those lines; the sample's position and the peak shape "
                "add to it.")
TILT_FITTED = ("The detector tilt was fitted with it and included in the conversion to q: rot1 = {rot1}°, "
               "rot2 = {rot2}° (pyFAI angles; 1σ).")
"""In place of ``TILT``: the fitted angles with their 1σ, not the total tilt without one."""
ENERGY_UNCHECKED = ("The X-ray energy was {source} and not fitted: at small angles the rings of a standard fix only "
                    "the product of distance and wavelength.")
ENERGY_UNCHECKED_PLAIN = ("The X-ray energy was not fitted: at small angles the rings of a standard fix only the "
                          "product of distance and wavelength.")
ENERGY_SOURCES = {"file header": "taken from the file header", "companion NXS": "taken from the companion NeXus file",
                  "entered by user": "entered by hand", "imported calibration": "taken from an imported calibration",
                  "geometry in Analyze": "taken from the geometry in use"}
"""Where the calibration's energy came from (``CalibrationRequest.energy_source``), as ENERGY_UNCHECKED says it."""
CALIBRATION_METHODS = {"ring jackknife": "leaving out one ring at a time",
                       "ring jackknife and least squares": "leaving out one ring at a time, and least squares",
                       "least squares": "least squares"}
ROLL = "A sample roll of {roll}° about the beam was included in the conversion to q."
CENTRE_SET = ("The beam centre was set to (x, y) = ({x}, {y}) px for this analysis, instead of ({x0}, {y0}) px of "
              "the instrument geometry.")
"""A session centre (by hand, by the symmetry of a cut, by Run Automatic Analysis) more than 0.05 px from the
profile's and different at 0.1 px: every q depends on it, and a reader of the profile alone would use the other."""
SUMMED_EXPOSURE = "{frames} frames were summed (total exposure {seconds} s)."
SUMMED = "{frames} frames were summed."
EXPOSURE = "The exposure time was {seconds} s."
COMBINED = ("The frame was combined from {frames} frames taken with the detector at different positions, shifted onto "
            "one pixel grid in whole pixels and weighted by their dose.")
COMBINED_MOVED = ("The frame was combined from {frames} frames taken with the detector at different positions (moved "
                  "by {shifts} pixels in rows and columns), shifted onto the pixel grid of the first in whole pixels "
                  "and weighted by their dose.")
COMBINED_AT = ("The frame was combined from {frames} frames taken at {positions} detector positions (moved by {shifts} "
               "pixels in rows and columns), shifted onto the pixel grid of the first in whole pixels and weighted by "
               "their dose.")
COMBINED_GUARD = "Pixels within {guard} px of a module gap or a bad pixel were left out of each frame before combining."
COMBINED_ONE = ("The frame was combined from {frames} frames taken at one detector position, weighted by their "
                "dose.")
COMBINED_SCALED = ("The frame moved by ({rows}, {cols}) pixels was put on the dose of the first frame by the intensity "
                   "of their overlap (×{factor}).")
COMBINED_SCALED_AT = ("A frame at the position of the first was put on the dose of the first frame by the intensity of "
                      "their overlap (×{factor}).")
COMBINED_DOSE = "Intensities are counts at the dose of the first frame (exposure {seconds} s)."
DARK = "A dark frame was subtracted."
DARK_SCALED = "A dark frame scaled by {scale} was subtracted."
BACKGROUND = "A background frame scaled by {scale} was subtracted."
BACKGROUND_DOSE = "A background frame scaled by the ratio of the two frames' {dose} ({scale}) was subtracted."
BACKGROUND_DOSE_T = ("A background frame scaled by the ratio of the two frames' {dose} times the ratio of the "
                     "sample's to the background's transmission, T / T_B = {sample} / {background} ({scale}), was "
                     "subtracted.")
DOSE_EXPOSURE, DOSE_MONITOR, DOSE_BOTH = "exposure times", "monitor counts", "exposure times and monitor rates"
FLAT = "The intensities were divided by a flat field."
EXCLUDED = "The reduction left out {items}."
HOT, HOT_ONE = "{n} hot pixels", "{n} hot pixel"
DEAD, DEAD_ONE = "{n} dead pixels", "{n} dead pixel"
LINES = "{n} pixels of defective detector lines"
GAPS = "the gaps between the detector modules"
RANGE = "pixels outside {low} to {high} counts"
BELOW = "pixels below {low} counts"
ABOVE = "pixels above {high} counts"
USER_MASK = "the regions of a user-defined mask"
"""The user mask when its edits do not say simply what they left out (pixels restored, grown, shrunk, inverted)."""
MASK_IMAGE = "the pixels of a mask image"
Q_RANGE = "the pixels at |q| = {low}–{high} Å⁻¹"
VALUE_ABOVE, VALUE_BELOW = "the pixels above {value} counts", "the pixels below {value} counts"
MEDIAN_ABOVE, MEDIAN_BELOW = "the pixels above {value} × the median", "the pixels below {value} × the median"
SATURATED = "the pixels at or above the saturation level of {value} counts"
NEGATIVE = "the pixels below zero"
DRAWN, DRAWN_ONE = "{n} regions drawn on the detector", "one region drawn on the detector"
USER_SHARE = "The user mask covered {pixels} pixels ({share} % of the detector)."
TRACED_SHARE = "The mask traced in the frame covered {pixels} pixels ({share} % of the detector)."
DRAWN_KINDS = ("rectangle", "polygon", "circle", "annulus", "ellipse", "brush")
INVALID = "the pixels the detector marked invalid in the frame"
GUARD = "the pixels within {guard} px of any of these"
BEAM_STOP_MASK = ("the shadow of the beam stop, traced in the frame as the pixels darker than a threshold and any thin "
                  "dark lines of its holder")
EDGE_SHADOW_MASK = ("a shadow at the edge of the detector, traced in the frame as a large dark region away from the "
                    "beam in rings that are lit elsewhere")
MIRROR = "Masked pixels were filled from their mirror image about q_y = 0."
CORRECTED = "The intensities were corrected for {items}."
SOLID_ANGLE = "the pixels' solid angle"
POLARISATION = "the polarisation of the beam (horizontal fraction {fraction})"
FILM_ABSORPTION = "absorption in a {thickness} nm film (attenuation length {length} µm)"
FILM_REFRACTED = "absorption and refraction in the film (δ = {delta}, β = {beta})"
LORENTZ = "the Lorentz factor"
NOT_CORRECTED = "{items} corrections were not applied to the curves."
NOT_CORRECTED_SPREAD = ("{items} corrections were not applied to the curves; they would change the relative intensities "
                        "over q = {low}–{high} Å⁻¹ by up to {percent} %.")
NOT_CORRECTED_FACTOR = ("{items} corrections were not applied to the curves; they would change the relative "
                        "intensities over q = {low}–{high} Å⁻¹ by up to a factor of {factor}.")
SOLID_ANGLE_WORD, POLARISATION_WORD = "Solid-angle", "polarisation"
SOLID_ANGLE_FIRST, POLARISATION_FIRST = "Solid-angle", "Polarisation"
REFRACTED = ("q_z was calculated inside the film, with a critical angle of {critical}°, for the refracted incident and "
             "exit beams.")
REFRACTED_FROM = ("q_z was calculated inside the film, with a critical angle of {critical}° {source}, for the "
                  "refracted incident and exit beams.")
REFRACTED_EXIT = ("q_z was calculated inside the film, with a critical angle of {critical}°, for the refracted exit "
                  "beam: at αi = {incidence}° the incident wave is evanescent in the film (1/e intensity depth about "
                  "{depth} nm) and adds no q_z.")
REFRACTED_EXIT_FROM = ("q_z was calculated inside the film, with a critical angle of {critical}° {source}, for the "
                       "refracted exit beam: at αi = {incidence}° the incident wave is evanescent in the film (1/e "
                       "intensity depth about {depth} nm) and adds no q_z.")
CRITICAL_COMPOSITION = "computed from the composition {formula} at {density} g/cm³"
CRITICAL_LIGHT = ("{source}, with the scattering factor f₁ of {elements} taken as the atomic number (within 3 % for "
                  "these light elements)")
CRITICAL_MIXTURE = ("computed for a mixture of {first_percent} vol% {first} at {first_density} g/cm³ and "
                    "{second_percent} vol% {second} at {second_density} g/cm³")
CRITICAL_CRYSTAL = ("computed from the composition and density of the crystal (a film with pores or ligands has a "
                    "smaller one)")
CRITICAL_YONEDA = "from the Yoneda band"
CRITICAL_OPTICS = "from tabulated optical constants of the material"
CRITICAL_UNSET = "(the program's starting value, not one determined for this film)"
VACUUM = "q_z was calculated in the vacuum approximation, without refraction in the film."
VACUUM_GISAXS = "q_z was calculated in the vacuum approximation, without a refraction correction."
"""GISAXS: the particles often sit on a bare substrate, where the vacuum q_z is the right one; no film is named."""
GIWAXS_REDUCTION = ("The patterns were converted to q = (4π/λ) sin θ (2θ the scattering angle) and azimuthally averaged "
                    "above the sample horizon into {bins} bins between {low} and {high} Å⁻¹.")
TRANSMISSION_REDUCTION = ("The patterns were converted to q = (4π/λ) sin θ (2θ the scattering angle) and azimuthally "
                          "averaged over the full ring into {bins} bins between {low} and {high} Å⁻¹.")
EMPTY_BINS = ("{points} of the bins hold measured pixels; the others (behind the beam stop, in detector gaps or "
              "masked) are left out.")
SECTORS = "Sectors were averaged in the same way: {items}."
OUT_OF_PLANE = "an out-of-plane sector (|χ| = {low}–{high}°)"
IN_PLANE = "an in-plane sector (|χ| = {low}–{high}°)"
Q_BOX = "The pixels of a q box q∥ = {par} Å⁻¹, q_z = {z} Å⁻¹ were averaged in the same way along |q|, q_z and q∥."
REGION_FOLDED, REGION_SIGNED = "a region |χ| = {low}–{high}°", "a region χ = {chi}°"
REGION_FOLDED_Q = "a region |χ| = {low}–{high}° at q = {q_low}–{q_high} Å⁻¹"
REGION_SIGNED_Q = "a region χ = {chi}° at q = {q_low}–{q_high} Å⁻¹"
HORIZONTAL_CUT = "A horizontal cut I(q_y) was taken at q_z = {low}–{high} Å⁻¹"
HORIZONTAL_YONEDA = "A horizontal cut I(q_y) was taken through the Yoneda band at q_z = {low}–{high} Å⁻¹"
HORIZONTAL_BELOW_CRITICAL = ("A horizontal cut I(q_y) was taken at α_f = {alpha_low}–{alpha_high}° (vacuum q_z = "
                             "{low}–{high} Å⁻¹), below the film's critical angle of {critical}° assumed for refraction")
YONEDA_BELOW_CRITICAL = ("A horizontal cut I(q_y) was taken through the Yoneda band at α_f = {alpha_low}–{alpha_high}° "
                         "(vacuum q_z = {low}–{high} Å⁻¹), below the film's critical angle of {critical}° assumed for "
                         "refraction")
"""A band under the αc used for refraction, where q_z inside the film is not defined."""
VERTICAL_CUT = "a vertical cut I(q_z) at q_y = {low}–{high} Å⁻¹"
CUTS = "{horizontal} and {vertical}, each point the mean of the valid pixels across the band."
ONE_CUT = "{cut}, each point the mean of the valid pixels across the band."
VERTICAL_ALONE = "A vertical cut I(q_z) was taken at q_y = {low}–{high} Å⁻¹"
FRINGES_GIVEN = ("The film thickness d was obtained from {count} fringe maxima and minima along the vertical cut "
                 "(α_f = {low}–{high}°): their positions k′_z = (2π/λ)(sin²α_f − sin²α_c)^½ were fitted linearly "
                 "against their order, with period Δk′_z = 2π/d, at α_c = {critical}°.")
FRINGES_RANGE = ("The film thickness d was obtained from {count} fringe maxima and minima along the vertical cut "
                 "(α_f = {low}–{high}°): their positions k′_z = (2π/λ)(sin²α_f − sin²α_c)^½ were fitted linearly "
                 "against their order, with period Δk′_z = 2π/d, for α_c from 0 to {critical}°, since the film's "
                 "critical angle was not known.")
STRUCTURE_INDEXED = ("The maxima of the horizontal cut at {ratios} × q₁ were indexed as {structure}, with q₁ fitted "
                     "to all of them.")
RINGS_INDEXED = ("No rod was found above q_z = {low} Å⁻¹ at the q_y of the horizontal cut's maximum. Its maxima were "
                 "converted to |q| = (q_y² + q′_z²)^½, with q′_z = K_i + K_f of the cut's rows in the film, "
                 "K_i = k(sin²α_i − sin²α_c)^½ and K_f = k(sin²α_f − sin²α_c)^½ (k = 2π/λ, α_c = {critical}°, "
                 "K_f = 0 for α_f ≤ α_c), and those at {ratios} × Q₁ were indexed as rings of "
                 "{structure}, with Q₁ fitted to all of them; its error joins the maxima's positions and the spread of "
                 "q′_z over the rows.")
RINGS_INDEXED_BAND = ("No rod was found above q_z = {low} Å⁻¹ at the q_y of the horizontal cut's maximum. Its maxima "
                      "were converted to |q| = (q_y² + q′_z²)^½ with q′_z = K_i = k(sin²α_i − sin²α_c)^½ (k = 2π/λ, "
                      "α_c = {critical}°): the cut lies on the film's Yoneda band, whose maximum, at α_f = α_c where "
                      "K_f = 0, makes them. Those at {ratios} × Q₁ were indexed as rings of {structure}, with Q₁ "
                      "fitted to all of them; its error joins the maxima's positions and the spread of K_i + K_f over "
                      "the cut's rows.")
RINGS_FITTED = ("No rod was found above q_z = {low} Å⁻¹ at the q_y of the horizontal cut's maximum. The cut's maxima "
                "q_y,j were fitted with q_y,j² = Q₁² m_j/m₁ − q′_z², rings of radius Q₁(m_j/m₁)^½ crossed at one q′_z, "
                "weighted by the errors of their positions: those at {ratios} × Q₁ index as rings of {structure} "
                "with d{index} = 2π/Q₁, so that neither α_i nor α_c enters d{index}, whose error is that of the fit.")
RINGS_SUGGESTED = ("No rod was found above q_z = {low} Å⁻¹ at the q_y of the horizontal cut's maximum. Its maxima, "
                   "converted to |q| = (q_y² + q′_z²)^½ with q′_z = K_i = k(sin²α_i − sin²α_c)^½ (k = 2π/λ), stand at "
                   "{ratios} × Q₁ of rings of {structure} for α_c = {critical}°, the exit angle of the film's Yoneda "
                   "band on which the cut lies (where K_f = 0); the spacing of the first ring changes by {shift} nm "
                   "per 0.01° of α_c.")
RINGS_SUGGESTED_SET = "At the film's critical angle given for refraction, {set}°, they index no lattice."
ROD_CONTINUES = ("The maximum of the horizontal cut at q_y = {q} Å⁻¹ continues as a rod from q_z = {low} to "
                 "{high} Å⁻¹, above the top of every ring through it (including the branch scattered from the wave "
                 "reflected at the substrate), fitted row by row and on both sides with a Gaussian above a quadratic "
                 "background: the structure is arranged in the plane of the film, and lengths were taken from q_y.")
NORMALISED = "The intensities were divided by {items}."
NORM_EXPOSURE = "the exposure time"
NORM_MONITOR = "the incident-flux monitor ({key})"
NORM_MONITOR_TYPED, NORM_MONITOR_LOG = "the incident-flux monitor", "the incident-flux monitor of the run log"
NORM_TRANSMISSION = "the sample transmission ({value})"
NORM_THICKNESS = "the sample thickness ({value} mm)"
ABSOLUTE_STANDARD = "The intensities were put on an absolute scale with a calibrated standard and are given in {unit}."
ABSOLUTE_FACTOR = "The intensities were multiplied by an absolute-scale factor of {factor} and are given in {unit}."
UNIT = "The intensities are given in {unit}."
ERRORS = {
    "poisson": "The uncertainties are Poisson counting errors propagated to each point.",
    "scaled_poisson": ("The uncertainties are Poisson counting errors propagated to each point, including those of the "
                       "subtracted frames and the scale factors."),
    "pixel_scatter": ("The uncertainties are the standard errors of the mean from the scatter of the pixels in each "
                      "point."),
    "sigma_frame": "The uncertainties were propagated from the detector's σ frame.",
}
SIGMA_COMBINED = "The uncertainties are the counting errors of the combined frames, propagated through the combination."
SOFTWARE_LINE = "The data were reduced with {software} ({url})."


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _g(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}g}"


def _seconds(value: float) -> str:
    """An exposure as a paper writes it: 18000 s, not 1.8e+04 s (four significant digits below 10⁴ s)."""
    return f"{value:.0f}" if 1e4 <= abs(value) < 1e9 else _g(value)


def _level(value: float, digits: int = 4) -> str:
    """A level in counts as a paper writes it: 1000000, not 1e+06 (whole numbers below 10⁹)."""
    return f"{value:.0f}" if 1e4 <= abs(value) < 1e9 and value == round(value) else _g(value, digits)


def _counted(n: int, many: str, one: str) -> Phrase:
    return Phrase(one if n == 1 else many, {"n": str(n)})


def _detector(record: Mapping[str, Any], geometry: Mapping[str, Any]) -> Phrase:
    height, width = (list(record.get("frame_shape") or []) + [None, None])[:2]
    px = [_number(geometry.get(key)) for key in ("pixel_size_x_m", "pixel_size_y_m")]
    name = str(record.get("detector_name") or "").strip()
    vowel = name[:1].lower() in "aeiou" if name else False  # an Eiger, a Pilatus
    if None in px or not height or not width:
        if not name:
            return Phrase(DETECTOR_PLAIN)
        return Phrase(DETECTOR_NAME_ONLY_AN if vowel else DETECTOR_NAME_ONLY, {"name": name})
    pixel = _g(px[0] * 1e6, 4) if abs(px[0] - px[1]) < 1e-12 else f"{_g(px[0] * 1e6, 4)} × {_g(px[1] * 1e6, 4)}"
    values = {"width": str(width), "height": str(height), "pixel": pixel}
    if not name:
        return Phrase(DETECTOR, values)
    return Phrase(DETECTOR_NAMED_AN if vowel else DETECTOR_NAMED, {"name": name, **values})


def _recorded(record: Mapping[str, Any]) -> list:
    geometry = record.get("geometry") or {}
    wavelength, distance = _number(geometry.get("wavelength_angstrom")), _number(geometry.get("distance_m"))
    if not wavelength or not distance:
        return []
    kind = record.get("measurement")
    technique = {"giwaxs": GIWAXS_WORDS, "gisaxs": GISAXS_WORDS}.get(kind, TRANSMISSION_WORDS)
    values = {"technique": Phrase(technique), "detector": _detector(record, geometry), "wavelength": f"{wavelength:.6g}",
              "energy": f"{HC_KEV_A / wavelength:.5g}", "distance": f"{distance * 1e3:.1f}"}  # (12.398, not 12.40)
    preview = (record.get("geometry_resolution") or {}).get("incidence_preview")
    incidence = _number(geometry.get("incidence_deg"))
    if kind in ("giwaxs", "gisaxs") and not preview and incidence is not None and incidence > 0:  # 0°: not known
        from src.gimap.shared.methods_incidence import incidence_sentences

        sentences = [Phrase(RECORDED_GRAZING, {**values, "incidence": _g(incidence)}),
                     *incidence_sentences(record.get("incidence_measurement") or {}, incidence)]
    else:
        sentences = [Phrase(RECORDED, values)]
        if kind in ("giwaxs", "gisaxs"):
            sentences.append(Phrase(INCIDENCE_ZERO if not preview and incidence == 0 else INCIDENCE_UNKNOWN))
    rot = [_number(geometry.get(f"rot{i}_rad")) or 0.0 for i in (1, 2)]
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, math.cos(rot[0]) * math.cos(rot[1])))))
    if tilt >= TILT_SAID_DEG:
        sentences.append(Phrase(TILT, {"tilt": _g(tilt, 3)}))
    roll = _number(geometry.get("sample_roll_deg")) or 0.0
    if kind in ("giwaxs", "gisaxs") and abs(roll) >= TILT_SAID_DEG:
        sentences.append(Phrase(ROLL, {"roll": _g(roll, 3)}))
    calibrated = _calibrated(record, distance, wavelength)
    if any(phrase.template == TILT_FITTED for phrase in calibrated):  # the fitted angles say the tilt, with their 1σ
        sentences = [phrase for phrase in sentences if phrase.template != TILT]
    return sentences + _centre_set(record, geometry) + _unchecked(record, geometry) + calibrated


def _unchecked(record: Mapping[str, Any], geometry: Mapping[str, Any]) -> list:
    """``HEADER_GEOMETRY``, ``PLACEHOLDER_GEOMETRY`` and ``TYPED_GEOMETRY`` for the distance and beam centre the frame
    still has from its instrument profile, when no fitted calibration is in use; nothing for a value read from a .poni
    file, a calibration made elsewhere."""
    if calibration_in_use(record) is not None:
        return []
    from src.gimap.shared.geometry.calibration_origin import geometry_field_sources, wavelength_source

    profile = record.get("instrument_profile") or {}
    given = profile.get("geometry") or {}
    said = geometry_field_sources(profile.get("source"))
    same = {"distance": _same(geometry, given, ("distance_m",), 1e-9),
            "centre": _same(geometry, given, ("beam_center_x_px", "beam_center_y_px"), 1e-3)}
    sentences = []
    for kind, templates in (("header", HEADER_GEOMETRY), ("placeholder", PLACEHOLDER_GEOMETRY),
                            ("typed", TYPED_GEOMETRY)):
        fields = tuple(field for field in ("distance", "centre") if said.get(field) == kind and same[field])
        if fields:
            sentences.append(Phrase(templates[fields]))
    origin = wavelength_source(profile.get("source"))
    if origin and _same(geometry, given, ("wavelength_angstrom",), 1e-6):
        sentences.append(Phrase(WAVELENGTH_SOURCES[origin]))
    return sentences


def _same(frame: Mapping[str, Any], profile: Mapping[str, Any], keys, tolerance: float) -> bool:
    values = [(_number(frame.get(key)), _number(profile.get(key))) for key in keys]
    return all(a is not None and b is not None and abs(a - b) <= tolerance for a, b in values)


def _centre_set(record: Mapping[str, Any], geometry: Mapping[str, Any]) -> list:
    """``CENTRE_SET`` when the record's centre is a session's, lies more than 0.05 px from its profile's and
    differs from it at the 0.1 px the sentence gives."""
    if (record.get("geometry_resolution") or {}).get("beam_center_source") != "session":
        return []
    profile = (record.get("instrument_profile") or {}).get("geometry") or {}
    used = [_number(geometry.get(key)) for key in ("beam_center_x_px", "beam_center_y_px")]
    given = [_number(profile.get(key)) for key in ("beam_center_x_px", "beam_center_y_px")]
    if None in used or None in given or max(abs(a - b) for a, b in zip(used, given)) <= 0.05:
        return []
    shown = [f"{value:.1f}" for value in (*used, *given)]
    if shown[:2] == shown[2:]:  # (no difference a reader could see at 0.1 px)
        return []
    return [Phrase(CENTRE_SET, {"x": shown[0], "y": shown[1], "x0": shown[2], "y0": shown[3]})]


def standard_in_sentence(standard: str) -> str:
    """A calibration standard's name inside a sentence: "silver behenate (AgBH)"; "LaB6", "Si" as they are."""
    first = standard.split()[0] if standard.split() else ""
    if len(first) > 2 and first.isalpha() and first[1:].islower():
        return standard[:1].lower() + standard[1:]
    return standard


def calibration_in_use(record: Mapping[str, Any]) -> Optional[dict]:
    """The fitted calibration of the record's instrument profile (``InstrumentProfile.geometry_calibration``) when
    the frame's distance, wavelength, beam centre and tilt are still the calibrated ones, else ``None``: a geometry
    changed by hand after the calibration is not the calibration's."""
    profile = record.get("instrument_profile") or {}
    found = profile.get("geometry_calibration") or {}
    geometry = record.get("geometry") or {}
    distance_m, wavelength = _number(geometry.get("distance_m")), _number(geometry.get("wavelength_angstrom"))
    distance, measured = _number(found.get("distance_mm")), _number(found.get("wavelength_A"))
    if (found.get("status") != "fitted" or not distance or not distance_m
            or abs(distance - distance_m * 1e3) > 1e-6 * distance
            or not measured or not wavelength or abs(measured - wavelength) > 1e-6 * wavelength
            or not _same_centre_and_tilt(geometry, profile.get("geometry") or {})):
        return None
    return dict(found)


def _calibrated(record: Mapping[str, Any], distance_m: float, wavelength: float) -> list:
    """How the geometry in use was calibrated (``calibration_in_use``), with the geometry fitted to the rings. No
    file name."""
    found = calibration_in_use(record)
    if found is None:
        return []
    distance = _number(found.get("distance_mm"))
    # The standard's name as a phrase of its own: translated with the templates ("silver behenate (AgBH)").
    standard = Phrase(standard_in_sentence(str(found.get("standard_name") or found.get("standard") or "")))
    rings = int(found.get("rings") or 0)
    sigma, rms = _number(found.get("distance_sigma_mm")), _number(found.get("point_rms_px"))
    centre = [_number(value) for value in (list(found.get("center_sigma_px") or []) + [None, None])[:2]]
    method = CALIBRATION_METHODS.get(str(found.get("uncertainty_method") or ""))
    lines = found.get("line_check") or {}
    within = [Phrase(LINES_WITHIN, {"lines": str(int(lines["lines"])), "largest": f"{100 * lines['max_relative']:.2g}",
                                    "mean": f"{100 * lines['mean_relative']:.2g}"})] if lines.get("lines") else []
    source = ENERGY_SOURCES.get(str(found.get("energy_source") or ""))
    energy = [Phrase(ENERGY_UNCHECKED, {"source": Phrase(source)}) if source else Phrase(ENERGY_UNCHECKED_PLAIN)]
    if None in (sigma, rms, *centre) or not method or not sigma > 0:
        return [Phrase(CALIBRATED_PLAIN, {"standard": standard, "rings": str(rings)})] + within + energy
    tilt = [_number(value) for value in (list(found.get("tilt_sigma_deg") or []) + [None, None])[:2]]
    geometry = record.get("geometry") or {}
    angles = [_number(geometry.get(key)) for key in ("rot1_rad", "rot2_rad")]
    fitted = [] if None in (*tilt, *angles) else [Phrase(TILT_FITTED, {
        "rot1": format_number(math.degrees(angles[0]), tilt[0]),
        "rot2": format_number(math.degrees(angles[1]), tilt[1])})]
    return [Phrase(CALIBRATED, {
        "standard": standard, "rings": str(rings), "rms": f"{rms:.2g}",
        "distance": format_number(distance, sigma, value_only=True),
        "sigma": format_number(distance, sigma).split(" ± ")[-1],
        "x": _centre_value(geometry.get("beam_center_x_px"), centre[0]),
        "y": _centre_value(geometry.get("beam_center_y_px"), centre[1]),
        "method": Phrase(method), "relative": f"{100 * sigma / distance:.2g}"})] + fitted + within + energy


def _centre_value(value, sigma: float) -> str:
    """A beam centre coordinate with its 1σ, ``179.736 ± 0.076`` (as Analyze shows the centre); ``± 0.076`` alone
    when the record has no centre."""
    value = _number(value)
    return f"± {sigma:.2g}" if value is None else format_number(value, sigma)


def _same_centre_and_tilt(frame: Mapping[str, Any], calibrated: Mapping[str, Any]) -> bool:
    """Whether the frame's beam centre (within 0.001 px) and detector rotations (within 1e-6 rad) are the calibrated
    profile's: a centre moved by hand after the calibration is not the calibration's."""
    for key, tolerance in (("beam_center_x_px", 1e-3), ("beam_center_y_px", 1e-3), ("rot1_rad", 1e-6),
                           ("rot2_rad", 1e-6), ("rot3_rad", 1e-6)):
        here, there = _number(frame.get(key)), _number(calibrated.get(key))
        if key.startswith("rot"):
            here, there = here or 0.0, there or 0.0
        if here is None or there is None or abs(here - there) > tolerance:
            return False
    return True


def _combined(combined: Mapping[str, Any]) -> list:
    """How a frame was combined from detector positions: the frames, the positions and their shifts, the gap guard of
    each frame and any frame scaled to the overlap."""
    frames = int(combined["frames"])
    inputs = [item for item in combined.get("inputs") or () if isinstance(item, Mapping)]
    shifts = list(dict.fromkeys((item.get("rows"), item.get("cols")) for item in inputs[1:]))
    shifts = [shift for shift in shifts if shift != (0, 0)]  # (a frame at the first one's position is not moved)
    positions = int(combined.get("positions") or frames)
    if not shifts:
        sentences = [Phrase(COMBINED_ONE if inputs and positions == 1 else COMBINED, {"frames": str(frames)})]
    else:
        values = {"frames": str(frames), "shifts": Listing(tuple(f"({rows}, {cols})" for rows, cols in shifts))}
        sentences = [Phrase(COMBINED_AT, dict(values, positions=str(positions))) if positions < frames
                     else Phrase(COMBINED_MOVED, values)]
    if combined.get("gap_guard_px"):
        sentences.append(Phrase(COMBINED_GUARD, {"guard": str(combined["gap_guard_px"])}))
    for item in inputs[1:]:  # (named by their shift: a file name is no part of a paper's methods)
        if item.get("intensity_factor"):
            rows, cols, factor = item.get("rows"), item.get("cols"), _g(float(item["intensity_factor"]), 3)
            sentences.append(Phrase(COMBINED_SCALED_AT, {"factor": factor}) if (rows, cols) == (0, 0) else
                             Phrase(COMBINED_SCALED, {"rows": str(rows), "cols": str(cols), "factor": factor}))
    return sentences


def _own_sigma(record: Mapping[str, Any]) -> bool:
    """Whether the σ frame used is the one Combine Detector Positions wrote for this frame."""
    combined = record.get("combined_positions")
    used = str((record.get("corrections") or {}).get("sigma_path") or "")
    return isinstance(combined, Mapping) and bool(combined.get("sigma")) and PurePath(used).name == combined["sigma"]


def _exposure(record: Mapping[str, Any]) -> list:
    frames = 1 + len(record.get("summed_frames") or ())
    term = (record.get("normalisation") or {}).get("exposure_time_s")
    seconds = _number(term.get("value")) if isinstance(term, Mapping) else None
    if seconds is None:  # the header's, of a sum the summed exposure (``summed_header_values``)
        seconds = _number((record.get("header_values") or {}).get("exposure_time_s"))
    combined = record.get("combined_positions")
    if isinstance(combined, Mapping) and combined.get("frames") and frames == 1:
        sentences = _combined(combined)
        return sentences + ([Phrase(COMBINED_DOSE, {"seconds": _seconds(seconds)})] if seconds else [])
    if frames > 1:
        return [Phrase(SUMMED_EXPOSURE, {"frames": str(frames), "seconds": _seconds(seconds)}) if seconds
                else Phrase(SUMMED, {"frames": str(frames)})]
    return [Phrase(EXPOSURE, {"seconds": _seconds(seconds)})] if seconds else []


def _subtracted(record: Mapping[str, Any]) -> list:
    corrections, sentences = record.get("corrections") or {}, []
    if corrections.get("dark_path"):
        scale = _number(corrections.get("dark_scale"))
        sentences.append(Phrase(DARK) if scale in (None, 1.0) else Phrase(DARK_SCALED, {"scale": _g(scale)}))
    used = corrections.get("background_scale_used") or {}
    if corrections.get("background_path"):
        scale = _number(used.get("value"))
        if scale is None:
            scale = _number(corrections.get("background_scale")) or 1.0
        source = str((used.get("ratio") or {}).get("source") or "")
        if used.get("auto") and source:
            dose = DOSE_BOTH if "exposure" in source and "monitor" in source else (
                DOSE_EXPOSURE if "exposure" in source else DOSE_MONITOR)
            ratio = used.get("ratio") or {}
            sample, background = (list(ratio.get("transmissions") or []) + [None, None])[:2]
            if ratio.get("transmitted") and _number(sample) is not None and _number(background) is not None:
                sentences.append(Phrase(BACKGROUND_DOSE_T, {"dose": Phrase(dose), "scale": _g(scale),
                                                            "sample": _g(_number(sample)),
                                                            "background": _g(_number(background))}))
            else:
                sentences.append(Phrase(BACKGROUND_DOSE, {"dose": Phrase(dose), "scale": _g(scale)}))
        else:
            sentences.append(Phrase(BACKGROUND, {"scale": _g(scale)}))
    if corrections.get("flat_field") or corrections.get("flat_field_path"):
        sentences.append(Phrase(FLAT))
    return sentences


def _excluded(record: Mapping[str, Any]) -> list:
    corrections, items = record.get("corrections") or {}, []
    bad = record.get("bad_pixels_left_out") or {}
    hot, dead, lines = (int(bad.get(key) or 0) for key in ("hot", "dead", "defective_line_pixels"))
    if hot:
        items.append(_counted(hot, HOT, HOT_ONE))
    if dead:
        items.append(_counted(dead, DEAD, DEAD_ONE))
    if lines:
        items.append(Phrase(LINES, {"n": str(lines)}))
    gaps = record.get("module_gaps_left_out")
    guarded = record.get("gap_guard_left_out") if isinstance(record.get("gap_guard_left_out"), Mapping) else {}
    if (bool(gaps.get("pixels") or gaps.get("count")) if isinstance(gaps, Mapping) else bool(gaps)):
        items.append(Phrase(GAPS))
    elif (guarded.get("invalid_in_frame") or 0) > 0:
        items.append(Phrase(INVALID))
    low, high = _number(corrections.get("minimum")), _number(corrections.get("maximum"))
    if low is not None and high is not None:
        items.append(Phrase(RANGE, {"low": _g(low, 6), "high": _g(high, 6)}))
    elif low is not None:
        items.append(Phrase(BELOW, {"low": _g(low, 6)}))
    elif high is not None:
        items.append(Phrase(ABOVE, {"high": _g(high, 6)}))
    image, shapes = mask_edits_in_effect(corrections)
    covered = record.get("drawn_mask_pixels")
    if covered == 0:  # the user mask left nothing out: none of its edits is said
        image, shapes = False, []
    inverted = any(shape.get("kind") == "invert" for shape in shapes)  # a traced shadow is then what is kept
    traced = [] if inverted else [shape for shape in shapes if shape.get("origin") in ("beam_stop", "edge_shadow")]
    if any(shape.get("origin") == "beam_stop" for shape in traced):
        items.append(Phrase(BEAM_STOP_MASK))
    if any(shape.get("origin") == "edge_shadow" for shape in traced):
        items.append(Phrase(EDGE_SHADOW_MASK))
    drawn = (covered or 0) > 0 and not (traced and len(traced) == len(shapes))
    coverage = record.get("user_mask_before_corrections")
    nothing = isinstance(coverage, Mapping) and coverage.get("marked") and coverage.get("newly_excluded") == 0
    user = bool(image or len(shapes) > len(traced) or drawn) and not nothing
    if user:  # (not a mask on pixels left out anyway: it changed nothing)
        items.extend(_user_mask(image, [shape for shape in shapes if shape not in traced]))
    if items and (guarded.get("left_out") or 0) > 0:
        items.append(Phrase(GUARD, {"guard": str(guarded["guard_px"])}))
    sentences = [Phrase(EXCLUDED, {"items": Listing(tuple(items))})] if items else []
    pixels, size = covered or 0, math.prod(record.get("frame_shape") or (0,))
    if (user or traced) and pixels > 0 and size > 0:
        sentences.append(Phrase(USER_SHARE if user else TRACED_SHARE,
                                {"pixels": str(int(pixels)), "share": f"{100 * pixels / size:.2g}"}))
    if (record.get("pixels_filled_from_mirror") or 0) > 0:
        sentences.append(Phrase(MIRROR))
    return sentences


def mask_edits_in_effect(corrections: Mapping[str, Any]) -> tuple[bool, list]:
    """Whether a mask image is part of the user mask, and the mask edits that are: those after the last Clear,
    which clears the mask image as well."""
    shapes = [shape for shape in corrections.get("mask_shapes") or () if isinstance(shape, Mapping)]
    last = max((index for index, shape in enumerate(shapes) if shape.get("kind") == "clear"), default=-1)
    return bool(corrections.get("mask_path")) and last < 0, shapes[last + 1:]


def _user_mask(image: bool, shapes: list) -> list:
    """What the user mask's own edits left out (the traced shadows are said apart): a mask image, q ranges, value
    rules and the number of regions drawn; the general phrase when an edit restores, grows, shrinks or inverts."""
    if any(shape.get("mode", "exclude") != "exclude" or shape.get("kind") not in (*DRAWN_KINDS, "q_annulus", "above",
                                                                                    "below", "saturated", "negative",
                                                                                    "image")
           for shape in shapes):
        return [Phrase(USER_MASK)]
    parts = [Phrase(MASK_IMAGE)] if image or any(shape.get("kind") == "image" for shape in shapes) else []
    for shape in shapes:
        kind, value = shape.get("kind"), _number(shape.get("value"))
        points = shape.get("points") or ()
        if kind == "q_annulus" and points and len(points[0]) == 2:
            low, high = sorted(float(v) for v in points[0])
            parts.append(Phrase(Q_RANGE, {"low": _g(low, 3), "high": _g(high, 3)}))
        elif kind in ("above", "below") and value is not None:
            template = {("above", False): VALUE_ABOVE, ("below", False): VALUE_BELOW, ("above", True): MEDIAN_ABOVE,
                        ("below", True): MEDIAN_BELOW}[kind, bool(shape.get("relative"))]
            parts.append(Phrase(template, {"value": _g(value, 4) if shape.get("relative") else _level(value)}))
        elif kind == "saturated" and value is not None:
            parts.append(Phrase(SATURATED, {"value": _level(value, 6)}))
        elif kind == "negative":
            parts.append(Phrase(NEGATIVE))
    drawn = sum(1 for shape in shapes if shape.get("kind") in DRAWN_KINDS)
    if drawn:
        parts.append(_counted(drawn, DRAWN, DRAWN_ONE))
    return parts or [Phrase(USER_MASK)]


def _intensity(record: Mapping[str, Any]) -> list:
    applied, sentences = record.get("intensity_corrections") or {}, []
    items = []
    if applied.get("solid_angle"):
        items.append(Phrase(SOLID_ANGLE))
    polarisation = applied.get("polarization")
    if isinstance(polarisation, Mapping) and _number(polarisation.get("factor")) is not None:
        items.append(Phrase(POLARISATION, {"fraction": _g(float(polarisation["factor"]), 3)}))
    film = applied.get("film_absorption") or {}
    if film.get("delta") is not None and film.get("beta") is not None:
        items.append(Phrase(FILM_REFRACTED, {"delta": _g(float(film["delta"]), 3), "beta": _g(float(film["beta"]), 3)}))
    elif _number(film.get("thickness_nm")) and _number(film.get("attenuation_length_um")):
        items.append(Phrase(FILM_ABSORPTION, {"thickness": _g(float(film["thickness_nm"])),
                                              "length": _g(float(film["attenuation_length_um"]))}))
    if applied.get("lorentz"):
        items.append(Phrase(LORENTZ))
    if items:
        sentences.append(Phrase(CORRECTED, {"items": Listing(tuple(items))}))
    if record.get("measurement") == "giwaxs" and record.get("curves"):
        missing = [] if applied.get("solid_angle") else ["solid_angle"]
        missing += [] if isinstance(polarisation, Mapping) else ["polarization"]
        if missing:
            names = (Phrase(SOLID_ANGLE_FIRST if missing[0] == "solid_angle" else POLARISATION_FIRST),
                     *([Phrase(POLARISATION_WORD)] if len(missing) > 1 else []))
            spread = record.get("correction_spread") or {}
            change, span = _number(spread.get("change")), spread.get("q_range") or []
            limit = _number(spread.get("limit")) or SPREAD_SAID
            if change is not None and change >= limit and len(span) == 2:
                values = {"items": Listing(names), "low": _g(float(span[0]), 3), "high": _g(float(span[1]), 3)}
                if change < 1.0:  # (from 100 % on as a factor, as on the screen: ``numbers.change_text``)
                    sentences.append(Phrase(NOT_CORRECTED_SPREAD, {**values, "percent": f"{100.0 * change:.0f}"}))
                else:
                    factor = f"{1.0 + change:.1f}" if change < 9.0 else f"{1.0 + change:.0f}"
                    sentences.append(Phrase(NOT_CORRECTED_FACTOR, {**values, "factor": factor}))
            else:
                sentences.append(Phrase(NOT_CORRECTED, {"items": Listing(names)}))
    return sentences


def _refraction(record: Mapping[str, Any]) -> list:
    if record.get("measurement") not in ("giwaxs", "gisaxs") or not record.get("curves"):
        return []
    geometry = record.get("geometry") or {}
    critical = _number(geometry.get("critical_angle_deg")) or 0.0
    if critical > 0:
        source = _critical_source(str((record.get("corrections") or {}).get("critical_angle_source") or ""))
        incidence = _number(geometry.get("incidence_deg")) or 0.0
        wavelength = _number(geometry.get("wavelength_angstrom")) or 0.0
        if 0.0 < incidence < critical and wavelength > 0.0:  # (an evanescent incident wave: the exit term alone)
            root = math.sqrt(math.sin(math.radians(critical)) ** 2 - math.sin(math.radians(incidence)) ** 2)
            values = {"critical": _g(critical, 3), "incidence": _g(incidence, 3),
                      "depth": _g(wavelength / (4.0 * math.pi * root) / 10.0, 2)}
            if source is not None:
                return [Phrase(REFRACTED_EXIT_FROM, {**values, "source": source})]
            return [Phrase(REFRACTED_EXIT, values)]
        if source is not None:
            return [Phrase(REFRACTED_FROM, {"critical": _g(critical, 3), "source": source})]
        return [Phrase(REFRACTED, {"critical": _g(critical, 3)})]
    preview = (record.get("geometry_resolution") or {}).get("incidence_preview")
    if not preview and refraction_matters(geometry.get("wavelength_angstrom"), geometry.get("incidence_deg")):
        return [Phrase(VACUUM if record.get("measurement") == "giwaxs" else VACUUM_GISAXS)]
    return []


def _critical_source(source: str) -> Optional[Phrase]:
    """Where a critical angle came from, for Methods (``Corrections.critical_angle_source``); ``None`` for one entered
    or given to the run. A CIF's file name is not said."""
    light = re.fullmatch(r"(.+) \(f1 of (.+) taken as the atomic number\)", source)
    source, elements = (light.group(1), light.group(2)) if light else (source, None)
    mixture = re.fullmatch(r"computed from the compositions of a mixture of ([0-9.eE+-]+) vol% (.+) at "
                           r"([0-9.eE+-]+) g/cm³ and ([0-9.eE+-]+) vol% (.+) at ([0-9.eE+-]+) g/cm³", source)
    if mixture:
        keys = ("first_percent", "first", "first_density", "second_percent", "second", "second_density")
        phrase = Phrase(CRITICAL_MIXTURE, dict(zip(keys, mixture.groups())))
        return Phrase(CRITICAL_LIGHT, {"source": phrase, "elements": elements}) if elements else phrase
    composition = re.fullmatch(r"computed from the composition (.+) at ([0-9.eE+-]+) g/cm³", source)
    if composition:
        phrase = Phrase(CRITICAL_COMPOSITION, {"formula": composition.group(1), "density": composition.group(2)})
        return Phrase(CRITICAL_LIGHT, {"source": phrase, "elements": elements}) if elements else phrase
    if "crystal density of a CIF" in source:
        return Phrase(CRITICAL_CRYSTAL)
    if "Yoneda" in source:
        return Phrase(CRITICAL_YONEDA)
    if "optical constants" in source:
        return Phrase(CRITICAL_OPTICS)
    if source == CRITICAL_DEFAULT:
        return Phrase(CRITICAL_UNSET)
    return None


def _regions(record: Mapping[str, Any]) -> dict:
    return {str(curve.get("key")): curve.get("region") or {} for curve in record.get("curves") or ()}


def value_range(low: float, high: float, digits: int = 4):
    """``low``–``high`` sorted, to ``digits`` significant digits: a string, or ``RANGE_TO`` when an end is negative
    (written with the minus sign −)."""
    low, high = sorted((float(low), float(high)))
    if low >= 0.0:
        return f"{_g(low, digits)}–{_g(high, digits)}"
    return Phrase(RANGE_TO, {"low": _g(low, digits).replace("-", "−"), "high": _g(high, digits).replace("-", "−")})


def _span(values: Sequence[Any], digits: int = 3) -> dict:
    low, high = sorted(float(value) for value in values)
    return {"low": _g(low, digits), "high": _g(high, digits)}


def _reduction(record: Mapping[str, Any]) -> list:
    kind, regions, sentences = record.get("measurement"), _regions(record), []
    binning = record.get("binning") or {}
    if kind == "gisaxs":
        horizontal, vertical = regions.get("horizontal", {}).get("qz_edges"), regions.get("vertical", {}).get("qy_edges")
        yoneda = (record.get("markers") or {}).get("horizontal_source") == "yoneda"
        first = Phrase(HORIZONTAL_YONEDA if yoneda else HORIZONTAL_CUT, _span(horizontal, 3)) if horizontal else None
        band = regions.get("horizontal", {})
        if horizontal and band.get("qz_vacuum") and band.get("alpha_f_edges_deg"):
            angles = _span(band["alpha_f_edges_deg"], 3)
            first = Phrase(YONEDA_BELOW_CRITICAL if yoneda else HORIZONTAL_BELOW_CRITICAL, {
                **_span(horizontal, 3), "alpha_low": angles["low"], "alpha_high": angles["high"],
                "critical": _g(float(band["critical_deg"]), 3)})
        if first is not None and vertical:
            sentences.append(Phrase(CUTS, {"horizontal": first, "vertical": Phrase(VERTICAL_CUT, _span(vertical, 3))}))
        elif first is not None:
            sentences.append(Phrase(ONE_CUT, {"cut": first}))
        elif vertical:
            sentences.append(Phrase(ONE_CUT, {"cut": Phrase(VERTICAL_ALONE, _span(vertical, 3))}))
        return sentences
    bins, low, high = binning.get("radial_bins"), _number(binning.get("q_min")), _number(binning.get("q_max"))
    if not bins or low is None or high is None or "radial" not in regions:
        return sentences
    template = GIWAXS_REDUCTION if kind == "giwaxs" else TRANSMISSION_REDUCTION
    sentences.append(Phrase(template, {"bins": str(int(bins)), "low": _g(low, 3), "high": _g(high, 3)}))
    points = next((curve.get("points") for curve in record.get("curves") or () if curve.get("key") == "radial"), None)
    if isinstance(points, int) and 0 < points < int(bins):  # the curve has fewer points than bins: said, not hidden
        sentences.append(Phrase(EMPTY_BINS, {"points": str(points)}))
    sectors = []
    for key, template in (("out_of_plane", OUT_OF_PLANE), ("in_plane", IN_PLANE)):
        chi = regions.get(key, {}).get("chi_deg")
        if chi:
            sectors.append(Phrase(template, _span(chi, 3)))
    sectors += _region_items(regions)
    if sectors:
        sentences.append(Phrase(SECTORS, {"items": Listing(tuple(sectors))}))
    box = next((regions[key] for key in ("box_qz", "box_qpar", "box_q") if key in regions), None) or {}
    if kind == "giwaxs" and len(box.get("q_parallel") or ()) == 2 and len(box.get("qz") or ()) == 2:
        sentences.append(Phrase(Q_BOX, {"par": value_range(*box["q_parallel"], digits=3),
                                        "z": value_range(*box["qz"], digits=3)}))
    return sentences


def _region_items(regions: Mapping[str, Mapping[str, Any]]) -> list:
    """Each region of the cut set-up by its χ (|χ| when both sides are folded) and q, in the order made; never by
    its name, a label of the person's (each region gives an I(q) and an I(χ), ``<key>_chi``: counted once)."""
    items = []
    for key in sorted((key for key in regions if key.startswith("region") and not key.endswith("_chi")),
                      key=lambda key: (len(key), key)):
        region = regions[key]
        chi, q = region.get("chi_deg"), region.get("q")
        if not chi or len(chi) != 2:
            continue
        folded = region.get("both_sides") is not False
        values = _span(chi, 3) if folded else {"chi": value_range(*chi, digits=3)}  # (−45 to −15°)
        if q and len(q) == 2:
            q_span = _span(q, 3)
            values.update(q_low=q_span["low"], q_high=q_span["high"])
            items.append(Phrase(REGION_FOLDED_Q if folded else REGION_SIGNED_Q, values))
        else:
            items.append(Phrase(REGION_FOLDED if folded else REGION_SIGNED, values))
    return items


def _normalisation(record: Mapping[str, Any]) -> list:
    norm = record.get("normalisation") or {}
    if not norm:
        return []
    items = []
    if isinstance(norm.get("exposure_time_s"), Mapping):
        items.append(Phrase(NORM_EXPOSURE))
    if isinstance(norm.get("monitor"), Mapping):
        chosen = (record.get("corrections") or {}).get("normalisation") or {}
        key, mode = chosen.get("monitor_key"), chosen.get("monitor")
        items.append(Phrase(NORM_MONITOR, {"key": str(key)}) if mode == "header" and key else
                     Phrase(NORM_MONITOR_LOG if mode == "log" else NORM_MONITOR_TYPED))
    if isinstance(norm.get("transmission"), Mapping):
        items.append(Phrase(NORM_TRANSMISSION, {"value": _g(float(norm["transmission"]["value"]))}))
    if isinstance(norm.get("thickness_mm"), Mapping):
        items.append(Phrase(NORM_THICKNESS, {"value": _g(float(norm["thickness_mm"]["value"]))}))
    sentences = [Phrase(NORMALISED, {"items": Listing(tuple(items))})] if items else []
    unit = str(norm.get("intensity_unit") or "")
    if norm.get("standard_calibration"):
        sentences.append(Phrase(ABSOLUTE_STANDARD, {"unit": unit}))
    elif isinstance(norm.get("absolute_factor"), Mapping):
        sentences.append(Phrase(ABSOLUTE_FACTOR, {"factor": _g(float(norm["absolute_factor"]["value"]), 6), "unit": unit}))
    elif unit and items:
        sentences.append(Phrase(UNIT, {"unit": unit}))
    return sentences


def _numbers(record: Mapping[str, Any]) -> list:
    """How the thickness and the in-plane structure of Results were read (``numbers_without_model``), when they were."""
    numbers = record.get("numbers_without_model") or {}
    sentences = []
    fringes = numbers.get("fringes") or {}
    window = fringes.get("window_alpha_f_deg") or ()
    if fringes.get("determined") and len(window) == 2 and fringes.get("extrema"):
        values = {"count": str(len(fringes.get("extrema") or ())), **_span(window, 3)}
        critical = _number(fringes.get("critical_angle_deg"))
        if critical is not None:
            sentences.append(Phrase(FRINGES_GIVEN, {**values, "critical": _g(critical, 3)}))
        elif (upper := _number(fringes.get("critical_angle_upper_deg"))) is not None:
            sentences.append(Phrase(FRINGES_RANGE, {**values, "critical": _g(upper, 3)}))
    structure = numbers.get("in_plane_structure") or {}
    if structure.get("structure") and structure.get("name") and structure.get("ratios"):
        sentences.append(Phrase(STRUCTURE_INDEXED, {"ratios": str(structure["ratios"]),
                                                    "structure": Phrase(str(structure["name"]))}))
    rod = numbers.get("rod_or_ring") or {}
    span = [_number(value) for value in rod.get("qz_range_inv_A") or ()]
    if rod.get("verdict") == "rods" and len(span) == 2 and None not in span and _number(rod.get("q1_inv_A")):
        sentences.append(Phrase(ROD_CONTINUES, {"q": _g(float(rod["q1_inv_A"]), 4), "low": _g(span[0], 3),
                                                "high": _g(span[1], 3)}))
    rings = rod.get("rings") or {}
    critical = _number(rings.get("critical_deg"))
    if not (rod.get("verdict") == "not_rod" and rings.get("name") and rings.get("ratios") and critical is not None
            and span and span[0] is not None):
        return sentences
    values = {"low": _g(span[0], 3), "critical": _g(critical, 3), "ratios": str(rings["ratios"]),
              "structure": Phrase(str(rings["name"]))}
    if not rings.get("tentative"):
        template = (RINGS_FITTED if rings.get("qz_cut") == "fitted" else RINGS_INDEXED_BAND
                    if rings.get("qz_cut") == "K_i" else RINGS_INDEXED)
        first = str(rings.get("first_reflection") or "")
        if template == RINGS_FITTED:
            values["index"] = SUBSCRIPTS.get(first, first)
        return [*sentences, Phrase(template, values)]
    shift = _number(rings.get("d1_shift_per_0.01deg_critical_nm"))  # (a suggestion: the αc it was read at, said)
    sentences.append(Phrase(RINGS_SUGGESTED, {**values, "shift": f"{shift:+.2g}" if shift is not None else "?"}))
    if (given := _number(rings.get("critical_set_deg"))) is not None:
        sentences.append(Phrase(RINGS_SUGGESTED_SET, {"set": _g(given, 3)}))
    return sentences


def methods_sentences(record: Mapping[str, Any]) -> list[Phrase]:
    """The sentences of the Methods paragraph of a frame's record, in order (empty: no geometry in the record)."""
    record = record or {}
    sentences = _recorded(record)
    if not sentences:
        return []
    sentences += _exposure(record) + _subtracted(record) + _excluded(record) + _intensity(record)
    sentences += _refraction(record) + _reduction(record) + _numbers(record) + _normalisation(record)
    model = str(record.get("error_model") or "")
    error = SIGMA_COMBINED if model == "sigma_frame" and _own_sigma(record) else ERRORS.get(model)
    if error and record.get("curves"):
        sentences.append(Phrase(error))
    software = str(record.get("software_version") or SOFTWARE)
    sentences.append(Phrase(SOFTWARE_LINE, {"software": software, "url": REPOSITORY_URL}))
    return sentences


def render(item: Any, translate: Callable[[str], str] = str) -> str:
    """``item`` (a ``Phrase``, a ``Listing`` or a plain value) as text, every template through ``translate``."""
    if isinstance(item, Phrase):
        values = {key: render(value, translate) for key, value in item.values.items()}
        return str(translate(item.template)).format(**values)
    if isinstance(item, Listing):
        parts = [render(part, translate) for part in item.items]
        if not parts:
            return ""
        text = parts[-1]
        if len(parts) > 1:
            head = parts[0]
            for part in parts[1:-1]:
                head = str(translate(SEPARATOR)).format(a=head, b=part)
            text = _spaced(str(translate(PAIR)), head, parts[-1])
        return text
    return str(item)


def _cjk(character: str) -> bool:
    return "\u4e00" <= character <= "\u9fff"


def _cjk_mark(character: str) -> bool:
    """Chinese punctuation and full-width forms (“，”, “（”): no space beside them."""
    return "\u3000" <= character <= "\u303f" or "\uff00" <= character <= "\uffef"


def _spaced(joint: str, a: str, b: str) -> str:
    """``joint`` (a translated ``PAIR``) filled, with a space between a Chinese word of the joint and a part that
    ends in Latin text, a symbol or a unit (“MAPbI3 (tetragonal) 和 PbI2”, “1.5 Å⁻¹ 和 χ”); other joints as they are."""
    if not (joint.startswith("{a}") and joint.endswith("{b}") and len(joint) > 6):
        return joint.format(a=a, b=b)
    middle = joint[3:-3]

    def latin(text: str, at: int) -> bool:
        return bool(text) and not (_cjk(text[at]) or _cjk_mark(text[at]) or text[at].isspace())
    before = " " if _cjk(middle[0]) and latin(a, -1) else ""
    after = " " if _cjk(middle[-1]) and latin(b, 0) else ""
    return f"{a}{before}{middle}{after}{b}"


def methods_text(record: Mapping[str, Any], translate: Callable[[str], str] = str) -> str:
    """The Methods paragraph of ``record`` (``""`` without a geometry), every template through ``translate``."""
    text = ""
    for sentence in methods_sentences(record):
        said = render(sentence, translate)
        text = str(translate(SENTENCES)).format(a=text, b=said) if text else said
    return text


from src.gimap.shared.methods_incidence import TEMPLATES as _INCIDENCE  # noqa: E402 - (it reads Phrase lazily)

TEMPLATES = tuple(dict.fromkeys(
    [value for name, value in globals().items() if name.isupper() and isinstance(value, str)
     and name not in ("REPOSITORY_URL", "SOFTWARE", "CRITICAL_DEFAULT")] + list(ERRORS.values())
    + list(CALIBRATION_METHODS.values()) + list(ENERGY_SOURCES.values()) + list(HEADER_GEOMETRY.values())
    + list(PLACEHOLDER_GEOMETRY.values()) + list(TYPED_GEOMETRY.values()) + list(WAVELENGTH_SOURCES.values())
    + list(_INCIDENCE)))
"""Every template a paragraph can use (each needs its translation)."""

__all__ = ["Listing", "Phrase", "TEMPLATES", "calibration_in_use", "mask_edits_in_effect", "methods_sentences",
           "methods_text", "render", "value_range"]
