"""The GISAXS part of the standard procedure: cut, symmetry, halves, spacing, fit.

After the geometry and the frames (shared with GIWAXS): the horizontal cut at the Yoneda band
(or a question when there is none), the beam-centre column moved to the symmetry axis, the
halves chosen with their reason, the length scale 2π/q* of a side maximum or shoulder of I(qy)
(a length the curve shows, not necessarily the particle spacing), and — when a fitter is
available — Predict parameters on the curve: the most probable solution is reported with its
model probability and intervals; with the particle shape given (``--shape``), one population of that shape is
fitted. Competing compositions prompt a model choice, and solutions of the reported composition are checked against
each other's size intervals; both ask for the shape when it was not given.
Each step is a tool call, so the GUI shows it and the AI could do the same. Like the GIWAXS run, the
report always says what its numbers are (q kinematic, uncertainties statistical only:
``giwaxs_decisions``), and a reported fit far from its curve (χ²ᵣ above Fitting's poor-fit limit),
with a value of a population at a bound of its range, or with a sphere too large for the form factor at q_z = 0
(``qzR``) is a point to check; values of the background, beam tail and resolution at a bound are decisions.
"""

from __future__ import annotations

import math
from typing import Optional

from src.gimap.shared import fit_names
from src.gimap.shared.mesophase_text import IN_PLANE, SUBSCRIPTS, fill
from src.gimap.shared.rod_ring_text import rod_ring_text
from src.gimap.shared.numbers import format_number

from ..domain.notes import substrate_from_notes
from ..domain.substrate_optics import substrate_record
from .report_numbers import gisaxs_chi2, spacing_number
from .gisaxs_choice import (
    INTERVAL_KEYS,
    LENGTH_SCALE,
    ORDERED_LENGTH,
    LINEAR_TERMS,
    ORDERED_NO_FIT,
    RINGS_LENGTH,
    RINGS_NO_FIT,
    POOR_CHI2,
    PRECISE_SHARE,
    QZ_R_HINT,
    RISE_REASON,
    bounds_text,
    chance,
    chosen,
    compare_same_model,
    second_search_values,
    plain_digits,
    component_estimate,
    component_number,
    interface_caveat,
    interval,
    model_probability,
    open_radii,
    misfit,
    no_measurement,
    model_spread,
    poor_fit,
    rivals,
    sizes,
    stated_radii,
    stated_text,
    undetermined_values,
    weight_text,
    zero_terms,
)
from .gisaxs_report import cut_locations
from .gisaxs_tools import MAX_SYMMETRY_SHIFT_PX, PARTICLE_SHAPES
from .giwaxs_decisions import flat_field_decision, refraction_decision, uncertainty_decision
from .pipeline_progress import FIT_STAGES, fit_stage_text
from .pipeline_roll import choose_frame_angles

PREDICTED = (
    "the most probable solution of Predict parameters on {curve}: GIMaP's network proposes compositions and values, "
    "each solution is refined by least squares and weighted by its posterior probability; "
    "χ²ᵣ = Σ((I − model)²/σ²)/(N − number of free values) over the fitted points{points}; "
    "probabilities are relative to the compositions that were tried"
)
"""Why the first solution is the one the run reports."""
INTERVALS = "{values} (refined value [68 % posterior interval])"
INTERVALS_BIC = ("{values} (refined value [68 % interval from the least-squares errors: the posterior's sampling did "
                 "not converge])")
POOR_INTERVALS = "none: the fit does not describe the curve (χ²ᵣ above {limit}), so its values are not measurements"
"""The *fit intervals* decision of a poor fit (``misfit``: "poor"): no interval of such a fit is a measurement, as
the answer card and the Methods paragraph say."""
UNCONVERGED_INTERVALS = "none: the fit did not converge, so its values are not measurements"
"""The *fit intervals* decision of a fit that did not converge."""
INTERVALS_WHY = (
    "the posterior of Predict parameters given the σ of the points, sampled around the solution; the geometry and "
    "the choice of model are not in it"
)
"""The intervals of the reported solution's sizes (a decision of their own)."""
AT_ZERO = "{names} at 0, the non-negativity limit"
AT_ZERO_WHY = (
    "the particle amplitudes, the background and the beam-tail amplitude cannot go below 0: a term at 0 is held there "
    "by that limit, not by the curve, and is not counted among the values at a bound of their range, which are the "
    "non-linear ones"
)
BEAM_TAIL_OFF = "; with Tail A = 0 the beam tail is absent, so Tail w and Tail ν do not change the curve"
MORE_CAVEATS = "background, beam tail and resolution: {notes}"
MORE_CAVEATS_WHY = "reported by the fit; these are not values of the particles"
"""The ``fit caveat`` of a reported solution whose linear terms ended at 0 (``gisaxs_choice.zero_terms``)."""
AT_BOUND = "The reported solution ({model}) has {bounds}: those values are not determined by the curve."
AT_BOUND_HINT = (
    "Refine the model you expect in Fitting (Send to Fitting), with the value at the bound fixed or its range changed."
)
BROAD_SIZES_HINT = ("σR/R at its upper bound: the cut asks for a wider spread of sizes than this Gaussian by number "
                    "gives (sizes spread widely or not as a Gaussian, such as log-normal or two sizes; a shape that is "
                    "not the model's can do the same). Refine with Log-normal Sizes (under the fit) refits them as a "
                    "log-normal by number, which takes a wider spread; compare the fits.")
"""A reported solution with a non-linear value at a bound of its range (``at_bounds``); the hint when the size spread
is at its largest (a log-normal reaches the large sizes a broad distribution scatters most from)."""
POOR_FIT = (
    "The reported solution ({model}) has χ²ᵣ = {chi2}, above {limit}: it misses the curve by far more than the σ of "
    "its points, so none of the compositions Predict parameters tried describes this cut, and its R and D are not "
    "measurements."
)
SYSTEMATIC_MISFIT = (
    "The reported solution ({model}) misses the curve systematically: the residuals stay on one side along stretches "
    "of it, so the model leaves out something the curve shows: check the residuals before quoting its R and D."
)
SYSTEMATIC_SIZE = (
    "The reported solution ({model}) misses the curve systematically: the residuals stay on one side along stretches "
    "of it, by up to {percent} % of the intensity where they exceed the noise, so the model leaves out something the "
    "curve shows: check the residuals before quoting its R and D."
)
"""A converged reported solution whose residuals Fitting calls systematic (``gisaxs_choice.misfit``). ``percent``:
the larger of the typical stretch beyond the noise and the worst single point (``fit_quality.misfit_share``): "up
to", since one point near the beam stop or a gap edge can set it."""
PRECISE_FIT = ("χ²ᵣ = {chi2}: where the reported solution departs from the curve by more than the counting noise, it "
               "departs by up to {percent} % of the intensity")
PRECISE_WHY = ("deviations of {limit} % of the intensity or less are the precision of the data (binning, q resolution, "
               "the shape of the size distribution), not a poor fit; R and D are usable, and their ± treat these "
               "deviations as noise, so they may be too small")
POOR_FIT_HINT = (
    "Look at the fit over the curve (the Results tab, fit_curve.csv): Bragg rings of a powder or a calibrant, a cut "
    "off the Yoneda band, a second population or particles of a shape other than the spheres and upright cylinders "
    "Predict parameters tries (dome-shaped islands: Hemispheroid in Fitting) give such a misfit. Refine a model "
    "you expect in Fitting."
)
"""A converged reported solution with χ²ᵣ above ``POOR_CHI2`` (the limit of Fitting's poor fit)."""
"""``POOR_FIT_HINT`` of a fit given a substrate (the fourth level): the likeliest cause first."""
PROBABLE = "The curve alone does not decide the model. Model probabilities: {models}."
BIC_DECISION = "Predict parameters on {curve} compared the solutions by BIC weight after evidence sampling failed."
BIC_RIVALS = "The curve alone does not decide the model. Model BIC weights: {models}."
MODEL_SPREAD = ("Over the probable models, R of the population that accounts for most of the curve lies between {low} "
                "and {high} nm ({models} models, {percent} % of the weight).")
"""``gisaxs_choice.model_spread``: how much the size depends on the model, said with the competing models."""
SUBSTRATE_GIVEN = "as given (Results: Substrate, or --substrate)"
SUBSTRATE_IN_NOTES = "from the notes"
SUBSTRATE_IN_FILE = "from the file's header"
POOR_SUBSTRATE_HINTS = {
    SUBSTRATE_GIVEN: (
        "With a substrate given, the reflection off it shapes the whole cut: a film, an oxide or a porous layer"
        " under the particles that the model leaves out, or a substrate other than the one given, gives such a "
        "misfit, and so do particles of a shape other than the spheres and upright cylinders Predict "
        "parameters tries (dome-shaped islands: "
        "Hemispheroid in Fitting). Run again with Substrate (GISAXS) set to Not known and compare χ²ᵣ; the Yoneda "
        "band row of the numbers without a model says whether a less dense layer makes the band. A layer you know "
        "goes into "
        "Fitting: Cut geometry and substrate… ▸ Top layer."),
    SUBSTRATE_IN_NOTES: (
        "With a substrate given, the reflection off it shapes the whole cut: a film, an oxide or a porous layer"
        " under the particles that the model leaves out, or a substrate other than the one given, gives such a "
        "misfit, and so do particles of a shape other than the spheres and upright cylinders Predict "
        "parameters tries (dome-shaped islands: "
        "Hemispheroid in Fitting). The substrate came from the notes: take it out of them, run again and compare "
        "χ²ᵣ; the Yoneda "
        "band row of the numbers without a model says whether a less dense layer makes the band. A layer you "
        "know goes into Fitting: Cut geometry and substrate… ▸ Top layer."),
    SUBSTRATE_IN_FILE: (
        "With a substrate given, the reflection off it shapes the whole cut: a film, an oxide or a porous layer"
        " under the particles that the model leaves out, or a substrate other than the one given, gives such a "
        "misfit, and so do particles of a shape other than the spheres and upright cylinders Predict "
        "parameters tries (dome-shaped islands: "
        "Hemispheroid in Fitting). The substrate came from the file's header: compare χ²ᵣ with a fit without it in "
        "Fitting (Cut "
        "geometry and substrate… ▸ Substrate: Unknown, then Predict parameters); the Yoneda band row of the "
        "numbers without a model says whether a less dense layer makes the band. A layer you know goes into "
        "Fitting: Cut geometry and substrate… ▸ Top layer."),
}
"""The hint of a poor or systematic fit given a substrate (fourth level), by where the substrate came from."""
SUBSTRATE_WHY = "its Fresnel coefficients make the four-term DWBA of the fit"
SUBSTRATE_UNUSED_WHY = ("its Fresnel coefficients make the four-term DWBA of spheres; the reported solution has none, "
                        "and the curve of cylinders along the cut does not depend on the substrate")
REFLECTED_TYPES = ("sphere",)
"""The particle types of Predict parameters with a reflected path: the substrate changes their curve along the cut
(an upright cylinder's axial factor is the same at every point, random cylinders are averaged at one q_z)."""


def _reflected(solution: Optional[dict]) -> bool:
    """Whether ``solution`` has a population that the substrate's reflection reaches (``REFLECTED_TYPES``)."""
    return any(component.get("type") in REFLECTED_TYPES for component in (solution or {}).get("components") or ())
SHAPE_OPTION = "particle_shape"
"""The question a run asks when the shape would settle what the cut leaves open (``--shape``; Results: Particle shape)."""
SHAPE_HINT = ("If you know the particle shape, give it (Particle shape in Results) and run again: the cut is then "
              "fitted with one population of that shape. Or refine a model in Fitting.")
"""(A command-line report gives the flag of the answer beside it: ``pipeline_report.OPTION_FLAGS``.)"""
SHAPE_GIVEN = "{shape}, as given: one population, with or without a paracrystal"
SHAPE_GIVEN_WHY = ("a shape the person knows settles what one cut leaves open: the network does not choose among one "
                   "or two populations of spheres and upright cylinders")
PARACRYSTAL_HINT = ("Both are one population of the shape you gave, with and without a paracrystal: compare their fitted "
                    "curves, or refine the one you expect in Fitting.")
INTERVAL_CAVEAT_WHY = "said in the population's row; the intervals are statistical and narrower than the error here"
SPHERE_SETTLED_WHY = "the shape you gave settles it: the cut is fitted with upright cylinders only"
FORM_FACTOR_PEAK = "2π/q* = {d} nm: a maximum of the particles' own form factor, not a spacing"
FORM_FACTOR_PEAK_WHY = ("the model fit describes the cut there without interference between the particles ({model}, "
                        "χ²ᵣ = {chi2}), and no model with a paracrystal competes")
"""The length scale of the cut, read again after the fit (``spacing["reading"]``: ``FORM_FACTOR``)."""
FORM_FACTOR = "form factor"
"""Why the flag ``cyl_sphere`` is a decision, not a question, once the person gave the shape."""
HEIGHT_NOT_SEEN = ("upright cylinders: the horizontal cut does not measure their height. To measure it, fit the "
                   "vertical cut as well: Analyze ▸ Send Both Cuts to Fitting (Fit Several Curves Together gives the "
                   "height with its interval)")
HEIGHT_NOT_SEEN_WHY = ("the horizontal cut lies at the Yoneda band, where q_z·h is small: its intensity barely "
                       "changes with the height")
OVERLAP = "{n} solutions of this model with overlapping 68 % intervals."
DIFFERENT_VALUES = "Two solutions of the same model give {name} values of {first_value} and {second_value}."
SEVERAL_VALUES = "{name} is {first_value} in the reported solution; other solutions of the same model give {other_values}."
"""One sentence per value differing in more than one other solution: the reported value, then the others."""
SECOND_SEARCH_VALUE = ("{name} is {first_value} in the reported solution and {second_value} in a second search of the "
                       "same model that fits about as well (BIC {difference} higher).")
SECOND_SEARCH_BETTER = ("{name} is {first_value} in the reported solution and {second_value} in a second search of the "
                        "same model that fits better (BIC {difference} lower).")
"""A value the second search of the reported composition places elsewhere (``gisaxs_choice.second_search_values``):
that search's solution is not in the table, so the sentence names it."""
VALUES_UNDECIDED = "The curve does not decide between these values."
VALUES_HINT = "In Fitting, refine from each start and compare the fitted curves and parameter values."
RADIUS_OPEN = ("{names}: not determined by this cut alone. At this q_z·R, fits with another particle shape or "
               "composition often place the radius elsewhere.")
"""A radius flagged ``qzR_cov`` without a stated error (``gisaxs_choice.open_radii``): a point to check, with the shape."""
YONEDA_CUT = "at the Yoneda band, αf = {alpha}° ({where})"
ABOVE_ANY_CUT = "at the brightest row beside the specular rod, αf = {alpha}° ({where}): no Yoneda band"
ABOVE_ANY = ("The brightest row beside the specular rod is at αf = {alpha}°, above the critical angle of any material "
             "({limit}° at most at this wavelength): it is no Yoneda band, so the horizontal cut is not at the band.")
ABOVE_ANY_HINT = ("Check the beam centre in Analyze ▸ Geometry (y counts from the top edge of the image as shown) and "
                  "αi. To cut at the band yourself, drag the yellow band on the image to a bright diffuse row between "
                  "the horizon and αf = {limit}°.")
REFLECTED_HINT = ("The brightest row is the reflected beam: the specular spot found on the frame agrees with αi and "
                  "the beam centre, and at this αi it outshines the band. To cut at the band, drag the yellow band on "
                  "the image down to a bright diffuse row between the horizon and αf = {limit}°.")
"""``ABOVE_ANY_HINT`` when the brightest row is the reflected beam at the αi in use (``yoneda_reflected_beam``)."""
YONEDA_WHY = "the diffuse maximum just above the sample horizon, where the in-plane structure is strongest"
TWO_BANDS_CUT = "at the brighter of two Yoneda bands, αf = {alpha}° ({where}); the other at αf = {other}°"
TWO_BANDS_WHY = ("two layers of different electron density, such as a film and its substrate, or, below the brighter "
                 "band, an interference maximum of particles on the substrate (tall ones, as the four paths of the DWBA "
                 "give): structures inside a film scatter most at the film's band (Analyze ▸ Cuts: Cut at the other "
                 "band)")
ORDERED = "ordered structure"
"""The decision about the structure the maxima of the cut are consistent with (the report's key)."""
ORDERED_WHY = f"the side maxima of I(qy) stand at the ratios of one lattice's reflections; {IN_PLANE}"
RINGS_ASSUMED = ("the rings are read at αc = {critical}°, the middle of the cut's band; the film's own αc changes "
                 "d{index} by {shift} nm per 0.01°")
RINGS_ASSUMED_SET = ("the maxima index no lattice at the film's αc of {set}°: the rings are read at αc = {critical}°, "
                     "the middle of the cut's band; the film's own αc changes d{index} by {shift} nm per 0.01°")
RINGS_ASSUMED_SET_HINT = ("Check the film's critical angle in Analyze (Mask & corrections ▸ Corrections ▸ Refraction "
                          "in the film, αc): its material, density and the X-ray energy.")
RINGS_ASSUMED_HINT = ("Give the film's critical angle in Analyze (Mask & corrections ▸ Corrections ▸ Refraction in the "
                      "film, αc): Results then read the rings at it.")
RINGS_WHY = ("no rod continues above the rings through the cut's maximum, and its maxima stand at the ratios of one "
             "lattice's reflections in |q| = (q_y² + q′_z²)^½: domains of every orientation, whose spacings are 2π/|q| "
             "(Physics and Methods 8.4)")
SPACING = "length scale"
ROD_RING = "rod or ring"
ROD_RING_WHY = ("a rod keeps its q_y up the frame (an arrangement in the plane of the film: length 2π/q_y); a ring "
                "keeps |q| (every orientation: length 2π/|q|); the rod is looked for above every ring through the "
                "maximum (Physics and Methods 8.4)")
"""The decision about 2π/q* (the report's key)."""
UNCORRELATED_D_NM = 250.0
"""D beyond this: no correlation peak in a GISAXS q range (a structure factor that is flat there)."""
SAME_D = 0.15
"""A fitted D within 15 % of 2π/q* is named in the model question (a coincidence of lengths, not a proof)."""


def _distance(solution: dict) -> Optional[float]:
    components = solution.get("components") or []
    return float(components[0]["D"]) if components and components[0].get("D") is not None else None


def _solution_text(solution: dict, solutions=(), fit: Optional[dict] = None) -> str:
    """Formatted once, from the fit record (the tool's answer is rounded to 4 significant digits: 48.3484 → 48.35,
    which ``.3g`` then made 48.4 while the table said 48.3). D only for a solution with a paracrystal."""
    said = chance(solution, solutions)
    return (f"{solution['model']}: {sizes(solution, solutions=solutions, fit=fit)}, "
            f"χ²ᵣ = {gisaxs_chi2(solution['chi2'])}" + (f", {said}" if said else ""))


def _interval_text(solution: dict, solutions=(), fit: Optional[dict] = None) -> str:
    """``_interval_parts`` joined."""
    return ", ".join(text for text, _bracketed in _interval_parts(solution, solutions, fit))


def _interval_parts(solution: dict, solutions=(), fit: Optional[dict] = None) -> list[tuple[str, bool]]:
    """The refined R, h and D of every component with their 68 % intervals, named as everywhere else
    (``R (1) 3.06 [3.02, 3.23] nm, D (1) 49.4 [37.8, 65.0] nm``; one population: ``R 9.44 [9.12, 9.68] nm``; "" when
    the fit gave no interval). A value the curve does not determine is left out — one a second search places
    elsewhere, a radius ``undetermined_radii`` names and the D of those particles: Needs attention and the answer card
    say them, not determined first. A radius of ``stated_radii`` is said with the error the run states, not its
    interval (``(text, False)``; an interval is ``(text, True)``)."""
    many = len(solution.get("components") or ()) > 1
    elsewhere = undetermined_values(solution, list(solutions or ()) or [solution], fit)
    stated = stated_radii(solution, list(solutions or ()) or [solution], fit)
    parts = []
    for number, component in enumerate(solution.get("components") or ()):
        for key in INTERVAL_KEYS:
            if (key, number) in elsewhere:
                continue
            if key == "R" and number in stated:  # the error such radii have, as the card says it
                parts.append((f"{fit_names.display_name(f'R_{number + 1}', many)} "
                              + stated_text(solution, number, stated[number]), False))
                continue
            found = interval(solution, key, number) if component.get(key) is not None else None
            if found is not None:
                best = component_estimate(solution, key, number)  # an interval always holds its refined value (rounding apart)
                parts.append((f"{fit_names.display_name(f'{key}_{number + 1}', many)} "
                              + fit_names.interval_text(best, min(found[0], best), max(found[1], best), "nm"), True))
    return parts


SYMMETRY_FAR = (
    "The calibration does not match this frame: the symmetry axis of the horizontal cut is at x {x} px, {shift} px "
    "from the calibrated beam centre. A calibration of this measurement is off by a few pixels at most, so the "
    "refined centre was not applied and every qy is that of the calibrated centre."
)
SYMMETRY_FAR_DECISION = ("the symmetry axis found (x {x} px) is {shift} px away, more than a calibration of this "
                         "measurement can be off: not applied")
SYMMETRY_FAR_HINT = ("Give the calibration of this measurement (--calibration); if it is the right one, check the "
                     "horizontal cut: its halves should mirror each other about the beam.")
SYMMETRY_FAILED = ("The symmetry axis of the horizontal cut could not be found ({reason}): the beam-centre column is "
                   "the calibration's, not checked against the frame.")
SYMMETRY_FAILED_HINT = ("Check that the calibration belongs to this frame and that the cut has measured pixels on "
                        "both sides of the beam.")
SYMMETRY_SHIFT = ("The symmetry axis is {shift} px from the calibrated centre: check the calibration or the sample "
                  "alignment.")
SYMMETRY_SHIFT_HINT = "Look at the horizontal cut: its halves should mirror each other."
SYMMETRY_WHY = "the horizontal cut must be symmetric about qy = 0; the direct beam itself is hidden by the beam stop"


class GisaxsProcedureMixin:
    """Needs ``catalog``, ``options``, ``progress``, ``_call``, ``_decide``, ``_attention`` and ``_incidence`` (the αi
    given or noted, ``None`` when none was: ``StandardPipeline``)."""

    def _analyse_gisaxs(self) -> None:
        results = self.catalog.results
        symmetry = self._call("refine_beam_center_symmetry", {"max_shift_px": MAX_SYMMETRY_SHIFT_PX})
        if symmetry is not None:
            # The tool's answer is rounded to 4 significant digits (597.263 → 597.3): the decision states the
            # centre applied, from the record the tool kept at full precision.
            symmetry = {**symmetry, **(results.gisaxs.get("symmetry") or {})}
            shift = float(symmetry.get("shift_px", 0.0))
            if symmetry.get("not_applied"):
                self._decide("beam centre", f"kept at x {symmetry['initial_x_px']:.2f} px", SYMMETRY_FAR_DECISION.format(
                    x=f"{symmetry['x_px']:.2f}", shift=f"{shift:+.0f}"))
                self._attention("calibration", SYMMETRY_FAR.format(shift=f"{shift:+.0f}", x=f"{symmetry['x_px']:.2f}"),
                                "calibration", SYMMETRY_FAR_HINT)
            else:
                self._decide(
                    "beam centre", f"x {symmetry['initial_x_px']:.2f} → {symmetry['x_px']:.2f} px ({shift:+.2f} px)"
                    if symmetry.get("changed") else "already on the symmetry axis", SYMMETRY_WHY)
            if abs(shift) > 20 and not symmetry.get("not_applied"):
                self._attention("beam centre", SYMMETRY_SHIFT.format(shift=f"{shift:+.0f}"), None, SYMMETRY_SHIFT_HINT)
        else:  # never plain OK on a centre nobody could check
            self._attention("beam centre", SYMMETRY_FAILED.format(reason=self._run.steps[-1]["summary"]), None,
                            SYMMETRY_FAILED_HINT)
        # The angle record belongs to the final calibrated beam centre, including any x refinement.
        choose_frame_angles(self)
        status = results.status or {}
        self._decide(**refraction_decision(status.get("geometry"), "gisaxs", given=self._incidence is not None,
                                          incidence_measurement=status.get("incidence_measurement")))
        self._decide(**uncertainty_decision(status.get("error_model"), "gisaxs", corrections=status.get("corrections")))
        flat = flat_field_decision(status)
        if flat is not None:
            self._decide(**flat)
        self._horizontal_cut(status.get("gisaxs") or {})
        halves = self._call("choose_halves")
        if halves is not None:
            self._call("set_halves", {"side": halves["recommended"]})
            self._decide("halves", halves["recommended"], halves["reason"])
        ordered = self._spacing()
        if ordered and not getattr(self.options, "particle_shape", None):
            self._decide("fit", "not run", RINGS_NO_FIT if ordered == "rings" else ORDERED_NO_FIT)
        elif self.options.fit and self.catalog.fitter is not None:
            self._fit()
        elif self.catalog.fitter is None:
            self._decide("fit", "not run here", "no fitter in this session: Send to Fitting fits the prepared curve")
        self._uncertainties_without_fit(status)

    def _uncertainties_without_fit(self, status: dict) -> None:
        """No model fitted, so no R, h or D: the ± the run reports are those of the numbers read without a model."""
        if ((self.catalog.results.gisaxs or {}).get("fit") or {}).get("solutions"):
            return
        said = uncertainty_decision(status.get("error_model"), "gisaxs_no_fit", corrections=status.get("corrections"))
        for item in self._run.decisions:
            if item["what"] == "uncertainties":
                item.update(said)

    def _horizontal_cut(self, cuts: dict) -> None:
        source = cuts.get("horizontal_source")
        # The rows the cut uses, both ends included (as Analyze's Cuts card says them).
        where = cut_locations(cuts, self.catalog.results.status)[0]
        other = cuts.get("yoneda_second_band_alpha_f_deg")
        if source == "yoneda" and cuts.get("yoneda_above_any"):  # (a beam centre or αi that is off, as a rule)
            alpha = f"{cuts.get('yoneda_alpha_f_deg'):.3f}"
            self._decide("horizontal cut", ABOVE_ANY_CUT.format(alpha=alpha, where=where), "")
            self._attention("Yoneda band", ABOVE_ANY.format(alpha=alpha, limit=f"{cuts['yoneda_above_any']:.2g}"),
                            None, (REFLECTED_HINT if cuts.get("yoneda_reflected_beam") else ABOVE_ANY_HINT).format(
                                limit=f"{cuts['yoneda_above_any']:.2g}"))
        elif source == "yoneda" and other is not None:  # a film and its substrate: the brighter band is cut
            self._decide(
                "horizontal cut", TWO_BANDS_CUT.format(alpha=f"{cuts.get('yoneda_alpha_f_deg'):.3f}", where=where,
                                                       other=f"{other:.3f}"),
                TWO_BANDS_WHY,
            )
        elif source == "yoneda":
            self._decide("horizontal cut", YONEDA_CUT.format(alpha=f"{cuts.get('yoneda_alpha_f_deg'):.3f}", where=where),
                         YONEDA_WHY)
        elif source == "horizon":
            self._attention(
                "Yoneda band",
                "No Yoneda band was found above the horizon; the horizontal cut sits just above it.",
                "incidence_deg",
                "Check αi (the horizon moves with it), or drag the yellow band on the image to the Yoneda row.",
            )
        elif source == "series":
            self._decide("horizontal cut", f"cut of the series ({where})", "the cut of one frame, held for every frame")
        else:
            self._decide("horizontal cut", f"set by hand ({where})", "kept as chosen")

    def _spacing(self):
        """The length scale of the cut, and the ordered structure its maxima are consistent with: True when one is
        (``"rings"`` when they index rings in |q|), else False."""
        found = self._call("in_plane_spacing")
        if found is None:
            return False
        rise = found.get("rise_to_end")
        # (the record, not the tool's answer: that is rounded to four digits, which a ± would pad with zeros)
        catalog = getattr(self, "catalog", None)  # (a stand-in without the record reads the tool's answer)
        spacing = (catalog.results.gisaxs.get("spacing") if catalog is not None else None) or found.get("spacing")
        ordered = found.get("structure")
        rings = bool((ordered or {}).get("rings"))
        if spacing is None and rise:
            self._decide(SPACING, f"2π/q* ≤ {rise['bound_nm']:.3g} nm (peak beyond the end of the cut)",
                         f"{RISE_REASON} (from |qy| = {rise['from_q']:.4g} to {rise['end_q']:.4g} Å⁻¹)")
        elif spacing is None:
            self._decide(
                SPACING, "no side maximum",
                "I(qy) has no side maximum or change of slope away from qy = 0 above the noise: the cut gives no "
                "model-free length scale 2π/q* in the q range (see the model fit)",
            )
        elif spacing["kind"] in ("maximum", "broad_maximum"):  # the decision says where; the reason what it is, once
            where = "the peak" if spacing["kind"] == "maximum" else "a broad peak"
            self._decide(
                SPACING, f"2π/q* = {spacing_number(spacing)} nm at {where} of the cut (|qy| = {spacing['q']:.4g} Å⁻¹)",
                RINGS_LENGTH if rings else ORDERED_LENGTH if ordered else LENGTH_SCALE,
            )
        else:
            self._decide(
                SPACING, f"2π/q* = {spacing['distance_nm']:.3g} nm at a shoulder of the cut (|qy| = {spacing['q']:.4g} "
                "Å⁻¹), no resolved peak",
                f"{LENGTH_SCALE}; a form factor or the beam tail makes a shoulder too",
            )
        if ordered:
            self._decide(ORDERED, ordered["text"], RINGS_WHY if rings else ORDERED_WHY)
        if rings and ordered.get("tentative"):
            first = SUBSCRIPTS.get(str(ordered.get("first_reflection")), str(ordered.get("first_reflection")))
            values = {"critical": f"{float(ordered['critical_deg']):.3g}", "index": first,
                      "shift": f"{float(ordered['d1_shift_per_0.01deg_critical_nm']):+.2g}"}
            if ordered.get("critical_set_deg") is not None:
                self._attention("film critical angle", RINGS_ASSUMED_SET.format(
                    set=f"{float(ordered['critical_set_deg']):.3g}", **values), None, RINGS_ASSUMED_SET_HINT)
            else:
                self._attention("film critical angle", RINGS_ASSUMED.format(**values), None, RINGS_ASSUMED_HINT)
        said = rod_ring_text(found.get("rod_ring"))
        if said is not None:
            self._decide(ROD_RING, fill(*said), ROD_RING_WHY)
        return "rings" if rings else bool(ordered)

    def _fit(self) -> None:
        # The time grows with the points and the compositions tried (``pipeline_progress.FIT_TAKES``): no one figure.
        self.progress("fit_horizontal_cut: predicting the particles of I(qy) (some seconds to a few minutes)…")
        options = getattr(self, "options", None)
        substrate = getattr(options, "substrate", None)
        source = SUBSTRATE_GIVEN if substrate is not None else ""
        try:
            if substrate is None:
                substrate = substrate_from_notes(getattr(options, "notes", ""))
                source = SUBSTRATE_IN_NOTES if substrate is not None else SUBSTRATE_IN_FILE
            if substrate is not None:
                substrate = substrate_record(substrate)
        except ValueError as exc:
            self._attention("substrate", str(exc), "--substrate", "Give one material or a complete optical description.")
            return
        listener = given = getattr(self.catalog, "fit_progress", None)
        if listener is None:  # the command line: one line as each stage of the fit begins
            begun = set()

            def listener(info: dict) -> None:
                stage = info.get("stage")
                if stage in FIT_STAGES and stage not in begun:
                    begun.add(stage)
                    text = fit_stage_text(info)
                    self.progress(f"fit_horizontal_cut: {text[:1].lower()}{text[1:]}")

        shape = getattr(options, "particle_shape", None)
        arguments = {**({"substrate": substrate} if substrate is not None else {}), **({"shape": shape} if shape else {})}
        self.catalog.fit_progress = listener
        try:
            outcome = self._call("fit_horizontal_cut", arguments) if arguments else self._call("fit_horizontal_cut")
        finally:
            self.catalog.fit_progress = given
        if outcome is None:
            return
        # The fit as the tool kept it, at full precision: every number below is formatted once from it.
        fit = self.catalog.results.gisaxs.get("fit") or {}
        solutions = fit.get("solutions") or []
        if not solutions:
            return
        if fit.get("substrate_metadata_warning"):
            self._decide("substrate", "file optics unused", fit["substrate_metadata_warning"])
        if fit.get("shape"):
            self._decide("particle shape", SHAPE_GIVEN.format(shape=PARTICLE_SHAPES[fit["shape"]]), SHAPE_GIVEN_WHY)
        self._substrate_source = source
        if fit.get("substrate_level") == 4:
            self._decide("substrate", source, SUBSTRATE_WHY if _reflected(chosen(fit)[1]) else SUBSTRATE_UNUSED_WHY)
            self._decide("model fit", "at the fourth level", fit["sphere_model"])
        elif fit.get("substrate_level") == 3:
            self._decide("model fit", "at the third level",
                         f"Born term at the cut's q_z = {fit['cut_qz']['q_z_inv_nm']:.4g} nm⁻¹; spheres also on the "
                         f"exit-reflected path at k_i − k_f = {fit['cut_qz']['q_z_minus_inv_nm']:.4g} nm⁻¹ with a free r")
        elif fit.get("substrate_level") == 2:
            self._decide("model fit", "at the second level",
                         f"Born term at the cut's q_z = {fit['cut_qz']['q_z_inv_nm']:.4g} nm⁻¹")
        elif fit.get("substrate_level") == 1:
            self._decide("model fit", "at the first level (q_z = 0)", "the angles of the cut are not known")
        _index, best = chosen(fit)
        over = fit_names.points_text(best.get("points") or fit.get("fitted_points"))
        by_errors = fit_names.weight_key(best) == "bic_weight"
        reason = BIC_DECISION if by_errors else PREDICTED
        overlap, differences = compare_same_model(solutions, best)
        decision = _solution_text(best, solutions, fit)
        if overlap > 1:
            decision += ". " + OVERLAP.format(n=overlap)
        self._decide("fit", decision, reason.format(curve=fit.get("curve"), points=f" ({over})" if over else ""))
        if any(component.get("type") == "vertical_cylinder" and "h" not in component
               for component in best.get("components") or ()):  # what the person most likely asks next
            self._decide("height", HEIGHT_NOT_SEEN, HEIGHT_NOT_SEEN_WHY)
        parts = _interval_parts(best, solutions, fit)
        failed = no_measurement(best)
        if parts and failed:
            self._decide("fit intervals", POOR_INTERVALS.format(limit=f"{POOR_CHI2:g}") if failed == "poor"
                         else UNCONVERGED_INTERVALS, "the fit's χ²ᵣ" if failed == "poor" else "the fit's convergence")
        elif parts:  # the refined values with their intervals; from the errors when the sampling did not converge
            ranges = ", ".join(text for text, _bracketed in parts)
            template = ((INTERVALS_BIC if by_errors else INTERVALS) if any(bracketed for _text, bracketed in parts)
                        else "{values}")  # (a stated error alone: no brackets to explain)
            self._decide("fit intervals", template.format(values=ranges),
                         "reported by the fit" if by_errors else INTERVALS_WHY)
        for template, values in fit_names.diagnostic_lines(best.get("diagnostics") or {}, best.get("ess")):
            self._decide("fit", template.format(**values), "reported by the fit")
        settled = set(fit_names.sentences([flag for flag in best.get("flags") or () if flag.startswith("cyl_sphere:")],
                                          len(best.get("components") or ()) > 1)) if fit.get("shape") else set()
        for warning in best.get("warnings") or ():  # (a doubt the shape given settles says so)
            self._decide("fit caveat", warning, SPHERE_SETTLED_WHY if warning in settled else "reported by the fit")
        if best.get("more_warnings"):  # one line for the values that are not the particles'
            self._decide("fit caveat", MORE_CAVEATS.format(notes="; ".join(best["more_warnings"])), MORE_CAVEATS_WHY)
        if bounds_text(best):
            self._decide("fit caveat", bounds_text(best), "a value on the edge of its range is not determined by the curve")
        zeros = zero_terms(best)  # linear terms at their non-negativity limit: said, not counted as a bound
        if zeros:
            self._decide("fit caveat", AT_ZERO.format(names=" and ".join(zeros)),
                         AT_ZERO_WHY + (BEAM_TAIL_OFF if LINEAR_TERMS[-1][1] in zeros else ""))
        distance = _distance(best)
        if distance is not None and distance >= UNCORRELATED_D_NM:
            self._decide(
                "fit caveat", f"D = {component_number(best, 'D', 0)} nm: this solution has no interparticle correlation in the q range",
                "a structure factor that is flat here; D itself is not determined by the curve",
            )
        shape = fit.get("shape")
        ask = None if shape else SHAPE_OPTION  # what a person can answer that the cut cannot
        others = rivals(solutions, best)
        if others:
            self._model_question([best, *others], solutions, shape)
        spacing = self.catalog.results.gisaxs.get("spacing")
        if (spacing and spacing.get("kind") in ("maximum", "broad_maximum") and not others and _distance(best) is None
                and best.get("converged", True) and not poor_fit(best)):  # the fit answers "check it with a model fit"
            spacing["reading"] = FORM_FACTOR
            self._decide(SPACING, FORM_FACTOR_PEAK.format(d=spacing_number(spacing)),
                         FORM_FACTOR_PEAK_WHY.format(model=best["model"], chi2=gisaxs_chi2(best["chi2"])))
        searched = second_search_values(best)
        if differences or searched:
            grouped: dict[str, tuple[str, list[str]]] = {}
            for name, first, second in differences:  # one sentence per value, however many solutions differ
                grouped.setdefault(name, (first, []))[1].append(second)
            details = [DIFFERENT_VALUES.format(name=name, first_value=first, second_value=others[0]) if len(others) == 1
                       else SEVERAL_VALUES.format(name=name, first_value=first, other_values=", ".join(others))
                       for name, (first, others) in grouped.items()]
            count = max(len(best.get("components") or ()), 1)
            for key, index, value, difference in searched:  # (that search's solutions are not in the table)
                template = SECOND_SEARCH_BETTER if difference < 0 else SECOND_SEARCH_VALUE
                shown = float(component_estimate(best, key, index))  # (its narrow interval would mislead here)
                details.append(template.format(
                    name=fit_names.display_name(f"{key}_{index + 1}", count > 1),
                    first_value=f"{plain_digits(format_number(shown, digits=3))} nm",
                    second_value=f"{plain_digits(format_number(value, digits=3))} nm",
                    difference=f"{abs(difference):.1f}"))
            self._attention("values", " ".join([*details, VALUES_UNDECIDED]), ask, VALUES_HINT if shape else SHAPE_HINT)
        if bounds_text(best, particles=True):  # those of the background, beam tail and resolution: in the decisions
            broad = any(item.get("parameter") == "sigma_R" and item.get("bound") == "upper"
                        for item in best.get("at_bounds") or ())
            self._attention("fit", AT_BOUND.format(model=best["model"], bounds=bounds_text(best, particles=True)), None,
                            BROAD_SIZES_HINT if broad else AT_BOUND_HINT)
        if not best.get("converged", True):
            self._attention(
                "fit", "The best fit did not converge.", None,
                "Open the curve in Fitting (Send to Fitting) and refine it with a chosen model.",
            )
        caveat = interface_caveat(best, fit.get("cut_qz"))
        if caveat:  # fitted at q_z = 0 while q_z·R of the cut is beyond what that treatment holds for
            self._attention("fit", caveat, None, QZ_R_HINT)
        grazing = [flag for flag in best.get("flags") or () if flag.split(":", 1)[0] in fit_names.GRAZING_FLAGS
                   and not flag.startswith("qzR:")]
        many = len(best.get("components") or ()) > 1
        for kind in dict.fromkeys(flag.split(":", 1)[0] for flag in grazing):
            for note in fit_names.sentences([flag for flag in grazing if flag.startswith(kind + ":")], many):
                if kind == "qzR_cov" and open_radii(best, fit):  # its row reads "not determined": what settles it
                    self._attention("values", RADIUS_OPEN.format(names=" and ".join(open_radii(best, fit))), ask,
                                    QZ_R_HINT if shape else SHAPE_HINT)  # given a shape: below level 3, which settles it
                elif kind == "qzR_cov":  # the row of the population says it, with the error of such radii
                    self._decide("fit caveat", note, INTERVAL_CAVEAT_WHY)
                elif kind == "cyl_sphere" and shape:  # the person's answer: a decision (the warnings above), not a question
                    if note not in settled:
                        self._decide("fit caveat", note, SPHERE_SETTLED_WHY)
                elif kind == "cyl_sphere":
                    self._attention("fit", note, ask, SHAPE_HINT)
                else:
                    self._attention("fit", note, None, "")
        verdict = misfit(best)  # converged, but not describing the curve: as Fitting's Results says it
        percent = best.get("misfit_percent")
        percent = percent if isinstance(percent, (int, float)) and math.isfinite(percent) and percent > 0 else None
        hint = (POOR_SUBSTRATE_HINTS.get(getattr(self, "_substrate_source", ""), POOR_SUBSTRATE_HINTS[SUBSTRATE_GIVEN])
                if fit.get("substrate_level") == 4 and _reflected(best) else POOR_FIT_HINT)
        if verdict == "poor":
            self._attention("fit", POOR_FIT.format(model=best["model"], chi2=gisaxs_chi2(best["chi2"]), limit=f"{POOR_CHI2:g}"),
                            None, hint)
        elif verdict == "systematic":
            said = (SYSTEMATIC_SIZE.format(model=best["model"], percent=f"{percent:.2g}") if percent
                    else SYSTEMATIC_MISFIT.format(model=best["model"]))
            self._attention("fit", said, None, hint)
        elif verdict == "precise" and percent:
            self._decide("fit caveat", PRECISE_FIT.format(chi2=gisaxs_chi2(best["chi2"]), percent=f"{percent:.2g}"),
                         PRECISE_WHY.format(limit=f"{100 * PRECISE_SHARE:g}"))

    def _model_question(self, probable: list[dict], solutions: list[dict], shape: Optional[str] = None) -> None:
        """Name the competing compositions and keep the spacing comparison tied to their representative fits."""
        spacing = self.catalog.results.gisaxs.get("spacing")
        fit = self.catalog.results.gisaxs.get("fit")
        agree = [
            item for item in probable
            if spacing and _distance(item) and abs(_distance(item) - spacing["distance_nm"]) <= SAME_D * spacing["distance_nm"]
        ]
        hint = ""
        if agree:
            hint += (f"Solutions whose D is within {SAME_D:.0%} of 2π/q* of the cut: "
                     + "; ".join(_solution_text(item, solutions, fit) for item in agree)
                     + " (2π/q* is a length scale, not necessarily the particle spacing). ")
        listed = ", ".join(f"{item['model']} ({weight_text(model_probability(item))})" for item in probable)
        template = BIC_RIVALS if fit_names.weight_key(probable[0]) == "bic_weight" else PROBABLE
        said = template.format(models=listed)
        spread = model_spread(solutions, probable[0])
        if spread:
            said += " " + MODEL_SPREAD.format(low=f"{spread['low']:.3g}", high=f"{spread['high']:.3g}",
                                              models=spread["models"], percent=f"{100 * spread['weight']:.0f}")
        self._attention("model", said, None if shape else SHAPE_OPTION,
                        hint + (PARACRYSTAL_HINT if shape else SHAPE_HINT))

    def _gisaxs_report(self) -> Optional[dict]:
        results = self.catalog.results
        status = results.status or {}
        if not results.gisaxs and status.get("measurement") != "gisaxs":
            return None
        halves = results.gisaxs.get("halves")
        return {
            "cuts": status.get("gisaxs"),
            "symmetry": results.gisaxs.get("symmetry"),
            "horizontal_export": {"axis": "signed_qy", "unit": "1/A", "averaged_halves": False},
            "halves": None if halves is None else {
                "side": halves.side, "fit_side": halves.fit_side, "reason": halves.reason,
                "coverage": halves.coverage, "reach": halves.reach, "mismatch": halves.mismatch,
            },
            "spacing": results.gisaxs.get("spacing"),
            "rise_to_end": results.gisaxs.get("rise_to_end"),
            "structure": results.gisaxs.get("structure"),
            "rod_ring": results.gisaxs.get("rod_ring"),
            "fit": results.gisaxs.get("fit"),
            "curves": [item for item in status.get("curves") or () if item.get("key") in ("horizontal", "vertical")],
        }


__all__ = ["AT_BOUND", "AT_ZERO", "GisaxsProcedureMixin", "MODEL_SPREAD", "POOR_FIT", "POOR_FIT_HINT",
    "POOR_SUBSTRATE_HINTS",
    "PRECISE_FIT", "PRECISE_WHY", "SYSTEMATIC_MISFIT", "SYSTEMATIC_SIZE", "PROBABLE", "TWO_BANDS_CUT",
    "TWO_BANDS_WHY", "YONEDA_CUT", "YONEDA_WHY", "ABOVE_ANY", "ABOVE_ANY_CUT", "ABOVE_ANY_HINT", "REFLECTED_HINT",
    "SYMMETRY_FAILED",
    "SYMMETRY_FAILED_HINT", "SYMMETRY_FAR", "SYMMETRY_FAR_DECISION", "SYMMETRY_FAR_HINT", "SYMMETRY_SHIFT",
    "SYMMETRY_SHIFT_HINT", "SYMMETRY_WHY"]
