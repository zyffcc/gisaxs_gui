"""A Methods and a Results paragraph from a fit of one curve (Fitting ▸ Results ▸ Copy Methods Text; Physics and
Methods 9.8, 9.16).

Built like Analyze's paragraph (``shared/methods_text``): English templates (``Phrase``) with their values, in a
fixed order, so the same fit gives the same text; a translator (the window's ``tr``) turns each template into another
language (``zh_methods.py``). Only what the model and the fit hold is said. A value the curve does not determine
begins with "not determined" and has no number in front; a value held fixed is said to be held, with its value; the
errors are said to be 1σ from the covariance matrix scaled by χ²ᵣ; a limit from the χ² profile of the same fit is said
as a limit, with its confidence. File names and folders are never written.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

from src.gimap.shared.methods_text import SENTENCES, Listing, Phrase, render
from src.gimap.shared.numbers import format_number
from src.gimap.shared.version import REPOSITORY_URL, SOFTWARE

from ..domain import fit_links
from ..domain.beam_tail import undetermined
from ..domain.cut_model.film import clipped_share
from ..domain.fit_edges import bound_side
from ..domain.fit_engine import log_rmse
from ..domain.fit_model import grazing, has_reflected_paths, parameter_info, reflected_paths
from ..domain.fit_profile import ONE_SIDED_95
from ..domain.substrates import MATERIALS
from ..domain.vertical_cut import VerticalCut
from .fit_quality import MISFITS, POOR_CHI2, POOR_FIT, PRECISE_DATA, SYSTEMATIC_FIT, caution, precise_data
from .fit_uncertainty import describe_links, disordered_distances, island_heights, rod_lengths

FITTED = "The curve ({points} points, |q| = {low}–{high} nm⁻¹) was fitted with {software} ({url})."
FITTED_HALVES = "The curve ({points} points, |q| = {low}–{high} nm⁻¹; {halves}) was fitted with {software} ({url})."
FITTED_VERTICAL = ("The vertical cut at q_y = {q_parallel} nm⁻¹ ({points} points, q_z = {low}–{high} nm⁻¹) was fitted "
                   "with {software} ({url}).")
HALVES = {"mean": "the mean of the cut's two halves", "both": "both halves of the cut on |q|",
          "positive": "the q > 0 half of the cut", "negative": "the q < 0 half of the cut"}
LEFT_OUT, LEFT_OUT_ONE = "{n} points were left out by hand.", "One point was left out by hand."

MODELLED = "The intensity was modelled as {components}, plus {terms}."
MODELLED_ALONE = "The intensity was modelled as {components}."
COMPONENT = "{family} with {sizes} (independent particles)"
SIZES_AND_LENGTHS = "{sizes} and a Gaussian number distribution of lengths"
COMPONENT_ORDERED = "{family} with {sizes} and {interference} in the {coupling}"
FAMILY_WORDS = {"sphere": "spheres", "cylinder": "randomly oriented cylinders",
                "vertical_cylinder": "cylinders standing upright on the substrate",
                "core_shell_sphere": "core–shell spheres", "hemispheroid": "hemispheroidal islands on the substrate",
                "lying_cylinder": "cylinders lying flat on the substrate in random in-plane directions"}
SIZE_WORDS = {"gaussian": "a Gaussian number distribution of radii",
              "lognormal_median": "a log-normal number distribution of radii (R its median)",
              "lognormal": "a log-normal number distribution of radii (R its mean)",
              "schulz": "a Schulz (Gamma) number distribution of radii",
              "intensity_gauss": "a Gaussian intensity-weighted distribution of radii",
              "number_gauss": "a tabulated Gaussian number distribution of radii"}
INTERFERENCE_WORDS = {"paracrystal": "a one-dimensional paracrystal structure factor",
                      "hex2d": "a two-dimensional hexagonal paracrystal structure factor",
                      "hard_sphere": "a hard-sphere (Percus–Yevick) structure factor"}
COUPLING_WORDS = {"lma": "local monodisperse approximation", "da": "decoupling approximation"}
BACKGROUND_TERM = "a constant background"
TAIL_TERM = "an empirical beam tail A/(1 + (|q|/w)^ν)"
DIFFUSE_TERM = "the diffuse scattering of a rough interface"
DIFFUSE_DEBYE = "a diffuse term of the Debye–Bueche form (1 + q²ξ²)⁻²"
"""The diffuse term with its Hurst exponent held at 1: the form of a random two-phase structure (Debye–Anderson–
Brumberger), named by its form, not by what it is taken for."""

EIA = "The particle terms were evaluated at q_z = 0 (effective-interface approximation)."
BORN = ("The particle terms were evaluated at the q_z of the cut in the Born approximation (αi = {alpha_i}°, "
        "αf = {alpha_f}°, λ = {wavelength} nm).")
TWO_PATH = ("The particle terms include the direct and the substrate-reflected exit beam (αi = {alpha_i}°, "
            "αf = {alpha_f}°, λ = {wavelength} nm, reflection coefficient |r| = {reflection}, arg r = {phase} rad).")
NO_REFLECTED_PATH = "The substrate and the reflection coefficient do not change the fitted curve: {reasons}."
SOME_WITHOUT_PATH = "For some particle terms the substrate does not change the curve: {reasons}."
NO_PATH_WORDS = {
    "vertical_cylinder": ("the form factor of cylinders standing upright separates into a q_y and a q_z factor, so "
                          "every scattering path has the same q_y dependence along a horizontal cut and changes only "
                          "the scale"),
    "cylinder": ("randomly oriented cylinders are averaged over their orientations at one q_z for the whole cut, "
                 "without the reflected paths"),
    "core_shell_sphere": "core–shell spheres are evaluated at q_z = 0, without the reflected paths"}
"""Why the substrate does not change the curve of a component (``has_reflected_paths`` false), said in the Methods."""
DWBA = ("The particle terms were calculated in the four-term distorted-wave Born approximation (DWBA) on {substrate} "
        "(αi = {alpha_i}°, αf = {alpha_f}°, λ = {wavelength} nm).")
DWBA_YONEDA = ("The particle terms were calculated in the four-term distorted-wave Born approximation (DWBA) on "
               "{substrate} (αi = {alpha_i}°, αf at the substrate's critical angle, λ = {wavelength} nm).")
VERTICAL = ("The vertical cut was calculated in the distorted-wave Born approximation on {substrate} "
            "(αi = {alpha_i}°, λ = {wavelength} nm).")
THE_SUBSTRATE = "the substrate"
TOP_SURFACE = "the top surface of {substrate}"
"""Where particles on a coated substrate lie, in the DWBA sentence (inside its top layer: ``FILM_SPREAD`` …)."""
FILM_SPREAD = ("The particles lie inside the top layer ({thickness} nm thick, δ = {delta}, β = {beta}) on "
               "{substrate}, their centres spread evenly through its depth. The particle terms were calculated in "
               "the distorted-wave Born approximation with the four waves of the field inside the layer and averaged "
               "over the depth of the centres (αi = {alpha_i}°, αf = {alpha_f}°, λ = {wavelength} nm).")
FILM_DEPTH = ("The particles lie inside the top layer ({thickness} nm thick, δ = {delta}, β = {beta}) on "
              "{substrate}, their centres at a depth of {depth} nm. The particle terms were calculated in the "
              "distorted-wave Born approximation with the four waves of the field inside the layer (αi = {alpha_i}°, "
              "αf = {alpha_f}°, λ = {wavelength} nm).")
FILM_THICK_SPREAD = ("The particles lie inside a layer thicker than the beam reaches (δ = {delta}, β = {beta}), their "
                     "centres spread through its depth. The particle terms were calculated in the distorted-wave Born "
                     "approximation with the waves transmitted into the layer, averaged over the depth with their "
                     "absorption (αi = {alpha_i}°, αf = {alpha_f}°, λ = {wavelength} nm).")
FILM_THICK_DEPTH = ("The particles lie inside a layer thicker than the beam reaches (δ = {delta}, β = {beta}), their "
                    "centres at a depth of {depth} nm. The particle terms were calculated in the distorted-wave Born "
                    "approximation with the waves transmitted into the layer (αi = {alpha_i}°, αf = {alpha_f}°, "
                    "λ = {wavelength} nm).")
TABLE_MEDIUM = "δ and β of the layer are those of {name} at its bulk density, from the material table."
"""The layer the particles are in or on, chosen from the table (``Substrate.medium``, ``Layer.material``): a porous
or less dense film differs."""
FILM_SLICES = ("In the decoupling approximation the particles interfere with those at their own depth only, as "
               "layers of ordered particles that add without interference.")
FILM_CLIPPED = ("Sizes of population {number} that do not fit in the layer were left out ({share} % of its intensity "
                "at q = 0).")
CLIPPED_SAID = 0.01
"""The share of a population's intensity in sizes that do not fit in the layer from which Methods says so."""
SMEARED = "The particle terms were smeared with a Gaussian q resolution of σ_q = {sigma} nm⁻¹."
SMEARED_FITTED = ("The particle terms were smeared with a Gaussian q resolution whose width was fitted "
                  "(σ_q = {sigma} nm⁻¹).")
SMEARED_FILE = "The particle terms were smeared with the q resolution of each point given in the file."

OBJECTIVE_SIGMA = "χ² = Σ((I − M)/σ)², M the model and σ the point errors of the curve"
OBJECTIVE_POISSON = "χ² = Σ((I − M)/σ)², M the model and σ = √I (Poisson errors)"
OBJECTIVE_RELATIVE = "χ² = Σ((I − M)/I)², M the model (relative errors)"
OBJECTIVE_LOG = "Σ(ln I − ln M)², M the model (the curve has no point errors)"
MINIMISED_LOCAL = ("The parameters were fitted by bounded least squares (trust-region reflective), minimising "
                   "{objective}.")
MINIMISED_GLOBAL = ("The parameters were fitted by a search of their ranges (differential evolution) followed by "
                    "bounded least squares, minimising {objective}.")
ERRORS = "The uncertainties are 1σ errors from the covariance matrix of the fit, scaled by χ²ᵣ."
ERRORS_LOG = ("The uncertainties are 1σ errors from the covariance matrix of the fit, scaled by the variance of the "
              "residuals ln I − ln M.")
ERRORS_PROFILE = ("The uncertainties are 1σ errors from the covariance matrix of the fit, scaled by χ²ᵣ; for {name}, "
                  "a χ² profile (the other parameters fitted again at each value) gives the limit.")
ERRORS_LOG_PROFILE = ("The uncertainties are 1σ errors from the covariance matrix of the fit, scaled by the variance "
                      "of the residuals ln I − ln M; for {name}, a profile of that sum (the other parameters fitted "
                      "again at each value) gives the limit.")
MODEL_NOT_INCLUDED = "These errors do not include the choice of model (shape, size distribution, structure factor)."
HELD = "Held fixed: {items}."
LINKED = "Constraints between the values: {items}."
NAMED_VALUE = "{name} = {value}{unit}"

RESULTS_ONE = "The fit gave {values} (χ²ᵣ = {chi2}, {points} points, {free} free parameters)."
RESULTS_POPULATION = "Population {n} ({family}): {values}."
RESULTS_QUALITY = "χ²ᵣ = {chi2} ({points} points, {free} free parameters)."
POOR_STATED = ("With χ²ᵣ above {limit} the model does not describe the curve within its uncertainties: its values are "
               "not measurements and are given without uncertainties.")
SYSTEMATIC_STATED = "The residuals stay on one side along stretches of the curve: the model misses it systematically."
"""What the Results paragraph, written for a paper, says of a poor fit; what to do about it follows the paragraphs
(``CHECK_FIRST``), not inside them."""
CHECK_FIRST = "Before quoting these values (not part of the paragraphs): {caution}"
RESULTS_ONE_LOG = "The fit gave {values} (log RMSE = {rmse}, {points} points, {free} free parameters)."
RESULTS_QUALITY_LOG = "log RMSE = {rmse} ({points} points, {free} free parameters)."
RESULTS_ONE_HELD = "Every value of the particles was held fixed or linked ({quality})."
QUALITY_CHI2 = "χ²ᵣ = {chi2}, {points} points, {free} free parameters"
QUALITY_LOG = "log RMSE = {rmse}, {points} points, {free} free parameters"
RESULTS_POPULATION_HELD = "Population {n} ({family}): every value held fixed or linked."
VALUE_PAIR, VALUE_SEPARATOR = "{first} and {second}", "{first}, {second}"
"""How the values of a population are joined (their own templates: the Chinese joins numbers with commas)."""
WITH_PROFILE = "{name} = {value}{unit} (χ² profile: {low}–{high}{unit})"
NOT_DETERMINED = "{name} not determined by the curve"
HEIGHT_OPEN = "H not determined (R or H/R at an end of its range)"
BEYOND = ("L = {value} nm, beyond 2π/q_min = {limit} nm, where the curve shows the length only through its lowest "
          "points")
AT_END = "{name} not determined (at the {end} of its range, {value}{unit})"
LOWER_END, UPPER_END = "lower end", "upper end"
LONGER = "L not determined (the rods are longer than about 2π/q_min = {limit} nm)"
NO_ORDER_SAID = "D not determined (σnn/D at the upper end of its range: no neighbour order)"
PROFILE_ABOVE = ("{name} not determined by the covariance; its χ² profile gives {name} > {low}{unit} "
                 "(1σ, 84 % one-sided)")
PROFILE_ABOVE_95 = ("{name} not determined by the covariance; its χ² profile gives {name} > {low}{unit} "
                    "(1σ, 84 % one-sided) and > {strict}{unit} at 95 %")
PROFILE_BELOW = ("{name} not determined by the covariance; its χ² profile gives {name} < {high}{unit} "
                 "(1σ, 84 % one-sided)")
PROFILE_BELOW_95 = ("{name} not determined by the covariance; its χ² profile gives {name} < {high}{unit} "
                    "(1σ, 84 % one-sided) and < {strict}{unit} at 95 %")
PROFILE_FLAT = "{name} not determined (its χ² profile stays within Δχ² = 1 over {low}–{high}{unit})"
HEIGHT = "H = (H/R)·R = {value} nm"
DIAMETER = "2R = {value} nm"
DIAMETER_FAMILIES = ("cylinder", "vertical_cylinder", "lying_cylinder")
NO_RESULT = "No methods text yet: fit the curve first (Predict parameters, Refine or Search)."

NOT_SAID = frozenset({"Int"})
"""Component values not reported: the scale of each population (its intensity) is a nuisance of the fit."""


def _g(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}g}"


def _limit(value: float) -> str:
    """A limit as the χ² profile writes it: whole numbers from 1000 to 10⁶, else three significant digits."""
    return f"{value:.0f}" if 1000 <= abs(value) < 1e6 else f"{value:.3g}"


def _limits(low: float, high: float) -> tuple[str, str]:
    """Both ends of a χ² profile interval, to the digits its half-width needs (3.9962–3.9996, not 4–4)."""
    half = 0.5 * (high - low)
    tiny = not (math.isfinite(half) and half > 1e-9 * max(abs(low), abs(high), 1e-300))  # (no twelve digits)
    if tiny or (max(abs(low), abs(high)) >= 1000 and half >= 1):
        return _limit(low), _limit(high)
    return format_number(low, half, value_only=True), format_number(high, half, value_only=True)


def _unit(info) -> str:
    return f" {info.unit}" if info.unit else ""


PROFILE_POINTS = 3
"""Grid fits with a finite χ² a profile needs to be said."""


def _usable_profile(profile, result) -> bool:
    """A finished profile of a reported value of ``result``: a particle's free value, not a scale, with at least
    ``PROFILE_POINTS`` grid fits."""
    if profile is None or getattr(profile, "stopped", False) or result is None:
        return False
    path = tuple(getattr(profile, "path", ()) or ())
    if len(path) != 2 or path[0] == "globals" or path[1] in NOT_SAID or path not in result.errors:
        return False
    return int(np.isfinite(np.asarray(profile.delta, float)).sum()) >= PROFILE_POINTS


def _profile_of(profile, result, path) -> Optional[object]:
    """``profile`` when it is a usable χ² profile of ``path`` for this ``result``."""
    if not _usable_profile(profile, result) or tuple(profile.path) != tuple(path):
        return None
    return profile


def _curve_sentences(model, data, curve, side: str, excluded) -> list:
    low, high = (float(np.min(data.q)), float(np.max(data.q))) if data.q.size else (math.nan, math.nan)
    values = {"points": int(data.q.size), "low": _g(low, 3), "high": _g(high, 3), "software": SOFTWARE,
              "url": REPOSITORY_URL}
    geometry = grazing(model)
    if isinstance(geometry, VerticalCut):
        sentences = [Phrase(FITTED_VERTICAL, {**values, "q_parallel": _g(geometry.q_parallel, 3)})]
    elif curve is not None and np.any(np.asarray(curve.q, float) < 0) and side in HALVES:
        sentences = [Phrase(FITTED_HALVES, {**values, "halves": Phrase(HALVES[side])})]
    else:
        sentences = [Phrase(FITTED, values)]
    count = len(tuple(excluded or ()))
    if count:
        sentences.append(Phrase(LEFT_OUT_ONE) if count == 1 else Phrase(LEFT_OUT, {"n": count}))
    return sentences


def _component(component) -> Phrase:
    family = Phrase(FAMILY_WORDS.get(component.family, component.family))
    sizes = Phrase(SIZE_WORDS.get(component.law, component.law))
    if component.family == "lying_cylinder" and (component.params["sigma_L"].free or component.value("sigma_L") > 0):
        sizes = Phrase(SIZES_AND_LENGTHS, {"sizes": sizes})
    if not component.structure:
        return Phrase(COMPONENT, {"family": family, "sizes": sizes})
    return Phrase(COMPONENT_ORDERED, {"family": family, "sizes": sizes,
                                      "interference": Phrase(INTERFERENCE_WORDS[component.interference]),
                                      "coupling": Phrase(COUPLING_WORDS.get(component.coupling, component.coupling))})


def _on(parameter) -> bool:
    """A term is in the model when its scale is fitted or held above 0."""
    return bool(parameter.free or parameter.tie or parameter.value != 0)


def _model_sentences(model) -> list:
    terms = []
    if _on(model.globals["background"]):
        terms.append(Phrase(BACKGROUND_TERM))
    if _on(model.globals["res_amplitude"]):
        terms.append(Phrase(TAIL_TERM))
    if _on(model.globals["diffuse_amplitude"]):
        hurst = model.globals["diffuse_hurst"]
        debye = not hurst.free and not hurst.tie and hurst.value == 1.0
        terms.append(Phrase(DIFFUSE_DEBYE if debye else DIFFUSE_TERM))
    components = Listing(tuple(_component(component) for component in model.components))
    if terms:
        return [Phrase(MODELLED, {"components": components, "terms": Listing(tuple(terms))})]
    return [Phrase(MODELLED_ALONE, {"components": components})]


def _geometry_sentences(model) -> list:
    geometry = grazing(model)
    if geometry is None:
        return [Phrase(EIA)]
    if isinstance(geometry, VerticalCut):
        substrate = model.substrate.label if model.substrate is not None else Phrase(THE_SUBSTRATE)
        return [Phrase(VERTICAL, {"alpha_i": _g(geometry.alpha_i_deg), "wavelength": _g(geometry.wavelength_nm),
                                  "substrate": substrate})]
    angles = {"alpha_i": _g(geometry.alpha_i_deg), "wavelength": _g(geometry.wavelength_nm)}
    if geometry.alpha_f_deg is not None:
        angles["alpha_f"] = _g(geometry.alpha_f_deg)
    if geometry.mode in ("dwba", "two_path"):
        families = dict.fromkeys(component.family for component in model.components
                                 if not has_reflected_paths(component))
        reasons = Listing(tuple(Phrase(NO_PATH_WORDS[family]) for family in families if family in NO_PATH_WORDS))
        if not reflected_paths(model) and reasons.items:
            return [Phrase(NO_REFLECTED_PATH, {"reasons": reasons})]
        without = [Phrase(SOME_WITHOUT_PATH, {"reasons": reasons})] if reasons.items else []
        if geometry.mode == "dwba":
            template = DWBA if geometry.alpha_f_deg is not None else DWBA_YONEDA
            where = geometry.substrate_label or Phrase(THE_SUBSTRATE)
            if getattr(geometry, "layers", ()):
                where = Phrase(TOP_SURFACE, {"substrate": where})
            return [Phrase(template, {**angles, "substrate": where})] + _medium(model) + without
        return [Phrase(TWO_PATH, {**angles, "reflection": _g(geometry.refl_amp, 3),
                                  "phase": _g(geometry.refl_phase, 3)})] + without
    if geometry.mode == "born":
        return [Phrase(BORN, angles)]
    if geometry.mode == "film":
        return _film_sentences(model, geometry)
    return [Phrase(EIA)]


def geometry_sentences(model) -> list:
    """The sentences of the cut geometry, the substrate and where the particles lie (for the fit report too)."""
    return _geometry_sentences(model)


def _film_sentences(model, geometry) -> list:
    """Where the particles lie in the layer and how they were calculated (Physics and Methods 9.21), and the share
    of sizes left out because they do not fit."""
    film = geometry.film
    values = {"alpha_i": _g(geometry.alpha_i_deg), "alpha_f": _g(geometry.exit_angle_deg),
              "wavelength": _g(geometry.wavelength_nm), "delta": _g(film.delta, 4), "beta": _g(film.beta, 3),
              "depth": _g(film.depth_nm), "thickness": _g(film.thickness_nm) if film.thickness_nm else "",
              "substrate": geometry.substrate_label or Phrase(THE_SUBSTRATE)}
    spread = film.placement == "spread"
    template = ((FILM_THICK_SPREAD if spread else FILM_THICK_DEPTH) if film.thick else
                (FILM_SPREAD if spread else FILM_DEPTH))
    out = [Phrase(template, values)] + _medium(model)
    if spread and any(c.structure and c.coupling == "da" for c in model.components):
        out.append(Phrase(FILM_SLICES))
    for number, component in enumerate(model.components, 1):
        if component.family != "sphere":
            continue
        share = clipped_share("sphere", component.law, component.value("R"), component.value("sigma_R"), film)
        if share >= CLIPPED_SAID:
            out.append(Phrase(FILM_CLIPPED, {"number": str(number), "share": _g(100 * share, 2)}))
    return out


def _medium(model) -> list:
    """The table material of the layer the particles are in or on (a thick layer, or the top layer), if named."""
    substrate = model.substrate
    layers = getattr(substrate, "layers", ())
    medium = (layers[0].material if layers else getattr(substrate, "medium", "")) if substrate is not None else ""
    return [Phrase(TABLE_MEDIUM, {"name": Phrase(MATERIALS[medium].label)})] if medium else []  # (its name translated)


def _resolution_sentences(model) -> list:
    if model.resolution_mode == "file":
        return [Phrase(SMEARED_FILE)]
    resolution = model.globals["q_resolution"]
    sigma = float(resolution.value)
    template = SMEARED_FITTED if resolution.free and not resolution.tie else SMEARED
    return [Phrase(template, {"sigma": _g(sigma, 3)})] if sigma > 0 else []


def _objective(data) -> Phrase:
    if data.sigma is None:
        return Phrase(OBJECTIVE_LOG)
    return Phrase({"poisson": OBJECTIVE_POISSON, "relative": OBJECTIVE_RELATIVE}.get(data.weight_mode,
                                                                                    OBJECTIVE_SIGMA))


def _name(model, path) -> str:
    owner, key = path
    info = parameter_info(None if owner == "globals" else model.components[owner], key)
    return info.label


def _held_sentences(model) -> list:
    items = []
    for index, component in enumerate(model.components):
        for key in component.keys():
            parameter = component.params[key]
            if key in NOT_SAID or parameter.free or parameter.tie:
                continue
            info = parameter_info(component, key)
            name = info.label if len(model.components) == 1 else f"{info.label} ({index + 1})"
            items.append(Phrase(NAMED_VALUE, {"name": name, "value": _g(parameter.value, 4), "unit": _unit(info)}))
    background = model.globals["background"]
    if not background.free and not background.tie and background.value != 0:
        items.append(Phrase(NAMED_VALUE, {"name": parameter_info(None, "background").label,
                                          "value": _g(background.value, 4), "unit": ""}))
    sentences = [Phrase(HELD, {"items": Listing(tuple(items))})] if items else []
    links = _prose_links(model)
    if links:
        sentences.append(Phrase(LINKED, {"items": Listing(tuple(links))}))
    return sentences


def _prose_links(model) -> list:
    """Every link and constraint in the words of the paragraph: the values' names (with the population's number when
    there are several) and ≥, ≤, · for the operators (``D ≥ 2·R``, not ``D_1 >= 2*R_1``)."""
    several = len(model.components) > 1
    labels = {}
    for name, (owner, key) in fit_links.names(model).items():
        component = None if owner == "globals" else model.components[int(owner)]
        label = parameter_info(component, key).label
        labels[name] = f"{label} ({int(owner) + 1})" if several and owner != "globals" else label
    return [(fit_links.rename(text, labels) or text).replace(">=", "≥").replace("<=", "≤").replace("*", "·")
            for text in describe_links(model)]


def methods_sentences(model, data, result, *, curve=None, side: str = "mean", excluded=(), profile=None) -> list:
    """The sentences of the Methods paragraph, in order (empty without a fit result)."""
    if result is None:
        return []
    model = result.model
    sentences = _curve_sentences(model, data, curve, side, excluded)
    sentences += _model_sentences(model) + _geometry_sentences(model) + _resolution_sentences(model)
    template = MINIMISED_GLOBAL if result.method == "global" else MINIMISED_LOCAL
    sentences.append(Phrase(template, {"objective": _objective(data)}))
    logarithmic = data.sigma is None
    if _usable_profile(profile, result):
        sentences.append(Phrase(ERRORS_LOG_PROFILE if logarithmic else ERRORS_PROFILE,
                                {"name": _name(model, tuple(profile.path))}))
    else:
        sentences.append(Phrase(ERRORS_LOG if logarithmic else ERRORS))
    sentences.append(Phrase(MODEL_NOT_INCLUDED))  # (another model fitted to the curve can move a value by more)
    return sentences + _held_sentences(model)


def _profile_value(model, path, profile, value_phrase) -> Phrase:
    """The value of ``path`` as its χ² profile gives it (two-sided: the value and the interval; one-sided: a limit)."""
    owner, key = path
    info = parameter_info(model.components[owner], key)
    unit, name = _unit(info), info.label
    low, high = profile.interval()
    if low is not None and high is not None:
        low_text, high_text = _limits(low, high)
        return Phrase(WITH_PROFILE, {**value_phrase.values, "low": low_text, "high": high_text})
    strict_low, strict_high = profile.interval(ONE_SIDED_95)
    if low is not None:
        if strict_low is not None:
            return Phrase(PROFILE_ABOVE_95, {"name": name, "low": _limit(low), "strict": _limit(strict_low),
                                             "unit": unit})
        return Phrase(PROFILE_ABOVE, {"name": name, "low": _limit(low), "unit": unit})
    if high is not None:
        if strict_high is not None:
            return Phrase(PROFILE_BELOW_95, {"name": name, "high": _limit(high), "strict": _limit(strict_high),
                                             "unit": unit})
        return Phrase(PROFILE_BELOW, {"name": name, "high": _limit(high), "unit": unit})
    values = np.asarray(profile.values, float)
    return Phrase(PROFILE_FLAT, {"name": name, "low": _limit(float(values.min())),
                                 "high": _limit(float(values.max())), "unit": unit})


def _values(model, data, result, index, profile, poor: bool = False) -> list:
    """The value phrases of one population; ``poor``: a fit with χ²ᵣ above ``POOR_CHI2``, whose values are said without
    an error (``POOR_STATED`` follows)."""
    component = model.components[index]
    loose, bounds = set(undetermined(result)), set(result.at_bounds)
    q_min = float(np.min(data.q)) if data.q.size else 0.0
    lengths = {i: (length, sigma, determined, longest)
               for i, length, sigma, determined, longest in rod_lengths(model, result, q_min)}
    heights = {i: (height, sigma, bound) for i, height, sigma, bound in island_heights(model, result)}
    unordered = set(disordered_distances(model, result))
    out = []
    for key in component.keys():
        parameter, path = component.params[key], (index, key)
        if key in NOT_SAID or not parameter.free or parameter.tie or path not in result.errors:
            continue  # (a value the curve does not depend on is not fitted: H/R at q_z = 0)
        info = parameter_info(component, key)
        unit, value, error = _unit(info), parameter.value, result.errors.get(path, math.nan)
        shown = Phrase(NAMED_VALUE, {"name": info.label, "value": _g(value, 3) if poor else format_number(value, error),
                                     "unit": unit})
        profiled = _profile_of(profile, result, path)
        if profiled is not None and not poor:
            out.append(_profile_value(model, path, profiled, shown))
            if profiled.interval()[0] is not None and profiled.interval()[1] is not None:
                out += _derived(component, index, key, value, error, heights)
        elif path in unordered:  # (as Results says it: Physics and Methods 9.5)
            out.append(Phrase(NO_ORDER_SAID))
        elif path in bounds:
            end = LOWER_END if bound_side(parameter) == "lower" else UPPER_END  # (as the fit's notes say it)
            out.append(Phrase(AT_END, {"name": info.label, "end": Phrase(end), "value": _g(value, 3), "unit": unit}))
        elif key == "L" and index in lengths and not lengths[index][2]:
            longest = lengths[index][3]
            out.append(Phrase(LONGER, {"limit": _limit(longest)}) if math.isfinite(longest) and value > longest
                       else Phrase(NOT_DETERMINED, {"name": info.label}))
        elif path in loose or not math.isfinite(error):
            out.append(Phrase(NOT_DETERMINED, {"name": info.label}))
        elif key == "L" and index in lengths and math.isfinite(lengths[index][3]) and value > lengths[index][3]:
            out.append(Phrase(BEYOND, {"value": _g(value, 3) if poor else format_number(value, error),
                                       "limit": _limit(lengths[index][3])}))
        else:
            out.append(shown)
            out += [] if poor else _derived(component, index, key, value, error, heights)
    return out


def _derived(component, index, key, value, error, heights) -> list:
    """2R after the R of a cylinder; H = (H/R)·R after the H/R of an island (not determined when R or H/R is at an
    end of its range)."""
    if key == "R" and component.family in DIAMETER_FAMILIES and math.isfinite(error):
        return [Phrase(DIAMETER, {"value": format_number(2 * value, 2 * error)})]
    if key == "aspect" and index in heights:
        height, sigma, bound = heights[index]
        if bound:
            return [Phrase(HEIGHT_OPEN)]
        if math.isfinite(sigma):
            return [Phrase(HEIGHT, {"value": format_number(height, sigma)})]
    return []


def _listed(values: list) -> Phrase:
    """The values of a population joined with their own templates (``VALUE_PAIR``, ``VALUE_SEPARATOR``)."""
    if len(values) == 1:
        return values[0]
    head = values[0]
    for value in values[1:-1]:
        head = Phrase(VALUE_SEPARATOR, {"first": head, "second": value})
    return Phrase(VALUE_PAIR, {"first": head, "second": values[-1]})


def results_sentences(model, data, result, *, profile=None) -> list:
    """The sentences of the Results paragraph: the values of each population, χ²ᵣ and the fit's own cautions."""
    if result is None:
        return []
    model = result.model
    logarithmic = data.sigma is None
    quality = {"chi2": _g(result.chi2_reduced, 3), "points": int(data.q.size), "free": int(result.free),
               "rmse": _g(log_rmse(model, data), 3)}
    said = caution(result)
    poor = said == POOR_FIT
    if len(model.components) == 1:
        values = _values(model, data, result, 0, profile, poor)
        if not values:
            sentences = [Phrase(RESULTS_ONE_HELD, {"quality": Phrase(QUALITY_LOG if logarithmic else QUALITY_CHI2,
                                                                     quality)})]
        else:
            sentences = [Phrase(RESULTS_ONE_LOG if logarithmic else RESULTS_ONE, {"values": _listed(values),
                                                                                  **quality})]
    else:
        sentences = []
        for index, component in enumerate(model.components):
            family, values = Phrase(FAMILY_WORDS.get(component.family, component.family)), \
                _values(model, data, result, index, profile, poor)
            sentences.append(Phrase(RESULTS_POPULATION, {"n": index + 1, "family": family,
                                                         "values": _listed(values)}) if values else
                             Phrase(RESULTS_POPULATION_HELD, {"n": index + 1, "family": family}))
        sentences.append(Phrase(RESULTS_QUALITY_LOG if logarithmic else RESULTS_QUALITY, quality))
    if poor:
        sentences.append(Phrase(POOR_STATED, {"limit": f"{POOR_CHI2:g}"}))
    elif said == SYSTEMATIC_FIT:
        sentences.append(Phrase(SYSTEMATIC_STATED))
    elif said:  # a fit that did not converge: its values are provisional, as the paper must say
        sentences.append(Phrase(said))
    percent = precise_data(result)
    if math.isfinite(percent):
        sentences.append(Phrase(PRECISE_DATA, {"percent": f"{percent:.2g}"}))
    return sentences


def _joined(sentences, translate) -> str:
    text = ""
    for sentence in sentences:
        said = render(sentence, translate)
        text = str(translate(SENTENCES)).format(a=text, b=said) if text else said
    return text


def fit_methods_text(model, data, result, *, curve=None, side: str = "mean", excluded=(), profile=None,
                     translate: Callable[[str], str] = str) -> str:
    """The Methods paragraph and, after a blank line, the Results paragraph (``""`` without a fit result); after a
    poor fit, a line apart says what to check before quoting (``CHECK_FIRST``)."""
    methods = methods_sentences(model, data, result, curve=curve, side=side, excluded=excluded, profile=profile)
    if not methods:
        return ""
    said = caution(result) if result is not None else ""
    note = "\n\n" + render(Phrase(CHECK_FIRST, {"caution": Phrase(said)}), translate) if said in MISFITS else ""
    return (_joined(methods, translate) + "\n\n"
            + _joined(results_sentences(model, data, result, profile=profile), translate) + note)


NEUTRAL = (NAMED_VALUE, HEIGHT, DIAMETER)
"""Templates of symbols and numbers only: the same in every language."""
TEMPLATES = tuple(dict.fromkeys(
    [value for name, value in globals().items() if name.isupper() and isinstance(value, str)
     and name not in ("REPOSITORY_URL", "SOFTWARE", "SENTENCES") and value not in NEUTRAL]
    + [text for table in (HALVES, FAMILY_WORDS, SIZE_WORDS, INTERFERENCE_WORDS, COUPLING_WORDS, NO_PATH_WORDS)
       for text in table.values()]))
"""Every template the paragraphs can use that needs its translation."""

__all__ = ["NO_RESULT", "TEMPLATES", "fit_methods_text", "methods_sentences", "results_sentences"]
