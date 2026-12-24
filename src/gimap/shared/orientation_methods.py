"""A Methods paragraph from the crystal-orientation fits of a GIWAXS frame (Pole Figure ▸ Crystal orientation (from
phase) ▸ Copy Methods Text, and report.md of Run Automatic Analysis; Physics and Methods 7.11, 14.12).

Built like the frame's paragraph (``methods_text``): English templates (``Phrase``) with their values, in a fixed
order with fixed digits, said only from what the fit records hold (one per phase, as
``frame_crystal_orientation`` returns them). It follows the frame's paragraph, which says how the frame was reduced
and names the software. It describes the method, not the results: those stay in the tables and records, each with
its status; only a phase whose orientation met none of the criteria is named (not determined), so that a number
quoted from its table is not read as an orientation.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping

from .methods_text import SENTENCES, Listing, Phrase, render

BAND_WINDOW = "the I(χ) band"
"""``q_window_source`` of a ring integrated over the band set on I(q) (as ``analyze``'s crystal orientation names
it: features do not import each other)."""

RINGS = ("The crystal orientation of {phase} was fitted jointly to the azimuthal profiles of its {n} assigned rings "
         "(q = {qs} Å⁻¹), each integrated over ±max(0.75 FWHM, 2 bins) about its fitted peak with a local "
         "background from the radial intensity beside the ring.")
RING = ("The crystal orientation of {phase} was fitted to the azimuthal profile of its assigned ring (q = {qs} Å⁻¹), "
        "integrated over ±max(0.75 FWHM, 2 bins) about the fitted peak with a local background from the radial "
        "intensity beside the ring.")
RING_BAND = ("The crystal orientation of {phase} was fitted to the azimuthal profile of its assigned ring (q = {qs} "
             "Å⁻¹), integrated over the band q = {low}–{high} Å⁻¹ chosen on I(q) with a local background from the "
             "radial intensity beside the ring.")
BAND = "The ring at q = {q} Å⁻¹ was integrated over the band q = {low}–{high} Å⁻¹ chosen on I(q) instead."
VARYING = "Where the background differed between sectors of the ring, it was taken to vary with χ."
POLE_DENSITY = ("Pole densities N(χ) = I(χ) sin|χ| were formed in 1° bins of χ, the polar angle of the plane normal "
                "from the surface normal{polarisation}, {exits}.")
REACH = "The fit, and the Hermans factor of each ring, used the bins up to |χ| = {chi}°."
REACH_PHASES = "For {phases} the fit, and the Hermans factor of each ring, used the bins up to |χ| = {chi}°."
"""Said when Fit up to χ was below 90° (``fitted_up_to_chi_deg``): the orientation, its verdict and f depend on it."""
CUTOFF_CHECKED = ("The fit was repeated up to |χ| = {chis}°; an orientation is reported as found only when it is "
                  "determined with the same planes there as well.")
"""Said when the fit was repeated 5° either side of the cutoff (``cutoff_check``, Pole Figure)."""
POLARISED = ", after correction for polarisation"
EXIT_HORIZON = "from every exit angle above the sample horizon"
EXIT_LIMIT = "from exit angles of at least {limit}° ({source})"
EXIT_LIMIT_BARE = "from exit angles of at least {limit}°"
EXIT_SOURCES = {"2 × αc": "twice the critical angle", "2 × αi": "twice the incidence angle",
                "user setting": "set by hand",
                "2 × αc of the least dense films": "twice the critical angle of the least dense common films, 0.10° "
                                                   "per Å of wavelength, as no critical angle was given"}
OPTICS = ("The model includes the transmission of the exit wave through the film surface and the absorption along "
          "the refracted paths, with δ = {delta} and β = {beta} from the composition in the CIF at λ = {wavelength} "
          "Å ({depth}), and χ is the polar angle inside the film.")
OPTICS_CORRECTED = ("The frame had been corrected for the refracted waves in the film (δ = {delta}, β = {beta}), and χ "
                    "is the polar angle inside the film.")
THICK = "thick-film limit"
THICKNESS = "film thickness {thickness} nm"
DEPTH_FITTED = "absorption depth fitted"
NO_OPTICS = ("The transmission of the film surface was not modelled, because the optical constants of the phase were "
             "not available.")
MODEL = ("The pole density was modelled as an isotropic part plus up to two fibre-textured populations, each a "
         "Gaussian mosaic distribution (FWHM {low}°–{high}°) of a plane normal (hkl), |h|, |k|, |l| ≤ {limit}, about "
         "the surface normal; every ring has its own scale, and the reflections in its window contribute with "
         "{weights}.")
KINEMATIC = "weights |F|² from the CIF, each symmetry-equivalent reflection counted"
KINEMATIC_UNIT = "equal weights per allowed reflection (the CIF has no atom sites)"
FREE = "fitted family weights (the ratios within each family from |F|²)"
SELECTION = ("Candidate models were compared by the Bayesian information criterion BIC = χ² + k ln N, χ² from the "
             "statistical errors. An orientation is reported as determined when the best candidate is at least "
             "{delta} BIC units below the next; the reduced χ² of the joint fit and of every ring is at most {chi2}, "
             "with {floor} % of each bin's pole density before background subtraction added in quadrature to its "
             "error; the total share of each oriented axis exceeds three standard errors; and no width lies at a "
             "bound. For two widths about one axis, the split between them is given only when each share exceeds "
             "three standard errors.")
HERMANS = ("The Hermans factor of the crystals, f = Σₐ pₐ (3⟨cos²γ⟩ₐ − 1)/2, weights the alignment of each "
           "population's plane normal with the surface normal by its share pₐ (0: random, 1: perfect fibre "
           "alignment; the isotropic part contributes 0). The Hermans factor of each ring, f = (3⟨cos²χ⟩ − 1)/2 "
           "(−0.5 in the plane, 0 random, 1 along the surface normal), is evaluated over its measured χ bins.")
UNDETERMINED = "For {phases} no candidate met these criteria, so its orientation is reported as not determined."
UNDETERMINED_MANY = ("For {phases} no candidate met these criteria, so their orientations are reported as not "
                     "determined.")
ERRORS = ("The uncertainties are statistical (1σ), from the covariance of the joint fit scaled by max(1, χ²ᵣ); the "
          "background under each ring and the q windows are taken as exact, and the oriented share depends on them.")


def _usable(phases: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [phase for phase in phases or () if isinstance(phase, Mapping) and phase.get("ok") and phase.get("rings")]


def _number(value: Any, digits: str = ".3g") -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    return format(value, digits) if math.isfinite(value) else ""


def _exits(settings: list[Mapping[str, Any]]) -> Phrase:
    """Which exit angles the profiles took: with film optics every one above the horizon (``refracted film waves``),
    else those above the threshold (Physics and Methods 7.7)."""
    limited = [item for item in settings if item.get("exit_angle_source") != "refracted film waves"]
    if not limited:
        return Phrase(EXIT_HORIZON)
    first = limited[0]
    limit = first.get("min_exit_deg")
    if not isinstance(limit, (int, float)) or not math.isfinite(limit) or limit <= 0:
        return Phrase(EXIT_HORIZON)
    source = EXIT_SOURCES.get(str(first.get("exit_angle_source") or ""))
    if source is None:
        return Phrase(EXIT_LIMIT_BARE, {"limit": _number(limit)})
    return Phrase(EXIT_LIMIT, {"limit": _number(limit), "source": Phrase(source)})


def _reach(phases: list[Mapping[str, Any]]) -> list[Phrase]:
    """The |χ| up to which each phase was fitted, when below 90° (one sentence when all phases share it)."""
    reaches = {}
    for phase in phases:
        try:
            chi = float(phase.get("fitted_up_to_chi_deg"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(chi) and chi < 90.0 - 1e-9:
            reaches.setdefault(_number(chi), []).append(str(phase.get("phase") or ""))
    if not reaches:
        return []
    named = len(phases) > 1 and (len(reaches) > 1 or sum(len(v) for v in reaches.values()) < len(phases))
    if not named or not all(all(names) for names in reaches.values()):  # (a phase without a name: not "For  and …")
        return [Phrase(REACH, {"chi": chi}) for chi in reaches]
    return [Phrase(REACH_PHASES, {"chi": chi, "phases": Listing(tuple(names))}) for chi, names in reaches.items()]


def _phase_sentences(phase: Mapping[str, Any]) -> list[Phrase]:
    rings = phase["rings"]
    qs = Listing(tuple(_number(ring.get("q"), ".4g") for ring in rings))
    name = str(phase.get("phase") or "")
    if len(rings) == 1 and rings[0].get("q_window_source") == BAND_WINDOW and rings[0].get("q_window"):
        low, high = sorted(rings[0]["q_window"])
        sentences = [Phrase(RING_BAND, {"phase": name, "qs": qs, "low": _number(low, ".4g"),
                                        "high": _number(high, ".4g")})]
        rings = []  # (the band is said)
    else:
        sentences = [Phrase(RINGS if len(rings) > 1 else RING, {"phase": name, "n": len(rings), "qs": qs})]
    for ring in rings:
        if ring.get("q_window_source") == BAND_WINDOW and ring.get("q_window"):
            low, high = sorted(ring["q_window"])
            sentences.append(Phrase(BAND, {"q": _number(ring.get("q"), ".4g"), "low": _number(low, ".4g"),
                                           "high": _number(high, ".4g")}))
    optics = phase.get("film_optics") or {}
    if optics.get("model") == "frame corrected with refracted waves":
        sentences.append(Phrase(OPTICS_CORRECTED, {"delta": _number(optics.get("delta")),
                                                   "beta": _number(optics.get("beta"))}))
    elif optics.get("available"):
        source = optics.get("depth_source")
        thickness = _number(optics.get("thickness_nm"))
        depth = (Phrase(DEPTH_FITTED) if source == "fitted"
                 else Phrase(THICKNESS, {"thickness": thickness}) if source == "frame thickness" and thickness
                 else Phrase(THICK))
        sentences.append(Phrase(OPTICS, {"delta": _number(optics.get("delta")), "beta": _number(optics.get("beta")),
                                         "wavelength": _number(optics.get("wavelength_angstrom"), ".4g"),
                                         "depth": depth}))
    elif optics:
        sentences.append(Phrase(NO_OPTICS))
    return sentences


def orientation_methods_sentences(phases: Iterable[Mapping[str, Any]]) -> list[Phrase]:
    """The sentences for the phases whose fit ran (none: ``[]``)."""
    usable = _usable(phases)
    if not usable:
        return []
    sentences = []
    for phase in usable:
        sentences += _phase_sentences(phase)
    settings = [ring.get("profile_settings") or {} for phase in usable for ring in phase["rings"]]
    if any((item.get("background_chi") or {}).get("active") for item in settings):
        sentences.append(Phrase(VARYING))
    polarised = any(item.get("polarization") is not None for item in settings)
    sentences.append(Phrase(POLE_DENSITY, {"polarisation": Phrase(POLARISED) if polarised else "",
                                           "exits": _exits(settings)}))
    sentences += _reach(usable)
    checked = sorted({float(item["chi_max_deg"]) for phase in usable for item in phase.get("cutoff_check") or ()})
    if checked:
        sentences.append(Phrase(CUTOFF_CHECKED, {"chis": Listing(tuple(f"{chi:g}" for chi in checked))}))
    first = usable[0]
    low, high = (first.get("width_bounds_deg") or (2.0, 120.0))[:2]
    search = first.get("search_settings") or {}
    free = any(phase.get("family_weights") == "free" for phase in usable)
    unit = any(phase.get("structure_factor_source") == "unit intensity per allowed reflection" for phase in usable)
    weights = Phrase(FREE if free else KINEMATIC_UNIT if unit else KINEMATIC)
    sentences.append(Phrase(MODEL, {"low": _number(low), "high": _number(high),
                                    "limit": int(search.get("axis_index_limit", 2)), "weights": weights}))
    floor = 100 * float(search.get("relative_systematic_floor", 0.02))
    sentences.append(Phrase(SELECTION, {"delta": _number(first.get("min_delta_bic", 6.0)), "floor": _number(floor),
                                        "chi2": _number(first.get("max_reduced_chi2", 5.0))}))
    open_ = [str(phase.get("phase")) for phase in usable if not phase.get("determined") and phase.get("phase")]
    if open_:
        sentences.append(Phrase(UNDETERMINED if len(open_) == 1 else UNDETERMINED_MANY,
                                {"phases": Listing(tuple(open_))}))
    sentences.append(Phrase(HERMANS))
    sentences.append(Phrase(ERRORS))
    return sentences


def orientation_methods_text(phases: Iterable[Mapping[str, Any]], translate: Callable[[str], str] = str) -> str:
    """The paragraph, every template through ``translate`` (``""`` when no phase was fitted)."""
    text = ""
    for sentence in orientation_methods_sentences(phases):
        said = render(sentence, translate)
        text = str(translate(SENTENCES)).format(a=text, b=said) if text else said
    return text


TEMPLATES = tuple(value for name, value in globals().items()
                  if name.isupper() and isinstance(value, str) and name != "BAND_WINDOW") + tuple(EXIT_SOURCES.values())
"""Every template the paragraph can use (each needs its translation)."""

__all__ = ["TEMPLATES", "orientation_methods_sentences", "orientation_methods_text"]
