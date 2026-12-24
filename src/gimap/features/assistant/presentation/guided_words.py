"""The sentences a run writes, in the interface language of the Results tab and the answer form.

The procedure (domain and application layers) writes its reasons in English, with the numbers in them: the
report, the command line and the AI read them so. Here every known form of such a sentence is an English
template (``SENTENCES``); a sentence of that form is shown as the template's translation filled with the same
values, so numbers, units, file and model names stay exactly as written. Values named in ``NESTED`` are
sentences themselves and are translated the same way. A sentence of no known form stays as it is.
"""

from __future__ import annotations

import re
from functools import lru_cache

from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, current_language, tr, trf
from src.gimap.shared import fit_names
from src.gimap.shared.model_free_words import row_words
from src.gimap.shared.numbers import FACTOR
from src.gimap.shared.orientation_notes import COVERAGE_WARNING, NO_EXCESS, RANDOM_RESOLVED, TWO_SHARES

from ..domain.orientation import (CONSTANT_F, FLAT_RING, MINOR_NORMAL, MINOR_PLANE, NO_ORIENTED_PART, PART_NORMAL,
                                  PART_PLANE)

from ..application.gisaxs_procedure import (MODEL_SPREAD, PRECISE_FIT, PRECISE_WHY, RINGS_ASSUMED, RINGS_ASSUMED_SET,
                                            SYSTEMATIC_MISFIT, SYSTEMATIC_SIZE)
from ..application.gisaxs_procedure import (ABOVE_ANY, ABOVE_ANY_CUT, ABOVE_ANY_HINT, REFLECTED_HINT, SYMMETRY_FAILED,
                                            SYMMETRY_FAR, SYMMETRY_FAR_DECISION, SYMMETRY_SHIFT)
from ..application.gisaxs_procedure import (BIC_RIVALS, DIFFERENT_VALUES, FORM_FACTOR_PEAK, FORM_FACTOR_PEAK_WHY, OVERLAP,
                                            PROBABLE, RADIUS_OPEN, SECOND_SEARCH_BETTER, SECOND_SEARCH_VALUE,
                                            SEVERAL_VALUES, TWO_BANDS_CUT, TWO_BANDS_WHY, YONEDA_CUT, YONEDA_WHY)
from ..application.giwaxs_decisions import ASSUMED_POLARIZATION, RINGS_KEPT, RINGS_KEPT_ONE, UNAFFECTED
from ..application.pipeline_geometry import FILE_COMMENTS
from ..application.pipeline_layers import (CRYSTAL_CRITICAL, CRYSTAL_ONLY, DEFAULT_CRITICAL, FILM_AXIS, FILM_NONE,
                                           FILM_TOO, LAYER_RANGE, LAYER_STRICT, LEFT_OUT, OFFSET, OTHER_RANGE,
                                           OTHER_STRICT, POOR_FIT, POOR_FITS, SCALE_TOO, VACUUM_TOO)
from ..application.pipeline_phases import EDITED_CELL, PHASE_SCALE, TWO_DECIDED
from ..application.calibrant_check import AGREES, AGREES_WHY, NOT_PAIRED, OFF, OFF_HINT
from ..application.powder_procedure import (INDEXED_LINE, OUTSIDE, PEAKS_LINE, PEAKS_LINE_ONE, POWDER_DECISION, SECOND,
                                            POWDER_WHY, WIDTHS_DECISION, WIDTHS_DECISION_ONE, WIDTHS_LINE,
                                            WIDTHS_LINE_ONE)
from src.gimap.shared.mesophase_text import ALSO, NOT_JUDGED, NOT_SEEN, ORDERS_VALUE, STRUCTURE_VALUE
from src.gimap.shared.rod_ring_text import (NO_REFERENCE, NOT_REACHED, NOT_ROD_RANGE, NOT_ROD_TEXT, NOT_ROD_VACUUM,
                                             ONE_PLACE, RINGS_STRUCTURE, RINGS_STRUCTURE_TENTATIVE,
                                             RINGS_STRUCTURE_TENTATIVE_SET, RINGS_TENTATIVE, RINGS_TENTATIVE_SET,
                                             RINGS_TEXT, RODS_TEXT, TOO_CLOSE, TOO_FAINT, TOO_FEW_ROWS, WEAK)
from src.gimap.shared.rod_ring_text import RINGS_STRUCTURE_FITTED, RINGS_TEXT_FITTED
from ..application.transmission_procedure import (BEAM_STOP_FAILED, BEAM_STOP_LARGE, BEAM_STOP_MASKED,
                                                   BEAM_STOP_MASKED_HOLDER, BEAM_STOP_MASKED_HOLDER_ONE,
                                                  INCIDENCE_NOT_USED, INCIDENCE_NOT_USED_WHY, SHADOW_FOUND,
                                                  SHADOW_FOUND_PX)
from ..application.pipeline_roll import (
    COARSE_WHY, COMBINED_ONLY_WHY, SINGLE_FEATURE_WHY, SUPPORTED, UNCORROBORATED_HINT, UNCORROBORATED_WHY,
)
from ..application.giwaxs_checks import (ABSORPTION_WHY, BELOW_CRITICAL_MEASURED, BELOW_CRITICAL_WHY, PEAK_EDGE_WHY,
                                         REFRACTION_HINT, REFRACTION_WHY, REFRACTION_WHY_KEPT, REFRACTION_WHY_NO_PEAK,
                                         REFRACTION_WHY_NO_PEAK_KEPT, SATURATION_WHY)

SENTENCES = (
    "Peak search skipped · {points} of {minimum} required points",
    "Crystal orientation of {phase} not determined: {reasons}",  # pipeline_phases.CRYSTAL_UNDETERMINED
    "{n} clear peak(s) match none of the phases given: q = {q} Å⁻¹ (d = {d} Å)",  # pipeline_phases.UNASSIGNED
    TWO_DECIDED,  # a ring with two directions (pipeline_phases)
    # the beam centre and a brightest row above any critical angle (gisaxs_procedure)
    ABOVE_ANY, ABOVE_ANY_CUT, ABOVE_ANY_HINT, REFLECTED_HINT, SYMMETRY_FAILED, SYMMETRY_FAR, SYMMETRY_FAR_DECISION,
    SYMMETRY_SHIFT,
    PHASE_SCALE,  # a phase given that matches at one common scale of every d (pipeline_phases)
    EDITED_CELL,  # a phase indexed with a cell edited from its CIF (pipeline_phases)
    AGREES, AGREES_WHY, NOT_PAIRED, OFF, OFF_HINT,  # a standard's rings against its lines (calibrant_check)
    LAYER_STRICT, LAYER_RANGE, POOR_FIT, POOR_FITS, LEFT_OUT, OFFSET,  # a layer period (pipeline_layers)
    VACUUM_TOO, CRYSTAL_CRITICAL, CRYSTAL_ONLY, DEFAULT_CRITICAL, FILM_TOO, FILM_NONE, FILM_AXIS, OTHER_STRICT,
    OTHER_RANGE, SCALE_TOO,
    FILE_COMMENTS,  # a calibration file's own comments beside why it was used (pipeline_geometry)
    "used the calibration opened with the frames (instrument profile '{name}')",  # pipeline_geometry.OPENED_DECISION
    "The estimate draws {weight}% of its weight from {feature}.",
    "The estimate comes from {feature} alone.",
    "{reference} and frame αi = {value}° ({method}) differ by more than 3σ.",
    "{reference} and frame αi = {value}° ({method}) agree within 3σ.",
    "frame αi = {value}° ({method}).",
    "The frame estimate is unresolved ({method}).",
    COARSE_WHY,
    UNCORROBORATED_WHY, COMBINED_ONLY_WHY, UNCORROBORATED_HINT, SINGLE_FEATURE_WHY, SUPPORTED,
    "q = {q} Å⁻¹.", COVERAGE_WARNING, NO_EXCESS,  # (NO_RING has no value: translated as it is)
    RANDOM_RESOLVED,  # a range of f across 0 whose pole fit resolves an oriented part
    ABSORPTION_WHY, REFRACTION_WHY, REFRACTION_WHY_NO_PEAK, REFRACTION_HINT, SATURATION_WHY,  # giwaxs_checks:
    REFRACTION_WHY_KEPT, REFRACTION_WHY_NO_PEAK_KEPT, BELOW_CRITICAL_WHY, BELOW_CRITICAL_MEASURED,
    PEAK_EDGE_WHY,  # the points to check of a GIWAXS run
    "Exclude pixels with αf < {angle}° ({source}). Polarisation: {factor}.",
    UNAFFECTED, ASSUMED_POLARIZATION, FACTOR,  # solid angle and polarisation left off (giwaxs_decisions)
    "factor {factor} ({why})", "factor {factor}",  # the polarisation of a ring profile and why
    "unpolarised laboratory source assumed: the wavelength is the {line} line",
    "no clear preferred orientation; the strongest measured bin is at |χ| ≈ {chi}°",
    "no single preferred orientation: the maximum at |χ| ≈ {chi}° and the measured moment disagree",
    # A ring's orientation (domain/orientation.py): the texture, the notes and why there is no f.
    "{texture} — but the strongest measured |χ| ({chi}°) borders an unmeasured range, so the true maximum may lie "
    "inside it",
    "no single preferred orientation: maxima of similar height at |χ| ≈ {a}° and {b}°",
    "tilted: maximum at χ ≈ ±{chi}°",
    NO_ORIENTED_PART,
    FLAT_RING,
    MINOR_NORMAL,
    MINOR_PLANE,
    PART_NORMAL,
    PART_PLANE,
    CONSTANT_F,
    TWO_SHARES,
    "The radial background under the ring ({background} counts/pixel) was subtracted.",
    "The background under the ring changes with χ ({low}–{high} counts/pixel, measured beside the ring in q); it was "
    "subtracted at each χ.",
    "|χ| {where} is shadowed: the intensity there is below {fraction} of the diffuse background at this q (a shadow, "
    "absorber or insensitive detector area), so it counts as unmeasured.",
    "The missing wedge covers |χ| < {angle}°. The measured f excludes these orientations.",
    "A random (isotropic) ring measured over the same |χ| would give f = {f}: compare f with that, not with 0.",
    "Only {n} measured χ bins in this ring.",
    "The ring is not above the radial background: at most {snr}σ in any 1° χ bin.",
    "Only {covered} of the orientation range Hermans f weighs (sin χ) is measured at this q (|χ| {where}); f and the "
    "orientation distribution need most of it, above all near the sample plane. Within the measured part the ring is "
    "strongest at |χ| ≈ {chi}°.",
    # The halves of a GISAXS cut (domain/gisaxs_cut.py) and the curve that was fitted.
    "Only the {where} half is on the detector.",
    "The {side} half reaches only |qy| = {reach} Å⁻¹ (the {other} half {other_reach} Å⁻¹), so the {used} half is used.",
    "The {side} half has points in only {coverage} of its |qy| range (detector gaps or the beam-stop shadow; the "
    "{other} half: {other_coverage}), so the {used} half is used.",
    "The halves differ by {percent} % (median) up to |qy| = {q} Å⁻¹ even after the symmetry correction (a shadow, an "
    "absorber or real in-plane anisotropy): both are kept and the {better} half, the better covered one, is fitted.",
    "Both halves are usable (points in {a} and {b} of their |qy| ranges) and {agree}: they are averaged where both "
    "exist{extend}.",
    "agree within {percent} %",
    "differ by {percent} % (median) but agree within {within} % where well measured: the rest is counting noise",
    "; beyond {q} Å⁻¹ the longer {side} half continues alone to {reach} Å⁻¹",
    "mean of both halves up to |qy| = {q} Å⁻¹",
    "then the {side} half alone to {q} Å⁻¹",
    "the {side} half",
    "{group} neighbouring points merged ({count} points for the fit)",
    "{averaged} points averaged, {single} from one half alone ({inside} of them inside that range, where the other "
    "half has no points)",  # gisaxs_cut.HOLES_SENTENCE, character for character
    # The points a GISAXS run asks a person to look at (application/gisaxs_procedure.py).
    "cut of the series (rows {rows})",
    YONEDA_CUT, TWO_BANDS_CUT, "rows {rows}", "set by hand ({where})",  # the horizontal cut (its rows: ``where``)
    FORM_FACTOR_PEAK, FORM_FACTOR_PEAK_WHY,  # the length scale read again after the fit
    "Born term at the cut's q_z = {qz} nm⁻¹",
    "Born term at the cut's q_z = {qz} nm⁻¹; spheres also on the exit-reflected path at k_i − k_f = {qm} nm⁻¹ with a "
    "free r",
    "two paths (direct + exit-reflected)",
    "four-term DWBA on {substrate}",
    "Unsupported substrate material {material}.",
    "{film} is a film material: give the wafer or slide under it as the substrate and the film as its top layer "
    "(thickness, δ and β), or fit the curve in Fitting with the film as Top layer.",
    PROBABLE, BIC_RIVALS, OVERLAP, DIFFERENT_VALUES, SEVERAL_VALUES, RADIUS_OPEN, SECOND_SEARCH_VALUE,
    SECOND_SEARCH_BETTER,
    "Model probabilities: {models}.",
    "Model BIC weights: {models}.",
    "{fit_values}. {n} solutions of this model with overlapping 68 % intervals.",
    "{model}: {sizes}, χ²ᵣ = {chi2}, {fit_weight}",
    "model probability {weight} (this solution {share})",
    "model BIC weight {weight} (this solution {share})",
    "probability {weight}",
    "BIC weight {weight}",
    "{value} nm (68 % interval unavailable)",
    "Predict parameters on {curve} compared the solutions by BIC weight after evidence sampling failed.",
    fit_names.MC_ERROR, fit_names.ESS_TEXT, fit_names.DENSITY_NOTICE, fit_names.PEAK_SPACING, fit_names.COMPOSITION_RANGE,
    "The reported solution ({model}) has χ²ᵣ = {chi2}, above {limit}: it misses the curve by far more than the σ of "
    "its points, so none of the compositions Predict parameters tried describes this cut, and its R and D are not "
    "measurements.",  # gisaxs_procedure.POOR_FIT, character for character
    SYSTEMATIC_MISFIT, SYSTEMATIC_SIZE, PRECISE_FIT, PRECISE_WHY, MODEL_SPREAD,
    "Solutions whose D is within {percent} of 2π/q* of the cut: {solutions} (2π/q* is a length scale, not necessarily "
    "the particle spacing).",
    "The reported solution ({model}) has {bounds}: those values are not determined by the curve.",
    "The reported solution ({model}) was fitted with the form factor at q_z = 0 (the effective interface), but at the "
    "cut's q_z = {qz} nm⁻¹ q_z·R is {values} for {names}, above {limit}: there that treatment biases the radius, "
    "usually too small.",  # gisaxs_choice.QZ_R, character for character
    # A value of a fit solution at a bound of its range (application/gisaxs_choice.py).
    "{name} at its upper bound",
    "{name} at its lower bound",
    # (The notes of a solution of Predict parameters: ``shared/fit_names.SENTENCES``, added below.)
    "The symmetry axis is {shift} px from the calibrated centre: check the calibration or the sample alignment.",
    # Why a run could not go on (application/pipeline.py, pipeline_progress.py).
    "No calibration file and no image of a standard GIMaP can fit was found ({n} folders searched).",
    "GIMaP reduces this frame as {mode} and could not switch to GISAXS.",
    "GIMaP reduces this frame as {mode} and could not switch to GIWAXS.",
    "{name} has no pixel size in its header, so it cannot be calibrated.",
    "{name} and the frame give no energy.",
    "The frame changed during the run: it started on {start}, Analyze now shows {now}.",
    # How good a calibration is and which standard an image shows (domain/calibration_quality.py).
    "good: {lines} lines of the standard land within {error} of their q on average",
    "usable: {lines} lines within {error} of their q; peak positions good to about that",
    "doubtful: the standard's lines are {error} off on average; try another image or standard",
    "none fits well: the best, {standard}, still puts its lines {error} off their q; the image may show another "
    "standard, or the energy or pixel size is wrong",
    "clear: {standard} — {lines} lines within {error} of their q",
    "ambiguous: {standard} ({error}) and {second} ({second_error}) place their lines about equally well; check a log "
    "or ask the user",
    "none fits well (best {standard}: {rings} rings, ring-radius RMS {rms} px): the image may show another standard, "
    "the energy or pixel size may be wrong, or the rings are too weak",
    "clear: {standard} ({rings} rings, ring-radius RMS {rms} px) beats {second} ({second_rings} rings, ring-radius RMS {second_rms} px)",
    "clear: {standard} ({rings} rings, ring-radius RMS {rms} px)",
    "clear: {standard}, and its distance agrees with the expected {distance} mm",
    "probably {second}: its distance agrees with the expected {distance} mm, although {standard} matches as many rings",
    "ambiguous: {standard} and {second} fit about equally well; check the distance in the header or a log, or ask "
    "the user",
    # The decisions about the geometry (application/pipeline.py); file names as they are.
    "calibrated from {name}",
    "could not use {name}",
    "rejected {name} ({standard})",
    "rejected {name}",
    "{name} ({standard}) failed",
    "skipped {name}",
    "from {name}",
    "it is a {kind} file, not a calibration",
    "{shape} pixels, the frame has {frame}: another detector",
    "made for {pixel} µm pixels, the frame has {frame_pixel} µm: another detector",
    "made for {shape} pixels, the frame has {frame}",
    # Calibrations, calibrants and the pixel size the person gave (application/pipeline_geometry.py).
    "the notes name {n}: {names}",
    "from given; it replaces the {value}° set in Analyze's command bar",
    "from the notes; it replaces the {value}° set in Analyze's command bar",
    "compared ({name})",
    "Your last session used αi = {value}° with another instrument profile; it is not used here, give it again if "
    "it holds for this sample.",
    "the notes name {noted}, the file name {from_name}",
    "given; the image header says {header} µm, the given value is used",
    "did not keep the instrument profile '{name}'",
    "made for {pixel} µm pixels, the given pixel size is {given} µm",
    "The calibration given was not used ({reason}); the geometry comes from {origin} instead.",
    "The calibration given was not used ({reason}), and no other calibration gave a good geometry.",
    "GIMaP's Auto detection could not classify this frame ({kind}), so the GIWAXS procedure ran.",
    # Where the automatic search found the calibration it adopted (application/pipeline_geometry.py); the places
    # are the file search's own words (infrastructure/local_files.py), folder names as they are.
    "{names}; {n} further candidate(s) not needed",  # pipeline_geometry.UNTRIED
    "{place}, subfolder {path}, seen from the frame's folder",
    "{place}, seen from the frame's folder",
    "sibling folder {name}",
    "folder {name} two levels up",
    "folder {name} three levels up",
    # A .poni tilt the flat geometry leaves out (application/pipeline_geometry.py: TILT_WHY, TILT_SMALL).
    "The calibration describes a detector tilted by {tilt}°; GIMaP's geometry is a flat detector perpendicular to "
    "the beam, so the tilt is left out and |q| is off by up to {error} % over the valid detector area.",
    "GIMaP's geometry is a flat detector perpendicular to the beam; leaving the tilt out changes |q| by at most "
    "{error} % over the valid detector area (an open point above {limit_deg}° or {limit_error} %)",
    "{tilt}° left out",
    "{tilt}° in the geometry",
    "The calibration's rotations (rot1, rot2, rot3 = {rotations}°) are part of the geometry: q, χ and the solid "
    "angle are those of the tilted detector, as pyFAI computes them.",
    "The calibration's rotation about the beam (Rot3 = {rotation}°) is left out. Rot3 alone does not change |q|, "
    "but it rotates χ and changes the directional assignment of qy/qz and in-plane/out-of-plane cuts.",
    "Rot3 = {rotation}° left out",
    # A calibration of another folder that contradicts the frame (application/calibration_match.py), the header's
    # distance against the calibration's (shared/geometry/header_check.py), a calibrant in transmission
    # (application/ring_frames.py).
    "{name} lies in another folder and was made for a detector of {shape} pixels, the frame has {frame_shape}: "
    "another experiment's calibration",
    "{name} was found by the search in another folder than the frame's and was made at {energy} keV, while the "
    "frame was measured at {frame_energy} keV: its distance and beam centre are used with the frame's energy.",
    "{name}: made at another energy than the frame's",
    # One calibration saved twice near the frame (calibration_match.SAME_GEOMETRY_*), an αi answer carried into
    # another folder (guided_folders.CARRIED_*).
    "{used} used; {other} gives the same geometry",
    "the two files agree in distance, beam centre, wavelength, pixel size and detector rotations within rounding: "
    "one calibration saved twice, counted once (the GIMaP calibration is preferred)",
    "{value}° carried over from the folder {folder}, not confirmed for this one",
    "answered for a frame in another folder; the αi of these data may differ, and qz depends on it",
    "The file header gives λ = {header} Å. The curves use λ = {used} Å.",
    "The file header gives a detector distance of {header} mm, the calibration in use {used} mm ({percent} % apart); "
    "q is computed with the calibration's.",
    POWDER_DECISION, POWDER_WHY, WIDTHS_DECISION, PEAKS_LINE, WIDTHS_LINE, INDEXED_LINE, RINGS_KEPT,  # powder rings
    WIDTHS_DECISION_ONE, PEAKS_LINE_ONE, WIDTHS_LINE_ONE, RINGS_KEPT_ONE,
    ORDERS_VALUE, STRUCTURE_VALUE, NOT_SEEN, NOT_JUDGED, ALSO, OUTSIDE, SECOND,  # a powder run's ordered structure
    RODS_TEXT, NOT_ROD_TEXT, NOT_ROD_RANGE, TOO_CLOSE, NOT_REACHED, TOO_FEW_ROWS, WEAK,  # rods or rings
    TOO_FAINT, NO_REFERENCE, NOT_ROD_VACUUM, ONE_PLACE,
    RINGS_TEXT, RINGS_TENTATIVE, RINGS_STRUCTURE, RINGS_STRUCTURE_TENTATIVE, RINGS_ASSUMED,  # rings indexed in |q|
    RINGS_TENTATIVE_SET, RINGS_STRUCTURE_TENTATIVE_SET, RINGS_ASSUMED_SET, RINGS_TEXT_FITTED, RINGS_STRUCTURE_FITTED,
    BEAM_STOP_LARGE, BEAM_STOP_FAILED, BEAM_STOP_MASKED,  # transmission_procedure: the beam stop of a SAXS frame
    BEAM_STOP_MASKED_HOLDER, BEAM_STOP_MASKED_HOLDER_ONE,
    SHADOW_FOUND, SHADOW_FOUND_PX,  # transmission_procedure: a shadow at the detector's edge
    INCIDENCE_NOT_USED, INCIDENCE_NOT_USED_WHY,
) + tuple(fit_names.SENTENCES.values())  # the notes of a Predict-parameters solution, with the Model table's names
"""English templates of the sentences a run writes; ``{name}`` is a value written as it is (or ``NESTED``).
The fixed sentences (no values) are plain keys of the table. The form with the most fixed text is tried first,
so a short form never takes a sentence of a longer one ("clear: … beats …")."""
NESTED = frozenset({"texture", "agree", "extend", "now", "place", "feature", "method", "first_value", "second_value",
                    "fit_values", "fit_weight", "factor", "why", "change", "where", "own", "direction",
                    "other_axis", "film", "structure", "length", "source"})
"""Values that are sentences themselves (a texture, whether the halves agree, how far one goes on, "no frame",
where the search found a file, a film material's name, where an exit angle or a background comes from)."""
LISTS = frozenset({"bounds", "features", "reasons"})
"""Values that are lists of such sentences joined by ", " (the values of a fit solution at a search bound)."""
_FIELD = re.compile(r"\{(\w+)\}")
_SENTENCE_BREAK = re.compile(r"(?<=[.。])\s+(?=[A-Z])")
"""Between two sentences of a text that has no form of its own (a hint made of several sentences)."""

_SAVED_SENTENCES = (
    "{n} solutions have a probability of at least {limit} ({solutions}): the curve alone does not decide the model.",
    "{n} solutions have a BIC weight of at least {limit} ({solutions}).",
    "Both halves are usable (points in {a} and {b} of their |qy| ranges) and {agree}: they are averaged where both "
    "exist, which halves the noise{extend}.",
    "no clear preferred orientation (f − f_iso = {f}, within ±{margin}): the ring is strongest at |χ| ≈ {chi}° but "
    "nearly as intense elsewhere",
    "no single preferred orientation: strongest at |χ| ≈ {chi}°, but f − f_iso = {f} puts most of the intensity "
    "nearer the sample plane",
    "no single preferred orientation: strongest at |χ| ≈ {chi}°, but f − f_iso = {f} puts most of the intensity "
    "nearer the surface normal",
    "Leaving out |χ| ≥ {chi}°, next to the sample horizon, changes f − f_iso from {a} to {b} ({n}σ_f): f depends on "
    "those bins. There the exit angle αf is smallest, and absorption in the film, the transmission function or a "
    "shadow can lower the intensity; GIMaP corrects none of them.",
    "Without those bins the texture rule (|f − f_iso| against {margin}) would give another verdict.",
    "The radial background under the ring ({background} counts/pixel) was subtracted, scaled like an isotropic ring "
    "(∝ sin χ).",
    "none fits well (best {standard}: {rings} rings, rms {rms} px): the image may show another standard, the energy "
    "or pixel size may be wrong, or the rings are too weak",
    "clear: {standard} ({rings} rings, rms {rms} px) beats {second} ({second_rings} rings, rms {second_rms} px)",
    "clear: {standard} ({rings} rings, rms {rms} px)",
)
"""Wording from earlier analyses, still translated when a saved report is reopened."""


@lru_cache(maxsize=1)
def _ordered() -> tuple[str, ...]:
    return tuple(sorted((*SENTENCES, *_SAVED_SENTENCES), key=lambda template: -len(_FIELD.sub("", template))))


@lru_cache(maxsize=None)
def _pattern(template: str) -> re.Pattern:
    pieces = _FIELD.split(template)  # text, name, text, name, …, text
    return re.compile("".join(re.escape(piece) if index % 2 == 0 else f"(?P<{piece}>.*?)"
                              for index, piece in enumerate(pieces)), re.DOTALL)


_OPTION = r"--[a-z][\w-]*"
_VALUE = r"(?: \d+(?:\.\d+)?| \{\w+\}| (?:giwaxs|gisaxs|saxs)\b)?"  # a number (not a full stop after it), a
# placeholder or a technique
_OPTIONS = tuple((re.compile(pattern), "") for pattern in (
    rf"{_OPTION}, then ",  # (--calibration, then the notes)
    rf"先 ?{_OPTION}，再是",
    rf"\s*[(（]{_OPTION}[^()（）]*[)）]",  # (--incidence-deg), （--keep-incidence）
    rf",? or (?:pass |use )?{_OPTION}{_VALUE}",  # …, or --incidence-deg 0.501; or pass --keep-incidence
    rf"[，,]?\s*或(?:使用)?\s*{_OPTION}{_VALUE}",
))


def without_options(text: str) -> str:
    """``text`` without the command-line options a run also names for ``tools/gimap_agent.py`` (the window has its
    own controls for them, which the same sentence names)."""
    if "--" not in text:
        return text
    for pattern, replacement in _OPTIONS:
        text = pattern.sub(replacement, text)
    return text


def why_words(item: dict) -> str:
    """Why a run raised a point, in the interface language: from its ``parts`` when it carries them (a value of the
    numbers without a model, ``shared/model_free_words``), else ``words`` of its ``why``."""
    parts = item.get("parts")
    if parts:
        notes = [(note[0], note[1]) for note in parts.get("notes") or ()]
        return without_options(row_words(parts["template"], parts.get("values") or {}, tr, parts.get("reason_values"),
                                         notes))
    return words(item.get("why"))


def words(text) -> str:
    """A sentence of a run in the interface language: its own translation, else that of its form
    (``SENTENCES``) with the values as written; else, for a text of several sentences, each sentence so;
    else the sentence as it is. Command-line options are left out (``without_options``)."""
    return without_options(_words(text))


def _words(text) -> str:
    text = str(text or "")
    if not text or current_language() == DEFAULT_LANGUAGE:
        return text
    exact = tr(text)
    if exact != text:
        return exact
    pieces = _SENTENCE_BREAK.split(text)
    if len(pieces) > 1:  # a hint of several sentences, each of a known form (a Chinese text needs no spaces);
        shown = [_sentence(piece) for piece in pieces]  # first, so a form's last value cannot swallow the rest
        if all(piece is not None for piece in shown):
            return ("" if current_language() == "zh" else " ").join(shown)
    whole = _sentence(text)
    return text if whole is None else whole


def _sentence(text: str):
    """The translation of one sentence (its own, or its form's), or ``None`` when it has neither."""
    exact = tr(text)
    if exact != text:
        return exact
    for template in _ordered():
        found = _pattern(template).fullmatch(text)
        if found is not None:
            values = {name: _value(name, value) for name, value in found.groupdict().items()}
            return trf(template, **values)
    return None


def _value(name: str, value: str) -> str:
    if name in LISTS:
        return ("、" if current_language() == "zh" else ", ").join(words(piece) for piece in value.split(", "))
    return words(value) if name in NESTED else value


def parts(text, separator: str = "; ") -> str:
    """A line of parts joined by ``separator`` (the curve that was fitted), each part in the interface language."""
    pieces = [words(piece) for piece in str(text or "").split(separator)]
    joiner = "；" if current_language() == "zh" and separator.strip() == ";" else separator
    return joiner.join(pieces)


__all__ = ["LISTS", "NESTED", "SENTENCES", "parts", "why_words", "without_options", "words"]
