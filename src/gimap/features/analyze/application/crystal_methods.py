"""Methods paragraphs of the Unit Cell tab (Phases ▸ Unit Cell ▸ Copy Methods Text; Physics and Methods 7.12) and of
d Along the Ring (Fit Peaks in a Window ▸ d Along the Ring… ▸ Copy Methods Text; Physics and Methods 7.15).

Built like the frame's paragraph (``shared/methods_text``): English templates (``Phrase``) with their values, in a
fixed order with fixed digits, said only from what the records hold (a cell fit of ``frame_cell_refinement``; the
record ``ring_spacing_record`` makes, the one written beside the d-along-the-ring table). They follow the frame's
paragraph, which says how the frame was reduced and names the software, and describe the method; the values stay in
the tables and records, each with its status.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping, Optional

from src.gimap.shared.methods_text import SENTENCES, Listing, Phrase, render

from ..domain.crystal.cell_observations import AMBIGUOUS as SHARED_REASON
from .cell_refinement import SET_BY_HAND

CELL_PEAKS = ("The {system} unit cell of {phase} was refined by weighted least squares (weights 1/σ² of the fitted "
              "peak centres) to the radial positions of {n} assigned peaks ({hkls}), q = 2π √(hᵀMh) for the "
              "reciprocal metric M of the cell{shift}.")
CELL_SPOTS = ("The {system} unit cell of {phase} was refined by weighted least squares (weights 1/σ² of the measured "
              "positions) to the positions of {n} assigned spots on the detector ({hkls}), q = 2π √(hᵀMh) for the "
              "reciprocal metric M of the cell{shift}.")
SHIFT_FITTED = ", with an additive zero shift of q fitted with it"
SHIFT_FIXED = "; there were too few peaks to fit an additive zero shift of q with it, so none was applied"
SHARED_LEFT = ("{n} peaks whose windows hold reflections of more than one family were left out, since texture changes "
               "the share of each family in an unresolved peak.")
SHARED_LEFT_ONE = ("One peak whose window holds reflections of more than one family was left out, since texture "
                   "changes the share of each family in an unresolved peak.")
OTHERS_LEFT = "{n} further measured peaks could not be assigned to one reflection and were not used."
OTHERS_LEFT_ONE = "One further measured peak could not be assigned to one reflection and was not used."
TRANSMITTED = ("The positions are those of the waves transmitted into a film of critical angle αc = {angle}° "
               "(refraction of the incident and exit beams, q∥ conserved).")
KINEMATIC = "The positions are kinematic q; refraction in the film was not included."
REFRACTION_TRIAL = ("To estimate the effect of refraction, the positions were measured again and the cell refitted "
                    "with refraction in a film of αc = {angle}°{origin}.")
FROM_CIF = " (from the composition and density of the CIF)"
REFERENCE = "Strains are given relative to the cell of the CIF ({cell}){errors}."
REFERENCE_EDITED = ("The reflections were assigned with a cell edited from that of the CIF ({cell}); strains are given "
                    "relative to the cell of the CIF ({reference}){errors}.")
REFERENCE_TYPED = "Strains are given relative to the cell entered ({cell})."
WITH_ERRORS = ", whose uncertainties are included in those of the strains"
FIBRE = ("Directional strains in the plane and along the surface normal were fitted with the fibre axis ({axis}) of "
         "the pole figure held fixed, to the peak positions in the in-plane and out-of-plane sectors.")
CELL_ERRORS = ("The uncertainties are statistical (1σ), from the covariance of the fit scaled by max(1, χ²ᵣ) and "
               "propagated to the cell lengths and the volume; refitting with each peak left out in turn gives the "
               "sensitivity to any single assignment. They do not include the uncertainty of the wavelength or of "
               "the sample–detector distance, which scale every length by nearly the same fraction.")

SPACING = ("The spacing of the reflection at q = {q} Å⁻¹ was measured along its ring: the window q = {low}–{high} "
           "Å⁻¹ was fitted again in sectors of 10° of χ, the polar angle ψ of q from the surface normal, from −90° "
           "to 90°, with the peak shapes{halo} of the fit of the full ring and free centres, widths, areas and "
           "straight background.")
SPACING_HALO = " and the amorphous halo"
LINE = ("d(ψ) = d⊥ + (d∥ − d⊥) sin²ψ was fitted by weighted least squares to the spacing at each |χ|, the mean of "
        "the two sides of the beam where both were measured ({used} directions, sin²ψ = {low}–{high}); d⊥ is the "
        "spacing of planes parallel to the substrate, d∥ that of planes normal to it.")
SIDES_APART = ("Because the two sides of the beam differed beyond their errors, only the directions measured on both "
               "sides entered the line.")
SPACING_REFRACTED = "q_z was corrected for refraction in a film of critical angle αc = {angle}°."
SPACING_KINEMATIC = "q_z was not corrected for refraction in the film."
SPACING_ERRORS = ("The uncertainties are statistical (1σ), from the sector fits and the scatter about the line "
                  "(covariance scaled by max(1, χ²ᵣ)); the distance and the wavelength cancel in (d∥ − d⊥)/d⊥, and "
                  "the change for a vertical beam-centre error of 1 pixel was computed from the geometry.")
NO_CELL_METHODS = "No methods text: no cell was refined for this phase."
NO_SPACING_METHODS = "No methods text: d⊥ and d∥ were not determined."



def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _cell_text(cell: Iterable[Any]) -> str:
    a, b, c, alpha, beta, gamma = (float(value) for value in cell)
    lengths = f"a = {a:.6g} Å, b = {b:.6g} Å, c = {c:.6g} Å"
    if any(abs(angle - 90.0) > 1e-6 for angle in (alpha, beta, gamma)):
        lengths += f", α = {alpha:.6g}°, β = {beta:.6g}°, γ = {gamma:.6g}°"
    return lengths


def _hkl(row: Mapping[str, Any]) -> str:
    """``110``; with a negative index or one of two digits, spaced: ``1 0 -2``, ``1 0 12``."""
    values = [int(value) for value in row["hkl"]]
    spaced = any(value < 0 or value >= 10 for value in values)
    return (" " if spaced else "").join(map(str, values))


def cell_methods_sentences(fit: Mapping[str, Any]) -> list[Phrase]:
    """The sentences for one phase's cell fit (``[]`` when the cell was not refined)."""
    rows = [row for row in (fit or {}).get("residuals") or () if row.get("hkl")]
    if not fit or not fit.get("ok") or not rows:
        return []
    spots = all(row.get("q_parallel") is not None and row.get("qz") is not None for row in rows)
    shift = Phrase(SHIFT_FITTED) if fit.get("zero_shift_fitted") else Phrase(SHIFT_FIXED)
    sentences = [Phrase(CELL_SPOTS if spots else CELL_PEAKS, {
        "system": Phrase(str(fit.get("system") or "")), "phase": str(fit.get("phase") or ""), "n": len(rows),
        "hkls": Listing(tuple(_hkl(row) for row in rows)), "shift": shift})]
    excluded = list(fit.get("excluded") or ())
    shared = sum(row.get("reason") == SHARED_REASON for row in excluded)
    others = len(excluded) - shared
    if shared:
        sentences.append(Phrase(SHARED_LEFT_ONE) if shared == 1 else Phrase(SHARED_LEFT, {"n": shared}))
    if others:
        sentences.append(Phrase(OTHERS_LEFT_ONE) if others == 1 else Phrase(OTHERS_LEFT, {"n": others}))
    angle = _number((fit.get("q_axis") or {}).get("critical_angle_deg"))
    sentences.append(Phrase(TRANSMITTED, {"angle": f"{angle:.3g}"}) if angle else Phrase(KINEMATIC))
    trial = fit.get("refraction_sensitivity") or {}
    trial_angle = _number(trial.get("critical_angle_deg"))
    if trial.get("available") and trial_angle and not angle:
        origin = Phrase(FROM_CIF) if trial.get("source") and trial.get("source") != SET_BY_HAND else ""
        sentences.append(Phrase(REFRACTION_TRIAL, {"angle": f"{trial_angle:.3g}", "origin": origin}))
    spec = fit.get("phase_spec") or {}
    start, reference = spec.get("cell"), spec.get("reference_cell")
    errors = Phrase(WITH_ERRORS) if any(value is not None for value in spec.get("reference_cell_errors") or ()) else ""
    if (reference or start) and not spec.get("source"):  # a cell typed in Phases (Add Cell), no CIF
        sentences.append(Phrase(REFERENCE_TYPED, {"cell": _cell_text(reference or start)}))
    elif start and reference and any(abs(float(x) - float(y)) > 1e-6 for x, y in zip(start, reference)):
        sentences.append(Phrase(REFERENCE_EDITED, {"cell": _cell_text(start), "reference": _cell_text(reference),
                                                   "errors": errors}))
    elif reference or start:
        sentences.append(Phrase(REFERENCE, {"cell": _cell_text(reference or start), "errors": errors}))
    fibre = fit.get("fibre_strain") or {}
    if fibre.get("ok") and fibre.get("axis_hkl"):
        sentences.append(Phrase(FIBRE, {"axis": " ".join(str(int(v)) for v in fibre["axis_hkl"])}))
    sentences.append(Phrase(CELL_ERRORS))
    return sentences


def spacing_methods_sentences(record: Mapping[str, Any]) -> list[Phrase]:
    """The sentences for a determined d along the ring (``[]`` otherwise); ``record`` as ``ring_spacing_record`` makes
    it (the record written beside the table, with ``halo`` and ``sides_apart``)."""
    window = [_number(value) for value in (record or {}).get("window_q_inv_A") or ()]
    q, used = _number((record or {}).get("peak_q_inv_A")), (record or {}).get("sectors_used")
    span = [_number(value) for value in (record or {}).get("sin2_psi_range") or ()]
    if (not record or record.get("not_determined") or len(window) != 2 or None in window or q is None
            or not used or len(span) != 2 or None in span):
        return []
    low, high = sorted(window)
    sentences = [Phrase(SPACING, {"q": f"{q:.4g}", "low": f"{low:.4g}", "high": f"{high:.4g}",
                                  "halo": Phrase(SPACING_HALO) if record.get("halo") else ""}),
                 Phrase(LINE, {"used": int(used), "low": f"{min(span):.2f}", "high": f"{max(span):.2f}"})]
    if record.get("sides_apart"):
        sentences.append(Phrase(SIDES_APART))
    angle = _number(record.get("critical_angle_deg"))
    sentences.append(Phrase(SPACING_REFRACTED, {"angle": f"{angle:.3g}"}) if angle else Phrase(SPACING_KINEMATIC))
    sentences.append(Phrase(SPACING_ERRORS))
    return sentences


def _text(sentences: list[Phrase], translate: Callable[[str], str]) -> str:
    text = ""
    for sentence in sentences:
        said = render(sentence, translate)
        text = str(translate(SENTENCES)).format(a=text, b=said) if text else said
    return text


def cell_methods_text(fit: Mapping[str, Any], translate: Callable[[str], str] = str) -> str:
    """The paragraph of one phase's cell fit (``""`` when not refined), every template through ``translate``."""
    return _text(cell_methods_sentences(fit), translate)


def spacing_methods_text(record: Mapping[str, Any], translate: Callable[[str], str] = str) -> str:
    """The paragraph of a d along the ring (``""`` when not determined), every template through ``translate``."""
    return _text(spacing_methods_sentences(record), translate)


TEMPLATES = tuple(dict.fromkeys(value for name, value in globals().items() if name.isupper()
                                and isinstance(value, str) and name not in ("SENTENCES", "SHARED_REASON",
                                                                            "SET_BY_HAND")))
"""Every template a paragraph can use (each needs its translation)."""

__all__ = ["NO_CELL_METHODS", "NO_SPACING_METHODS", "SHARED_REASON", "TEMPLATES", "cell_methods_sentences",
           "cell_methods_text", "spacing_methods_sentences", "spacing_methods_text"]
