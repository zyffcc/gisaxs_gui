"""The answer of an automatic analysis at a glance: the top of the Results tab.

A card of a few rows, each a name, a mark and the value: ✓ the value can be used as it is, ! it needs a look (the
reason follows the value), — nothing was found or nothing applies. Only the marks are coloured; the values are plain
text that can be selected. Under the card, **To check** lists the points of the report a person looks at, one line
each, with what to do in its tooltip. Every mark is read from a field of the report (a GISAXS fit's quality from
``gisaxs_choice.poor_fit``, as Fitting judges it, which also takes the ✓ from R and D): no threshold of its own except
the shares that make a population ``MINOR`` or ``NEGLIGIBLE``.

GISAXS: the length scale 2π/q*, the model, the radius of each population (its share of the scattered intensity when
there are several), the paracrystal distance D, χ²ᵣ and αi. GIWAXS: the peaks, the phases, the orientation of each
analysed ring and each phase, and αi.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QFrame, QGridLayout, QLabel, QVBoxLayout, QWidget

from src.gimap.app.presentation.i18n import current_language, tr, trf
from src.gimap.shared import fit_names
from src.gimap.shared.mesophase import LATTICES
from src.gimap.shared.mesophase_text import ALSO, IN_PLANE, NEXT_STRUCTURE, NOT_JUDGED, NOT_SEEN, SUBSCRIPTS, fill
from src.gimap.shared.rod_ring_text import ROW_NAME as ROD_RING_NAME
from src.gimap.shared.rod_ring_text import ROW_TIP as ROD_RING_TIP
from src.gimap.shared.rod_ring_text import rings_structure, rod_ring_row, rod_ring_text
from src.gimap.shared.mesophase import PROMINENT_SHARE
from src.gimap.shared.numbers import format_number, significant
from src.gimap.shared.orientation_notes import background_above, range_ends, two_shares, wide_range

from ..application import chosen_solution, rivals
from ..application.giwaxs_summary import one_peak_phases, review_count
from ..application.powder_procedure import STRUCTURE_WHY, structure_said, width_range
from ..application.gisaxs_choice import (GIVEN_SHAPE_RADIUS_ERROR, NEGLIGIBLE_SHARE, component_estimate,
                                         interval, main_population, misfit,
                                         model_probability, model_spread, poor_fit, radius_error, second_search_values,
                                         undecided_values, weight_text)
from ..application.peak_status import no_detection, search_problem
from ..application.report_numbers import gisaxs_chi2
from ..domain.orientation import NO_ORIENTED_PART, oriented_share
from .guided_inputs import angle_note, incidence_line, transmission_geometry
from .guided_populations import (MAY_BE_BIASED, SPAN, UNDETERMINED_FLAGS, WITHIN, left_aside, population_facts,
                                 share_percent, span_text, tentative_text)
from .guided_text import attention_title, label, ring_summary
from .guided_words import why_words, words

OK, CHECK, NONE, PARTIAL = "ok", "check", "none", "partial"
D_TIP = "Mean centre-to-centre distance between neighbours (paracrystal; the gap is D − 2R)"
NO_INTERVAL = "68 % interval unavailable"
MARKS = {OK: ("✓", "success"), CHECK: ("!", "warning"), NONE: ("—", "muted"), PARTIAL: ("≈", "info")}
"""PARTIAL: a usable answer that is a range or lacks a part (a ring's f as its systematic range, no pole-fit width)."""
"""A row's mark and the role that colours it."""
MINOR, NEGLIGIBLE = 0.05, NEGLIGIBLE_SHARE
"""A population scattering less than these shares of the intensity is said to be minor, or negligible (then its
radius is not given: a share this small fixes it hardly at all)."""
SPACING_TIP = ("At |qy| = {q} Å⁻¹. A length the curve shows (2π/q* of its side maximum or shoulder): not necessarily "
               "the particle spacing.")
RISE_TIP = ("The cut falls from qy = 0 and rises to the end of the measured range, highest from |qy| = {start} to "
            "{end} Å⁻¹: a side maximum the end of the detector cuts off, unless the image shows scattering near the "
            "edge of the detector. A shorter sample–detector distance, or the frames in which the peak has moved "
            "inside the range, give its position.")
ORDERED_VALUE = "{structure}: maxima at {ratios}, {length} {a} nm"
ORDERED_VALUE_D = "{structure}: maxima at {ratios}, d{index} = {d} nm, {length} {a} nm"
ORDERED_SPACING_TIP = ("At |qy| = {q} Å⁻¹: the strongest maximum of the cut. The ordered structure (next row) gives d "
                       "and the lattice length from all its reflections.")
ORDERED_TIP = ("The maxima of I(qy) stand at the ratios of this lattice's reflections: the cut is consistent with it, "
               "which does not prove it. Fit Peaks in a Window (Analyze menu) fits the reflections: the spacing with "
               "its uncertainty and the lateral coherence length L∥.")
ORDERED_NOT_FITTED = "Not fitted: Bragg reflections, which a particle model does not describe"
ORDERED_NOT_FITTED_TIP = ("Fit Peaks in a Window (Analyze menu) fits the reflections. If the maxima come from particles "
                          "after all, choose the particle shape below and run again.")
RINGS_SPACING_TIP = ("At |qy| = {q} Å⁻¹: the strongest maximum of the cut, which for rings is not a spacing. The rings "
                     "(row above) give d and the lattice length from 2π/|q| of all their reflections.")
RINGS_TIP = ("The maxima stand at the ratios of this lattice's reflections in |q| = (q_y² + q′_z²)^½, and no rod "
             "continues above the rings through the first: domains of every orientation, consistent with this lattice, "
             "which does not prove it. The ± joins the maxima's positions and the spread of q′_z over the cut's rows.")
RINGS_CONFIRM = ("Without the film's critical angle the rings are read at αc = the middle of the cut's band: set it "
                 "(Mask & corrections ▸ Corrections ▸ Refraction in the film, αc) to confirm them.")
RINGS_CONFIRM_SET = ("The maxima index no lattice at the film's αc in Refraction in the film, so the rings are read "
                     "at αc = the middle of the cut's band: check that αc (Mask & corrections ▸ Corrections ▸ "
                     "Refraction in the film).")
RINGS_NOT_FITTED = "Not fitted: rings of an ordered structure, which a particle model does not describe"
RINGS_LENGTH_VALUE = "{d} nm at the cut's maximum: not the ring spacing"
RINGS_NOT_FITTED_TIP = "If the maxima come from particles after all, choose the particle shape below and run again."
SHARE = "{percent} % of the intensity"
MINOR_SHARE = "minor: {percent} % of the intensity"
NEGLIGIBLE_SHARE = "— {family}: negligible ({percent} % of the intensity)"
SHARE_TIP = ("The shares are of the model's intensity over the fitted points; the rest is the background, the beam "
             "tail and the diffuse scattering of the fit.")
"""Under the tooltip of a radius said with its share: the shares of the populations do not add up to 100 %."""
NOT_USED = "— {family}: not used (Scale 0)"
CHECK_HINT = "Under each point: what to do next."
NO_RING_ROW = "No ring above the background"
BACKGROUND_ABOVE_ROW = "Background beside the ring above it"
"""rDoC far below zero: not an absent ring, a background measured where it is higher (``background_above``)."""
UNDECIDED = "not determined (this fit {value} nm; others of this model {values} nm)"
UNSETTLED = "not determined (this fit {value} nm)"
"""A value the curve does not fix leads with that, not with the number a novice would read first (Gemini, round 9)."""
NOT_UNIQUE = "{chi} — other models or values fit as well"
OVER_MODELS = "{low}–{high} nm over the probable models"
OVER_MODELS_TIP = ("R of the population that accounts for most of the curve, in each of the {models} probable models "
                   "({percent} % of the weight): the size depends on the particle shape assumed. If you know the "
                   "shape, give it (Particle shape in Results) and run again, or refine a model in Fitting.")
OVER_MODELS_D_TIP = ("D of the population that accounts for most of the curve, in each of the {models} probable models "
                     "({percent} % of the weight): the distance depends on the model assumed.")
MODEL_FAILED = {"poor": "does not describe the cut: none of its values is a measurement",
                "unconverged": "the fit did not converge: none of its values is a measurement"}
FIT_DOUBTS = {
    "poor": ("from a poor fit: not a measurement",
             "None of the compositions tried describes the cut (Fit quality χ²ᵣ below), so this value is not a "
             "measurement. To check says what to try."),
    "systematic": ("the model leaves out part of the curve: look at the residuals first",
                   "The residuals lie on one side along stretches of the curve: the model leaves out something the "
                   "curve shows. Look at the fit over the curve (the Results tab, fit_curve.csv) before you quote this "
                   "value."),
    "unconverged": ("the fit did not converge: not a measurement",
                    "The fit stopped before it converged, so this value is not a measurement. Refine the model in "
                    "Fitting."),
}
"""The reason on the R and D rows of a fit whose values cannot be quoted as they are (``_doubted``), and its tooltip."""
SIZE_UNSETTLED = "tentative: the size of a population is not determined"
SIZE_UNSETTLED_TIP = ("A composition with a population whose size the curve does not determine is one description of "
                      "the curve, not a finding about the sample. Refine the model you expect in Fitting.")
RANK_MAY_CHANGE = ("Several solutions fit this curve about equally well: another computer, or a slightly different "
                   "angle or cut, may put a different one first.")
"""The model of a solution with a population whose R is not determined (``_unsettled``)."""
OWN_SIZE = "{name} of its population not determined"
NEEDS_RADIUS = "not determined: it needs {name}, which is not determined"
SEE_LENGTH = "see the length scale 2π/q* = {d} nm above: not necessarily the spacing"
"""A D whose population's R is not determined: no number on the row (the one fitted holds only for the radius it
assumed; in the tooltip), and the model-free length beside it — not called the spacing."""
THIS_FIT_D = "This fit gives D = {value} nm, for the radius it assumed."
SHAPE_NEXT = ("if you know the particle shape (SEM, TEM), choose it under Particle shape (GISAXS) and press Run Again "
              "with These Answers")
"""The next step on the row of a radius the curve does not determine, when the run was given no shape."""
WITH_SPACING = "(S): with a structure factor — the distance D between neighbours is fitted with the particles."
SPACING_WORDS = "(S, with a distance D between neighbours)"
"""The Model row says once in words what the letter of the model's name means (the table and files keep ``(S)``)."""
OPEN_RADIUS_TIP = ("A 68 % interval in Fit details is of this model only: fits with another particle shape or "
                   "composition put this radius elsewhere.")
DISORDERED = "σnn/D at its upper bound: the curve shows no neighbour order"
SEARCHED_D = "a second search of the same model gives {value} nm"
"""The other D of a solution of the second search that fits about as well (``gisaxs_choice.second_search_values``)."""
SHAPE_OPEN = "tentative: spheres of a similar radius may describe this cut as well"
SHAPE_OPEN_TIP = ("At this size (q_z·R above 2) the cut of upright cylinders and that of spheres of a similar radius look "
                  "alike: the cut does not tell the shape. Refine both shapes in Fitting and compare.")
"""The model of a solution with an upright cylinder flagged ``cyl_sphere``; its R row says ``SPHERES_TOO``."""
SPHERES_TOO = "may stand for spheres of a similar radius"
UNCONVERGED = {"bic": "the sampling of the fit did not converge", "low_ess": "few effective samples: rough interval"}
"""A radius of a solution whose posterior sampling did not converge (``bic``) or drew few effective samples
(``low_ess``): a point to check, not ✓, with the reason."""
BEFORE = "the run before on this frame: {chi} ({inputs})"
ON_SUBSTRATE, NO_SUBSTRATE, SHAPE_GIVEN = "on {substrate}", "substrate not given", "{shape} given"
NO_SHAPE = "shape not given"
GIVEN_SHAPES = {"sphere": "spheres", "vertical_cylinder": "upright cylinders"}
"""The χ²ᵣ of the run before on the same frame (``guided_frames.remember_fit_before``), said after this one's: a run
again with a substrate or a shape is compared by the two χ²ᵣ, as the fit's notes ask."""
WITHIN_TIP = ("At this q_z·R the 68 % interval of the radius is narrower than its error. On cuts simulated on Si and "
              "fitted as this one was (the right shape given, no substrate), 9 of 10 such radii lay within this "
              "percentage of the truth.")
SPAN_TIP = ("At this q_z·R, on cuts simulated on Si and fitted as this one was (the right shape given, no substrate), "
            "9 of 10 radii lay within about {percent} % of the truth. This fit's 68 % interval is wider than that, so "
            "it is the error given.")
"""A D whose population's R is not determined: the distance of particles of unknown size is not determined either."""


@dataclass(frozen=True)
class Row:
    name: str
    value: str
    mark: str = OK
    tip: str = ""


def _percent(share: float) -> str:
    return share_percent(share)


def _joined(items) -> str:
    return ("；" if current_language() == "zh" else "; ").join(items)


def _bracketed(text: str) -> str:
    return (f"（{text}）" if current_language() == "zh" else f" ({text})") if text else ""


def _kinds(solution: dict, key: str, slot: int) -> set:
    """The kinds of the flags that name ``key`` of population ``slot`` (``unconstrained:D_2``)."""
    found = set()
    for flag in solution.get("flags") or ():
        kind, names = fit_names.flag_names(flag)
        if any(fit_names.split_name(name) == (key, slot) for name in names):
            found.add(kind)
    return found


def _at_bound(solution: dict, key: str, index: int, side: str | None = None) -> bool:
    return any(item.get("parameter") == key and item.get("component") == index
               and (side is None or item.get("bound") == side) for item in solution.get("at_bounds") or ())


def _left_aside(fact: dict, count: int) -> bool:
    """A population the solution does not use, or one that scatters a negligible share: its row gives no radius."""
    return left_aside(fact, count)


def _unsettled(fact: dict, count: int) -> bool:
    """A population in use whose R the curve does not determine (competing values or undetermined)."""
    return not _left_aside(fact, count) and bool(fact["competing"] or fact["undetermined"])


def _radius(fact: dict, count: int, spread: dict | None = None, shape_known: bool = False) -> Row:
    """The R row; ``spread`` (``model_spread``, for the main population): the range over the probable models, said
    after the value and its model and before any reason. A radius with no error stated, no interval and no such
    range gets no ✓ (as the D row)."""
    name = "R" if count == 1 else f"R ({fact['number']})"
    family, share = fact["name"], fact["share"]
    if fact["absent"]:
        return Row(name, trf(NOT_USED, family=family), NONE)
    portion = ""
    if count > 1 and share is not None:
        if share < NEGLIGIBLE:
            return Row(name, trf(NEGLIGIBLE_SHARE, family=family, percent=_percent(share)), NONE)
        portion = trf(MINOR_SHARE if share < MINOR else SHARE, percent=_percent(share))
    reasons = [tr(MAY_BE_BIASED)] if fact["biased"] and not (fact["competing"] or fact["undetermined"]) else []
    open_ = fact["competing"] or fact["undetermined"]
    within = ("" if open_  # a radius not determined has no error to state
              else trf(WITHIN, percent=f"{100 * fact['within']:.0f}") if fact["within"]
              else trf(SPAN, span=fact["span"]) if fact.get("span")
              else trf(SPAN, span=fact["interval"]) if fact.get("interval") else "")
    if fact["shape_open"]:
        reasons.append(tr(SPHERES_TOO))
    if fact.get("unconverged") in UNCONVERGED and not open_:
        reasons.append(tr(UNCONVERGED[fact["unconverged"]]))
    reasons += fact["others"]
    if not within and not spread and not open_:  # a number without its uncertainty is no ✓
        reasons.append(tr(NO_INTERVAL))
    if open_ and not shape_known:  # the way forward: a shape the person knows
        reasons.append(tr(SHAPE_NEXT))
    if fact["competing"]:
        lead = trf(UNDECIDED, value=fact["radius"], values=fact["competing"])
    elif fact["undetermined"]:
        lead = trf(UNSETTLED, value=fact["radius"])
    else:
        lead = f"{fact['radius']} nm"
    value = " · ".join(part for part in (lead, within, family, portion) if part)
    unsure = reasons or open_  # a stated error is an answer, not a doubt
    tip = (tr(OPEN_RADIUS_TIP) if open_
           else tr(WITHIN_TIP) if fact["within"]
           else trf(SPAN_TIP, percent=f"{100 * GIVEN_SHAPE_RADIUS_ERROR:.0f}") if fact.get("span") else "")
    if portion:  # (the populations' shares leave out the background terms)
        tip = "\n".join(part for part in (tip, tr(SHARE_TIP)) if part)
    if spread and not open_:  # how far the model moves it
        value += " · " + trf(OVER_MODELS, low=f"{spread['low']:.3g}", high=f"{spread['high']:.3g}")
        tip = "\n".join(part for part in (trf(OVER_MODELS_TIP, models=spread["models"],
                                               percent=f"{100 * spread['weight']:.0f}"), tip) if part)
    return Row(name, value + (" — " + _joined(reasons) if reasons else ""), CHECK if unsure else OK, tip)


def _distance(solution: dict, fact: dict, count: int, spacing: dict | None = None,
              spread: dict | None = None) -> Row | None:
    """The D row; ``spread`` (``model_spread`` of D, for the main population): the range over the probable models,
    said after the value and before any reason, is its uncertainty when the fit gave no interval."""
    component = (solution.get("components") or [])[fact["index"]]
    if component.get("D") is None or _left_aside(fact, count):  # its R row says the population is left aside
        return None
    number, index = fact["number"], fact["index"]
    name = "D" if count == 1 else f"D ({number})"
    if _unsettled(fact, count):  # particles of a size not determined have no determined distance either
        value = trf(NEEDS_RADIUS, name="R" if count == 1 else f"R ({number})")
        if spacing:
            value += ("；" if current_language() == "zh" else "; ") + trf(SEE_LENGTH, d=f"{spacing['distance_nm']:.3g}")
        tip = trf(THIS_FIT_D, value=format_number(float(component_estimate(solution, "D", index)), digits=3))
        return Row(name, value, CHECK, tip + "\n" + tr(D_TIP))
    reasons = []
    disordered = _at_bound(solution, "sigma_nn", index, "upper")  # the largest disorder: no peak left to place D
    if disordered:
        reasons.append(tr(DISORDERED))
    elif _at_bound(solution, "sigma_nn", index) or _kinds(solution, "sigma_nn", number) & UNDETERMINED_FLAGS:
        reasons.append(trf("{name} not determined", name="σnn/D"))
    shown = format_number(float(component_estimate(solution, "D", index)), digits=3)  # the refined value, as the table
    unsettled = _at_bound(solution, "D", index) or _kinds(solution, "D", number) & UNDETERMINED_FLAGS or disordered
    searched = [value for key, at, value, _difference in second_search_values(solution) if key == "D" and at == index]
    if searched:  # the other value, as a radius row gives the other fits' radii
        reasons.append(trf(SEARCHED_D, value=format_number(searched[0], digits=3)))
    value = trf(UNSETTLED, value=shown) if unsettled else f"{shown} nm"
    bounds = None if unsettled else interval(solution, "D", index)
    tip = tr(D_TIP)
    if bounds:  # a ✓ says how well: the 68 % interval, as the radius row gives it
        value += " · " + trf(SPAN, span=span_text(*bounds))
    if spread and not unsettled:  # how far the model moves it
        value += " · " + trf(OVER_MODELS, low=f"{spread['low']:.3g}", high=f"{spread['high']:.3g}")
        tip = trf(OVER_MODELS_D_TIP, models=spread["models"], percent=f"{100 * spread['weight']:.0f}") + "\n" + tip
    elif not bounds and not unsettled:  # a number without its uncertainty is no ✓ (the fit gave no interval for it)
        reasons.append(tr(NO_INTERVAL))
    return Row(name, value + (" — " + _joined(reasons) if reasons else ""), CHECK if reasons or unsettled else OK, tip)


def _doubted(row: Row, best: dict) -> Row:
    """``row`` (a value of the fit) with the doubt of the whole fit: no ✓ on a value of a poor or unfinished fit."""
    kind = "unconverged" if not best.get("converged", True) else misfit(best)
    if kind not in FIT_DOUBTS or row.mark == NONE:
        return row
    reason, tip = FIT_DOUBTS[kind]
    head, sep, rest = row.value.partition(" — ")
    first, dot, more = head.partition(" · ")
    if kind != "systematic" and first.endswith(" nm") and not first.startswith(tr("not determined")):
        # not a measurement: “not determined” first, the number of this fit after it (``UNSETTLED``), and not
        # the 68 % interval of a fit that does not describe the curve
        said = [text for text in (trf(SPAN, span="\0").split("\0")[0], trf(WITHIN, percent="\0").split("\0")[0])
                if text]  # (the error a calibration gives a good fit is no error of this one either)
        more = " · ".join(part for part in more.split(" · ") if part and not part.startswith(tuple(said)))
        head = trf(UNSETTLED, value=first[:-3]) + (dot if more else "") + more
    reasons = _joined([tr(reason), rest] if rest else [tr(reason)])
    return Row(row.name, f"{head} — {reasons}", CHECK, "\n".join(part for part in (tr(tip), row.tip) if part))


def _incidence(report: dict) -> list[Row]:
    if transmission_geometry(report) or not report.get("geometry"):
        return []
    # An angle kept against the frame asks nothing more (``check_angle``), but it is not a ✓ either.
    return [Row(tr("Incidence angle αi"), incidence_line(report), CHECK if angle_note(report) else OK)]


def gisaxs_rows(report: dict) -> list[Row]:
    gisaxs = report.get("gisaxs") or {}
    spacing = gisaxs.get("spacing")
    if spacing:
        template = {"maximum": "{d} nm (peak)", "broad_maximum": "{d} nm (broad peak)"}.get(
            spacing.get("kind"), "{d} nm (shoulder)")
        ordered = gisaxs.get("structure") or {}  # (no fit checks it then)
        if ordered.get("rings"):  # (not a spacing: said after the lattice)
            template = RINGS_LENGTH_VALUE
        tip = RINGS_SPACING_TIP if ordered.get("rings") else ORDERED_SPACING_TIP if ordered else SPACING_TIP
        broad = spacing.get("kind") != "maximum"  # (no ±: ≈, as Results says it)
        rows = [Row(tr("Length scale 2π/q*"), trf(template, d=significant(spacing["distance_nm"])),
                    NONE if ordered.get("rings") else PARTIAL if broad else OK, trf(tip, q=f"{spacing['q']:.4g}"))]
    elif rise := gisaxs.get("rise_to_end"):  # a side maximum the end of the detector cuts off: a bound
        rows = [Row(tr("Length scale 2π/q*"), trf("≤ {d} nm (peak beyond the end of the cut)",
                                                    d=f"{rise['bound_nm']:.3g}"), PARTIAL,
                    trf(RISE_TIP, start=f"{rise['from_q']:.4g}", end=f"{rise['end_q']:.4g}"))]
    else:
        rows = [Row(tr("Length scale 2π/q*"), tr("No side maximum or change of slope away from qy = 0"), NONE)]
    ordered = gisaxs.get("structure")
    if ordered:  # (rings: the lattice before the maximum's 2π/q_y, which is no spacing of theirs)
        rows.insert(0 if ordered.get("rings") else len(rows), _ordered_row(ordered))
    oriented = _rod_ring_row(gisaxs.get("rod_ring"))
    if oriented is not None:
        rows.append(oriented)
    fit = gisaxs.get("fit") or {}
    _index, best = chosen_solution(fit)
    if best is None and ordered:
        said = (RINGS_NOT_FITTED, RINGS_NOT_FITTED_TIP) if ordered.get("rings") else \
            (ORDERED_NOT_FITTED, ORDERED_NOT_FITTED_TIP)
        return rows + [Row(tr("Model"), tr(said[0]), NONE, tr(said[1]))] + _incidence(report)
    if best is None:
        return rows + [Row(tr("Model"), tr("Not fitted here: Refine in Fitting fits a model you choose"), NONE)] + \
            _incidence(report)
    solutions = fit.get("solutions") or []
    model = str(best.get("model") or "").replace("_", " ")
    named = model.replace("(S)", tr(SPACING_WORDS), 1)  # (the first: the words once, the letter after)
    others = rivals(solutions, best)
    facts = population_facts(best, undecided_values(solutions, best), radius_error(fit))
    failed = "poor" if poor_fit(best) else "unconverged" if not best.get("converged", True) else ""
    if failed:  # (no ✓ for a model none of whose values is a measurement: To check says what to try)
        rows.append(Row(tr("Model"), f"{named} — {tr(MODEL_FAILED[failed])}", CHECK, tr(FIT_DOUBTS[failed][1])))
    elif others:
        weights = ", ".join(f"{str(r['model']).replace('_', ' ')} ({weight_text(model_probability(r))})"
                            for r in [best, *others])
        rows.append(Row(tr("Model"), f"{named} — {tentative_text(fit, best)}", CHECK,
                        f"{weights}\n{tr(RANK_MAY_CHANGE)}"))
    elif any(_unsettled(fact, len(facts)) for fact in facts):  # the Model row never contradicts the χ²ᵣ row
        rows.append(Row(tr("Model"), f"{named} — {tr(SIZE_UNSETTLED)}", CHECK,
                        f"{tr(SIZE_UNSETTLED_TIP)} {tr(RANK_MAY_CHANGE)}"))
    elif any(fact["shape_open"] and not _left_aside(fact, len(facts)) for fact in facts):
        rows.append(Row(tr("Model"), f"{named} — {tr(SHAPE_OPEN)}", CHECK, tr(SHAPE_OPEN_TIP)))
    else:
        rows.append(Row(tr("Model"), named, OK))
    if "(S)" in model:  # what the letter means, before anything else the row's tooltip says
        rows[-1] = Row(rows[-1].name, rows[-1].value, rows[-1].mark,
                       "\n".join(part for part in (tr(WITH_SPACING), rows[-1].tip) if part))
    spread, main = model_spread(solutions, best), main_population(best)
    for fact in facts:
        rows.append(_doubted(_radius(fact, len(facts), spread if fact["index"] == main else None,
                                     shape_known=bool(fit.get("shape"))), best))
    spacing_spread = model_spread(solutions, best, "D")
    for fact in facts:
        row = _distance(best, fact, len(facts), spacing, spacing_spread if fact["index"] == main else None)
        if row is not None:
            rows.append(_doubted(row, best))
    poor = poor_fit(best) or not best.get("converged", True)  # (as the Needs attention list and Fitting say it)
    chi2 = gisaxs_chi2(best.get("chi2"))
    if others or any(fact["competing"] or fact["undetermined"] for fact in facts):  # a good χ² is not a unique answer
        chi2 = trf(NOT_UNIQUE, chi=chi2)
    before = fit.get("before") or {}
    if before.get("chi2") is not None:  # the run before on this frame: the two χ²ᵣ side by side
        chi2 += " · " + trf(BEFORE, chi=gisaxs_chi2(before["chi2"]), inputs=_inputs_of(before))
    rows.append(Row(tr("Fit quality χ²ᵣ"), chi2, CHECK if poor else OK, tr(fit_names.CHI2_DEFINITION)))
    return rows + _incidence(report)


def _inputs_of(before: dict) -> str:
    """What the run before was given, in a few words: its substrate and shape, or neither."""
    parts = [trf(ON_SUBSTRATE, substrate=before["substrate"]) if before.get("substrate") else tr(NO_SUBSTRATE)]
    if before.get("shape"):
        shape = str(before["shape"])
        parts.append(trf(SHAPE_GIVEN, shape=tr(GIVEN_SHAPES.get(shape, shape.replace("_", " ")))))
    else:  # (both inputs said: the run before may differ in either)
        parts.append(tr(NO_SHAPE))
    return ("，" if current_language() == "zh" else ", ").join(parts)


def _rod_ring_row(record) -> "Row | None":
    """Whether the first reflection is a Bragg rod or a ring up the frame (``shared/rod_ring_text``)."""
    shown = rod_ring_row(record)
    if shown is None:
        return None
    template, values, mark = shown
    said = rod_ring_text(record)
    tip = "\n".join(([trf(said[0], **said[1])] if said is not None else []) + [tr(ROD_RING_TIP)])
    return Row(tr(ROD_RING_NAME), trf(template, **values), {"ok": OK, "check": CHECK}.get(mark, NONE), tip)


def _ordered_row(ordered: dict) -> Row:
    """The ordered structure the maxima of the cut are consistent with, its notes and what it means in the tooltip."""
    if ordered.get("rings"):  # (indexed in |q|: ``shared.rod_ring_text``)
        unseen = ordered.get("not_seen_text") or ordered.get("not_seen")
        notes = [fill(NOT_SEEN, {"ratios": unseen}, tr)] if unseen else []
        notes += [fill(ALSO, {"structure": other, "unseen": unseen}, tr) for other, unseen in ordered.get("also") or ()]
        confirm = ([tr(RINGS_CONFIRM_SET if ordered.get("critical_set_deg") is not None else RINGS_CONFIRM)]
                   if ordered.get("tentative") else [])
        decide = [tr(NEXT_STRUCTURE)] if ordered.get("also") else []
        return Row(tr("Ordered structure"), fill(*rings_structure(ordered), tr),
                   CHECK if ordered.get("tentative") or ordered.get("also") else OK,
                   "\n".join([*notes, *decide, *confirm, tr(RINGS_TIP)]))
    lattice = next((item for item in LATTICES if item.key == ordered.get("structure")), None)
    name = lattice.name if lattice is not None else str(ordered.get("structure"))
    a = format_number(float(ordered["a_A"]) / 10.0, float(ordered["a_err_A"]) / 10.0)
    values = {"structure": tr(name), "ratios": ordered.get("ratios", ""), "length": tr(ordered.get("a_is", "")), "a": a}
    if lattice is not None and ordered.get("d1_A") is not None and ordered.get("structure") != "lamellae":
        value = trf(ORDERED_VALUE_D, index=SUBSCRIPTS.get(lattice.first, lattice.first),
                    d=format_number(float(ordered["d1_A"]) / 10.0, float(ordered["d1_err_A"]) / 10.0), **values)
    else:  # (lamellae: d is the lattice length)
        value = trf(ORDERED_VALUE, **values)
    unseen = ordered.get("not_seen_text") or ordered.get("not_seen")
    notes = [fill(NOT_SEEN, {"ratios": unseen}, tr)] if unseen else []
    if ordered.get("left_out_inv_A"):  # the weak maxima the second pass of the test left out
        notes.append(fill(NOT_JUDGED, {"q": ", ".join(f"{q:.4g}" for q in ordered["left_out_inv_A"]),
                                       "share": f"{100 * PROMINENT_SHARE:.0f}"}, tr))
    notes += [fill(ALSO, {"structure": other, "unseen": unseen}, tr) for other, unseen in ordered.get("also") or ()]
    decide = [tr(NEXT_STRUCTURE)] if ordered.get("also") else []
    tip = "\n".join([*notes, *decide, tr(ORDERED_TIP), tr(IN_PLANE)])
    return Row(tr("Ordered structure"), value, CHECK if ordered.get("also") else OK, tip)


MISFIT_REASON = "joint or ring reduced χ² exceeds 5"
"""The reason (``domain/crystal/texture.py``) whose next step is where the fit misses (features do not import each
other: the English text)."""
MISFIT_HORIZON = ("the fit misses most at |χ| = {chi}°, near the horizon: set Fit up to χ to about {limit}° in Pole "
                  "Figure with Crystal orientation (from phase), and fit again")
MISFIT_AT = "the fit misses most at χ = {chi}° ({sigma}σ): look at the pole figure there (Pole Figure)"
HORIZON_DEG = 60.0
"""A largest misfit at |χ| this far from the normal or farther lies near the horizon, where refraction, absorption
and the sample's edge bend the measured pole figure: the next step leaves it out."""


def _misfit_step(fit: dict) -> str:
    """Where the orientation fit misses most, as the next step, when a χ² above its limit is why it is not
    determined; ``""`` otherwise."""
    if MISFIT_REASON not in (fit.get("reasons") or ()):
        return ""
    limit = fit.get("max_reduced_chi2") or 5.0
    rings = [ring for ring in fit.get("rings") or () if _finite_residual(ring.get("largest_residual"))]
    above = [ring for ring in rings if ring.get("reduced_chi2") is None or ring["reduced_chi2"] > limit]
    misses = [ring["largest_residual"] for ring in above or rings]  # (only the joint χ² above it: every ring)
    if not misses:
        return ""
    worst = max(misses, key=lambda item: abs(float(item["observed_minus_fit_sigma"])))
    chi = float(worst["chi_deg"])
    if abs(chi) >= HORIZON_DEG:
        return trf(MISFIT_HORIZON, chi=f"{abs(chi):.0f}", limit=f"{5 * int((abs(chi) - 10.0) // 5):d}")
    return trf(MISFIT_AT, chi=f"{chi:.0f}", sigma=f"{float(worst['observed_minus_fit_sigma']):+.0f}")


def _finite_residual(residual) -> bool:
    """A largest residual with a finite χ and size (a ring fitted without one has none)."""
    try:
        return bool(residual) and math.isfinite(float(residual["chi_deg"])) and math.isfinite(
            float(residual["observed_minus_fit_sigma"]))
    except (KeyError, TypeError, ValueError):
        return False


def _phase_row(fit: dict) -> Row:
    """The orientation fitted for one phase over all its rings (not determined: why, and where the fit misses)."""
    name = trf("Orientation of {phase}", phase=fit.get("phase") or "?")
    populations = []
    for pop in fit.get("populations") or ():
        axis = pop.get("axis")
        plane = "(" + " ".join(str(int(v)) for v in axis) + ")" if axis else ""
        width = format_number(pop.get("fwhm_deg"), pop.get("fwhm_err_deg"))
        share = format_number(100 * pop["fraction"], 100 * pop["fraction_err"]) if pop.get("fraction_err") is not None \
            else format_number(100 * (pop.get("fraction") or 0.0))
        populations.append(trf("{plane} FWHM {width}° · {share} %", plane=plane, width=width, share=share).strip())
    found = " / ".join(populations) or tr("isotropic material only")
    if fit.get("determined"):
        return Row(name, found, OK)
    reasons = _joined(words(str(reason)) for reason in fit.get("reasons") or ())
    step = _misfit_step(fit)
    value = tr("not determined") + _bracketed(reasons) + (" · " + step if step else "")
    return Row(name, value, CHECK, trf("Values of the preferred candidate, for diagnosis only: {values}", values=found))


RANDOM_PREFIX = NO_ORIENTED_PART.split(":")[0]
RANDOM_ROW = "no preferred orientation: f = {f}, as a random ring over the measured χ gives ({iso})"
"""The row of a ring random within its errors (``random_texture``)."""


def _ring_row(ring: dict) -> Row:
    """One analysed ring: the measured Hermans f (a value, or its systematic range when the measured χ range leaves it
    open) and the pole fit's width and oriented share when that fit is determined. ✓ when all are given, ≈ for a
    range or a missing width, ! when f itself is not determined; — when no ring stands above the background (the
    answer is rDoC, near 0)."""
    pole = ring.get("pole_figure") or {}
    parts, gaps, mark = [], [], OK
    limits = wide_range(pole.get("systematics") or {})
    if pole.get("ring_not_determined"):
        crystallinity = pole.get("relative_crystallinity") or {}
        above = background_above(crystallinity)  # (a point to check, with what to do: not the answer "no ring")
        parts.append(tr(BACKGROUND_ABOVE_ROW if above else NO_RING_ROW))
        if crystallinity.get("measured") is not None and not above:  # (far below zero: no rDoC, the tooltip says)
            parts.append("rDoC = " + format_number(crystallinity["measured"], crystallinity.get("measured_err")))
        summary, detail = ring_summary(ring)
        return Row(trf("Ring {q} Å⁻¹", q=f"{float(ring['q']):.3f}"), " · ".join(parts), CHECK if above else NONE,
                   summary + ("\n" + detail if detail else ""))
    if ring.get("herman") is not None and str(ring.get("texture") or "").startswith(RANDOM_PREFIX):
        summary, detail = ring_summary(ring)  # (a random ring: the pole fit's tiny or very broad part is its noise)
        iso = ring.get("herman_isotropic")
        value = trf(RANDOM_ROW, f=format_number(ring["herman"], ring.get("herman_err")),
                    iso=format_number(iso) if iso is not None else "?")
        return Row(trf("Ring {q} Å⁻¹", q=f"{float(ring['q']):.3f}"), value, OK,
                   summary + ("\n" + detail if detail else ""))
    if ring.get("herman") is None and limits:  # too little measured for one value; the range is the answer
        low, high = range_ends(limits)
        coverage = ring.get("weighted_coverage")
        parts.append(trf("f between {low} and {high}", low=low, high=high) + (trf(
            " ({percent} % of the χ range measured)", percent=f"{100 * float(coverage):.0f}") if coverage else ""))
        mark = PARTIAL
    elif ring.get("herman") is None:  # too little of the χ range f weighs was measured
        coverage = ring.get("weighted_coverage")
        gaps.append(trf("f not determined: {percent} % of the χ range measured",
                        percent=f"{100 * float(coverage):.0f}") if coverage else tr("f not determined"))
        mark = CHECK
    elif limits:  # measured, but the unmeasured part leaves this range open
        low, high = range_ends(limits)
        parts.append(trf("f between {low} and {high}", low=low, high=high))
        mark = PARTIAL
    else:
        parts.append("f = " + format_number(ring["herman"], ring.get("herman_err")).replace("-", "−"))
    two = two_shares(pole.get("systematics"), trf) if pole else ""
    if two:  # (two directions and random describe the ring: their shares are its answer, not one direction's)
        parts.append(two)
    elif pole and pole.get("ok") and not pole.get("quality_reasons"):
        if pole.get("fwhm_deg") is not None:
            width = format_number(pole["fwhm_deg"], pole.get("fwhm_deg_err"))
            parts.append(trf("orientation FWHM {value}°", value=width))
        if pole.get("oriented_fraction") is not None:
            parts.append(oriented_share(pole, trf))
    elif pole:
        why = _joined(words(str(reason)) for reason in pole.get("quality_reasons") or ())
        gaps.append(tr("width not determined") + _bracketed(why))
        mark = CHECK if mark == CHECK else PARTIAL
    summary, detail = ring_summary(ring)
    value = " · ".join(parts) + (" — " if parts and gaps else "") + _joined(gaps)
    return Row(trf("Ring {q} Å⁻¹", q=f"{float(ring['q']):.3f}"), value, mark, summary + ("\n" + detail if detail else ""))


WIDTHS_TIP = ("The widths include the instrument's broadening. On a calibrant they are the instrument's resolution: "
              "give it in Analyze ▸ Fit Peaks in a Window to remove it from the widths and sizes of a sample's peaks.")
"""The tooltip of a powder run's widths row."""


def powder_rows(report: dict) -> list[Row]:
    """Powder rings in transmission: the peaks, their widths and the phases they were indexed to (no orientation)."""
    rows = giwaxs_rows(report)
    powder = report.get("powder") or {}
    calibrant = powder.get("calibrant") or {}
    off = calibrant.get("ok") is False  # a standard's rings off its lines: the geometry, not the spacing, is wrong
    peaks = report.get("peaks") or []
    flagged = [peak for peak in peaks if peak.get("flags") or peak.get("caveat")]
    if (calibrant.get("ok") is True and flagged and rows and rows[0].name == tr("Peaks") and rows[0].mark == CHECK
            and all(list(peak.get("flags") or ()) == ["poor_fit"] and not peak.get("caveat") for peak in flagged)):
        # the strong rings of a standard on its lines: a shape misfit is expected there, not a point to check
        rows[0] = Row(tr("Peaks"), trf(CALIBRANT_SHAPES, n=len(peaks), k=len(flagged)), PARTIAL,
                      tr(CALIBRANT_SHAPES_TIP))
    if said := structure_said(powder, tr):  # a mesophase: its spacing from all orders, not a crystal phase to give
        rows = [row for row in rows if not (row.name == tr("Phases") and row.mark == NONE)]
        rows.insert(1, Row(tr("Ordered structure"), said, CHECK if off else OK, tr(STRUCTURE_WHY)))
    widths = powder.get("fwhm_range")
    if widths:
        count = powder.get("fitted") or 0
        low, high = width_range(*widths)
        value = trf("FWHM {low}–{high} Å⁻¹ ({count} rings)" if count > 1 else "FWHM {low} Å⁻¹ (1 ring)",
                    low=low, high=high, count=count)
        rows.insert(1, Row(tr("Peak widths"), value, OK, tr(WIDTHS_TIP)))
    if calibrant.get("ok") is not None:
        values = {"standard": tr(calibrant.get("standard", "")), "count": calibrant.get("count", 0),
                  "offset": f"{100 * calibrant.get('offset', 0.0):+.2f}"}
        rows.insert(1, Row(tr("Calibration standard"), trf(CALIBRANT_OFF if off else CALIBRANT_ON, **values),
                           CHECK if off else OK, tr(CALIBRANT_TIP)))
    return rows


CALIBRANT_ON = "{standard} (named in the file name): {count} rings on its lines, median {offset} %"
CALIBRANT_OFF = ("{standard} (named in the file name): {count} rings {offset} % from its lines with this geometry; "
                 "the Results step asks for a calibration made on this image")
CALIBRANT_TIP = ("A frame of a calibration standard checks the geometry in use: a geometry made on this image puts the "
                 "standard's rings within about 0.1 % of its lines; a geometry from another set-up scales every q, and "
                 "every d with it.")
"""The row of a frame of a calibration standard whose rings were checked against its lines (``calibrant_check``)."""
CALIBRANT_SHAPES = "{n} found · {k} with a shape misfit, usual on the strong rings of a calibrant"
CALIBRANT_SHAPES_TIP = ("With many counts a slight asymmetry of a ring shows as a shape misfit (χ²_r above 10). The "
                        "positions are approximate, their ± scaled by √χ²_r, and the Calibration standard row found "
                        "them on the standard's lines; the peak table marks each one.")
"""The Peaks row of a standard's frame whose rings lie on its lines and whose only flags are shape misfits."""


SCALE_LARGER = ("None at its own cell; {phase} matches {n} peaks with every one of its d {change} % larger: check the "
                "distance first")
SCALE_SMALLER = ("None at its own cell; {phase} matches {n} peaks with every one of its d {change} % smaller: check "
                 "the distance first")
SCALE_WHY = ("A wrong sample–detector distance or wavelength scales every d by nearly one factor, as a lattice larger "
             "or smaller by that factor does. Needs attention says which peaks and how likely chance is; check the "
             "geometry (Geometry… ▸ Distance from a known peak) before reading it as strain.")


def scale_text(match: dict) -> str:
    """The Phases row of a phase that matches only at one common scale of every d (``phase_scale``)."""
    change = 100.0 * float(match["relative_d"])
    return trf(SCALE_LARGER if change > 0 else SCALE_SMALLER, phase=match["phase"], n=len(match["explained_q"]),
               change=f"{abs(change):.1f}")


def giwaxs_rows(report: dict) -> list[Row]:
    peaks = report.get("peaks") or []
    if problem := search_problem(report, tr):
        rows = [Row(tr("Peaks"), problem, CHECK)]
    elif no_detection(report):
        rows = [Row(tr("Peaks"), tr("None found"), CHECK)]
    else:
        flagged = review_count(peaks)
        value = trf("{n} found", n=len(peaks)) + (" · " + trf("{k} flagged in the table", k=flagged) if flagged else "")
        rows = [Row(tr("Peaks"), value, CHECK if flagged else OK)]
    matched = [peak for peak in peaks if peak.get("phase")]
    if matched:
        ambiguous = sum(bool(p.get("ambiguous") or p.get("alternatives")) for p in matched)
        names = ", ".join(dict.fromkeys(str(p["phase"]) for p in matched))
        value = trf("{m} of {n} peaks indexed ({phases})", m=len(matched), n=len(peaks), phases=names)
        if ambiguous:
            value += " — " + trf("{k} ambiguous", k=ambiguous)
        single = one_peak_phases(matched)
        if single:
            value += " · " + trf(ONE_PEAK, phases=", ".join(single))
        edited = any(item.get("item") == "edited cell" for item in report.get("needs_attention") or ())
        if edited:
            value += tr(EDITED_CELL)
        tips = [tr(ONE_PEAK_TIP)] * bool(single) + [tr(EDITED_CELL_TIP)] * edited
        rows.append(Row(tr("Phases"), value, CHECK if ambiguous or edited else PARTIAL if single else OK,
                        "\n".join(tips)))
    elif peaks:
        if report.get("phase_scale"):
            rows.append(Row(tr("Phases"), scale_text(report["phase_scale"][0]), CHECK, tr(SCALE_WHY)))
        elif report.get("phase_assignment"):
            rows.append(Row(tr("Phases"), tr("No phase matched the measured peaks."), CHECK))
        else:
            rows.append(Row(tr("Phases"), tr("None given: add candidate phases in Phases to index the peaks"), NONE))
    rows += [_layer_row(layer) for layer in report.get("layer_periods") or ()]
    rows += [_ring_row(ring) for ring in report.get("rings") or () if ring.get("q") is not None]
    rows += [_phase_row(fit) for fit in report.get("crystal_orientation") or ()]
    return rows + _incidence(report)


ONE_PEAK = "{phases} on one peak only"
EDITED_CELL = " · with a cell edited from its CIF: see To check"
EDITED_CELL_TIP = ("A cell changed until the peaks index can hide an error of the distance or the wavelength, which "
                   "moves every q the same way: To check gives the change.")
ONE_PEAK_TIP = ("A phase indexed by a single peak is not confirmed by a second reflection: any phase with a reflection "
                "at that q fits as well. Phases ▸ Rank Phases says how likely a chance match is; a frame reaching "
                "further in q, or the phase's other strong reflections, would decide it.")


LAYER_VALUE = "{period} nm · orders {orders}{where}"
LAYER_RANGE_VALUE = "{low}–{high} nm · orders {orders}{where} · not one strict spacing (up to {deviation} % off)"
LAYER_OUT = " · out of plane"
LAYER_IN = " · in plane"
LAYER_SLOPE = " · from the slope (every order shifted by {offset} Å⁻¹)"
LAYER_VACUUM = " · {other} without refraction"
LAYER_FILM = " · {other} with αc {critical}°"
LAYER_OTHER = "{period} nm"
LAYER_OTHER_RANGE = "{low}–{high} nm"
LAYER_SCALE = " · see the common scale of d under To check"
LAYER_AXIS = " · q_z in a film of αc {critical}° (αc not given)"
LAYER_NONE_VACUUM = " · no series without refraction"
LAYER_NONE_FILM = " · no series with αc {critical}°"
LAYER_DEFAULT = " · αc is the field's starting value"
LAYER_WHY = ("The repeat distance of a layer stack (a layer and its spacer, not one layer), D = 2π/q₁ from peaks at "
             "q₁, 2q₁, 3q₁ …; Decisions ▸ layer period names the peaks. The errors of the wavelength and the distance "
             "are not in the ±. Out of plane, refraction moves the low orders most: D depends on the film's critical "
             "angle αc, and the row gives D on the other q_z axis too when the two differ. Fit Peaks in a Window on "
             "these orders gives the coherence length from their widths. A crystal with a large cell has such orders "
             "too: with its CIF in Phases its peaks are indexed instead.")


def _layer_row(layer: dict) -> Row:
    """A layer period (``pipeline_layers.layer_series``): D ± σ of a strict series, else the range of 2π h/q_h."""
    orders = [int(order) for order in layer.get("orders") or ()]
    contiguous = orders == list(range(orders[0], orders[-1] + 1)) if orders else False
    values = {"orders": f"{orders[0]}–{orders[-1]}" if contiguous and len(orders) > 2 else ", ".join(map(str, orders)),
              "where": tr(LAYER_OUT) if layer.get("orientation") == "out"
              else tr(LAYER_IN) if layer.get("orientation") == "in" else ""}
    if layer.get("strict"):
        text = trf(LAYER_VALUE, period=format_number(layer["period_nm"], layer.get("period_err_nm")), **values)
    else:
        low, high = layer.get("period_range_nm") or (float("nan"), float("nan"))
        text = trf(LAYER_RANGE_VALUE, low=f"{low:.3g}", high=f"{high:.3g}",
                   deviation=f"{100.0 * float(layer.get('largest_deviation_of_q1') or 0.0):.2g}", **values)
    if str(layer.get("period_from") or "").startswith("slope"):
        text += trf(LAYER_SLOPE, offset=format_number(layer.get("offset_A^-1"), layer.get("offset_err_A^-1")))
    if layer.get("q_axis_critical_angle_deg"):
        text += trf(LAYER_AXIS, critical=f"{float(layer['q_axis_critical_angle_deg']):.3g}")
    other = layer.get("other_q_axis")
    if other and other.get("orders"):
        if other.get("strict"):
            value = LAYER_OTHER.format(period=format_number(other["period_nm"], other.get("period_err_nm")))
        else:
            low, high = other.get("period_range_nm") or (float("nan"), float("nan"))
            value = LAYER_OTHER_RANGE.format(low=f"{low:.3g}", high=f"{high:.3g}")
        critical = float(other.get("critical_angle_deg") or 0.0)
        text += (trf(LAYER_FILM, other=value, critical=f"{critical:.3g}") if critical > 0
                 else trf(LAYER_VACUUM, other=value))
    elif other:
        critical = float(other.get("critical_angle_deg") or 0.0)
        text += trf(LAYER_NONE_FILM, critical=f"{critical:.3g}") if critical > 0 else tr(LAYER_NONE_VACUUM)
    if layer.get("default_critical"):
        text += tr(LAYER_DEFAULT)
    if layer.get("scale_note"):
        text += tr(LAYER_SCALE)
    good = layer.get("strict") and not layer.get("check")
    return Row(tr("Layer period"), text, OK if good else CHECK, tr(LAYER_WHY))


class GlanceCard(QFrame):
    """The rows of the answer: name | mark | value."""

    def __init__(self, rows: list[Row], parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("guidedGlance")
        self.setProperty("gimapSection", True)
        self.rows = list(rows)
        grid = QGridLayout(self)
        grid.setContentsMargins(10, 8, 10, 8)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(2, 1)
        self.marks: list[QLabel] = []
        for line, row in enumerate(self.rows):
            name = label(row.name, self, role="muted")
            symbol, role = MARKS.get(row.mark, MARKS[NONE])
            mark = QLabel(symbol, self)
            mark.setProperty("gimapRole", role)
            font = mark.font()
            font.setWeight(QFont.DemiBold)
            mark.setFont(font)
            mark.setAlignment(Qt.AlignHCenter | Qt.AlignTop)
            value = label(row.value, self)
            for widget in (name, mark, value):
                widget.setToolTip(row.tip)
            grid.addWidget(name, line, 0, Qt.AlignTop)
            grid.addWidget(mark, line, 1, Qt.AlignTop)
            grid.addWidget(value, line, 2)
            self.marks.append(mark)

    def checks(self) -> int:
        return sum(row.mark == CHECK for row in self.rows)


class ToCheck(QWidget):
    """“To check (n)”: one line per point of the report a person looks at, and under it, muted, what to do next (the
    point's hint): a point that only says what is wrong leaves a materials scientist without a way forward."""

    def __init__(self, points: list[dict], parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("guidedToCheck")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        heading = QLabel(trf("To check ({n})", n=len(points)), self)
        heading.setProperty("gimapInspectorTitle", True)
        heading.setToolTip(tr(CHECK_HINT))
        layout.addWidget(heading)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(1, 1)
        self.lines: list[QLabel] = []
        self.hints: list[QLabel] = []
        row = 0
        for item in points:
            mark = QLabel("!", self)
            mark.setProperty("gimapRole", "warning")
            font = mark.font()
            font.setWeight(QFont.DemiBold)
            mark.setFont(font)
            text = label(trf("{title}: {why}", title=attention_title(item), why=why_words(item)), self)
            tip = words(item["hint"]) if item.get("hint") else ""
            for widget in (mark, text):
                widget.setToolTip(tip)
            grid.addWidget(mark, row, 0, Qt.AlignTop)
            grid.addWidget(text, row, 1)
            self.lines.append(text)
            row += 1
            if tip:
                hint = label(trf("Next: {hint}", hint=tip), self, role="muted")
                grid.addWidget(hint, row, 1)
                self.hints.append(hint)
                row += 1
        layout.addLayout(grid)


def short_title(report: dict, points: int) -> str:
    """The GISAXS line above the card: what was done and how many points to check (the card says the values)."""
    return trf("done · {n} to check", n=points) if points else tr("done")


__all__ = ["CHECK", "GlanceCard", "NONE", "OK", "Row", "ToCheck", "giwaxs_rows",
           "gisaxs_rows", "short_title"]
