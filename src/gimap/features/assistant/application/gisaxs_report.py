"""The GISAXS part of the report as Markdown: the cut, the halves, the length scale 2π/q* and the fit."""

from __future__ import annotations

import math
from pathlib import Path

from src.gimap.shared import fit_names
from src.gimap.shared.mesophase_text import IN_PLANE, fill
from src.gimap.shared.rod_ring_text import RINGS_EVERY_ORIENTATION, rod_ring_text
from src.gimap.shared.numbers import format_number

from .report_numbers import gisaxs_chi2, spacing_number
from .gisaxs_choice import (
    ASK_PROBABILITY, LENGTH_SCALE, ORDERED_LENGTH, ORDERED_NO_FIT, RINGS_LENGTH, RINGS_NO_FIT,
    POOR_CHI2, PRECISE_SHARE, SAME_MODEL_DELTA_BIC, SAME_MODEL_POOR_BIC,
    RISE_REASON, SAME_MODEL_RATIO, SPREAD_RELATIVE, SPREAD_WEIGHT,
    bounds_text, chance, chosen, component_estimate, component_number, composition_modes, model_probability,
    misfit, no_measurement, probability, second_search_values, sizeless_distances, sizes,
    undecided_values, undetermined_values, flagged_values, weight_text, stated_radii, stated_text,
)
from .report_table import batch_table, table_row
from .report_language import ENGLISH, heading

FORM_FACTOR_LINE = ("The model fit describes this peak without interference between the particles: it is a maximum of "
                    "the particles' own form factor, not a spacing.")
OUTER_LINE = ("A more significant maximum lies farther out, at |qy| = {q} Å⁻¹ (2π/q {d} nm): another length of the "
              "sample, a maximum of the form factor or a second order; a model fit tells which.")
"""Said after 2π/q* when the cut has a more significant maximum beyond the one it is read at (``Spacing.outer``)."""


ASYMMETRY_DEFINITION = (
    "asymmetry: the mean difference between the two halves of the cut mirrored about the axis — of asinh(I / scale) "
    "at equal distances left and right, large differences counted linearly, weighted by 1 / distance; 0 when the "
    "halves are equal, before → after the axis was refined (a score, not a probability or an uncertainty)"
)


def pixel_span(band, limit=None, pixels=None) -> str:
    """The detector pixels a cut uses, both ends included, as Analyze's Cuts card counts them (``605–609``).

    ``band``: the band's continuous edges ``(low, high)`` (``horizontal_rows``); the cut reduces the whole
    pixels ``floor(low)`` up to ``ceil(high)`` (exclusive), within ``0…limit`` (the image's rows or columns).
    ``pixels``: ``[first, last]``, both included, when Analyze's status names them (``horizontal_pixel_rows``,
    ``vertical_pixel_columns``); they win.
    """
    try:
        if pixels is not None:
            start, stop = int(pixels[0]), int(pixels[1]) + 1
        else:
            low, high = float(band[0]), float(band[1])
            start, stop = max(0, math.floor(low)), math.ceil(high)
            if limit:
                stop = min(int(limit), stop)
    except (TypeError, ValueError, IndexError):
        return "?"
    return f"{start}–{max(start, stop - 1)}"


def image_shape(status) -> tuple:
    """(rows, columns) of the frame a status describes (``(None, None)`` when it does not say)."""
    shape = (status or {}).get("shape") or ()
    return (shape[0], shape[1]) if len(shape) == 2 else (None, None)


def cut_spans(cuts: dict, status) -> tuple[str, str]:
    """(rows of the horizontal cut, columns of the vertical cut), both ends included, as Analyze counts them.

    ``cuts``: the status's ``gisaxs`` part; the pixels it names (``horizontal_pixel_rows``,
    ``vertical_pixel_columns``: first and last, both included) win over the band edges, which are clipped
    to the frame of ``status``.
    """
    cuts = cuts or {}
    rows, columns = image_shape(status)
    return (
        pixel_span(cuts.get("horizontal_rows"), rows, cuts.get("horizontal_pixel_rows")),
        pixel_span(cuts.get("vertical_columns"), columns, cuts.get("vertical_pixel_columns")),
    )


def _number(value, digits: int = 4) -> str:
    return format_number(value, digits=digits)


def _pixel(value) -> str:
    """A detector position to 0.01 px, as the decisions say it (four significant digits would round a column
    such as 597.263 to 597.3, and 1234.56 to 1235)."""
    return "—" if value is None else f"{float(value):.2f}"


def _parameters(solution: dict, index: int, undetermined=()) -> str:
    """The values of one component; one in ``undetermined`` (``undetermined_values``) not determined first, with the
    fitted value to three digits (as the Results card's tooltip and the posterior table give it)."""
    component = solution["components"][index]
    # The disorder of the distance under the name of Fitting's Model table, σnn/D (a row of an earlier version has
    # only σD/D = σnn/D / √(2π), and keeps that name).
    disorder = ("sigma_nn", "σnn/D") if component.get("sigma_nn") is not None else ("sigma_D", "σD/D")
    names = (("R", "R"), ("sigma_R", "σR/R"), ("h", "h"), ("sigma_h", "σh/h"), ("D", "D"), disorder)
    units = {"R": " nm", "h": " nm", "D": " nm"}
    def said(key):
        if (key, index) in undetermined:
            value = format_number(component_estimate(solution, key, index), digits=3)
            return f"not determined ({value}{units.get(key, '')})"
        return f"{component_number(solution, key, index)}{units.get(key, '')}"
    return ", ".join(f"{label} {said(key)}" for key, label in names if component.get(key) is not None)


def _all_parameters(solution: dict, undetermined=()) -> str:
    """The parameters of every component (``1: R …; 2: R …`` when there are two populations)."""
    components = solution.get("components") or []
    if len(components) == 1:
        return _parameters(solution, 0, undetermined)
    return "; ".join(f"{i + 1}: {_parameters(solution, i, undetermined)}" for i in range(len(components)))


def _probability(solution: dict, solutions) -> str:
    if solution.get("alone"):
        return fit_names.ONLY_ONE
    text = weight_text(model_probability(solution))
    if composition_modes(solution, solutions) > 1:
        text += f" ({weight_text(probability(solution))})"
    return text


def _undecided_notes(solution: dict, solutions) -> list[str]:
    """``R (2) not determined: other fits of this model give 6.51, 29.7 nm`` (``undecided_values``); for a radius,
    also the D of the same particles, which is not determined while their size is not."""
    several = len(solution.get("components") or ()) > 1
    units = {"R": " nm", "h": " nm", "D": " nm"}
    found = undecided_values(solutions, solution)
    notes = []
    for (key, number), values in found.items():
        if not values:
            continue
        label = f"{{}}{f' ({number})' if several else ''}"
        text = (f"{label.format(key)} not determined: other fits of this model give "
                + ", ".join(format_number(value, digits=3) for value in values) + units.get(key, ""))
        if key == "R" and not found.get(("D", number)) and component_estimate(solution, "D", number - 1) is not None:
            text += f"; {label.format('D')} of these particles is not determined either"
        notes.append(text)
    return notes


def fit_rows(fit: dict) -> list[str]:
    """The solutions as a Markdown table (units in the header); the values at a bound of their range named in the
    note, the solution the run reports (the most probable) marked "(chosen)"."""
    solutions = fit.get("solutions") or []
    if not solutions:
        return ["No fit solution."]
    index, _solution = chosen(fit)
    kind = fit_names.BIC_WEIGHT if fit_names.weight_key(_solution or {}) == "bic_weight" else "probability"
    if any(composition_modes(row, solutions) > 1 for row in solutions):
        kind = f"model {kind} (this solution)"
    lines = [f"| rank | model | {kind} | parameters | χ²ᵣ | note |", "|---|---|---|---|---|---|"]
    footnotes = []
    for number, row in enumerate(solutions):
        more = len(row.get("more_warnings") or ())  # of background, beam tail and resolution: under the table
        notes = ([bounds_text(row)] + list(row.get("warnings") or ())
                 + ([] if row.get("converged", True) else ["not converged"])
                 + ([f"{more} more on background, beam tail and resolution (below)"] if more else []))
        if number == index:  # the values another fit of this model places elsewhere: the curve does not decide them
            notes += _undecided_notes(row, solutions)
        rank = f"{row['rank']} (chosen)" if number == index else row["rank"]
        cells = [rank, row["model"], _probability(row, solutions),
                 _all_parameters(row, undetermined_values(row, solutions, fit)), gisaxs_chi2(row.get("chi2")),
                 "; ".join(note for note in notes if note)]
        lines.append(table_row(cells, footnotes, move_columns=(5, 3)))
    return lines + (["", *footnotes] if footnotes else [])


def cut_locations(cuts, status):
    rows, columns = cut_spans(cuts, status)
    horizontal, vertical = f"rows {rows}", f"columns {columns}"
    if cuts.get("horizontal_qz_edges_A_inv"):
        low, high = cuts["horizontal_qz_edges_A_inv"]
        horizontal = f"qz {low:.5g}–{high:.5g} Å⁻¹ (pixels spanning rows {rows})"
    if cuts.get("vertical_qy_edges_A_inv"):
        low, high = cuts["vertical_qy_edges_A_inv"]
        vertical = f"qy {low:.5g}–{high:.5g} Å⁻¹ (pixels spanning columns {columns})"
    return horizontal, vertical


def gisaxs_sections(report: dict, language: str = ENGLISH) -> list[str]:
    gisaxs = report.get("gisaxs") or {}
    cuts = gisaxs.get("cuts") or {}
    lines = [heading("Cuts", language), ""]
    # The pixels each cut uses, both ends included (as Analyze's Cuts card and the Results tab say them).
    horizontal, vertical = cut_locations(cuts, (report.get("tables") or {}).get("status"))
    source = {"yoneda": "at the Yoneda band", "horizon": "just above the horizon (no Yoneda band found)",
              "series": "at the cut of the series"}.get(
        cuts.get("horizontal_source"), "set by hand"
    )
    if cuts.get("horizontal_source") == "yoneda" and cuts.get("yoneda_above_any"):
        source = "at the brightest row beside the specular rod (above any critical angle: no Yoneda band)"
    alpha = cuts.get("yoneda_alpha_f_deg")
    lines.append(
        f"- horizontal cut I(qy) {source}: {horizontal}"
        + (f", αf = {_number(alpha, 3)}°" if alpha is not None else "")
    )
    lines.append(f"- vertical cut I(qz): {vertical}")
    symmetry = gisaxs.get("symmetry")
    if symmetry:
        lines.append(
            f"- symmetry axis x = {_pixel(symmetry.get('x_px'))} px (calibrated {_pixel(symmetry.get('initial_x_px'))} px; "
            f"asymmetry {_number(symmetry.get('loss_before'), 3)} → {_number(symmetry.get('loss_after'), 3)})"
            + (" — **not applied**: too far from the calibrated centre (see Needs attention)"
               if symmetry.get("not_applied") else "")
        )
        lines.append(f"  - {ASYMMETRY_DEFINITION}")
    halves = gisaxs.get("halves")
    if halves:
        lines.append(f"- halves: **{halves['side']}** — {halves['reason']}")
        lines.append("- Horizontal CSV and fit input retain signed qy (Å⁻¹) without averaging the two sides.")
    spacing, ordered = gisaxs.get("spacing"), gisaxs.get("structure")
    rings = bool((ordered or {}).get("rings"))
    lines += ["", heading("Length scale 2π/q*", language), ""]
    rise = gisaxs.get("rise_to_end")
    if spacing is None and rise:
        lines.append(f"- 2π/q* ≤ {_number(rise['bound_nm'])} nm: no maximum inside the measured range; the cut is "
                     f"highest from |qy| = {_number(rise['from_q'])} Å⁻¹ to its end at {_number(rise['end_q'])} Å⁻¹. "
                     f"{RISE_REASON[0].upper()}{RISE_REASON[1:]}.")
    elif spacing is None:
        lines.append("No side maximum or change of slope away from qy = 0: the cut gives no model-free length scale 2π/q* "
                     "in the q range (see the model fit).")
    else:
        where = {"maximum": "at the peak of the cut", "broad_maximum": "at a broad peak of the cut"}.get(
            spacing.get("kind"), "at a shoulder of the cut (a change of slope, not a resolved peak)")
        lines.append(f"- 2π/q* = {spacing_number(spacing)} nm {where}, |qy| = {_number(spacing['q'])} Å⁻¹: "
                     f"{RINGS_LENGTH if rings else ORDERED_LENGTH if ordered else LENGTH_SCALE}.")
        if spacing.get("reading") == "form factor":  # (gisaxs_procedure.FORM_FACTOR)
            lines.append(f"- {FORM_FACTOR_LINE}")
        outer = spacing.get("outer_maximum")
        if outer:
            lines.append("- " + OUTER_LINE.format(q=f"{outer['q']:.4g}", d=f"{outer['distance_nm']:.3g}"))
    if ordered:
        lines.append(f"- The maxima are {ordered['text']} ({RINGS_EVERY_ORIENTATION if rings else IN_PLANE}).")
    said = rod_ring_text(gisaxs.get("rod_ring"))
    if said is not None:
        sentence = fill(*said)
        lines.append(f"- {sentence[0].upper()}{sentence[1:]}.")
    fit = gisaxs.get("fit")
    lines += ["", heading("Fit of I(qy)", language), ""]
    if not fit and ordered:
        lines.append(f"Not fitted: {RINGS_NO_FIT if rings else ORDERED_NO_FIT}.")
    elif not fit:
        lines.append("Not fitted here: Send to Fitting in GIMaP fits the prepared curve with a chosen model.")
    else:
        _, selected = chosen(fit)
        by_bic = fit_names.weight_key(selected or {}) == "bic_weight"
        comparison = ("Evidence sampling failed. Each model's lowest BIC sets its weight among the models. "
                      "The fit divides that weight among the model's solutions according to their BIC values."
                      if by_bic else
                      "The fit compares models by their evidence and divides each model's probability among its "
                      f"solutions. {fit_names.RELATIVE}.")
        diagnostics = fit_names.diagnostic_lines((selected or {}).get("diagnostics") or {}, (selected or {}).get("ess"))
        lines += [
            f"Curve: {fit.get('curve')} ({fit.get('points')} points, |qy| {_number((fit.get('q_range_inv_angstrom') or [None])[0], 3)}–"
            f"{_number((fit.get('q_range_inv_angstrom') or [None, None])[1], 3)} Å⁻¹).",
            *[f"- {item['text']}" for item in fit.get("curve_notes") or () if item.get("text")],
            *_points_lines(fit),
            *_method_lines(fit),
            "",
            *fit_rows(fit),
            *_more_lines(fit),
            *_posterior_rows(selected or {}, fit),
            *[f"- {template.format(**values)}" for template, values in diagnostics],
            "",
            "Predict parameters: GIMaP's network proposes compositions — one or two populations of spheres and "
            "upright cylinders with size dispersity, \"(S)\" with a paracrystal distance D — and their values; each "
            f"solution is refined by least squares. {comparison} The run reports the highest-weight solution (chosen), "
            f"with its refined sizes and their 68 % intervals in the Decisions. Another model with weight "
            f"at least {ASK_PROBABILITY:g} prompts a model choice; with it the run gives the range of R of the "
            "population that accounts for most of the curve (the largest mean share of the model's intensity over the "
            f"fitted points) over the solutions of weight at least {SPREAD_WEIGHT:g} whose R is off its bounds, poor "
            f"fits left out, when it exceeds both {100 * SPREAD_RELATIVE:g} % of the reported R and the half-width of "
            "its 68 % interval. For another solution of the reported model that "
            f"the curve does not strongly reject (BIC at its optimum at most {SAME_MODEL_DELTA_BIC:g} above the "
            f"reported solution's, or weight at least e^−{SAME_MODEL_DELTA_BIC / 2:g} ≈ {SAME_MODEL_RATIO:.2f} of its "
            f"weight and BIC at most {SAME_MODEL_POOR_BIC:g} above), the run checks whether each solution's R, h and "
            "D lie within the other's 68 % intervals. Values that fail this check are listed under Needs attention. "
            f"{fit_names.CHI2_DEFINITION}; it is the number Fitting shows for the same solution. A "
            "non-linear value at a bound of its range (the note column) is not determined by the curve. The "
            "particle amplitudes (Scale), the Background and the beam tail's amplitude Tail A cannot go below 0; one "
            "at 0 is named in the Decisions (fit caveat). The reported solution is judged as Fitting's Results judges "
            f"a fit, on the points it fitted with their σ: with χ²ᵣ above {POOR_CHI2:g}, or with residuals that stay "
            "on one side along stretches of the curve, it misses the curve (Needs attention), unless the deviations "
            f"the noise does not explain are {100 * PRECISE_SHARE:g} % of the intensity or less: the precision of the "
            "data, said in the Decisions (fit caveat). Refine the model you expect in Fitting.",
            "",
            "Names and units: R, h, D in nm; σR/R, σh/h, σnn/D relative; Tail w and σ_q in nm⁻¹. With several "
            "populations a value carries its population's number, R (1), D (1), R (2): the populations as the "
            "parameters column numbers them. Keys of the CSV and JSON records — "
            f"{fit_names.legend(max(len(row.get('components') or ()) for row in fit.get('solutions') or [{}]))}.",
        ]
    return lines + [""]


SEARCHED_ROW = "not determined (this fit {value} nm; second search {other} nm)"
"""A value a second search of the same model places elsewhere (``gisaxs_choice.second_search_values``)."""
OPEN_ROW = "not determined (this fit {value})"
"""A value the curve does not determine (``gisaxs_choice.undetermined_values``), as the answer card says it."""
SIZELESS_ROW = "not determined (this fit {value}; {radius} not determined)"
"""The D of particles whose radius is not determined (``gisaxs_choice.sizeless_distances``)."""
POOR_TABLE = ("The fit does not describe the curve (χ²ᵣ above {limit}): the values below are not measurements; the "
              "table shows what the fit found, to see where it went wrong.")
"""Above the posterior table of a poor fit (``misfit``: "poor"), as the answer card says its values."""
UNCONVERGED_TABLE = ("The fit did not converge: the values below are not measurements; the table shows where it "
                     "stopped.")
"""Above the posterior table of a fit that did not converge."""


def _posterior_rows(solution, fit=None):
    medians = solution.get("posterior_summary") or {}
    if not medians:
        return []
    refined = solution.get("least_squares_values") or {}
    intervals = solution.get("intervals") or {}
    flags = {str(flag).split(":", 1)[0] for flag in solution.get("flags") or ()}
    rough = (" (sampling not converged: rough)" if "bic" in flags
             else " (few effective samples: rough)" if "low_ess" in flags else "")
    lines = ["", f"| parameter | least-squares value | posterior median{rough} | posterior 68 %{rough} |",
             "|---|---|---|---|"]
    failed = no_measurement(solution)  # (as the answer card says them: not a measurement)
    if failed:
        lines[1:1] = [POOR_TABLE.format(limit=f"{POOR_CHI2:g}") if failed == "poor" else UNCONVERGED_TABLE, ""]
    elsewhere = {f"{key}_{index + 1}": value for key, index, value, _difference in second_search_values(solution)}
    solutions = (fit or {}).get("solutions") or [solution]
    many = len(solution.get("components") or ()) > 1
    sizeless = {f"D_{index + 1}": index for index in sizeless_distances(solution, solutions, fit)}
    undetermined = {f"{key}_{index + 1}" for key, index in undetermined_values(solution, solutions, fit)}
    own = {f"{key}_{index + 1}" for key, index in flagged_values(solution)}  # (its own reason first, as Methods)
    stated = {f"R_{index + 1}": (index, error) for index, error in stated_radii(solution, solutions, fit).items()}
    for name, row in medians.items():
        if name in stated:  # the error such radii have, as the card says it (the interval is not calibrated here)
            lines.append(f"| {name} | {stated_text(solution, *stated[name])} | — | — |")
            continue
        if name in elsewhere:  # (its narrow interval holds for this minimum only: both values, as in Needs attention)
            lines.append(f"| {name} | " + SEARCHED_ROW.format(value=format_number(refined.get(name), digits=3),
                                                             other=format_number(elsewhere[name], digits=3))
                         + " | — | — |")
            continue
        if name in undetermined:  # not determined first, as the answer card and Needs attention say
            unit = fit_names.unit_of(name)
            value = format_number(refined.get(name), digits=3) + (f" {unit}" if unit else "")
            text = (SIZELESS_ROW.format(value=value, radius=fit_names.display_name(f"R_{sizeless[name] + 1}", many))
                    if name in sizeless and name not in own else OPEN_ROW.format(value=value))
            lines.append(f"| {name} | {text} | — | — |")
            continue
        median, low, high = fit_names.interval_values(row.get("median"), row.get("low68"), row.get("high68"))
        reported = intervals.get(name) or {}
        width = fit_names.interval_half_width(reported.get("low68"), reported.get("high68"))
        best = format_number(refined.get(name), width, value_only=True)
        lines.append(f"| {name} | {best} | {median} | {low}–{high} |")
    return lines


def _points_lines(fit: dict) -> list[str]:
    """How many of the curve's points Predict parameters fitted and why the others were left out."""
    text = fit_names.points_text(fit.get("fitted_points"))
    return [f"- fitted: {text} (χ²ᵣ is over the fitted points)"] if text else []


def _more_lines(fit: dict) -> list[str]:
    """The notes of background, beam tail and resolution of each solution, in one paragraph under the table."""
    rows = [(row.get("rank"), row.get("more_warnings") or ()) for row in fit.get("solutions") or ()]
    said = [f"rank {rank}: {'; '.join(notes)}" for rank, notes in rows if notes]
    return ["", "Background, beam tail and resolution — " + " · ".join(said) + "."] if said else []


def _method_lines(fit: dict) -> list[str]:
    """Which network and seed made the solutions (``fit["method"]``; nothing for a record without it)."""
    method = fit.get("method") or {}
    network = method.get("network") or {}
    if not network.get("name"):
        return []
    digest = f" (weights SHA-256 {network['sha256']})" if network.get("sha256") else ""
    seed = "" if method.get("seed") is None else f", seed {method['seed']}"
    return ["", f"Network: {network['name']}{digest}{seed}."]


def gisaxs_batch_row(report: dict) -> tuple[str, str, str]:
    """(halves, 2π/q*, the fit the run reports) of one frame for the batch table."""
    gisaxs = report.get("gisaxs") or {}
    halves = (gisaxs.get("halves") or {}).get("side") or "—"
    spacing = gisaxs.get("spacing")
    spacing_text = "—" if not spacing else spacing_number(spacing) + {
        "maximum": "", "broad_maximum": " (broad peak)"}.get(spacing.get("kind"), " (shoulder)")
    if not spacing and (rise := gisaxs.get("rise_to_end")):
        spacing_text = f"≤ {_number(rise['bound_nm'])} (peak beyond the end)"
    _index, best = chosen(gisaxs.get("fit"))
    if best is None:
        return halves, spacing_text, "—"
    said = chance(best, gisaxs["fit"]["solutions"])
    text = (f"{best['model']} {sizes(best, ' ', gisaxs['fit']['solutions'], gisaxs['fit'])}, "
            f"χ²ᵣ {gisaxs_chi2(best.get('chi2'))}"
            + (f", {said}" if said else ""))
    return halves, spacing_text, text + (f" ⚠ {bounds_text(best)}" if bounds_text(best) else "")


def gisaxs_batch_table(reports: list[dict], state_of, labels=None, *, link_ids=None) -> list[str]:
    """The GISAXS frames of a batch; ``labels``: what each frame is called, by ``id(report)`` (default: its name)."""
    labels = labels or {}
    headers = ["frame", "status", "halves", "2π/q* (nm)", "chosen fit", "open questions"]
    rows = []
    for report in reports:
        halves, spacing, fit = gisaxs_batch_row(report)
        asked = ", ".join(item["item"] for item in report.get("needs_attention") or []) or "—"
        name = labels.get(id(report)) or Path(report.get("frame") or "").name
        rows.append([name, state_of(report), halves, spacing, fit, asked])
    if link_ids is None:
        link_ids = {id(report): number for number, report in enumerate(reports, 1)}
    return batch_table(headers, reports, rows, move_columns=(2, 3, 4, 5), link_ids=link_ids)


__all__ = [
    "cut_spans", "fit_rows", "gisaxs_batch_row", "gisaxs_batch_table", "gisaxs_sections", "image_shape", "pixel_span",
]
