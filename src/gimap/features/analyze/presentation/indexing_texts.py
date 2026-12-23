"""Sentences of the Phases window, composed in the interface language (``tr``/``trf``; numbers stay numbers)."""

from __future__ import annotations

import math

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.numbers import format_number
from src.gimap.shared.orientation_notes import (
    CRYSTALLINITY_NOTE, coverage_warning, crystallinity_text, measured_f_text, one_direction_text, orientation_notes,
    polarization_text, TILT_SOLID_ANGLE, two_directions_found, two_fit_line,
)

from ..domain.crystal.pole_figure import strongest_direction
from .texts import message_text

MODEL_NAMES = {"gaussian": "Gaussian + isotropic", "gaussian_mosaic": "Gaussian mosaic + isotropic",
               "maier_saupe": "Maier–Saupe + isotropic"}


def percent_text(value, error):
    return format_number(value * 100 if value is not None else None,
                         error * 100 if error is not None else None)


def orientation_text(spec) -> str:
    h, k, l = spec.indices
    if spec.orientation == "plane":
        return trf("({h} {k} {l}) parallel to the substrate", h=h, k=k, l=l)
    if spec.orientation == "axis":
        return trf("[{h} {k} {l}] along the surface normal", h=h, k=k, l=l)
    return tr("powder (random orientation)")


def phase_cell_text(spec) -> str:
    a, b, c, alpha, beta, gamma = spec.cell
    return f"{a:.4g}, {b:.4g}, {c:.4g}; {alpha:.4g}, {beta:.4g}, {gamma:.4g}"


def symmetry_text(spec) -> str:
    """The Symmetry column of a phase: where its operations come from and what its intensities are. A phase
    without operations says so first, with ⚠, for as long as it is listed."""
    atoms = len(spec.atoms)
    group = f"{spec.space_group}, " if spec.space_group else ""
    if getattr(spec, "positions_only", False):
        return "⚠ " + trf("{group}positions only: no symmetry operations, every hkl, no intensities",
                          group=group)
    if getattr(spec, "symmetry", "") == "symbol":
        text = trf("{group}{count} operations from the space group (none in the CIF)", group=group,
                   count=len(spec.operations))
    elif spec.operations:
        text = trf("{group}{count} operations from the CIF", group=group, count=len(spec.operations))
    else:
        text = trf("lattice centring {centring}", centring=spec.centring)
    if atoms:
        return text + "; " + trf("{atoms} atom sites: |F|² from the atoms", atoms=atoms)
    return text + "; " + tr("no atoms: every allowed reflection has intensity 1")


CENTRING_TYPED = "Lattice centring of a cell typed in (the reflections it extinguishes)"
CENTRING_FROM_GROUP = "From the space group {group}: its symmetry operations give the extinctions"
CENTRING_FROM_CIF = "From the CIF's symmetry operations, which give the extinctions"
CENTRING_NONE = "No symmetry operations: every hkl is listed"
LATTICE_LETTERS = "PABCIFR"


def lattice_letter(spec) -> str:
    """The lattice letter of a phase's space group (``I`` of I4/mcm), ``""`` when there is none."""
    letter = (getattr(spec, "space_group", "") or "").strip()[:1].upper()
    return letter if letter and letter in LATTICE_LETTERS else ""


def centring_shown(spec) -> tuple[str, str, bool]:
    """``(letter, tooltip, editable)`` of the Centring box: a typed cell's own centring, which can be changed; for a
    phase with symmetry operations the lattice letter of its space group (blank without one), not to be changed."""
    if not spec.operations and not spec.symmetry:
        return spec.centring, tr(CENTRING_TYPED), True
    if getattr(spec, "positions_only", False):
        return "", tr(CENTRING_NONE), False
    letter = lattice_letter(spec)
    if letter:
        return letter, trf(CENTRING_FROM_GROUP, group=spec.space_group), False
    return "", tr(CENTRING_FROM_CIF), False


def phase_notes(spec) -> str:
    """The warnings and the notes of a phase (how its symmetry was found or why it was not), one per line."""
    return "\n".join(message_text(text) for text in (*spec.warnings, *getattr(spec, "notes", ())))


def ring_text(analysis, *, short: bool = False) -> str:
    reduction = analysis.reduction if analysis is not None else None
    window = reduction.markers.get("chi_q_window") if reduction is not None else None
    if not window:
        return tr("No ring of I(χ): open a GIWAXS frame and drag the purple band over I(q) onto a ring.")
    low, high = sorted(float(value) for value in window)
    if short:
        return trf("Pole figure, q = {low}–{high} Å⁻¹", low=f"{low:.3f}", high=f"{high:.3f}")
    return trf("Ring of I(χ): q = {low}–{high} Å⁻¹ (drag the purple band over I(q), or choose a reflection).",
               low=f"{low:.3f}", high=f"{high:.3f}")


def _bounded(text: str, name: str, at_bound) -> str:
    return text + " " + tr("(at its bound)") if name in at_bound else text


def _fit_lines(result):
    fit = result.fit
    values, errors = fit.values, fit.errors
    return [
        trf("{model}: oriented fraction {fraction}, FWHM {fwhm}, direction χ0 = {chi0}",
            model=tr(MODEL_NAMES.get(fit.model, fit.model)),
            fraction=_bounded(format_number(values.get("oriented_fraction"), errors.get("oriented_fraction")),
                              "fraction_iso", fit.at_bound),
            fwhm=_bounded(format_number(values.get("fwhm_deg"), errors.get("fwhm_deg")) + "°", "width", fit.at_bound),
            chi0=(trf("{value}° (set)", value=f"{values['chi0_deg']:g}") if "chi0_deg" in fit.fixed else
                  _bounded(format_number(values.get("chi0_deg"), errors.get("chi0_deg")) + "°", "chi0_deg",
                           fit.at_bound))),
        trf("Fitted Hermans f = {f} (missing wedge filled; f of the oriented crystals alone {f_oriented})",
            f=format_number(values.get("herman"), errors.get("herman")),
            f_oriented=format_number(values.get("herman_oriented"), errors.get("herman_oriented"))),
        trf("2D order 2<cos²χ> − 1 = {order}; χ²_red = {chi2} over {points} bins up to χ = {chi_max}°; "
            "weighted coverage {coverage}",
            order=format_number(values.get("order_2d"), errors.get("order_2d")), chi2=format_number(fit.chi2_red),
            points=fit.points, chi_max=f"{result.chi_max:g}",
            coverage=f"{fit.weighted_coverage:.3f}" if fit.weighted_coverage is not None else "—"),
    ]


FROM_BINS_NORMAL = "Direction from the strongest measured bins (χ ≈ {chi}°): along the normal, χ0 = 0°."
FROM_BINS_PLANE = "Direction from the strongest measured bins (χ ≈ {chi}°): in the plane, χ0 = 90°."
FROM_BINS_FITTED = "Direction from the strongest measured bins (χ ≈ {chi}°, between 20° and 70°): fitted."
"""Said when the first fit of a ring chose its direction (``AUTO_DIRECTION``); Direction shows the choice."""
DIRECTION_HINT = ("The strongest measured bins lie at χ ≈ {chi}°, away from the direction set ({set}°): choose "
                  "Direction ▸ Fitted direction and fit again.")
DIRECTION_AWAY = 20.0
"""How far (°) the strongest measured bins must lie from a set direction for ``DIRECTION_HINT``."""


def _direction_hint(fit) -> list[str]:
    """The next step when a fit at a set direction fails while the ring's strongest bins lie elsewhere."""
    if "chi0_deg" not in fit.fixed or fit.values.get("chi0_deg") is None:
        return []
    strongest = strongest_direction(fit.profile)
    direction = float(fit.values["chi0_deg"])
    if strongest is None or abs(strongest - direction) <= DIRECTION_AWAY:
        return []
    return [trf(DIRECTION_HINT, chi=f"{strongest:.0f}", set=f"{direction:g}")]


AROUND_RING = ("The background changes around the ring: {low}–{high} counts/pixel, measured beside the ring in q in "
               "sectors of χ and subtracted at each χ.")
AROUND_RING_F = ("The background changes around the ring: {low}–{high} counts/pixel, measured beside the ring in q in "
                 "sectors of χ and subtracted at each χ. With a background constant in χ, f would be {value}.")


def pole_result_text(result) -> str:
    """Show fit quality and the independently measured moment on the requested angular range."""
    fit = result.fit
    lines = []
    missing = getattr(result, "ring_note", None)  # no ring above the background: no pole fit to speak of
    values, errors = fit.values, fit.errors
    pole = {"ok": fit.ok, "quality_reasons": fit.quality_reasons, "systematics": result.systematics,
            **{key: values.get(key) for key in ("oriented_fraction", "fwhm_deg", "chi0_deg")},
            "oriented_fraction_err": errors.get("oriented_fraction")}
    warning = "" if missing else coverage_warning(result.systematics, trf, pole=pole)
    if warning:
        lines.append(warning)
    if missing:
        pass
    elif not fit.ok:
        lines.append(trf("Pole fit not determined ({reasons}).", reasons=tr(fit.message)))
    elif two_directions_found(result.systematics):
        lines.append(one_direction_text(", ".join(tr(reason) for reason in fit.quality_reasons), trf))
    elif fit.quality_reasons:
        lines.append("⚠ " + trf("Pole fit not determined ({reasons}).",
                                reasons=", ".join(tr(reason) for reason in fit.quality_reasons)))
    if not missing and (not fit.ok or fit.quality_reasons):
        lines.extend(_direction_hint(fit))
    if getattr(result, "direction_from_bins", False):
        strongest = strongest_direction(fit.profile)
        template = {0.0: FROM_BINS_NORMAL, 90.0: FROM_BINS_PLANE}.get(result.chi0_request, FROM_BINS_FITTED)
        lines.append(trf(template, chi="?" if strongest is None else f"{strongest:.0f}"))
    measured, error, _ = fit.measured_moment
    if missing:  # the test of a ring above the background that Batch Export applies to every frame
        lines.append("⚠ " + message_text(missing))
    elif measured is not None:
        text = trf("Measured f = {value}", value=measured_f_text(measured, error, stat_label=tr("stat"), word=tr))
        limits = result.systematics.get("range")
        if limits:
            text += trf(" [{low}, {high}] (systematic)", low=f"{limits[0]:#.3g}", high=f"{limits[1]:#.3g}")
        text += "   " + trf("Isotropic reference f_iso = {value}", value=f"{fit.herman_isotropic:#.3g}")
        lines.append(text)
    record = result.relative_crystallinity
    crystallinity = crystallinity_text({**record, "filled": None} if missing and record else record, trf)
    if crystallinity:
        lines.append(crystallinity + ". " + tr(CRYSTALLINITY_NOTE))
    if fit.ok and not missing and two_directions_found(result.systematics):
        lines.append(two_fit_line(result.systematics, trf))  # (the model drawn; the one-direction values would mislead)
    elif fit.ok and not missing:
        lines.extend(_fit_lines(result))
    lines.append(trf("Background {value} counts/pixel ({source}). 1 − φ is conditional on the background b.",
                     value=format_number(result.background, result.background_sigma), source=tr(result.background_source)))
    spread = getattr(result, "background_range", None)
    if spread:  # measured beside the ring in sectors of χ (Physics and Methods 7.7)
        low, high = f"{spread[0]:#.3g}", f"{spread[1]:#.3g}"
        constant = getattr(result, "herman_constant_background", None)
        if not missing and constant is not None and math.isfinite(constant):  # no f to compare without a ring
            lines.append(trf(AROUND_RING_F, low=low, high=high, value=f"{constant:#.3g}"))
        else:
            lines.append(trf(AROUND_RING, low=low, high=high))
    if result.min_exit_deg is not None:
        used = {"polarization": result.polarization, "polarization_source": result.polarization_source,
                "polarization_line": result.polarization_line}
        lines.append(trf("Excluded αf < {angle}°. Polarisation {factor}.",
                         angle=f"{result.min_exit_deg:g}", factor=polarization_text(used, trf, tr)))
        if result.tilt_solid_angle:
            lines.append(tr(TILT_SOLID_ANGLE))
    if result.systematics.get("incomplete"):
        lines.append(tr("Some systematic estimates are unavailable."))
    lines.extend(orientation_notes(result.systematics, result.systematics, trf))
    return "\n".join(lines)


__all__ = ["MODEL_NAMES", "centring_shown", "lattice_letter", "orientation_text", "percent_text", "phase_cell_text",
           "phase_notes", "pole_result_text", "ring_text", "symmetry_text"]
