"""The horizontal GISAXS cut I(qy): which halves to use, the curve to fit, the length scale 2π/q*.

Which halves and the curve of a fit are decided in ``shared/signed_cut.py`` — Fitting and Analyze prepare
their cuts with the same functions — and are named here as before (``choose_halves``, ``fit_curve``,
``HalvesChoice``). The length 2π/q* of the side maximum (``Spacing``, a name kept for the records) is in
``shared/cut_spacing.py``, which Analyze's numbers without a model read too.
"""

from __future__ import annotations

from src.gimap.shared.cut_spacing import (
    NOT_REFLECTIONS,
    SHOULDER_MIN_SNR,
    Spacing,
    ordered_structure,
    spacing_from_peaks,
)
from src.gimap.shared.signed_cut import (
    MAX_FIT_POINTS,
    MIN_COVERAGE,
    MIN_REACH,
    MISMATCH_LIMIT,
    SPECULAR_POINTS,
    HalvesChoice,
    choose_halves,
    fit_curve,
)

HALVES_SENTENCES = (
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
)
"""The sentences of ``choose_halves`` and ``fit_curve`` as the Results tab knows them: it shows a sentence of
one of these forms in the interface language (``presentation/guided_words.SENTENCES``), so the wording in
``shared/signed_cut.py`` has to stay in these forms (``tests/test_signed_cut.py`` compares them). The
sentences about a half that have no value in them ("the qy < 0 half has no points", "… is too sparse to
average with") need no form: they are entries of the translation table as they are written."""
HOLES_SENTENCE = ("{averaged} points averaged, {single} from one half alone ({inside} of them inside that range, "
                  "where the other half has no points)")
"""The part of ``fit_curve``'s note that counts the points of a mean when a half has a hole or begins later
than the other. Its translation is in the table and its form is listed in
``presentation/guided_words.SENTENCES``, so the Results tab says it in the interface language."""


__all__ = ["HALVES_SENTENCES", "HOLES_SENTENCE", "HalvesChoice", "MAX_FIT_POINTS", "MIN_REACH", "MISMATCH_LIMIT", "MIN_COVERAGE",
           "NOT_REFLECTIONS", "SHOULDER_MIN_SNR", "SPECULAR_POINTS", "Spacing", "choose_halves", "fit_curve", "ordered_structure",
           "spacing_from_peaks"]
