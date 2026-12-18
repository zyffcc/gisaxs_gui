"""The horizontal GISAXS cut I(qy): which halves to use, the curve to fit, the length scale 2π/q*.

Which halves and the curve of a fit are decided in ``shared/signed_cut.py`` — Fitting and Analyze prepare
their cuts with the same functions — and are named here as before (``choose_halves``, ``fit_curve``,
``HalvesChoice``). The length 2π/q* of the side maximum (``Spacing``, a name kept for the records) is the
automatic analysis' own.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from src.gimap.shared.mesophase import Structure, structure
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


@dataclass(frozen=True)
class Spacing:
    q: float
    """|qy| of the side maximum (Å⁻¹)."""
    distance_nm: float
    """2π / q* in nm: a length scale of the cut, not necessarily the particle spacing (a form factor or the beam
    tail makes a shoulder too; BornAgain simulations without interference show one). The name is kept for the
    records that store it."""
    snr: float
    kind: str = "maximum"
    """``maximum`` (a resolved side peak) or ``shoulder`` (a change of slope only: a hint, not a measurement)."""


SHOULDER_MIN_SNR = 5.0


NOT_REFLECTIONS = frozenset({"spike", "broad", "fit_failed"})
"""Maxima that are no Bragg reflection of an ordered film: a spike, a halo (wider than ``BROAD_RELATIVE_WIDTH`` of its
q: the correlation peak of particles, a form factor), a maximum whose fit failed."""


def ordered_structure(peaks, *, q_min: float, step: float) -> Optional[Structure]:
    """The ordered structure the sharp side maxima of I(qy) beyond ``q_min`` are consistent with (``shared.mesophase``:
    the ratios of their positions, δ half a bin), or None when they name none."""
    positions = sorted(abs(float(peak.q)) for peak in peaks
                       if abs(peak.q) >= q_min and not NOT_REFLECTIONS.intersection(peak.flags))
    found = structure(positions, 0.5 * float(step or 0.0))
    return found if found.ok else None


def spacing_from_peaks(peaks, *, q_min: float) -> Optional[Spacing]:
    """The strongest side maximum away from qy = 0 as a length 2π/q*; else the strongest shoulder."""
    side = [peak for peak in peaks if abs(peak.q) >= q_min and "spike" not in peak.flags]
    resolved = [peak for peak in side if "broad" not in peak.flags and "fit_failed" not in peak.flags]
    if resolved:
        best, kind = max(resolved, key=lambda peak: peak.snr), "maximum"
    else:
        shoulders = [peak for peak in side if peak.snr >= SHOULDER_MIN_SNR]
        if not shoulders:
            return None
        best, kind = max(shoulders, key=lambda peak: peak.snr), "shoulder"
    q = abs(float(best.q))
    return Spacing(q, 2.0 * math.pi / q / 10.0, float(best.snr), kind)


__all__ = ["HALVES_SENTENCES", "HOLES_SENTENCE", "HalvesChoice", "MAX_FIT_POINTS", "MIN_REACH", "MISMATCH_LIMIT", "MIN_COVERAGE",
           "NOT_REFLECTIONS", "SPECULAR_POINTS", "Spacing", "choose_halves", "fit_curve", "ordered_structure",
           "spacing_from_peaks"]
