"""What an automatic analysis did, in words: the line of the Results step, the technique and outcome line, the
decisions about the geometry and how a line changed along a series (the Results tab shows them)."""

from __future__ import annotations

from pathlib import Path

from src.gimap.app.presentation.i18n import current_language, tr, trf

from ..application import found_by_search
from ..application.peak_status import search_problem
from .guided_gisaxs import failed_fit, outcome_summary, report_warning
from .guided_inputs import check_angle, wavelength_warning
from .guided_text import attention_title, giwaxs_summary, powder_summary, required, to_check
from .guided_words import why_words, words

GEOMETRY_DECISIONS = {
    "geometry": "Geometry", "calibration": "Calibration", "calibration candidates": "Calibration candidates",
    "calibration standard": "Calibration standard", "energy": "X-ray energy", "incidence angle": "Incidence angle αi",
    "pixel size": "Pixel size", "detector tilt": "Detector tilt",
}
"""The decisions about the geometry shown under it: the report's key and its title (in the interface language)."""

PROFILE_SOURCE = "instrument profile '"
"""How the pipeline names a geometry from a profile: ``instrument profile '<name>'``."""
SHIFTED = "shifted "
"""How ``series_changes`` starts the change of a line that moved: ``shifted +0.012 Å⁻¹ (+0.5%) from 1.23``."""
KEPT_PROFILE = ("kept the instrument profile '", "' this detector already has")
"""How the pipeline says it kept a detector's saved profile (the ``geometry`` decision)."""
MOVED, MOVED_WHY = "moved? ", ": one line shifting further than its width, or one line replacing another"
"""``moved? 2.631 → 2.619 (-0.5%): one line …``: a line gone next to a new one (``series_changes``)."""
SEARCHED_NOTE = "Found by the automatic search, not named by you: {path} — {where}"
"""Under the geometry, when nobody named the calibration the run used: its full path and where it lies."""
SEARCHED_ABOVE = "The geometry is from a calibration the automatic search found ({name}): see Geometry below."
"""Under the outcome of an analysis: the Geometry section, with the path, is the last one of a long tab."""

REASON_IN_TIP = ("detector tilt",)
"""Decisions about the geometry whose reason is the line's tooltip (the line says what was decided); a kept
profile's too (``KEPT_PROFILE``). The others keep it on the line: where a value comes from decides how far it can be
trusted (αi from the notes, an energy from the file header)."""




def sentence(text: str) -> str:
    """``text`` with the full stop of the interface language."""
    return text + ("。" if current_language() == "zh" else ".")


def _separator() -> str:
    return "；" if current_language() == "zh" else "; "


def technique_line(report: dict) -> str:
    """The technique and outcome, or only the calibration assessment for Find Geometry."""
    procedure = report.get("procedure")
    if procedure == "gisaxs":
        return f"GISAXS — {outcome_summary(report)}"
    if procedure == "transmission" and report.get("powder"):
        return f"{tr('Powder rings')} — {powder_summary(report)}"
    if procedure == "transmission":
        return f"SAXS — {transmission_summary(report)}"
    if procedure == "geometry":
        quality = (report.get("calibration_quality") or {}).get("assessment") or "from the instrument profile"
        line = f"{tr('Geometry')} — {words(quality)}"
        found = found_by_search(report)
        if found:  # nobody named it: said where the person looks first (its path and place: the Results tab)
            line += _separator() + trf("found by the search: {name}", name=Path(str(found["decision"]).replace("\\", "/")).name)
        return line
    return f"GIWAXS — {giwaxs_summary(report)}"


SYMBOLS = {"rg": "R_g", "porod": "p", "spacing": "2π/q*"}
"""How the headline of a SAXS run names its numbers without a model (symbols, not translated)."""


NO_MODEL_FREE = "no number without a model"


def transmission_summary(report: dict) -> str:
    """``R_g = 6.47 ± 0.03 nm · 2π/q* = 8.76 ± 0.03 nm``: the values a SAXS run found (marked ``!`` when one needs a
    look), or that it found none."""
    rows = (report.get("transmission") or {}).get("rows") or ()
    said = [_symbol_value(SYMBOLS[row["key"]], row.get("short") or row["text"]) + (" !" if row.get("mark") == "check" else "")
            for row in rows if row.get("key") in SYMBOLS and row.get("mark") in ("ok", "partial", "check")]
    return " · ".join(said) if said else tr(NO_MODEL_FREE)


def _symbol_value(symbol: str, value: str) -> str:
    """``R_g = 6.47 ± 0.03 nm``, or ``R_g: 未确定`` for a value in words."""
    return f"{symbol} = {value}" if any(character.isdigit() for character in value) else f"{symbol}: {tr(value)}"


def automatic_outcome(report: dict) -> tuple[str, str]:
    """(state, one line) of an automatic analysis, for the Results step of Analyze.

    ``warn`` when there are questions to answer in the Results step (the workspace then shows it),
    after Find Geometry too (αi); points that only need a look (the model, the fit …) keep ``ok``.
    """
    attention = report.get("needs_attention") or []
    questions, points = required(attention), to_check(attention)
    if report.get("stopped"):
        return "warn", tr("Stopped by you; what was found so far is kept (Results tab).")
    if not report.get("ok"):
        if questions:
            return "warn", tr("Needs {n} answer(s) only you can give (Results step).").format(n=len(questions))
        return "warn", tr("No results yet: see the Results tab for why.")
    text = technique_line(report)
    if questions:
        return "warn", sentence(text + _separator() + tr("{n} question(s)").format(n=len(questions)))
    angle = bool((report.get("incidence_measurement") or report.get("header_incidence_deg")) and check_angle(report))
    if not angle and failed_fit(report):  # a fit that gives no measurement: never the green mark
        return "warn", sentence(text)
    if angle or (report.get("procedure") == "gisaxs" and any(i.get("item") == "model" for i in points)):
        # the run is complete: the orange mark asks for a check, not for more steps
        return "warn", tr("Done · Review αi") if check_angle(report) else tr("Done · Several models fit · Compare solutions")
    if warning := wavelength_warning(report.get("header_wavelength_A"), (report.get("geometry") or {}).get("wavelength_A")):
        return "warn", warning
    if search_problem(report) or report_warning(report):
        return "warn", sentence(text)
    if points:
        return "ok", sentence(text + _separator() + tr("{n} point(s) to check").format(n=len(points)))
    return "ok", sentence(text)


def change_text(change: str) -> str:
    """How a line changed along the series, in the interface language (the numbers of a shift as they are)."""
    if change.startswith(SHIFTED):
        move, _sep, origin = change[len(SHIFTED):].partition(" from ")
        return trf("shifted {move} from {q}", move=move, q=origin) if origin else change
    if change.startswith(MOVED) and change.endswith(MOVED_WHY):
        return trf("moved? {move}: one line shifting further than its width, or one line replacing another",
                   move=change[len(MOVED):-len(MOVED_WHY)])
    return tr(change)


def source_text(source, calibration_file=None) -> str:
    """Where the geometry came from, in the interface language (a file or profile name as it is). A profile is named
    with the calibration file it holds, when it holds one: the bar above names that file, and two names for one geometry
    read as two geometries."""
    source = str(source or "instrument profile")
    if source.startswith(PROFILE_SOURCE) and source.endswith("'"):
        name = source[len(PROFILE_SOURCE):-1]
        if calibration_file:
            return trf("instrument profile “{name}”, from {file}", name=name, file=str(calibration_file))
        return trf("instrument profile “{name}”", name=name)
    return tr(source)


def decision_text(decision) -> str:
    """A decision of the run in the interface language (a profile's name as it is)."""
    decision = str(decision or "")
    start, end = KEPT_PROFILE
    if decision.startswith(start) and decision.endswith(end) and len(decision) > len(start) + len(end):
        return trf("kept the instrument profile “{name}” this detector already has", name=decision[len(start):-len(end)])
    return words(decision)


def decision_line(item: dict) -> tuple[str, str]:
    """(“• what: decision”, its tooltip) of a decision about the geometry: the reason on the line, or in the
    tooltip for the decisions of ``REASON_IN_TIP`` and a kept profile."""
    what, decision, why = tr(GEOMETRY_DECISIONS[item["what"]]), decision_text(item["decision"]), words(item["why"])
    start, end = KEPT_PROFILE
    raw = str(item.get("decision") or "")
    if item["what"] in REASON_IN_TIP or (raw.startswith(start) and raw.endswith(end)):
        return "• " + trf("{what}: {decision}", what=what, decision=decision), why
    return "• " + trf("{what}: {decision} — {why}", what=what, decision=decision, why=why), ""


def point_text(item: dict) -> str:
    """“Title: why” of a point a run asks about, in the interface language."""
    return trf("{title}: {why}", title=attention_title(item), why=why_words(item))


def searched_note(report: dict) -> str:
    """“Found by the automatic search, not named by you: <full path> — <where>”; empty when the calibration was
    named or a saved profile was kept. The path is written with ``/``: a wrapped line breaks after ``/`` but
    never inside a path of backslashes, which would push the Results tab wider than its view."""
    found = found_by_search(report)
    if not found:
        return ""
    return trf(SEARCHED_NOTE, path=str(found["decision"]).replace("\\", "/"), where=words(found["why"]))


__all__ = ["SYMBOLS", "transmission_summary", "GEOMETRY_DECISIONS", "SEARCHED_ABOVE", "SEARCHED_NOTE", "automatic_outcome", "change_text", "decision_line",
           "decision_text", "point_text", "searched_note", "sentence", "source_text", "technique_line"]
