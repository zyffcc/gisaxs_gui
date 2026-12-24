"""What Batch Export says about the fits of its frames and about its end, in the interface language.

A fit takes one curve of the signed GISAXS cut — the mean of its halves, or one half (``BatchChoices.fit_halves``).
Here are the sentences of the dialog for each choice, the reason a frame was not fitted (the fit's own English
goes into the table and the record of the batch; the page shows it translated), what a trial fit was made of,
and how a batch ended: a batch whose fits failed, whose frames failed or that was stopped does not end as a
success — the status line, the notice and the panel say which, how far it got, and why each frame failed
(short: the folder by its last two names, a frame's reason without the file's path).
"""

from __future__ import annotations

import os
import re
from collections import Counter
from pathlib import Path

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.fit_names import interval_text
from src.gimap.shared.numbers import format_number
from src.gimap.shared.signed_cut import MISSING_HALF

from ..application import FIT_NUMBERS, FIT_ORIENTATION, FIT_WINDOW, NO_INTENSITY, poor_frames
from ..application.batch_report import scattered_frames
from ..application.peak_window_follow import moved_windows
from ..application.batch_gisaxs_numbers import numbers_end_text_values
from ..application.batch_preview import component_intervals
from ..application.batch_fit import column_prefix
from ..application.peak_window_batch import first_seen
from ..application.peak_window_texture import texture_change_line
from ..domain.peak_fit import SIGNIFICANCE
from .texts import message_text

HALVES_TEXTS = {"mean": "Mean of both halves", "positive": "q > 0 half", "negative": "q < 0 half"}
"""The three choices as the dialog's combo names them (``views/batch_export_view.HALVES``)."""
HALVES_FITTED = {
    "mean": "A fit takes the mean of both halves of each cut.",
    "positive": "A fit takes the q > 0 half of each cut.",
    "negative": "A fit takes the q < 0 half of each cut.",
}
"""Under the combo of a batch that fits a model and writes no curve for Fitting: which halves the fit takes."""
HALVES_KEPT = ("The file written for Fitting keeps both halves, with signed qy, so the choice can still be changed "
               "in Fitting.")
HALVES_NOTES = {halves: f"{fitted} {HALVES_KEPT}" for halves, fitted in HALVES_FITTED.items()}
"""Under the combo when the curve for Fitting is written: also that its file holds both halves whatever is chosen
(one entry of the Chinese table each, as a whole)."""
HALVES_UNUSED = "Used when the curve for Fitting is saved (Data, above) or a particle model is fitted (below)."
"""When the halves count (the end of the combo's tooltip): a batch that neither writes fit inputs nor fits a model
says nothing under the combo, which is off."""
MODEL_LINES = {
    "mean": "Each frame: Predict parameters on the mean of both halves of the horizontal cut (Halves of the cut, "
            "above); from some seconds to a few minutes per frame.",
    "positive": "Each frame: Predict parameters on the q > 0 half of the horizontal cut (Halves of the cut, "
                "above); from some seconds to a few minutes per frame.",
    "negative": "Each frame: Predict parameters on the q < 0 half of the horizontal cut (Halves of the cut, "
                "above); from some seconds to a few minutes per frame.",
}
"""What the particle model of the batch (Predict parameters) is fitted to."""
SENT_TO_FITTING = ("Each frame: the curve for Fitting (q in Å⁻¹, I, σ, pixels) → {file}. The folder then opens in "
                   "Fitting ▸ In-situ series.")
"""Send Series to Fitting: what is written, and what happens to it."""
SENT_GIWAXS = ("Fitting ▸ In-situ series fits particle form factors, made for the horizontal cut of a GISAXS frame: they "
               "do not describe diffraction peaks. To follow the peaks of this series use Batch Export ▸ Peaks of the "
               "ring regions.")
"""Send Series to Fitting of a GIWAXS series: what Fitting will fit its I(q) with, and where its peaks are fitted."""

CURVE_FIT_REASONS = (
    "Only {points} points on the q > 0 half: this fit needs at least {minimum}",
    "Only {points} points on the q < 0 half: this fit needs at least {minimum}",
    "Only {points} points in the mean of both halves: this fit needs at least {minimum}",
    "Only {points} points in the curve: this fit needs at least {minimum}",
)
"""The reasons of the fit of one cut that carry numbers (Fitting's ``TOO_FEW_FOR_CURVE_FIT``, written out
here: a feature does not import another; a test keeps the two alike). Its reasons without a number — a half
without points, a σ that cannot weight its point — are entries of the table as they are."""
REASONS_SHOWN = 3
"""At most this many different reasons are said at the end of a batch (the table has each frame's)."""
TRY_OTHER_HALVES = "{reason} in this frame: choose the mean of both halves or the other half (Halves of the cut, above)."
"""A trial on the frame on screen whose chosen half has no points, or no counts: what to do about it."""
ONE_HALF_REASONS = frozenset(MISSING_HALF.values()) | {NO_INTENSITY["positive"], NO_INTENSITY["negative"]}
"""The reasons that are about the chosen half alone: the other half, or the mean, may still be fitted."""


def _pattern(template: str) -> re.Pattern:
    parts = re.split(r"\{(\w+)\}", template)
    return re.compile("".join(re.escape(part) if index % 2 == 0 else f"(?P<{part}>.+?)"
                              for index, part in enumerate(parts)), re.DOTALL)


_PATTERNS = tuple((template, _pattern(template)) for template in CURVE_FIT_REASONS)


def halves_text(halves: str) -> str:
    """``mean`` / ``positive`` / ``negative`` as the combo says it (anything else: as it came)."""
    return tr(HALVES_TEXTS[halves]) if halves in HALVES_TEXTS else str(halves)


def spacing_text(d, q, sigma_q, *, value_only=False):
    """Display d = 2π/q at the precision of its peak centre (Physics Manual, Eq. 7.15)."""
    sigma_d = d * sigma_q / q if q and sigma_q is not None else None
    return format_number(d, sigma_d, value_only=value_only)


def model_value_text(value, interval=None, unit=""):
    if interval:
        return trf("{estimate} (68% interval)", estimate=interval_text(value, *interval, unit))
    return f"{format_number(value)} {unit}".rstrip()


def model_parameters_text(solution):
    intervals = component_intervals(solution)
    parts = []
    for index, component in enumerate(solution.get("components") or (), 1):
        params = []
        for key, value in (component.get("params") or {}).items():
            if key in ("R", "h", "D", "sigma_R", "pdi") and isinstance(value, (int, float)):
                interval = intervals.get(f"{column_prefix(index, component)} {key}")
                shown = model_value_text(value, interval, "nm" if key in ("R", "h", "D") else "")
                params.append(f"{key} = {shown}")
        if params:
            parts.append(", ".join(params))
    return "; ".join(parts)


def fit_reason_text(reason) -> str:
    """Why a frame was not fitted (the fit's English), in the interface language; other text as it came."""
    reason = str(reason)
    for template, pattern in _PATTERNS:
        found = pattern.fullmatch(reason)
        if found is not None:
            return trf(template, **found.groupdict())
    return message_text(reason)


def try_failed_text(reason) -> str:
    """Why the trial fit of the frame on screen gave nothing; for a half without points or without counts also
    the way out."""
    if str(reason) in ONE_HALF_REASONS:
        return trf(TRY_OTHER_HALVES, reason=fit_reason_text(reason))
    return fit_reason_text(reason)


def made_of_text(row: dict) -> str:
    """What a solution of the model fit was fitted on (``preparation`` of the rows of Predict parameters): “Fitted:
    Mean of both halves, 635 points (2 neighbouring points merged into one)”; ``""`` when the fit does not say."""
    made_of = row.get("preparation") or {}
    if not made_of.get("points"):
        return ""
    values = dict(halves=halves_text(made_of.get("halves") or ""), points=int(made_of["points"]))
    merged = int(made_of.get("merged") or 1)
    if merged > 1:
        return trf("Fitted: {halves}, {points} points ({merged} neighbouring points merged into one)", merged=merged, **values)
    return trf("Fitted: {halves}, {points} points", **values) if values["halves"] else trf("Fitted: {points} points", **values)


def _fit_words(text: str) -> str:
    """The latest fit in a few words, in the interface language: a reason as a whole; of the peaks of a frame
    (“Ring A: q 0.9973 Å⁻¹, FWHM 0.0110; Ring B: no significant peak …”) each peak's own words."""
    whole = fit_reason_text(text)
    if whole != text:
        return whole
    parts = []
    for part in str(text).split("; "):
        name, colon, words = part.partition(": ")
        parts.append(f"{name}{colon}{fit_reason_text(words)}" if colon else part)
    return "; ".join(parts)


def latest_fit_text(run) -> str:
    """The panel's line about the latest fit of the batch — the frame folded last and its fit in a few words, a
    reason in the interface language; ``""`` before the first fit."""
    if not run.last_fit:
        return ""
    return trf("Latest fit ({frame}): {fit}", frame=run.frames[-1] if run.frames else "", fit=_fit_words(run.last_fit))


POOR_FITS = ("{n} of them fit poorly (fit column): their values are not measurements; Send Series to Fitting… "
             "(Export step) fits the series frame by frame")
"""Said first among a batch's model fits when some fitted frames have a verdict of ``batch_fit.POOR_VERDICTS``."""


def fits_failed(run) -> int:
    """How many frames of the batch were to be fitted with a model and were not."""
    return sum(1 for frame in getattr(run, "fit_frames", ()) if frame.get("state") != "ok")


FIRST_STANDS_OUT = "{peak} first stands out (area at least {times} × its error) in {frame}"
NEVER_STANDS_OUT = "{peak} stands out in no frame (area below {times} × its error)"


SCATTERED_FRAMES = ("in {k} frame(s) ({frames}; χ²ᵣ up to {top}) the peak and the straight background do not follow "
                    "the cut closely: narrow the window around the peak (CHECK in the README)")
SCATTERED_FRAMES_GISAXS = ("in {k} frame(s) ({frames}; χ²ᵣ up to {top}) the peak and the straight background do not "
                           "follow the cut closely: a GISAXS cut is a form factor times a structure factor, not a peak "
                           "on a line; fit the series in Fitting for R and D (CHECK in the README)")


WINDOW_MOVED = "the window moved with the peak from {first} to {last} Å⁻¹ (the table gives each frame's)"


def _window_end_text(frames) -> str:
    """The window fits of a batch in one sentence: how many frames were fitted, why the others were not, in how
    many of the fitted Xc was not determined (with a halo), and the frame a peak first stands out in when that is
    not the first fitted (``first_seen``)."""
    reasons = Counter(str(frame.get("reason") or "") for frame in frames if frame.get("state") != "ok")
    fitted = len(frames) - sum(reasons.values())
    said = [trf("{n} frame(s): {reason}", n=count, reason=fit_reason_text(reason))
            for reason, count in reasons.most_common(REASONS_SHOWN)]
    scattered = scattered_frames(frames)
    if scattered:  # (the points scatter about the fit far more than their σ: said with the frames, CHECK in the README)
        template = SCATTERED_FRAMES_GISAXS if scattered["gisaxs"] else SCATTERED_FRAMES
        said.append(trf(template, k=scattered["k"], frames=scattered["frames"], top=f"{scattered['top']:.0f}"))
    first, last = moved_windows(frames)
    if first is not None:  # (one peak on GISAXS frames: the window followed it)
        said.append(trf(WINDOW_MOVED, first=f"{first[0]:.4g}–{first[1]:.4g}", last=f"{last[0]:.4g}–{last[1]:.4g}"))
    no_xc = sum(1 for frame in frames if frame.get("state") == "ok" and frame.get("xc_determined") is False)
    if no_xc:
        said.append(trf("Xc not determined in {n} frame(s): the note column says why", n=no_xc))
    if texture_change_line([frame.get("texture") for frame in frames]):
        said.append(tr("the texture changes across the frames, and Xc follows it as well (CHECK in the README)"))
    for name, frame, first in first_seen(frames):  # (a peak there from the first frame fitted is not news)
        if frame is None:
            said.append(trf(NEVER_STANDS_OUT, peak=name, times=f"{SIGNIFICANCE:g}"))
        elif not first:
            said.append(trf(FIRST_STANDS_OUT, peak=name, frame=frame, times=f"{SIGNIFICANCE:g}"))
    if not said:
        return trf("peaks in a window: {fitted} of {frames} frames fitted", fitted=fitted, frames=len(frames))
    return trf("peaks in a window: {fitted} of {frames} frames fitted — {why}", fitted=fitted, frames=len(frames),
               why=_joined(said))


def _orientation_end_text(frames) -> str:
    """The orientation of a batch in one sentence: in how many frames the ring was measured, why not in the others,
    and in how many of those f was not determined (no ring above the background)."""
    reasons = Counter(str(frame.get("reason") or "") for frame in frames if frame.get("state") != "ok")
    measured = len(frames) - sum(reasons.values())
    said = [trf("{n} frame(s): {reason}", n=count, reason=fit_reason_text(reason))
            for reason, count in reasons.most_common(REASONS_SHOWN)]
    no_f = sum(1 for frame in frames if frame.get("state") == "ok" and frame.get("f_determined") is False)
    if no_f:
        said.append(trf("f not determined in {n} frame(s): the note column says why", n=no_f))
    if not said:
        return trf("orientation of the ring: {measured} of {frames} frames", measured=measured, frames=len(frames))
    return trf("orientation of the ring: {measured} of {frames} frames — {why}", measured=measured,
               frames=len(frames), why=_joined(said))


NUMBERS_END = ("numbers without a model: d⊥ in {d_perp} of {frames} frames, 2π/q* in {in_plane}, the Yoneda band in "
               "{yoneda} — the note column says why a number is missing")
NUMBERS_ALL = "numbers without a model: d⊥, 2π/q* and the Yoneda band in all {frames} frames"
NUMBERS_NO_FRINGES = "no fringes along the vertical cut in {count} (a result: no layer of one thickness)"
NUMBERS_BELOW = ("the brightest diffuse row below the sample horizon in {count}: check αi and the beam centre "
                 "(Geometry), then export again")


def _numbers_end_text(frames) -> str:
    """The numbers without a model of a batch in one sentence: in how many frames each was determined."""
    values = numbers_end_text_values(frames)
    whole = values["frames"]
    if values["d_perp"] == values["in_plane"] == values["yoneda"] == whole:
        return trf(NUMBERS_ALL, frames=whole)
    parts = [trf(NUMBERS_END, **values)]
    if values["no_fringes"]:
        parts.append(trf(NUMBERS_NO_FRINGES, count=values["no_fringes"]))
    if values["below"]:
        parts.append(trf(NUMBERS_BELOW, count=values["below"]))
    return "; ".join(parts)


def fit_end_text(run) -> str:
    """The model fits of a batch in one sentence — “model fit: 2 of 3 frames fitted — No points on the q > 0
    half” — or ``""`` for a batch without a model fit. Several reasons: each with its number of frames. Under
    the mean, the frames whose cut had one half only (fitted on that half: their row of the table names it)
    are counted too, so that an odd value in the trend is no surprise."""
    frames = list(getattr(run, "fit_frames", ()) or ())
    if not frames:
        return ""
    if getattr(getattr(run, "choices", None), "fit", "") == FIT_WINDOW:
        return _window_end_text(frames)
    if getattr(getattr(run, "choices", None), "fit", "") == FIT_ORIENTATION:
        return _orientation_end_text(frames)
    if getattr(getattr(run, "choices", None), "fit", "") == FIT_NUMBERS:
        return _numbers_end_text(frames)
    reasons = Counter(str(frame.get("reason") or "") for frame in frames if frame.get("state") != "ok")
    values = dict(fitted=len(frames) - sum(reasons.values()), frames=len(frames))
    said = []
    if len(reasons) == 1:
        said.append(fit_reason_text(next(iter(reasons))))
    elif reasons:
        said.append(_joined(trf("{n} frame(s): {reason}", n=count, reason=fit_reason_text(reason))
                            for reason, count in reasons.most_common(REASONS_SHOWN))
                    + (" …" if len(reasons) > REASONS_SHOWN else ""))
    chosen = getattr(getattr(run, "choices", None), "fit_halves", "mean")
    alone = sum(1 for frame in frames
                if chosen == "mean" and frame.get("state") == "ok" and frame.get("halves") in ("positive", "negative"))
    if alone:
        said.append(trf("{n} frame(s) on one half alone", n=alone))
    poor = poor_frames(frames)
    if poor:  # (fitted, but not measurements: said before anything else, with what to do)
        said.insert(0, trf(POOR_FITS, n=poor))
    if not said:
        return trf("model fit: {fitted} of {frames} frames fitted", **values)
    return trf("model fit: {fitted} of {frames} frames fitted — {why}", why=_joined(said), **values)


def _joined(parts) -> str:
    """Clauses one after the other, with the semicolon of the interface language between them."""
    parts = [part for part in parts if part]
    text = parts[0] if parts else ""
    for part in parts[1:]:
        text = trf("{first}; {second}", first=text, second=part)
    return text


def with_fits(text: str, run) -> str:
    """``text`` with the batch's model fits said after it (``fit_end_text``), when it had any."""
    return _joined([text, fit_end_text(run)])


def fit_toast_text(run, *, stopped: bool = False) -> str:
    """The notice of a batch that ended with frames not fitted: short (the status line has the folder), and it
    begins like the panel's title — a batch the person stopped is not “done”."""
    return _joined([tr("Batch Export stopped") if stopped else tr("Batch Export done"), fit_end_text(run)])


FAILED_SHOWN = 6
"""The panel lists at most this many failed frames with their reasons (README.txt has every one)."""


def short_folder(path) -> str:
    """A folder by its last two names (``…/run_07/gimap_analysis``): what tells one target from another on a
    line. Where it is shown, the whole path is the tooltip."""
    parts = Path(path).parts
    return "…/" + "/".join(parts[-2:]) if len(parts) > 3 else str(path)


def _spellings(path) -> list[str]:
    """The ways a message may spell ``path``: as the system does, and with / (the same on Linux and macOS)."""
    return list(dict.fromkeys([str(path), Path(path).as_posix()]))


def failure_reason(request, error, folder=None) -> tuple[str, str]:
    """``(why, file)`` of a frame that failed, for ``BatchRun.fail``: the reason without the folder of the data
    in it (the reader's own words end in the whole path) and without the file's name in front, which is said
    beside it. ``folder``: the batch's folder — a file of it that could not be written is named from there."""
    text = str(error)
    if folder is not None:
        for spelled in _spellings(folder):  # a reader may write a Windows path with / (C:/data/run)
            text = text.replace(spelled + os.sep, "").replace(spelled + "/", "").replace(spelled, Path(folder).name)
    if request is None:
        return text, ""
    source = Path(request.path)
    for path in dict.fromkeys([source, *(Path(item[0]) for item in request.summed_frames)]):
        for spelled in _spellings(path):
            text = text.replace(spelled, path.name)
    for spelled in _spellings(source.parent):
        text = text.replace(spelled + os.sep, "").replace(spelled + "/", "")
    return (text[len(source.name) + 1:] if text.startswith(source.name + " ") else text), source.name


def failed_line(item) -> str:
    """One frame of a batch that failed (an entry of ``BatchRun.failed``) with its reason, in the interface
    language: “frame: reason”. The sentences about a file that cannot be read are known with the file's name in
    them; where the language puts the name inside the sentence and the frame is that file, the sentence alone
    says both."""
    frame, why, file = str(item.get("frame", "")), str(item.get("why", "")), str(item.get("file", ""))
    reason = fit_reason_text(why)
    if file:
        whole = f"{file} {why}"
        said = message_text(whole)
        if said != whole and said.startswith(file):
            reason = said[len(file):].lstrip()
        elif said != whole:
            if frame == file:
                return said
            reason = said
    return trf("{frame}: {reason}", frame=frame, reason=reason)


def failed_lines(run) -> str:
    """The frames of a batch that failed, one line each with the reason (``""``: none failed)."""
    failed = list(getattr(run, "failed", ()) or ())
    lines = [failed_line(item) for item in failed[:FAILED_SHOWN]]
    if len(failed) > FAILED_SHOWN:
        lines.append(trf("… and {n} more: README.txt in the folder has every one", n=len(failed) - FAILED_SHOWN))
    return "\n".join(lines)


def batch_conditions(run):
    """Summarise the successful reductions using the same metadata as the frame records."""
    rows = getattr(run, "frame_conditions", ())
    if not rows:
        return ""
    groups = Counter((Path(row["source_file"]).parent, row.get("poni_sha256"),
                      row.get("incidence_deg"), row.get("incidence_source"),
                      row.get("poni"), row.get("distance_mm")) for row in rows)
    folders = Counter(p.name for p in {item[0] for item in groups})
    lines = [trf("Batch {done}/{total} · actual settings, separate from the current frame",
                 done=len(rows), total=run.requested or len(rows))]
    for (folder, digest, angle, source, path, distance), count in list(groups.items())[:4]:
        name = folder.name if folders[folder.name] == 1 else str(folder)
        value = f"{angle:.9g}°" if angle is not None else "—"
        origin = {"entered": tr("entered"), "profile": tr("profile"), "missing": tr("missing")}.get(
            source, tr("header") if source else "—")
        calibration = "SHA-256 " + digest[:10] if digest else tr("no PONI fingerprint")
        if path:
            calibration = f"{Path(path).name} · {calibration}"
        if distance is not None:
            calibration += f" · {distance:g} mm"
        lines.append(f"{name} × {count} · αi {value} ({origin}) · {calibration}")
    if len(groups) > 4:
        lines.append(trf("{n} more groups in the batch JSON.", n=len(groups) - 4))
    return "\n".join(lines)


WITH_RECORDS = "{folder} {n} ({records} of them the settings records of the frames)"


def written_text(run) -> str:
    """What a batch that has ended wrote, in one line: how many files, and in which folders."""
    files, destination = list(getattr(run, "files", ()) or ()), Path(run.destination)
    if not files:
        return ""
    folders: Counter = Counter()
    records: Counter = Counter()  # the settings record beside each frame's curves (<frame>_analysis.json)
    for path in files:
        try:
            parts = Path(path).relative_to(destination).parts
        except ValueError:
            continue
        folder = parts[0] + "/" if len(parts) > 1 else ""
        folders[folder] += 1
        records[folder] += bool(folder) and parts[-1].endswith("_analysis.json")
    where = [trf(WITH_RECORDS, folder=folder, n=count, records=records[folder]) if 0 < records[folder] < count
             else f"{folder} {count}" for folder, count in sorted(folders.items()) if folder]
    if folders.get(""):
        where.append(trf("tables and records {n}", n=folders[""]))
    types = sorted({item["written_dtype"] for item in getattr(run, "converted_frames", ())})
    if types:
        names = [trf("floating point ({dtype})", dtype=dtype) if dtype.startswith("float") else dtype
                 for dtype in types]
        where.append(trf("Detector data: {types}", types=", ".join(names)))
    return trf("{n} files written: {where}", n=len(files), where=", ".join(where))


def _frames_asked(run) -> int:
    return int(getattr(run, "requested", 0) or len(run.frames) + len(getattr(run, "failed", ()) or ()))


def end_title(run, *, stopped: bool = False) -> str:
    """The panel's title when a batch has ended: “done” only for a batch that did what was asked. Short: the
    title shares its line with the time and two buttons."""
    failed = len(getattr(run, "failed", ()) or ())
    if getattr(run, "write_error", ""):
        return tr("Batch Export stopped: the folder takes no more files")
    if stopped:
        return tr("Batch Export stopped")
    if failed:
        return trf("{n} of {total} frames failed", n=failed, total=_frames_asked(run))
    return tr("Batch Export done")


def geometry_notice(rows):
    """List a few original frame numbers, even for a sparse sequence."""
    groups = ([], [])
    for number, checks in rows:
        for group, check in zip(groups, checks):
            if check[0] == "conflict":
                group.append(str(number))
    parts = []
    for group, name in zip(groups, ("Detector distance", "Wavelength")):
        if group:
            ids = ", ".join(group[:4]) + ("…" if len(group) > 4 else "")
            if len(group) == 1:
                parts.append(trf("{name} conflicts with the header of frame {frame}", name=tr(name), frame=ids))
            else:
                parts.append(trf("{name} conflicts with {n} headers · frames {frames}",
                                 name=tr(name), n=len(group), frames=ids))
    if not parts:
        return ""
    return " · ".join(parts) + " — " + tr("Check the log before comparing q.")


def end_toast_text(run, *, stopped: bool = False, tables_error: str = "") -> str:
    """The notice of a batch that did not end as a success: short (the status line has the folder), it says
    what happened and how far the batch got, then its model fits."""
    done, total, failed = len(run.frames), _frames_asked(run), len(getattr(run, "failed", ()) or ())
    if getattr(run, "write_error", ""):
        head = trf("Batch Export stopped: the folder takes no more files ({error})", error=run.write_error)
    elif tables_error:
        head = trf("Batch Export: the tables of all frames could not be written ({error})", error=tables_error)
    elif getattr(run, "stopped", False):
        head = trf("Batch Export stopped: {done} of {total} frames exported", done=done, total=total)
    elif failed:
        head = trf("Batch Export ended: {n} of {total} frames failed", n=failed, total=total)
    else:
        head = tr("Batch Export stopped") if stopped else tr("Batch Export done")
    warning = geometry_notice(getattr(run, "header_checks", ()))
    return _joined([head, warning, fit_end_text(run)])


def batch_end_text(run, *, seconds: float, tables_error: str = "") -> tuple[str, str]:
    """``(text, level)`` of the status line when a batch has ended: the frames exported of those asked for, a
    stop, how many failed (the panel lists them with their reasons), and its model fits. ``ok`` only when
    every frame asked for was exported and every fit asked for gave a solution."""
    failed = len(getattr(run, "failed", ()) or ())
    values = dict(done=len(run.frames), total=_frames_asked(run), folder=short_folder(run.destination),
                  seconds=f"{seconds:.0f}")
    level = ("warning" if failed or fits_failed(run) or poor_frames(getattr(run, "fit_frames", ()) or ())
             or getattr(run, "stopped", False) else "ok")
    if getattr(run, "write_error", ""):
        text, level = trf("Stopped: {folder} takes no more files ({error}); {done} of {total} frames were exported",
                          error=run.write_error, **values), "error"
    elif tables_error:
        text, level = trf("Exported {done}/{total} frames to {folder}, but the tables of all frames could not be "
                          "written: {error}", error=tables_error, **values), "error"
    elif getattr(run, "stopped", False):
        text = trf("Stopped: {done} of {total} frames exported to {folder} in {seconds} s ({left} not started)",
                   left=len(run.not_started), **values)
    else:
        text = trf("Exported {done}/{total} frames to {folder} in {seconds} s", **values)
    if failed:
        text = _joined([text, tr("{n} failed").format(n=failed)])
    warning = geometry_notice(getattr(run, "header_checks", ()))
    if warning:
        text = _joined([warning, text])
        if level == "ok":
            level = "warning"
    return with_fits(text, run), level


__all__ = [
    "WINDOW_MOVED",
    "HALVES_FITTED", "HALVES_KEPT", "HALVES_NOTES", "HALVES_TEXTS", "HALVES_UNUSED", "MODEL_LINES", "ONE_HALF_REASONS",
    "POOR_FITS", "SCATTERED_FRAMES", "SCATTERED_FRAMES_GISAXS",
    "CURVE_FIT_REASONS", "FAILED_SHOWN", "SENT_GIWAXS", "SENT_TO_FITTING", "TRY_OTHER_HALVES", "batch_end_text", "end_title",
    "end_toast_text", "failed_line", "failed_lines", "failure_reason", "fit_end_text", "fit_reason_text",
    "fit_toast_text", "fits_failed", "halves_text", "latest_fit_text", "made_of_text", "short_folder", "try_failed_text",
    "model_parameters_text", "model_value_text", "spacing_text", "with_fits", "written_text",
]
