"""Fitting a series of curves (in-situ): every frame with the model of Single analysis, each frame
starting from the previous frame's result (or every frame from the same start), and the table of
the results — every parameter with its error and the quality of each frame's fit.

A frame is fitted on one curve: the mean of the halves of its cut, or one half (``SeriesSettings.side``,
never both halves together). A frame without the chosen half fails with the sentence of ``MissingHalf``;
the other half does not stand in for it. Every frame says how many points it was fitted on and what
they are (``FrameFit.points``, ``halves_used``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import numpy as np

from src.gimap.shared.series_stages import SeriesStages, find_stages
from src.gimap.shared.signed_cut import FIT_HALVES, fit_halves
from src.gimap.shared.reproduction import replay_header
from src.gimap.shared.version import SOFTWARE

from ..domain import beam_tail
from ..domain.fit_engine import FitResult
from ..domain.fit_model import FAMILIES, INFO, FitModel, model_to_dict
from .fit_uncertainty import TAIL_CAUTION
from .series_incidence import EXIT_TOLERANCE_DEG, at_frame_exit, exit_used, model_exit
from .fit_quality import MISFITS, POOR_CHI2, SYSTEMATIC_FIT, SYSTEMATIC_LIMIT, SYSTEMATIC_RELATIVE, caution
from .single_fit import Curve, PreparedCurve, fit_resolving, prepare_points, tail_for_curve
from .models import InSituSourceFrame
from .fit_reproduction import fit_recipe, with_prediction
from .series_selection import DEFAULT_SCALE, PredictedStart, PredictAttempt, SolutionChoice

STARTS = (("previous", "Each frame starts from the previous frame's result"),
          ("same", "Every frame starts from the model in Single analysis"),
          ("stages", "From the previous frame's result, and from the model in Single analysis at every new stage"),
          ("chain", "From the previous frame's result; Predict parameters where the chain breaks (series_chain.py)"))
TOO_FEW_POINTS = "too few points in the fitting range"
UNREADABLE = "the curve could not be read"
STATES = ("ok", "not converged", "stopped", "failed", "other angle")
"""What became of a frame (``FrameFit.state``): fitted and converged; fitted, but the fit did not converge;
stopped by the person in the middle of its fit (its values are where the fit was, not a result); no fit;
measured at another incidence angle than the model's, not fitted (``series_incidence``)."""


@dataclass(frozen=True)
class SeriesSettings:
    side: str = "mean"
    """``mean``, ``positive`` or ``negative``; anything else (``both`` of Single analysis) becomes the mean."""
    q_range: Optional[tuple] = None
    excluded: frozenset = frozenset()
    method: str = "local"
    start: str = "previous"
    resolve_edges: bool = True
    """Answer the parameters that stop at an edge of their range (``single_fit.fit_resolving``)."""
    follow: bool = True
    """``predict``: of the solutions about as probable, keep the one closest to the previous frame."""
    backward: bool = False
    """After the frames in order, a backward pass: each frame from the result of the frame after it, the better fit
    kept (``series_chain.py``)."""
    smooth: bool = False
    """Select a joint HMM path through the Predict solutions of the series."""
    smooth_scale: float = DEFAULT_SCALE
    selection_recorded: bool = True
    """False for saved fits from before series selection provenance was recorded."""
    chain_drift_recorded: bool = True
    """Older projects used only the neighbouring frame for the χ²ᵣ break rule."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "side", fit_halves(self.side))
        if not self.smooth_scale > 0:
            raise ValueError("The continuity scale must be positive")


def series_side(chosen=None, observed=None, single=None, *, signed: bool = True) -> str:
    """The halves a series is fitted on (``SeriesSettings.side``), from what there is to go by, in this
    order: the person's own choice for the series, the ``halves`` the first listed fit input was sent with,
    the halves of Single analysis — each only when it is one a fit can take (not ``both``) — else the mean.

    ``signed``: whether a listed curve is a cut through the beam (points on both sides of q = 0). A series
    of curves with one side has no halves to choose from: it is fitted on the mean, which for such a curve is
    the curve itself — whatever is left of a choice made for other curves (a half would fail every frame)."""
    if not signed:
        return "mean"
    return next((choice for choice in (chosen, observed, single) if choice in FIT_HALVES), "mean")


@dataclass(frozen=True)
class FrameFit:
    """One frame of the series: its file and the fit, or why there is none."""

    index: int
    path: str
    result: Optional[FitResult] = None
    error: str = ""
    points: int = 0
    """The points the frame was fitted on (in the fitting range, without the left-out ones)."""
    halves_used: str = ""
    """What those points are: ``mean``, ``positive`` or ``negative`` (a frame with one half only, fitted
    under ``mean``, is that half); empty when the curve could not be prepared."""
    averaged: int = 0
    """How many of the points are the mean of two measurements (the others come from one half alone)."""
    left_out: int = 0
    """How many points the left-out names of the series took away in this frame."""
    resolved: tuple = ()
    """What was done to parameters that stopped at an edge (English sentences, ``domain.fit_edges``)."""
    q_unit: str = ""
    """The unit the q of the frame's file was read in (``angstrom`` / ``nm``), and where it came from
    (``curve_units``: stated in the file, the setting for files without one, a cut frame); empty: not read."""
    q_unit_from: str = ""
    start_from: str = ""
    """Where the kept fit started (``series_chain.STARTS_FROM``); empty: not said (a run before the chained fit)."""
    chain: str = ""
    """Why the chain broke at this frame (``series_chain.chain_break``, English); empty: it held."""
    fit_pass: str = ""
    """``forward`` or ``backward``: the pass whose fit was kept."""
    start_frame: int = 0
    """The frame (counted from 1) whose result the kept fit started from (``start_from`` previous or next); 0: none."""
    predict_choice: str = ""
    """How Predict's solution was chosen where the chain broke (``series_chain.restart_solution``, English); empty:
    the kept fit did not start from Predict, or the rule is not known."""
    selection: Optional[SolutionChoice] = None
    """Mode selected by Predict, with its probabilities and conditional intervals."""
    predict_attempts: tuple[PredictAttempt, ...] = ()
    """Every Predict restart of this frame, including the ones superseded by another fit."""
    reproduction: Optional[dict] = None
    acquisition: Optional[dict] = None
    """Detector time fields from the curve used for this fit."""
    chain_reference_frame: Optional[int] = None
    """Frame number (from 1) of this chain's most recent start or break in the kept pass."""
    chain_reference_chi2: Optional[float] = None
    """Reduced χ² of the fit kept at that frame, when available."""
    other_angle: str = ""
    """Why the frame was not fitted: measured at another αi than the model's (English, ``series_incidence``)."""
    exit_angle: Optional[float] = None
    """The exit angle αf (°) the frame was fitted at, that of its own cut (``series_incidence.exit_used``); ``None``:
    the model's (the curve states none, or the model has no grazing geometry or a free αf)."""

    @property
    def ok(self) -> bool:
        return self.result is not None and not self.error

    @property
    def fitted(self) -> bool:
        """Fitted to the end — converged or not: a result to keep. Where a stopped fit was is none."""
        return self.ok and not self.result.stopped

    @property
    def state(self) -> str:
        """One of ``STATES``."""
        if self.other_angle:
            return "other angle"
        if not self.ok:
            return "failed"
        if not self.fitted:
            return "stopped"
        return "ok" if self.result.converged else "not converged"

    @property
    def reason(self) -> str:
        """Why the frame is not ``ok``: the error, or what the fit said when it ended."""
        if self.other_angle:
            return self.other_angle
        return self.error if not self.ok else ("" if self.state == "ok" else str(self.result.message or ""))


def poor_fit(frame) -> bool:
    """Whether a frame's fit ended as a result (``ok``) that does not describe its curve, by the rule of a single
    fit's Results (``fit_quality.caution``): weighted by σ from the file, χ²ᵣ above ``POOR_CHI2`` or residuals on one
    side along stretches of the curve, unless the deviations are within the data's precision. Without σ in the file
    χ²ᵣ is the scatter of ln I and says nothing of this. (Before, χ²ᵣ alone: a frame of χ²ᵣ 9 whose single fit said
    "poor fit" for its systematic residuals was a clean frame of the series.)"""
    result = frame.result if frame.ok else None
    if result is None or not result.converged:
        return False
    return caution(result) in MISFITS


def systematic_fit(frame) -> bool:
    """``poor_fit`` for the residuals on one side along stretches of the curve rather than for χ²ᵣ."""
    return poor_fit(frame) and caution(frame.result) == SYSTEMATIC_FIT


def flagged_fit(frame) -> bool:
    """Whether a frame fitted to the end has a value the curve does not determine (its error not finite or above
    10× the value) or a beam tail at an edge of its range (``domain.beam_tail``): such a frame is counted as flagged,
    not as a clean fit."""
    return bool(frame.fitted and beam_tail.flagged(frame.result))


def flag_paths(frame) -> list[tuple]:
    """What is flagged in a frame (``flagged_fit``): ``(path, "bound" | "undetermined")``."""
    if not frame.fitted:
        return []
    result = frame.result
    named = list(beam_tail.tail_flags(result))
    tail = {path for path, _why in named}
    return named + [(path, "undetermined") for path in beam_tail.undetermined(result, finite_only=True)
                    if path not in tail]


def flag_names(frame) -> list[str]:
    """What is flagged in a frame, as the record names it: ``res_amplitude (bound)``, ``sigma_nn_1 (undetermined)``."""
    from .fit_uncertainty import parameter_name

    return [f"{parameter_name(path)} ({why})" for path, why in flag_paths(frame)]


def prepare_frame(curve: Curve, settings: SeriesSettings, model: Optional[FitModel] = None) -> PreparedCurve:
    """The points a frame is fitted on (the halves, range and left-out points of the series) and what they
    are. ``MissingHalf`` when the frame has no points on the chosen half."""
    options = (dict(weighting=model.weighting, resolution=model.resolution_mode)
               if model is not None and settings.method != "predict" else {})
    return prepare_points(curve, settings.side, settings.q_range, settings.excluded, strict=True, **options)


def fit_frame(index: int, path: str, curve: Curve, start: FitModel, settings: SeriesSettings,
              stop: Optional[Callable[[], bool]] = None, predict: Optional[Callable] = None) -> FrameFit:
    """The fit of one frame (``prepare_frame``). ``predict``: ``predict(data, start) -> model`` runs Predict
    parameters on the frame's points (the page knows the job runner and the previous frame). The frame keeps the unit its q was
    read in (``FrameFit.q_unit``)."""
    frame = _fit_frame(index, path, curve, start, settings, stop, predict)
    return replace(frame, q_unit=curve.source_unit, q_unit_from=curve.unit_from)


def _fit_frame(index: int, path: str, curve: Curve, start: FitModel, settings: SeriesSettings,
               stop: Optional[Callable[[], bool]], predict: Optional[Callable]) -> FrameFit:
    exit_deg = getattr(curve, "exit_angle_deg", None)
    start = at_frame_exit(start, exit_deg)  # (a cut that follows the Yoneda band: every frame its own αf)
    try:
        prepared = prepare_frame(curve, settings, start)
    except ValueError as exc:  # no points on the chosen half
        return FrameFit(index, path, error=str(exc) or type(exc).__name__)
    made_of = dict(points=prepared.points, halves_used=prepared.halves_used, averaged=prepared.averaged,
                   left_out=prepared.left_out, exit_angle=exit_used(start, exit_deg))
    if prepared.points < 3:
        return FrameFit(index, path, error=TOO_FEW_POINTS, **made_of)
    try:
        prediction = None
        if settings.method == "predict":  # the network's solution, then least squares for its errors and χ²
            proposed = predict(prepared.data, start)
            if isinstance(proposed, PredictedStart):
                prediction, proposed = proposed, proposed.model
            proposed = at_frame_exit(proposed, exit_deg)
            choice = getattr(predict, "choice", None)
            if choice is not None:
                rule = f"closest to frame {choice.reference_frame}" if choice.reference_frame else choice.rule
                made_of.update(selection=choice, predict_choice=rule)
            result, actions, _remaining = fit_resolving(proposed, prepared.data, method="local",
                                                        stop=stop, resolve=False, restarts=0)
        else:
            result, actions, _remaining = fit_resolving(tail_for_curve(start, prepared.data), prepared.data,
                                                        method=settings.method, stop=stop, resolve=settings.resolve_edges)
        recipe = fit_recipe(result.model, prepared.data, result, curve.source)
        if recipe is not None and prediction is not None and prediction.reproduction:
            with_prediction({"reproduction": recipe}, {"reproduction": prediction.reproduction}, None)
            recipe["start_solution_index"] = prediction.index
        return FrameFit(index, path, result, resolved=tuple(note.text for note in actions), reproduction=recipe, **made_of)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, KeyError, RuntimeError) as exc:
        return FrameFit(index, path, error=str(exc) or type(exc).__name__, **made_of)


def series_counts(frames: Sequence[FrameFit]) -> dict:
    """How many frames are in each of ``STATES`` (``not_converged`` for the second), and ``frames`` in all.
    Only the ``ok`` and ``not_converged`` ones were fitted to the end."""
    states = [frame.state for frame in frames]
    return {"frames": len(states), **{state.replace(" ", "_"): states.count(state) for state in STATES}}


def next_start(previous: Optional[FrameFit], single: FitModel, settings: SeriesSettings, *,
               new_stage: bool = False) -> FitModel:
    """Where the next frame starts: the previous frame's result (when it converged) or the Single model —
    also at the first frame of a new stage when ``start`` is ``"stages"``."""
    if settings.method == "predict":  # its particles are the model's; it follows by itself
        return single
    follows = settings.start in ("previous", "chain") or (settings.start == "stages" and not new_stage)
    if follows and previous is not None and previous.ok and previous.result.converged:
        return previous.result.model
    return single


@dataclass(frozen=True)
class FrameStages(SeriesStages):
    """The stages of a series whose rows are the curves it was asked for, in their order — also when some
    of them could not be used."""

    skipped: tuple = ()
    """``(row, why)`` of the curves left out of the search: they could not be read or prepared (no points
    on the chosen half, too few points in the fitting range). They lie in a stage by their place in the
    series; their ``scores`` and ``level`` are NaN, and they are never odd frames."""


def _on_every_row(found: SeriesStages, rows: Sequence[int], total: int, skipped) -> FrameStages:
    """``found`` (its rows: the curves at ``rows`` of ``total``) with every row counted among all curves."""
    place = np.asarray(rows, dtype=int)
    scores = np.full((total, *found.scores.shape[1:]), np.nan)
    level = np.full(total, np.nan)
    scores[place], level[place] = found.scores, found.level
    at = lambda row: None if row is None else int(place[row])  # noqa: E731
    values = {item.name: getattr(found, item.name) for item in fields(found)}
    values.update(
        rows=total, scores=scores, level=level, odd=tuple(replace(frame, row=at(frame.row)) for frame in found.odd),
        boundaries={count: tuple(at(row) for row in starts) for count, starts in found.boundaries.items()},
        representatives={count: tuple(at(row) for row in chosen) for count, chosen in found.representatives.items()},
        half_row=at(found.half_row), ninety_row=at(found.ninety_row), steady=tuple(at(row) for row in found.steady),
    )
    return FrameStages(**values, skipped=tuple(skipped))


def stages_of_curves(curves: Sequence[Optional[Curve]], settings: SeriesSettings,
                     unreadable: Optional[Mapping[int, str]] = None) -> FrameStages:
    """Stages and odd frames of the curves as they are fitted (``prepare_frame``), on the q (nm⁻¹) of the
    first curve that can be used.

    A curve that cannot be used does not end the search: ``None`` (it could not be read; ``unreadable``
    may say why, by its place), no points on the chosen half, fewer than two points in the range. The
    stages are found on the others and ``skipped`` names the ones left out, with the reason; the rows of
    the result are still the places in ``curves``."""
    prepared, skipped = _usable_curves(curves, settings, unreadable)
    if not prepared:
        raise ValueError(skipped[0][1] if skipped else "No curves to find stages in.")
    grid = prepared[0][1]
    image = np.full((len(prepared), grid.size), np.nan)
    for line, (_row, q, intensity) in enumerate(prepared):
        inside = (grid >= q[0]) & (grid <= q[-1])
        image[line, inside] = np.interp(grid[inside], q, intensity)
    return _on_every_row(find_stages(grid, image), [row for row, _q, _intensity in prepared], len(curves), skipped)


def unusable_curves(curves: Sequence[Optional[Curve]], settings: SeriesSettings,
                    unreadable: Optional[Mapping[int, str]] = None) -> tuple:
    """``(row, why)`` of the curves that cannot be used as the series stands — as ``FrameStages.skipped``
    names them — also when there are too few curves to find stages in."""
    return tuple(_usable_curves(curves, settings, unreadable)[1])


def _usable_curves(curves, settings: SeriesSettings, unreadable) -> tuple[list, list]:
    """``(row, q, I)`` of every curve as it is fitted (ascending q), and ``(row, why)`` of the others."""
    prepared, skipped = [], []
    for row, curve in enumerate(curves):
        if curve is None:
            skipped.append((row, str((unreadable or {}).get(row) or UNREADABLE)))
            continue
        try:
            data = prepare_frame(curve, settings).data
        except ValueError as exc:
            skipped.append((row, str(exc)))
            continue
        if data.q.size < 2:
            skipped.append((row, TOO_FEW_POINTS))
            continue
        order = np.argsort(data.q)
        prepared.append((row, np.asarray(data.q, dtype=float)[order], np.asarray(data.intensity, dtype=float)[order]))
    return prepared, skipped


def parameter_columns(model: FitModel) -> list[tuple[tuple, str]]:
    """The free parameters of the model, as (path, column name) — the columns of the table. The names are
    plain text for any program that reads the table (``res_width_nm^-1``, as the record writes its units)."""
    columns = []
    for path, parameter in model.parameters():
        if not parameter.free:
            continue
        owner, key = path
        prefix = "" if owner == "globals" else f"{owner + 1}_{FAMILIES[model.components[owner].family][0].replace(' ', '_')}_"
        unit = INFO[key].unit.replace("⁻¹", "^-1")
        columns.append((path, f"{prefix}{key}" + (f"_{unit}" if unit else "")))
    return columns


MADE_OF_COLUMNS = ("points", "halves_used")
FLAG_COLUMNS = ("flags", "start_from", "start_frame", "chain_break", "predict_choice", "fit_pass",
                "chain_reference_frame", "chain_reference_chi2")


def file_name(path, folder=None) -> str:
    """How a table and a record name a frame's file: its path below ``folder`` (with ``/``) when it lies
    there — frames of several subfolders with equal names stay apart — else its name.

    The listing follows links, so a frame may lie below the place ``folder`` leads to and not below
    ``folder`` as it was chosen (a linked folder, a linked mount point, a mapped drive): both are tried."""
    frame = InSituSourceFrame.from_token(str(path))  # a frame past the first of a detector source: “· frame N”
    suffix = (frame.display_name[len(frame.path.name):] if frame.columns is not None else
              f" · frame {frame.frame_index + 1}" if frame.frame_index else "")
    if folder:
        for root in (Path(folder), _resolved(str(folder))):
            try:
                return frame.path.relative_to(root).as_posix() + suffix
            except ValueError:
                pass
    return frame.path.name + suffix


@lru_cache(maxsize=16)
def _resolved(folder: str) -> Path:
    """Where ``folder`` leads to (asked of the file system once per folder: every frame of a series on a
    mapped drive comes here)."""
    try:
        return Path(folder).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):  # a folder that cannot be followed: as it is
        return Path(folder)


def series_table(frames: list[FrameFit], model: FitModel, *, details: bool = False,
                 folder=None, flags: bool = False, predict_columns: bool = False) -> tuple[list[str], list[list]]:
    """Header and rows: frame, file, χ²ᵣ, log RMSE, converged, then value and error of every free parameter.

    ``details``: with what each frame was fitted on after ``converged`` — ``points`` and ``halves_used``
    (``MADE_OF_COLUMNS``) — for the table that is saved, and after the values, for every parameter with Predict's
    posterior on some frame, its median and 68 % interval (``<name>_posterior_median``, ``_low68``, ``_high68``: what
    the trend plot draws; the value and error are least squares). A frame without a fit has NaN values.
    ``folder``: the folder of the series, for the ``file`` column (``file_name``). ``flags``: then, after the values,
    ``FLAG_COLUMNS`` — what to know before trusting a frame (``series_chain.flags_text``), where its kept fit started
    (and from which frame's result), why the chain broke there, how Predict's solution was chosen and the pass that
    gave it."""
    columns = parameter_columns(model)
    from .series_chain import elapsed_times
    elapsed = elapsed_times(frames) if details else {}
    with_sources = details and any(InSituSourceFrame.from_token(frame.path).columns is not None for frame in frames)
    header = ["frame", "file", "chi2_reduced", "log_rmse", "converged"] + (list(MADE_OF_COLUMNS) if details else [])
    if elapsed:
        header.append("elapsed_time_s")
    with_exit = details and several_exits(frames, model)
    if with_exit:
        header.append("alpha_f_deg")
    if with_sources:
        header += ["source_file", "q_column_1based", "intensity_column_1based", "sigma_column_1based", "sigma_source"]
    for _path, name in columns:
        header += [name, f"{name}_error"]
    posterior = [(path, name) for path, name in columns if details and any(
        _posterior(frame, path) for frame in frames)]
    for _path, name in posterior:
        header += [f"{name}_posterior_median", f"{name}_low68", f"{name}_high68"]
    if flags:
        from .series_chain import flags_text
    from .series_policy import PREDICT_COLUMNS, decision_cells

    with_choices = details and (predict_columns or any(frame.selection or frame.predict_attempts for frame in frames))
    if with_choices:
        header.extend(PREDICT_COLUMNS)
    rows = []
    for frame in sorted(frames, key=lambda item: item.index):
        tail = [flags_text(frame), frame.start_from, frame.start_frame or "", frame.chain, frame.predict_choice,
                frame.fit_pass, frame.chain_reference_frame or "",
                "" if frame.chain_reference_chi2 is None else frame.chain_reference_chi2] if flags else []
        if with_choices:
            tail = decision_cells(frame) + tail
        row = [frame.index + 1, file_name(frame.path, folder)]
        made_of = [frame.points, frame.halves_used] if details else []
        if elapsed:
            made_of.append(elapsed.get(frame.index, ""))
        if with_exit:
            made_of.append("" if frame.exit_angle is None else frame.exit_angle)
        if with_sources:
            source = InSituSourceFrame.from_token(frame.path)
            mapping = source.columns
            made_of += ([str(source.path), mapping.q + 1, mapping.intensity + 1,
                         "" if mapping.sigma is None else mapping.sigma + 1,
                         "none" if mapping.sigma is None else "column"] if mapping is not None else
                        [str(source.path), "", "", "", "legacy file layout"])
        if not frame.ok:
            rows.append(row + [math.nan, math.nan, False] + made_of + [math.nan] * (2 * len(columns))
                        + [math.nan] * (3 * len(posterior)) + tail)
            continue
        result = frame.result
        row += [result.chi2_reduced, result.log_rmse, bool(result.converged)] + made_of
        for path, _name in columns:
            row += [result.model.get(path).value, result.errors.get(path, math.nan)]
        for path, _name in posterior:
            row += list(_posterior(frame, path) or (math.nan,) * 3)
        rows.append(row + tail)
    return header + (list(FLAG_COLUMNS) if flags else []), rows


def _posterior(frame: FrameFit, path) -> tuple:
    """Predict's posterior median and 68 % interval of ``path`` on ``frame``, or () (as the trend plot reads it)."""
    interval = (frame.selection.interval(path) if frame.selection is not None else None) or ()
    values = tuple(interval[1:4]) if len(interval) >= 4 else ()
    return values if values and all(v is not None and math.isfinite(v) for v in values) else ()


def several_exits(frames: Sequence[FrameFit], model: Optional[FitModel] = None) -> bool:
    """Whether the frames were fitted at more than one exit angle (cuts that follow the Yoneda band), or at another
    than ``model``'s."""
    exits = [frame.exit_angle for frame in frames if frame.exit_angle is not None]
    own = model_exit(model) if model is not None else None
    if own is not None:
        exits.append(own)
    return bool(exits) and max(exits) - min(exits) > EXIT_TOLERANCE_DEG


def series_record(model: FitModel, settings: SeriesSettings, folder: str, pattern: str, frames: list[FrameFit], *,
                  q_unit: Optional[str] = None, saved: Optional[str] = None, side_from: str = "",
                  listing: Optional[Mapping] = None) -> dict:
    """What is written next to the table: the start model, how the series was fitted and, for every frame,
    what became of it and on which points.

    ``q_unit``: the unit of q of the files whose header states none, the setting at Start (``angstrom`` / ``nm``;
    detector frames: ``angstrom``, as cut) — every frame says the unit it was read in and where that came from
    (``per_frame``: ``q_unit``, ``q_unit_from``); the values of the record are in nm⁻¹; ``saved``: the time written into the record (now, when not given); ``side_from``: where
    the halves of the series came from (the person's own choice, the fit inputs, Single analysis …);
    ``listing``: which curves of the folder were fitted (first, last, every n-th, the frames left out …),
    written as it is given. Files are named as in the table (``file_name``)."""
    from .series_policy import frame_decisions, series_policy
    from .series_chain import elapsed_times

    ordered = sorted(frames, key=lambda item: item.index)
    elapsed = elapsed_times(ordered)
    failed = [{"frame": frame.index + 1, "file": file_name(frame.path, folder), "why": frame.error}
              for frame in ordered if frame.state == "failed"]
    record = {
        "schema": "gimap_series_fit_v2", "software": SOFTWARE, "software_version": SOFTWARE,
        "saved": saved or datetime.now().astimezone().isoformat(timespec="seconds"),
        "folder": folder, "pattern": pattern, "q_unit_of_files": q_unit,
        "start_model": model_to_dict(model),
        "series_policy": series_policy(settings),
        "settings": {"side": settings.side, "q_range_nm^-1": None if settings.q_range is None else list(settings.q_range),
                     "left_out_q_nm^-1": sorted(settings.excluded), "method": settings.method, "start": settings.start,
                     "resolve_edges": settings.resolve_edges, "backward_pass": settings.backward,
                     **({"follow": settings.follow} if settings.method == "predict" else {})},
        "frames": len(frames), "counts": series_counts(frames), "failed": failed,
        "not_converged": [frame.index + 1 for frame in ordered if frame.state == "not converged"],
        "stopped": [frame.index + 1 for frame in ordered if frame.state == "stopped"],
        "other_angle": [frame.index + 1 for frame in ordered if frame.state == "other angle"],
        "poor_fit": {"chi2_reduced_above": POOR_CHI2, "systematic_misfit_above": SYSTEMATIC_LIMIT,
                     "unless_deviations_within": SYSTEMATIC_RELATIVE,
                     "frames": [frame.index + 1 for frame in ordered if poor_fit(frame)]},
        "flagged": [{"frame": frame.index + 1, "values": flag_names(frame)} for frame in ordered if flagged_fit(frame)],
        "per_frame": [{"frame": frame.index + 1, "file": file_name(frame.path, folder), "state": frame.state,
                       "reason": frame.reason, "points": frame.points, "halves_used": frame.halves_used,
                       "averaged": frame.averaged, "left_out": frame.left_out,
                       "q_unit": frame.q_unit, "q_unit_from": frame.q_unit_from,
                       **({"acquisition": frame.acquisition} if frame.acquisition else {}),
                       **({"alpha_f_deg": frame.exit_angle} if frame.exit_angle is not None else {}),
                       **({"elapsed_time_s": elapsed[frame.index]} if frame.index in elapsed else {}),
                       **({"chain_reference_frame": frame.chain_reference_frame,
                           "chain_reference_chi2": frame.chain_reference_chi2}
                          if frame.chain_reference_frame is not None else {}),
                       **frame_decisions(frame),
                       **{key: value for key, value in (("start_from", frame.start_from),
                                                        ("start_frame", frame.start_frame), ("chain_break", frame.chain),
                                                        ("predict_choice", frame.predict_choice),
                                                        ("fit_pass", frame.fit_pass)) if value},
                       **({"covariance_warning": TAIL_CAUTION}
                          if beam_tail.sensitive_tail_errors(frame.result) else {}),
                       "weighting": frame.result.weighting if frame.result is not None else "",
                       **({"weight_mode": frame.result.model.weighting,
                           "resolution_mode": frame.result.model.resolution_mode,
                           "size_laws": [component.law for component in frame.result.model.components]}
                          if frame.result is not None else {}),
                       **curve_source_record(frame.path),
                       **({"resolved": list(frame.resolved)} if frame.resolved else {})} for frame in ordered],
    }
    if side_from:
        record["settings"]["side_from"] = side_from
    if listing is not None:
        record["listing"] = dict(listing)
    successful = [frame for frame in ordered if frame.ok]
    if successful and all(frame.reproduction is not None for frame in successful):
        record["reproduction"] = {**replay_header("batch", {}), "records": [
            {"frame": frame.index + 1, "reproduction": frame.reproduction} for frame in successful]}
    return record


def series_header(record: Mapping, record_name: str) -> list[str]:
    """The ``#`` lines above the columns of the saved table of a series (``series_table``): the frames and where they
    are, the frames whose fit is poor, what the errors are and the record beside it (the start model, the settings,
    how each frame was fitted), and the version, so the table says where its numbers come from on its own."""
    lines = [f"# GIMaP fit of a series: {record.get('frames')} frames of {record.get('folder')} "
             f"({record.get('pattern')})"]
    poor = (record.get("poor_fit") or {}).get("frames") or []
    lines.append(f"# poor fits (chi2_reduced above {POOR_CHI2:g} or a systematic misfit): "
                 + (", ".join(str(frame) for frame in poor) + "; their values are not measurements" if poor
                    else "none"))
    lines.append("# *_error: one standard deviation from the covariance of each fit, without the choice of model; "
                 f"the start model, the settings and how each frame was fitted in {record_name}")
    lines.append(f"# software: {record.get('software_version') or SOFTWARE}")
    return lines


def curve_source_record(token: str) -> dict:
    """Explicit table selections keep their real file and zero-based mapping, also when a fit failed."""
    source = InSituSourceFrame.from_token(token)
    if source.columns is None:
        return {}
    return {"curve_source": {"path": str(source.path), "columns": source.columns.to_dict(),
                             "sigma_source": "none" if source.columns.sigma is None else "column"}}


__all__ = [
    "FLAG_COLUMNS", "FrameFit", "FrameStages", "MADE_OF_COLUMNS", "POOR_CHI2", "STARTS", "STATES", "SeriesSettings",
    "TOO_FEW_POINTS", "UNREADABLE", "file_name", "fit_frame", "flag_names", "flag_paths", "flagged_fit",
    "next_start", "parameter_columns", "poor_fit", "prepare_frame", "series_counts", "series_record", "series_side",
    "series_header",
    "series_table", "several_exits", "stages_of_curves", "systematic_fit", "unusable_curves",
]
