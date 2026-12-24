"""Batch export and settings files in the Analyze view model (no QWidget).

``frame_job`` describes one listed frame; ``run_job`` reduces it and writes what ``BatchChoices``
asks for (thread-safe; the same ``run_frame_job`` runs in worker processes when several frames are
reduced at once, see ``open_workers``); ``fold_outcome`` adds its outcome to the batch in frame order
(tables, fits, the first frame's record, every file it wrote, its cuts) and ``finish_batch`` writes the
tables, ``README.txt`` and the JSON record of the batch as it went (``application/batch_report.py``).
``batch_frame`` does both for one frame. The choices and the destination of the last batch are remembered
(settings section ``analyze_batch``) together with the data they were chosen for (``batch_origin``): the
folder and “every n-th” are not carried to other data unasked. ``current_settings`` / ``apply_settings``
turn the whole set-up into a settings file and back.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Optional

import numpy as np

from src.gimap.app.presentation.i18n import tr
from src.gimap.shared.numbers import format_number

from ..application.geometry_checks import conflict_lines
from ..application import (
    FIT_MODEL,
    FIT_NONE,
    FIT_NUMBERS,
    FIT_PEAKS,
    FIT_ORIENTATION,
    FIT_WINDOW,
    FOLDERS,
    HALVES_WORDS,
    NO_FITTER,
    FitStarts,
    FitTable,
    AnalysisRequest,
    AnalyzeSettings,
    BatchChoices,
    BatchRun,
    FrameJob,
    FrameOutcome,
    FrameTools,
    MaskImage,
    batch_record,
    table_provenance_lines,
    fit_curve_rows,
    fit_halves,
    fit_model,
    fit_model_curve,
    fit_peaks,
    is_gisaxs,
    model_fit_curve,
    model_fit_frame,
    model_name,
    model_row,
    model_table_lines,
    model_preview,
    POOR_VERDICTS,
    fit_verdict,
    failed_preview,
    other_records,
    outcome_ref,
    output_names,
    peak_row,
    peak_preview,
    readme_text,
    orientation_preview,
    run_frame_job,
    window_preview,
    written_kinds,
)
from ..application.batch_fit import START_FRESH, ChainedStarts, chain_frame, incidence_axis
from ..application.peak_window_follow import WindowFollower, followed_line, with_window
from ..application.batch_series_checks import DIM_NOTE, ODD_POINTS, dim_rows, note_previews, series_findings
from ..application.batch_window_lengths import broad_length_lines
from ..application.batch_report import SHARES_PANEL, SCATTERED_NOTE, scattered_frames
from ..application.fit_trend import STANDS_OUT
from ..application.batch_orientation import (
    NO_RING,
    frame_orientation,
    orientation_comments,
    orientation_fit_curve,
    orientation_row,
)
from ..application.batch_gisaxs_numbers import (
    NOT_GISAXS,
    numbers_comments,
    numbers_panels,
    numbers_preview,
    row_lines,
)
from ..application.gisaxs_model_free import gisaxs_model_free_report
from ..application.batch_names import source_suffixes
from ..application.series_monitor import job_request
from ..application.peak_window import clean_start, fit_peaks_in_window
from ..application.peak_window_batch import (
    NO_WINDOW_CURVE, WINDOW_KEY, window_comments, peak_names, seen_peaks, window_curve_of, window_fit_curve,
    window_row, window_sectors,
)
from ..application.peak_window_table import with_saturation
from ..application.peak_reproduction import fit_recorded_peaks

BATCH_SECTION = "analyze_batch"
MISSING_NAMED = 6
"""A table names at most this many frames that are missing from it (the README has every one)."""


def _xc_trend(table: FitTable) -> list:
    """Xc against frame; on the full ring of GIWAXS frames with Xc out of plane and in plane beside it, so the figure
    shows a texture that the full ring's Xc follows (``domain/peak_window_sectors``)."""
    sectors = table.trend("Xc out of plane", "Xc out of plane err") + table.trend("Xc in plane", "Xc in plane err")
    ring = table.trend("Xc", "Xc err")
    return ([("Xc (full ring)",) + tuple(curve[1:]) for curve in ring] + sectors) if sectors else ring


SHARE_LABELS = (("parallel", "parallel (χ ≈ 0°)"), ("perpendicular", "perpendicular (χ ≈ 90°)"), ("random", "random"))
"""The CSV's ``fraction <part>`` columns and their names in the trend figure (a PNG read without the table)."""


def _share_trend(table: FitTable) -> list:
    """The shares of a ring with two directions against frame (empty when no frame has them): f averages the two and
    can fall toward an isotropic ring's f while the crystallites turn from one direction to the other."""
    return [(label,) + tuple(curve[1:]) for part, label in SHARE_LABELS
            for curve in table.trend(f"fraction {part}", f"fraction {part} err")]


def _named(curves: list, setup) -> list:
    """``curves`` of a window fit named ``PbI2 001`` instead of ``peak 1`` when Fit Peaks assigned them."""
    if setup is None or not any(setup.labels):
        return curves
    return [(setup.peak_name(int(name.split()[-1])) if name.startswith("peak ") and name.split()[-1].isdigit()
             else name, *rest) for name, *rest in curves]


def _shift_trend(curves: list) -> list:
    """(d − d₀)/d₀ in % of each peak from its first fitted frame in which it stands out (and its error, that of the
    frame alone: d₀ is common to all, so frame-to-frame changes are not widened by it): peaks far apart in q share one
    axis on which their shifts show. A peak that appears later starts from the frame it first appears in."""
    shifted = []
    for name, x, q, error, *rest in curves:
        q = np.asarray(q, dtype=float)
        weak = rest[1] if len(rest) > 1 and rest[1] is not None else np.zeros(q.shape, dtype=bool)
        valid = np.isfinite(q) & (q > 0)
        finite = np.flatnonzero(valid & ~weak) if (valid & ~weak).any() else np.flatnonzero(valid)
        if not finite.size:
            continue
        q0 = q[finite[0]]
        safe = np.where(valid, q, np.nan)
        change = 100.0 * (q0 / safe - 1.0)  # d/d₀ − 1 = q₀/q − 1
        bars = None if error is None else 100.0 * q0 * np.asarray(error, dtype=float) / safe ** 2
        shifted.append((name, x, change, bars, None, weak))
    return shifted


def _weak(table: FitTable, curves: list) -> list:
    """``curves`` (``FitTable.trend``) with, per frame, whether the peak does not stand out (area < 3 × its error,
    as the note says): drawn hollow and without its bar, so a collapsed fit's error does not set the axis."""
    columns = table.columns()
    marked = []
    for name, x, values, error, *_ in curves:
        weak = np.zeros(np.shape(values), dtype=bool)
        if f"{name} area" in columns and f"{name} area err" in columns:
            area, area_err = table._values(f"{name} area"), table._values(f"{name} area err")
            with np.errstate(invalid="ignore"):
                weak = np.isfinite(area) & np.isfinite(area_err) & (area < STANDS_OUT * area_err)
        marked.append((name, x, values, error, None, weak))
    return marked


SHIFT_PANEL = "Δd/d₀ (%)"  # (d₀: the peak's first frame fitted, as the README says)
"""The trend panel of the peaks' positions when there are several (``_shift_trend``)."""
AREA_PANEL = "area (I·Å⁻¹)"
"""Of a peak: its intensity integrated over q, in the curve's intensity unit times Å⁻¹."""


def _trend_panels(table: FitTable, kind: str, setup=None) -> list:
    """The fitted values against frame: position, width and area of the peaks (and Xc of a window fit with a
    halo), or the model's sizes. A window fit's peaks carry the names Fit Peaks gave them (``setup.labels``);
    several peaks show their positions as the change of d from the first frame, each from its own d₀."""
    if kind == FIT_ORIENTATION:  # the measured f in its systematic range, an isotropic ring's f, the shares of two
        # directions, and rDoC
        measured, low, high = table.trend("f measured", "f measured err"), table.trend("f sys low"), table.trend(
            "f sys high")
        if measured and low and high:
            name, frames, values, errors = measured[0]
            measured = [(name, frames, values, errors, (low[0][2], high[0][2]))]
        odd = np.asarray([str(row.get("note") or "").startswith(DIM_NOTE.split(":")[0] + ":") for row in table.rows])
        rdoc = table.trend("rDoC", "rDoC err")
        panels = [("Hermans f", measured + table.trend("f_iso")), (SHARES_PANEL, _share_trend(table)),
                  ("rDoC", rdoc, {"poor": odd, "poor_label": ODD_POINTS}) if odd.any() else ("rDoC", rdoc)]
        return [panel for panel in panels if panel[1]]
    if kind == FIT_NUMBERS:  # d⊥ (or its range), 2π/q* and the Yoneda band, with their 1σ
        return numbers_panels(table)
    if kind in (FIT_PEAKS, FIT_WINDOW):  # with the errors of the fit as bars
        panels = [("Xc", _xc_trend(table))] if kind == FIT_WINDOW else []
        positions = _named(_weak(table, table.trend(" q (1/A)", " q err")), setup if kind == FIT_WINDOW else None)
        lengths = _named(_weak(table, table.trend(" 2pi/q (nm)", " 2pi/q err")), setup) if kind == FIT_WINDOW else []
        if len(positions) == 1 and lengths:  # (one peak of GISAXS frames: its length 2π/q in nm, as the table)
            panels.append(("2π/q (nm)", lengths))
        else:
            panels.append((SHIFT_PANEL, _shift_trend(positions)) if len(positions) > 1 else ("q (Å⁻¹)", positions))
        panels += [(label, _named(_weak(table, table.trend(suffix, error)), setup if kind == FIT_WINDOW else None))
                   for label, suffix, error in (("FWHM (Å⁻¹)", " FWHM (1/A)", " FWHM err"),
                                                (AREA_PANEL, " area", " area err"))]
        return [panel for panel in panels if panel[1]]
    panels = [("χ²ᵣ", table.trend("chi2"))]  # the reduced χ² of Predict parameters, over the points it fitted
    models = {row.get("model") for row in table.rows if row.get("model")}
    # (hollow, not joined: a poor fit's values are not measurements; no lines between values of different models)
    poor = {"poor": table.poor(), "unjoined": len(models) > 1}
    for label, suffix in (("R (nm)", " R"), ("D (nm)", " D"), ("h (nm)", " h")):
        series = [(name, x, y, table.interval(f"{name}{suffix}")) for name, x, y, _ in table.trend(suffix)]
        panels.append((label, series, poor))  # with the 68 % interval of each value as its bar
    return [panel for panel in panels if panel[1]]


NAMED_FRAMES = 12
"""A trend of at most this many frames on the frame axis names each frame under its tick (samples of one frame each)."""


def _latest_model(rows) -> str:
    """The most probable solution of a frame in a few words (the panel's latest fit)."""
    best = rows[0]
    label = tr("BIC weight") if "bic_weight" in best else "p"
    chance = best.get("bic_weight", best.get("probability"))
    verdict = fit_verdict(best)
    return (f"{model_name(best)}" + ("" if chance is None else f", {label} {float(chance):.2f}")
            + f", χ²ᵣ {float(best.get('best_chi2_weighted', float('nan'))):.3g}"
            + (f" — {tr(verdict)}" if verdict in POOR_VERDICTS else ""))


ROW_ONLY = BatchChoices(tables=False)
"""What a watched frame given to a worker process asks for: nothing written, only the row of the live map."""

TRIAL_CHAINED = "chained"
TRIAL_OWN = "own"
"""What a trial window fit started from (``window_trial_start``): the values a batch started this frame with; the
window's own values."""


class BatchModelMixin:
    """Needs ``state``, ``settings``, ``_analyze_frame``, ``_export``, ``_profiles`` and ``_save_frame_images``."""

    model_fitter = None
    """Predict parameters of Fitting, for the particle model of a batch (injected by the application; ``None``: not
    available)."""
    frame_workers = None
    """``frame_workers(count, profiles)`` → worker processes for ``FrameJob``s (injected by the bootstrap;
    ``None``: every frame in the application)."""
    system_resources = None
    """``system_resources()`` → ``(physical cores, free memory in bytes or None)`` (injected)."""
    preview_cache_factory = None
    """Bounded RAM and private temporary overflow for actual fitted points (injected by bootstrap)."""
    peak_window_setup = None
    """The setup of Curves ▸ Fit Peaks in a Window that a batch fits in every frame (``peak_window.WindowSetup``;
    ``None``: none given yet)."""
    peak_window_for_batch = False
    """Use in Batch Export was chosen since the last batch: the dialog opens with Fitting ▸ Peaks in a window."""
    orientation_setup = None
    """The ring and pole model a batch fits in every frame (``batch_orientation.OrientationSetup``; set when the
    Batch Export dialog starts an orientation fit)."""
    chained_starts = None
    """The starts each frame of the window batches was fitted from (``ChainedStarts``), for trial fits."""

    # -- remembered choices ------------------------------------------------------------

    def batch_preferences(self) -> tuple[BatchChoices, str, bool]:
        """``(choices, destination, subfolder)`` of the last batch."""
        values: dict = {}
        if self.settings is not None:
            try:
                values = dict(self.settings.get_section(BATCH_SECTION) or {})
            except Exception:
                values = {}
        return (
            BatchChoices.from_dict(values.get("choices")),
            str(values.get("destination") or ""),
            bool(values.get("subfolder", True)),
        )

    def batch_origin(self) -> tuple[str, str]:
        """``(data folder, name)`` of the data the last batch was made of (``("", "")``: not known)."""
        values: dict = {}
        if self.settings is not None:
            try:
                values = dict(self.settings.get_section(BATCH_SECTION) or {})
            except Exception:
                values = {}
        return str(values.get("data_folder") or ""), str(values.get("data_name") or "")

    def remember_batch(self, choices: BatchChoices, destination: Path, subfolder: bool, *,
                       data_folder: Optional[Path] = None, data_name: str = "") -> None:
        """Keep the choices of a batch for the next one; ``data_folder`` / ``data_name``: the data it was made
        of (``batch_origin``; not given: what was kept stays)."""
        if self.settings is None:
            return
        values = {"choices": choices.to_dict(), "destination": str(destination), "subfolder": bool(subfolder)}
        if data_folder is not None:
            values.update(data_folder=str(data_folder), data_name=str(data_name))
        self.settings.update_section(BATCH_SECTION, values)
        self.settings.save()

    def remember_halves(self, halves: str) -> None:
        """The halves chosen in Send Series to Fitting, its one choice: the next dialog starts with them when the
        Cuts step does not say which. The other choices of the last batch, and its folder, stay as they are."""
        choices, destination, subfolder = self.batch_preferences()
        halves = fit_halves(halves)
        if halves != choices.fit_halves:
            self.remember_batch(replace(choices, fit_halves=halves), destination, subfolder)

    # -- one frame of a batch ------------------------------------------------------------

    def batch_suffixes(self):
        """The sources whose output names would be the same, with what tells them apart (``source_suffixes``)."""
        return source_suffixes(self.state.files, self.describe)

    def start_batch(self, destination: Path, choices: BatchChoices, stem: str, series=None,
                    live_key: Optional[str] = None) -> "BatchRun":
        """The state of one batch (its frames are then run with ``run_job`` and folded in order)."""
        run = BatchRun(choices=choices, destination=Path(destination), stem=stem, series=series, live_key=live_key)
        run.suffixes = self.batch_suffixes()
        if choices.fit == FIT_WINDOW:
            if self.peak_window_setup is None:
                raise ValueError("Set up the window first: Curves ▸ Fit Peaks in a Window…, then Use in Batch Export.")
            run.window_setup = self.peak_window_setup
            run.window_follower = WindowFollower.start(run.window_setup) if choices.fit_follow else None
            chain = self.chained_starts  # (kept for a resumed batch or more frames of the same setup and rule)
            if chain is None or not chain.matches(run.window_setup, choices.fit_start):
                self.chained_starts = ChainedStarts(run.window_setup, choices.fit_start)
        if choices.fit == FIT_ORIENTATION:
            if self.orientation_setup is None:
                raise ValueError("Drag the purple band over I(q) onto a ring first: its I(χ) is fitted in every frame.")
            run.orientation_setup = self.orientation_setup
        if choices.fit != FIT_NONE:
            run.fit_table = FitTable(choices.fit)
            if choices.fit in (FIT_PEAKS, FIT_WINDOW):  # Predict parameters needs no start: each frame from its data
                run.starts = FitStarts(choices.fit_start)
            if self.preview_cache_factory is not None:
                run.preview_cache = self.preview_cache_factory()
        return run

    def frame_job(self, index: int, request: AnalysisRequest, run: "BatchRun", number: Optional[int] = None) -> FrameJob:
        """One frame of the batch as a job (the series factor of the first frame once it is known). ``number``:
        its place among the listed frames, from 1."""
        request = job_request(request)  # (a monitor of the log: the values of its frames alone)
        return FrameJob(
            index=int(index), request=request, choices=run.choices, destination=run.destination,
            folder_source=run.folder_sources.get(request.path.parent),
            batch_suffix=run.suffixes.get(request.path, ""),
            series=run.series, series_factor=run.series_state.get("factor"), live_key=run.live_key,
            display=run.display, number=number, series_spool=self.series_spool if run.live_key else None,
            window_curve=run.window_setup.curve if run.window_setup is not None and run.choices.fit == FIT_WINDOW else "",
            orientation=run.orientation_setup if run.choices.fit == FIT_ORIENTATION else None,
            time_step_s=run.time_step_s,
        )

    def watch_frame_job(self, request: AnalysisRequest, key: str) -> FrameJob:
        """A new frame of a folder watch as a job for a worker process (``open_workers``): only its row of the live
        map, as ``series_row`` gives it here; nothing is written."""
        return FrameJob(index=0, request=job_request(request), choices=ROW_ONLY, destination=Path("."), live_key=key,
                        series_spool=self.series_spool)

    def needs_first_frame_alone(self, run: "BatchRun") -> bool:
        """A series normalised to its first frame: that frame gives the factor of all the others."""
        series = run.series
        return bool(series is not None and series.normalize and not series.per_frame and "factor" not in run.series_state)

    def frame_tools(self) -> FrameTools:
        return FrameTools(self._analyze_frame, self._export, self.figures)

    def run_job(self, job: FrameJob) -> FrameOutcome:
        """Thread-safe: reduce and write one frame in the application (``run_frame_job``)."""
        return run_frame_job(self.frame_tools(), job)

    def open_workers(self, count: int):
        """``count`` worker processes for the frames of a batch, or ``None`` (then one at a time here)."""
        if self.frame_workers is None or count < 2:
            return None
        profiles = self._profiles.load_all() if self._profiles is not None else []
        return self.frame_workers(int(count), list(profiles))

    def resources(self) -> tuple[int, Optional[int]]:
        """``(cores, free memory in bytes)`` for choosing how many frames run at once."""
        if self.system_resources is None:
            return 1, None
        try:
            return self.system_resources()
        except Exception:  # noqa: BLE001 - a guess only
            return 1, None

    def batch_frame(self, request: AnalysisRequest, run: "BatchRun") -> list[Path]:
        """Thread-safe for one batch at a time: reduce, write and (optionally) fit one frame."""
        outcome = self.run_job(self.frame_job(len(run.frames) + len(run.failures), request, run))
        return self.fold_outcome(run, outcome)

    def fold_outcome(self, run: "BatchRun", outcome: FrameOutcome) -> list[Path]:
        """Add one frame's outcome to the batch — in frame order: the tables, the fit (the peaks' start may be
        the previous frame's result), the first frame's record. Returns every file of the frame."""
        info = outcome.series_info
        if run.series is not None and "normalization_factor" in info and not run.series.per_frame:
            run.series_state.setdefault("factor", info["normalization_factor"])
        written = list(outcome.written)
        label = outcome.label
        if run.choices.tables and outcome.curves:
            run.tables.add(label, outcome.curves)
            for curve in outcome.curves:
                run.curve_titles.setdefault(curve.key, curve.title)
                if outcome.metadata.get("reproduction"):
                    run.table_frames.setdefault(curve.key, []).append(len(run.replay_records))
        if outcome.metadata.get("reproduction"):
            run.replay_records.append(outcome.metadata)
        if run.fit_table is not None:
            written.extend(self._fit_outcome(outcome, run))
        if run.folder_sources and outcome.metadata:
            profile = outcome.metadata.get("instrument_profile") or {}
            ref = profile.get("poni_reference") or {}
            run.frame_conditions.append({
                "frame": label, "number": outcome.number, "source_file": outcome.metadata.get("source_file"),
                "frame_index": outcome.metadata.get("frame_index"),
                "incidence_deg": (outcome.metadata.get("geometry") or {}).get("incidence_deg"),
                "incidence_source": (outcome.metadata.get("geometry_resolution") or {}).get("nominal_incidence_source"),
                "poni": ref.get("path"), "poni_sha256": ref.get("sha256"),
                "distance_mm": (float(outcome.metadata["geometry"]["distance_m"]) * 1000
                                if (outcome.metadata.get("geometry") or {}).get("distance_m") is not None else None),
            })
        run.frames.append(label)
        run.numbers.append(outcome.number)
        run.header_checks.append((outcome.number or outcome.index + 1, outcome.header_checks))
        run.sums.append(int(outcome.summed or 1))
        run.cuts.append({"frame": label, **(outcome.cuts or {})})
        run.written.extend(written)  # every file of the batch goes into its record
        if run.first_metadata is None:
            run.first_metadata = outcome.metadata
            run.first_frame = outcome.stem
        run.record_frame_statistics(label, outcome.metadata)
        return written

    def _fit_outcome(self, outcome: FrameOutcome, run: "BatchRun") -> list[Path]:
        choices, written, label = run.choices, [], outcome.label
        stem, text = outcome.stem, choices.text_format
        if choices.fit == FIT_WINDOW:
            return self._window_outcome(outcome, run)
        if choices.fit == FIT_ORIENTATION:
            return self._orientation_outcome(outcome, run)
        if choices.fit == FIT_NUMBERS:
            return self._numbers_outcome(outcome, run)
        if choices.fit == FIT_PEAKS:
            fits = fit_recorded_peaks(outcome, choices.fit_profile, run.starts)
            values = peak_row(label, fits)
            run.fit_table.add(values, outcome.number, outcome_ref(outcome))
            self._remember_batch_preview(run, peak_preview(outcome, fits, values))
            run.fit_keys = run.fit_keys or [target.key for target, _fit in fits]
            run.last_fit = "; ".join(
                f"{target.name}: q {format_number(fit.center, fit.center_err)} Å⁻¹, FWHM {format_number(fit.fwhm, fit.fwhm_err)}"
                if fit.ok else f"{target.name}: {fit.message}"
                for target, fit in fits[:3]
            )
            if choices.fit_curves:
                for key, header, rows in fit_curve_rows(None, fits):
                    path = run.destination / FOLDERS["fit_curves"] / f"{stem}_{key}_fit.{text}"
                    written.append(self._export.writer.write_table(
                        path, [f"{label}: {key}, the data and the fitted {choices.fit_profile} on a straight background"],
                        header, rows,
                    ))
            return written
        rows, error, halves = [], "", choices.fit_halves
        if self.model_fitter is None:
            error = NO_FITTER
        else:
            try:
                rows = fit_model_curve(outcome.model_curve, self.model_fitter, choices.fit_model, halves=halves,
                                       geometry=outcome.model_geometry)
            except (ValueError, RuntimeError) as exc:
                error = str(exc)
        values = model_row(label, rows, error=error, halves=halves)
        run.fit_table.add(values, outcome.number, outcome_ref(outcome))
        self._remember_batch_preview(run, model_preview(outcome, rows, values, error=error))
        run.fit_frames.append(model_fit_frame(label, rows, error=error, halves=halves))  # a failed fit is counted
        if rows and rows[0].get("reproduction"):
            run.replay_records.append({"frame": label, "reproduction": rows[0]["reproduction"]})
        run.last_fit = _latest_model(rows) if rows else error
        if rows and choices.fit_curves:  # the points that were fitted (the mean or the one half) and the model
            path = run.destination / FOLDERS["fit_curves"] / f"{stem}_model_fit.{text}"
            written.append(self._export.writer.write_table(path, *model_fit_curve(label, rows, halves=halves)))
        return written

    def _window_outcome(self, outcome: FrameOutcome, run: "BatchRun") -> list[Path]:
        """The window of one frame fitted from the previous (or first) frame's values; its row, preview and curve."""
        setup, label, written = run.window_setup, outcome.label, []
        result, reason, moved = None, "", []
        curve = outcome.window_curve
        follower = run.window_follower if curve is not None and curve.small_angle else None
        if follower is not None:  # (GISAXS, one peak: the window moves with it)
            frame_setup, moved = follower.setup_for(outcome.window_curve)
            if frame_setup is None:
                reason = moved.pop()
            setup = frame_setup or setup
        if outcome.window_curve is None:
            reason = NO_WINDOW_CURVE.format(curve=setup.curve_title or setup.curve)
        elif not reason:  # (a reason: the moved window holds too few points)
            chain = self.chained_starts
            if chain is not None and chain.matches(run.window_setup, run.starts.start):  # (its start, for a trial)
                source, index = outcome_ref(outcome)
                chain.remember(chain_frame(source, index, outcome.metadata.get("summed_frames")), run.starts,
                               window=setup if follower is not None else None)
            result = with_saturation(fit_peaks_in_window(outcome.window_curve, setup,
                                                         start=run.starts.for_key(WINDOW_KEY),
                                                         sectors=getattr(outcome, "window_sectors", None)),
                                     getattr(outcome, "window_saturated", ()), outcome.window_curve.q)
            rejected = follower.update(result) if follower is not None else []  # (a jump: another peak)
            moved += rejected
            begin = clean_start(result)
            if begin is not None and not rejected:  # the next frame starts from the last clean fit (``clean``)
                run.starts.remember(WINDOW_KEY, begin)
            if not result.ok:
                reason = result.fit.message
        small = bool(outcome.window_curve.small_angle) if outcome.window_curve is not None else is_gisaxs(run)
        values = window_row(label, setup, result, reason, small_angle=small)  # (GISAXS: 2π/q in nm)
        if follower is not None:
            values = with_window(values, setup.window, moved)
        run.fit_table.add(values, outcome.number, outcome_ref(outcome))
        self._remember_batch_preview(run, window_preview(outcome, result, values))
        fitted = result is not None and result.ok
        if fitted and run.window_first_fit is None:  # (how every frame was fitted, for the README's paragraph)
            run.window_first_fit = result.record()
        chi2 = float(result.fit.chi2_red) if fitted and result.fit.weighted else None
        run.fit_frames.append({"frame": label, "number": outcome.number, "state": "ok" if fitted else "failed",
                               "window": tuple(setup.window) if follower is not None else None,
                               "small_angle": small, "reason": reason,
                               "chi2": chi2 if chi2 is not None and math.isfinite(chi2) else None,
                               "xc_determined": bool(fitted and math.isfinite(values["Xc"])) if "Xc" in values else None,
                               "texture": result.texture.summary() if fitted and result.texture is not None else {},
                               "substrate": bool(fitted and result.substrate_note),
                               "across": result.across_deg if fitted else None,
                               "peaks": peak_names(setup) if fitted else [], "seen": seen_peaks(result)})
        run.fit_keys = run.fit_keys or [WINDOW_KEY]
        if not fitted:
            run.last_fit = reason
        else:
            peaks = "; ".join(
                f"peak {number}: q {format_number(values[f'peak {number} q (1/A)'], values[f'peak {number} q err'])} Å⁻¹"
                for number in range(1, min(len(setup.seeds), 2) + 1))
            xc = values.get("Xc")
            run.last_fit = (f"Xc {format_number(xc, values['Xc err'])}; " if xc is not None and math.isfinite(xc)
                            else "") + peaks
            if run.choices.fit_curves:
                path = run.destination / FOLDERS["fit_curves"] / f"{outcome.stem}_{WINDOW_KEY}_fit.{run.choices.text_format}"
                written.append(self._export.writer.write_table(path, *window_fit_curve(label, result)))
        return written

    def _orientation_outcome(self, outcome: FrameOutcome, run: "BatchRun") -> list[Path]:
        """The orientation of one frame's ring (found where the frame was reduced): its row, preview and pole figure."""
        label, written = outcome.label, []
        found = outcome.orientation or {}
        values = found.get("row") or orientation_row(label, None)
        run.fit_table.add(values, outcome.number, outcome_ref(outcome))
        self._remember_batch_preview(run, orientation_preview(outcome, values))
        measured = math.isfinite(values["rDoC"])
        determined = math.isfinite(values["f measured"])
        run.fit_frames.append({"frame": label, "state": "ok" if measured else "failed",
                               "reason": "" if measured else str(values.get("note") or ""), "f_determined": determined,
                               "exposure_divided": bool(found.get("exposure_divided")),
                               "two_directions": math.isfinite(values.get("fraction parallel", math.nan)),
                               "corrections": dict(found.get("corrections") or {})})
        run.fit_keys = run.fit_keys or ["orientation"]
        if not measured:
            run.last_fit = str(values.get("note") or "")
            return written
        rdoc = "rDoC " + format_number(values["rDoC"], values["rDoC err"])
        run.last_fit = (f"f {format_number(values['f measured'], values['f measured err'])}; {rdoc}" if determined
                        else f"{str(values.get('note') or NO_RING).split('; ')[0]}; {rdoc}")
        if run.choices.fit_curves and found.get("points"):
            path = run.destination / FOLDERS["fit_curves"] / f"{outcome.stem}_orientation_fit.{run.choices.text_format}"
            written.append(self._export.writer.write_table(path, *orientation_fit_curve(label, found["points"])))
        return written

    def _numbers_outcome(self, outcome: FrameOutcome, run: "BatchRun") -> list[Path]:
        """The numbers without a model of one frame's cuts (found where the frame was reduced): its row and preview."""
        found = outcome.gisaxs_numbers or {}
        values = found.get("row") or {"frame": outcome.label, "note": NOT_GISAXS}
        run.fit_table.add(values, outcome.number, outcome_ref(outcome))
        preview = numbers_preview(outcome, values)
        if found.get("rows"):  # Series ▸ Results says the frame's three rows in the language of the interface
            preview = replace(preview, note="\n".join(row_lines(found["rows"], tr)))
        self._remember_batch_preview(run, preview)
        run.fit_frames.append(dict(found.get("summary") or {"frame": outcome.label, "state": "failed",
                                                             "reason": NOT_GISAXS}))
        run.fit_keys = run.fit_keys or ["gisaxs_numbers"]
        said = []
        for name, column, error in (("d⊥", "d_perp (nm)", "d_perp err"), ("2π/q*", "2pi/q* (nm)", "2pi/q* err")):
            value = values.get(column)
            if isinstance(value, float) and math.isfinite(value):
                said.append(f"{name} {format_number(value, values.get(error))} nm")
        low, high = values.get("d_perp low (nm)"), values.get("d_perp high (nm)")
        if isinstance(low, float) and isinstance(high, float) and math.isfinite(low) and math.isfinite(high):
            said.insert(0, f"d⊥ {format_number(low)}–{format_number(high)} nm")
        angle = values.get("Yoneda alpha_f (deg)")
        if isinstance(angle, float) and math.isfinite(angle):
            said.append(f"Yoneda αf {format_number(angle, values.get('Yoneda alpha_f err'))}°")
        run.last_fit = "; ".join(said) or str(values.get("note") or "")
        return []

    def _remember_batch_preview(self, run, preview) -> None:
        with run.preview_lock:
            cache = run.preview_cache
            if cache is not None and cache.closed:
                return  # Clear/dispose while a worker finishes: export continues, the preview does not reappear
            index = len(run.fit_previews)
            run.fit_previews.append(preview)
            if cache is not None:
                for moved in cache.remember(index, preview.curves):
                    run.fit_previews[moved] = replace(run.fit_previews[moved], curves=(), cache_key=moved)

    def failed_batch_preview(self, run, label, number, ref, reason) -> None:
        if run.fit_table is not None:
            self._remember_batch_preview(run, failed_preview(label, number, ref, reason))

    def batch_preview_curves(self, run, preview):
        """Thread-safe: actual fitted points from RAM, or the owned temporary cache for an older frame."""
        if preview.cache_key is not None and run.preview_cache is not None:
            return run.preview_cache.read(preview.cache_key)
        return preview.curves

    def write_fit_trend(self, path: Path, comments, columns, rows) -> Path:
        """One parameter of a batch fit against the frame axis (Results: batch fitting ▸ Parameter trend) as a table."""
        return self._export.writer.write_table(Path(path), list(comments), list(columns), rows)

    def release_batch_previews(self, run) -> None:
        if run is not None:
            with run.preview_lock:
                if run.preview_cache is not None:
                    run.preview_cache.close()
                run.fit_previews.clear()

    def window_trial_start(self, analysis, choices: BatchChoices) -> tuple[Optional[dict], str]:
        """On the GUI thread, before a trial window fit: ``(start, said)``. A frame a batch of this window and start
        rule fitted starts where the batch started it (``TRIAL_CHAINED``: the trial gives the batch's answer);
        another from the window's own values (``TRIAL_OWN``), which the batch uses only for its first frame;
        "" with each frame found anew, or another fit."""
        if choices.fit != FIT_WINDOW or analysis is None or choices.fit_start == START_FRESH:
            return None, ""
        chain = self.chained_starts
        frame = chain_frame(analysis.path, analysis.frame_index, getattr(analysis, "summed_frames", ()))
        starts = None if chain is None else chain.for_frame(frame, self.peak_window_setup, choices.fit_start)
        return (None, TRIAL_OWN) if starts is None else (starts.for_key(WINDOW_KEY), TRIAL_CHAINED)

    def window_trial_setup(self, analysis, choices: BatchChoices):
        """The window a batch of this set-up and start rule fitted the frame on screen in, when it moved with the peak
        (a trial then fits that window, as the batch did); ``None``: the window as set up."""
        chain = self.chained_starts
        if choices.fit != FIT_WINDOW or analysis is None or chain is None:
            return None
        frame = chain_frame(analysis.path, analysis.frame_index, getattr(analysis, "summed_frames", ()))
        return chain.window_for(frame, self.peak_window_setup, choices.fit_start)

    def try_fit(self, analysis, choices: BatchChoices, start: Optional[dict] = None, window=None):
        """Thread-safe: the fit of the frame on screen with these choices (peaks: ``[(target, PeakFit)]``;
        model: the solutions), so the settings can be checked before the batch; ``start``: a window fit's starting
        values (``window_trial_start``); ``window``: the set-up a batch moved the window to for this frame
        (``window_trial_setup``)."""
        if analysis is None or analysis.reduction is None:
            raise ValueError("Open a frame with a geometry first.")
        if choices.fit == FIT_ORIENTATION:
            if self.orientation_setup is None:
                raise ValueError("Drag the purple band over I(q) onto a ring first: its I(χ) is fitted in every frame.")
            return frame_orientation(analysis, self.orientation_setup, "frame on screen")
        if choices.fit == FIT_NUMBERS:
            report = gisaxs_model_free_report(analysis)
            if report is None:
                raise ValueError(NOT_GISAXS)
            return report
        if choices.fit == FIT_WINDOW:
            setup = window or self.peak_window_setup
            if setup is None:
                raise ValueError("Set up the window first: Curves ▸ Fit Peaks in a Window…, then Use in Batch Export.")
            curve = window_curve_of(analysis, setup.curve)
            if curve is None:
                raise ValueError(NO_WINDOW_CURVE.format(curve=setup.curve_title or setup.curve))
            return fit_peaks_in_window(curve, setup, start=start, sectors=window_sectors(analysis, setup.curve))
        if choices.fit == FIT_PEAKS:
            fits = fit_peaks(analysis, choices.fit_profile, maps=self._analyze_frame.maps_of(analysis))
            if not fits:
                raise ValueError("No region with a q window to fit: pick rings in Cuts (Ring) first.")
            return fits
        if self.model_fitter is None:
            raise ValueError("The particle-model fit is not available in this session.")
        return fit_model(analysis, self.model_fitter, choices.fit_model, halves=choices.fit_halves)

    def _table_notes(self, run: "BatchRun") -> list[str]:
        """What a table of every frame must say besides its numbers: a batch that was stopped, the frames that
        failed (their columns are missing), sums of different sizes (their intensities are not alike)."""
        notes = conflict_lines(run.header_checks)
        if run.incidence_measured is not None:
            notes.append(f"check: incidence angle measured in each frame: {run.incidence_measured[0]}")
        notes += [f"check: {line}" for line in run.map_checks]
        requested = run.requested or len(run.frames) + len(run.failed)
        if run.stopped or run.write_error:
            notes.append(f"the batch ended early: {len(run.frames)} of {requested} frames are here")
        if run.failed:
            names = [item["frame"] for item in run.failed]
            notes.append(f"{len(names)} frames failed and are missing here: " + ", ".join(names[:MISSING_NAMED])
                         + (" ... (README.txt has every one)" if len(names) > MISSING_NAMED else ""))
        if run.sums and max(run.sums) > 1:
            sizes = Counter(run.sums)
            usual = max(sizes, key=lambda size: (sizes[size], size))
            odd = [f"{frame} ({size})" for frame, size in zip(run.frames, run.sums) if size != usual]
            notes.append(f"every column is the sum of {usual} frames: its intensities are sums over them"
                         + (f"; other sums: {', '.join(odd[:MISSING_NAMED])}{' ...' if len(odd) > MISSING_NAMED else ''}"
                            if odd else ""))
        return notes

    def finish_batch(self, run: "BatchRun") -> list[Path]:
        """Write the curve tables, the fit table and its trend plot, ``README.txt`` and ``<stem>_batch.json`` —
        the batch as it went (``application/batch_report.py``). Returns what was written here."""
        choices, destination, stem = run.choices, run.destination, run.stem
        # (here, on the worker: the odd frames take a moment)
        run.map_checks, dim = series_findings(run.check_series)
        dim_lines = dim_rows(run.fit_table.rows, dim) if choices.fit == FIT_ORIENTATION and run.fit_table else []
        if dim_lines:  # (the rows shown in Series ▸ Results are copies: they take the note too)
            with run.preview_lock:
                note_previews(run.fit_previews, run.fit_table.rows, dim)
        writer = self._export.writer
        fit_key = run.fit_keys[0] if run.fit_keys else None
        names = output_names(choices, batch=stem, frame=run.first_frame or "frame",
                             curve=next(iter(run.curve_titles), "region1"), fit_key=fit_key)
        provenance = table_provenance_lines(run.first_metadata, names["record"], run.frame_geometry)
        written = (run.tables.write(writer, destination, stem, choices.text_format, self._table_notes(run),
                                    provenance) if run.tables.keys else [])
        # The halves a fit takes of the cut: of a batch of GISAXS frames only (an I(q) has none).
        halves = choices.fit_halves if is_gisaxs(run) else None
        if run.fit_table is not None and run.fit_table.rows:
            comments = [*window_comments(run.window_setup, choices.fit_start, run.fit_frames),
                        *broad_length_lines(run.fit_table.rows),
                        *filter(None, [followed_line(run.fit_frames)])] if choices.fit == FIT_WINDOW else (
                numbers_comments(run.fit_table.rows, run.fit_frames) if choices.fit == FIT_NUMBERS else None) or (
                orientation_comments(run.orientation_setup, run.fit_table.rows,
                                     exposure_divided=all(frame.get("exposure_divided") for frame in run.fit_frames),
                                     corrections=next((frame["corrections"] for frame in run.fit_frames
                                                       if frame.get("corrections")), None)) + dim_lines
                if choices.fit == FIT_ORIENTATION else None) or [
                f"start values: {choices.fit_start}; peak shape: {choices.fit_profile} on a straight background"
                if choices.fit == FIT_PEAKS else
                f"model: {choices.fit_model} (Predict parameters, the most probable solution of each frame, fitted "
                "with the frame's alpha_i and wavelength and the cut's alpha_f as Fitting does; q of the fit in 1/nm, "
                "sizes in nm)",
            ]
            if choices.fit == FIT_MODEL:
                chosen = fit_halves(choices.fit_halves)
                comments.append(
                    f"halves of the cut: {HALVES_WORDS[chosen]} ({chosen}); the columns halves "
                    "and points say what each frame was fitted on (a frame without a fit: its reason in note)")
                comments.append(
                    "chi2: the reduced chi2 = sum((I - model)^2 / sigma^2) / (N - number of free values) over the "
                    "points Predict parameters fitted (it leaves out those below the network's q window), with the "
                    "curve's sigma; the number Fitting shows for the same solution")
                comments.extend(model_table_lines(run.fit_table.rows))
            scattered = scattered_frames(run.fit_frames) if choices.fit == FIT_WINDOW else None
            if scattered:  # (frames to check, in the table as in the README)
                comments.append(SCATTERED_NOTE.format(**scattered))
            comments += [line for line in self._table_notes(run) if line.startswith("check: ")]
            if run.fit_table.axis is None:  # (the Series map shows frames: a depth scan is drawn against αi)
                run.fit_table.axis = incidence_axis(run.fit_table, run.incidence)
            written.append(run.fit_table.write(writer, destination / names["fit"], [*provenance, *comments]))
            panels = _trend_panels(run.fit_table, choices.fit, run.window_setup)
            if panels and self.figures is not None:
                try:
                    table = run.fit_table
                    few = not table.x_label() and 0 < len(table.rows) <= NAMED_FRAMES  # (samples: names, not places)
                    written.append(self.figures.write_panels(
                        panels, destination / names["fit_plot"],
                        x_label=table.x_label() or ("frame" if few else "frame (its place among the listed frames)"),
                        **({"x_names": list(zip(table.frame_numbers(), (row.get("frame", "") for row in table.rows)))}
                           if few else {})))
                    run.fit_panels = [panel[0] for panel in panels]  # the README names the panels drawn
                except (ValueError, OSError):
                    pass  # no frame gave a value: the README says that the plot is missing
        record_path, readme_path = destination / names["record"], destination / names["readme"]
        files = [*run.written, *written, readme_path, record_path]
        kinds = written_kinds(files, destination, names)
        readme = readme_text(choices, batch=stem, frame=run.first_frame or "frame", frames=len(run.frames),
                             curves=list(run.curve_titles.items()), started=run.started, halves=halves, written=kinds,
                             run=run, fit_key=fit_key or "<region>")
        others = other_records(destination, stem)
        if others:  # exports of other data in the same folder: this README is about one of them
            readme += f"This folder also holds other exports: {', '.join(others)} (each lists its own files).\n"
        # The record first, the README last: a folder with its README holds the whole batch.
        written.append(writer.write_record(record_path, batch_record(run, files)))
        written.append(writer.write_text(readme_path, readme))
        run.files = files
        return written

    # -- settings files ------------------------------------------------------------------

    def current_settings(self, export: Optional[BatchChoices] = None) -> AnalyzeSettings:
        """The set-up in use; the profile is the one chosen or, if automatic, the one matched."""
        state = self.state
        name = state.profile_name
        profile = self._profiles.find(name) if name and self._profiles is not None else None
        analysis = state.analysis
        if profile is None and analysis is not None and analysis.resolution.profile is not None:
            profile = analysis.resolution.profile
            name = profile.name
        return AnalyzeSettings(
            mode=state.mode,
            profile_name=name,
            profile=profile,
            incidence_deg=state.incidence_deg,
            incidence_measurement=state.incidence_measurement, incidence_locked=state.incidence_locked,
            yoneda_critical_deg=state.yoneda_critical_deg,
            yoneda_material=state.yoneda_material,
            sample_roll_deg=state.sample_roll_deg, sample_roll_measurement=state.sample_roll_measurement,
            beam_center=state.beam_center,
            beam_center_shape=self.session_center_shape() if hasattr(self, "session_center_shape") else None,
            sum_count=self.sum_count,
            corrections=state.corrections,
            giwaxs=state.giwaxs,
            gisaxs=state.gisaxs,
            export=export.to_dict() if export is not None else None,
        )

    def apply_settings(self, settings: AnalyzeSettings, *, project=False) -> list[str]:
        """Use a loaded set-up; returns what could not be taken over (missing files, a new profile)."""
        from .embedded_geometry import embedded_geometry

        settings, notice = embedded_geometry(settings, self._profiles, project=project)
        notes = [notice] if notice else []
        name = settings.profile_name
        if name and self._profiles is not None and self._profiles.find(name) is None:
            notes.append(f"Instrument profile “{name}” is not here: the geometry is matched automatically.")
            name = None
        self._settings_geometry = None
        self.state.forced_shapes = ()  # a previous "Use Anyway" does not validate this calibration
        corrections = settings.corrections
        for label, key in (("Mask file", "mask_path"), ("Background frame", "background_path"),
                           ("Flat-field file", "flat_field_path"), ("Dark frame", "dark_path")):
            path = getattr(corrections, key)
            if path and not Path(path).exists():
                notes.append(f"{label} not found, left out: {path}")
                corrections = replace(corrections, **{key: None})
        kept = []
        for edit in corrections.mask_shapes:
            if isinstance(edit, MaskImage) and not Path(edit.path).is_file():
                notes.append(f"Mask file not found, left out: {edit.path}")
            else:
                kept.append(edit)
        corrections = replace(corrections, mask_shapes=tuple(kept))
        if corrections.normalisation.monitor == "log":  # (its values belong to the run it was matched to)
            notes.append(f"The frames are not divided by {corrections.normalisation.monitor_log}: choose the monitor "
                         "again under Series ▸ Logged quantity.")
            corrections = replace(corrections, normalisation=replace(
                corrections.normalisation, monitor="off", monitor_log=None, monitor_median=None, monitor_log_record=None))
        self.state.mode = settings.mode
        self.state.profile_name = name
        self.state.incidence_deg = settings.incidence_deg
        self.set_incidence_measurement(settings.incidence_measurement)
        self.state.incidence_locked = settings.incidence_locked
        if self.state.incidence_from_names and not project:  # (the names of another run may mean another angle)
            notes.append("αi is no longer taken from the file names: take it again beside the αi field if these "
                         "frames' names give it.")
            self.state.incidence_from_names = False
        self.state.yoneda_critical_deg = settings.yoneda_critical_deg
        self.state.yoneda_material = settings.yoneda_material
        self.set_sample_roll(settings.sample_roll_deg, settings.sample_roll_measurement)
        if settings.beam_center is None:
            self.clear_beam_center()
        else:
            self.set_beam_center(*settings.beam_center, shape=settings.beam_center_shape)
        self.state.corrections = corrections
        self.state.giwaxs = settings.giwaxs
        self.state.gisaxs = settings.gisaxs
        self.set_sum_count(settings.sum_count)
        return notes


__all__ = ["BATCH_SECTION", "BatchModelMixin", "BatchRun"]
