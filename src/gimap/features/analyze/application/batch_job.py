"""One frame of a batch as a job that can run in another process, and how many run at once.

A batch reduces every frame, writes its files and returns what the rest of the batch needs — a
``FrameOutcome``: small things only (the chosen curves for the tables, the I(q) windows of the
peaks to fit, the curve shown live), never the frame itself, so several frames can be reduced in
parallel worker processes. The outcomes are then *folded* into the batch in frame order in the
application (tables, fits whose start is the previous frame's result, the live map).

**How many at once** (``frames_at_once``): *gentle* is one frame at a time in the application
itself (no extra processes, as before); *balanced* uses about a quarter of the physical cores (at
most 4); *fast* all but two (at most 8). Never more than half of the free memory allows — a frame
needs about ``BYTES_PER_PIXEL`` bytes per detector pixel while it is reduced (measured: 1.36 GB for
a Lambda 9M frame, 14.9 Mpx) — and never more than the frames there are. A short batch (less than
``MIN_PARALLEL_SECONDS`` of work one frame at a time, about ``SECONDS_PER_PIXEL`` per pixel and
frame) stays in the application: starting worker processes would take longer than it saves.

**What it will cost** (``batch_cost``): the room on disk and the time a batch takes, roughly, from the frame
on screen and the choices — said in the dialog before the batch starts (pictures and converted frames of
a long series are gigabytes).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..domain import GISAXS, Curve, SeriesCorrection
from .export_record import detector_title
from .batch_export import BALANCED, FAST, FOLDERS, GENTLE, SPEEDS, BatchChoices, chosen_curves, export_frame
from .batch_geometry import FolderCalibration
from .batch_fit import FIT_MODEL, FIT_NUMBERS, FIT_ORIENTATION, FIT_PEAKS, FIT_WINDOW, cut_geometry, peak_inputs
from .batch_gisaxs_numbers import numbers_row
from .batch_orientation import OrientationSetup, frame_orientation
from .geometry_checks import geometry_checks
from .models import AnalysisRequest, FrameAnalysis
from .peak_pixels import saturated_bins
from .peak_window_batch import window_curve_of, window_sectors
from .ports import FigureWriter
from .series import CorrectSeriesFrame
from .export_record import frame_cuts, frame_name
from .series_map import row_label, series_row
from .series_reproduction import spool_row
from .use_cases import analysis_metadata, export_stem, fit_input_curve

BYTES_PER_PIXEL = 100
WORKER_BASE_BYTES = 200_000_000
"""Python, numpy, h5py and matplotlib of one worker process."""
MEMORY_SHARE = 0.5
"""The part of the free memory a batch may use."""
SECONDS_PER_PIXEL = 1.4e-7
"""Reduction time per pixel of one frame (measured: 2 s for a Lambda 9M frame)."""
MIN_PARALLEL_SECONDS = 20.0
POINT_BYTES = 45
"""One point of a curve in a text file (x, I, sigma, pixels at 8 digits)."""
CELL_BYTES = 9
"""One cell of a map written as numbers."""
PICTURE_BYTES = {"png": 3_000_000, "tif": 14_000_000, "svg": 3_000_000, "pdf": 3_000_000}
"""One picture of a frame (600 dpi; measured 1 to 5 MB as PNG by the frame, 13.7 MB as TIFF)."""
PICTURE_SECONDS = 0.6
WORKERS_START_SECONDS = 6.0
"""Starting the worker processes of a batch that reduces several frames at once."""
MODEL_FIT_SECONDS = {"auto": 180.0}
MODEL_FIT_SECONDS_GIVEN = 60.0
"""Predict parameters on the horizontal cut of one frame, before one was timed in the session: about 3 min when the
network chooses the composition (several compositions are fitted), about 1 min for one given model (measured on an
Apple M-series computer; longer on a slower one)."""


def model_fit_seconds(model: str, measured: Optional[dict] = None) -> tuple[float, bool]:
    """``(seconds of one model fit, measured)``: the last fit of ``model`` timed in this session (``measured``: model →
    seconds), else ``MODEL_FIT_SECONDS``."""
    seconds = (measured or {}).get(model)
    if seconds is not None and seconds > 0:
        return float(seconds), True
    return MODEL_FIT_SECONDS.get(model, MODEL_FIT_SECONDS_GIVEN), False


def frames_at_once(speed: str, *, cores: int, free_bytes: Optional[int], frame_pixels: int, frames: int) -> int:
    """How many frames a batch reduces at the same time (1: in the application, one after the other)."""
    if speed == GENTLE or frames <= 2 or frames * max(1, int(frame_pixels)) * SECONDS_PER_PIXEL < MIN_PARALLEL_SECONDS:
        return 1
    cores = max(1, int(cores))
    wanted = min(4, max(2, cores // 4)) if speed == BALANCED else min(8, max(2, cores - 2))
    if free_bytes is not None:
        per_frame = BYTES_PER_PIXEL * max(1, int(frame_pixels)) + WORKER_BASE_BYTES
        wanted = min(wanted, int(MEMORY_SHARE * free_bytes // per_frame))
    return max(1, min(wanted, int(frames), cores))


def watch_frames_at_once(*, cores: int, free_bytes: Optional[int], frame_pixels: int) -> int:
    """How many new frames a folder watch reduces at the same time, in the application: as many as a balanced batch
    (a quarter of the cores, 2 to 4), and no more than half the free memory holds (``BYTES_PER_PIXEL`` a pixel)."""
    cores = max(1, int(cores))
    wanted = min(4, max(2, cores // 4))
    if free_bytes is not None:
        wanted = min(wanted, int(MEMORY_SHARE * free_bytes // (BYTES_PER_PIXEL * max(1, int(frame_pixels)))))
    return max(1, min(wanted, cores))


def batch_cost(choices: BatchChoices, *, frames: int, frame_pixels: int, curve_points: int = 0, fit_points: int = 0,
               map_cells: int = 0, cake_cells: int = 0, at_once: int = 1,
               fit_seconds: Optional[dict] = None) -> tuple[int, int, float]:
    """``(bytes per frame, bytes in all, seconds)`` of a batch, roughly — for saying it before the batch starts.

    ``curve_points``: the points of the chosen curves of one frame together; ``fit_points``: of its curve for
    Fitting; ``map_cells`` / ``cake_cells``: the cells of its q map / unwrapped map; ``at_once``: frames reduced
    at the same time; ``fit_seconds``: model fits timed in the session (``model_fit_seconds``). Measured on a 2048²
    and a 4727 × 3142 detector; good to a factor of two."""
    pixels, frames = max(1, int(frame_pixels)), max(0, int(frames))
    per_frame, seconds = 0, pixels * SECONDS_PER_PIXEL
    if choices.per_frame:
        per_frame += curve_points * POINT_BYTES + 8_000  # the curves and the JSON record of the frame
    if choices.nxcansas:
        per_frame += curve_points * POINT_BYTES + 30_000  # Q, I, Idev, mask and the record in every entry
    if choices.fit_input:
        per_frame += fit_points * POINT_BYTES
    if choices.q_map:
        per_frame += map_cells * CELL_BYTES
    if choices.cake:
        per_frame += cake_cells * CELL_BYTES
        seconds += pixels * 5e-8
    if choices.needs_map:
        seconds += pixels * 1.5e-7
    pictures = int(choices.detector_image) + int(choices.q_map_image)
    per_frame += pictures * PICTURE_BYTES.get(choices.image_format, 3_000_000)
    seconds += pictures * (PICTURE_SECONDS + pixels * 5e-8)
    if choices.frames:
        per_frame += int(pixels * 4 * (0.3 if choices.frame_format == "hdf5" else 1.0))  # 32-bit; HDF5 is compressed
        seconds += pixels * 3e-8
    total = per_frame * frames + (curve_points * 13 * frames if choices.tables else 0)
    at_once = max(1, int(at_once))
    seconds = seconds * frames / at_once + (WORKERS_START_SECONDS if at_once > 1 else 0.0)
    if choices.fit == FIT_MODEL:  # one fit at a time, in frame order, whatever the frames reduced at once
        seconds += model_fit_seconds(choices.fit_model, fit_seconds)[0] * frames
    return int(per_frame), int(total), seconds


@dataclass(frozen=True)
class FrameJob:
    """One frame of a batch (picklable)."""

    index: int
    request: AnalysisRequest
    choices: BatchChoices
    destination: Path
    series: Optional[SeriesCorrection] = None
    series_factor: Optional[float] = None
    """The normalisation factor of the first frame (a series normalised to it)."""
    live_key: Optional[str] = None
    """The curve shown live (a row of the growing series map)."""
    display: Optional[dict] = None
    """Pictures: ``{"log", "colormap", "detector", "qmap"}`` — the limits in intensity units, or ``None``
    for each frame's own (``write_frame_images``)."""
    number: Optional[int] = None
    """The place of the frame among the listed frames, counted from 1 (every n-th frame: 1, n + 1, …)."""
    series_spool: Optional[str] = None
    batch_suffix: str = ""
    """What tells this source's output names from another source's of the same name (``batch_names``)."""
    folder_source: Optional[FolderCalibration] = None
    window_curve: str = ""
    """The key of the curve whose window is fitted (``FIT_WINDOW``)."""
    orientation: Optional[OrientationSetup] = None
    """The ring and pole model fitted in every frame (``FIT_ORIENTATION``)."""
    time_step_s: Optional[float] = None
    """Series ▸ Time Step…: frame ``number`` was taken at ``(number − 1) × time_step_s``. A Fitting input whose frame
    carries no clock of its own records that time (``step_time``), so that Fitting can draw its trend against it."""


@dataclass
class FrameOutcome:
    """What one frame gave, small enough to cross processes."""

    index: int
    label: str
    """How the frame is called in tables, records and titles (``export_record.frame_name``)."""
    stem: str
    written: list = field(default_factory=list)
    curves: list = field(default_factory=list)
    """The chosen curves (for the tables of every frame)."""
    live_row: Optional[tuple] = None
    """``(x, intensity, x_label, label, (path, frame_index))`` of the live curve."""
    peak_inputs: list = field(default_factory=list)
    model_curve: Optional[Curve] = None
    model_geometry: dict = field(default_factory=dict)
    """The geometry of the model curve's cut (``batch_fit.cut_geometry``; ``{}``: not known)."""
    window_curve: Any = None
    """The curve of the window fit (``peak_window.WindowCurve``; ``None``: the frame has none)."""
    window_saturated: tuple = ()
    """Where the window's curve averages saturated pixels (``peak_pixels.saturated_bins``)."""
    window_sectors: dict = field(default_factory=dict)
    """The out-of-plane and in-plane sector curves of a GIWAXS frame whose full ring is fitted
    (``peak_window.window_sectors``)."""
    orientation: Optional[dict] = None
    """The orientation of the frame's ring: its row, the points of its pole figure and whether the frame was
    divided by its exposure or a monitor (``batch_orientation.frame_orientation``)."""
    gisaxs_numbers: Optional[dict] = None
    """The numbers without a model of the frame's cuts: its row, its summary and its vertical cut
    (``batch_gisaxs_numbers.numbers_row``)."""
    metadata: dict = field(default_factory=dict)
    series_info: dict = field(default_factory=dict)
    seconds: float = 0.0
    number: Optional[int] = None
    """``FrameJob.number``."""
    cuts: dict = field(default_factory=dict)
    """Where the automatic cuts of this frame were taken (``export_record.frame_cuts``)."""
    summed: int = 1
    """Frames summed into this one (1: none)."""
    header_checks: tuple = ()


@dataclass
class FrameTools:
    """What a job needs: the analysis (``AnalyzeFrame``), the curve export and the figures."""

    analyze_frame: Any
    export: Any
    figures: Optional[FigureWriter] = None


def write_frame_images(
    figures: FigureWriter, analysis: FrameAnalysis, destination: Path, *, detector: bool = True,
    q_map: bool = True, suffix: str = "png", display: Optional[dict] = None,
) -> list[Path]:
    """The detector frame and/or the q map as pictures (each only when asked for).

    ``display``: log or linear, the colour map, and fixed limits per picture (``None``: each frame's own)."""
    display = display or {}
    style = {"log_scale": bool(display.get("log", True)), "colormap": str(display.get("colormap", "viridis"))}
    stem, title = export_stem(analysis), detector_title(analysis)  # the title says which frame of its source it is
    images = []
    if detector:
        images.append(figures.write_frame(
            analysis.data, analysis.valid, destination / f"{stem}_detector.{suffix}", title=title,
            levels=display.get("detector"), **style,
        ))
    rsm = analysis.reduction.reciprocal_space_map if analysis.reduction is not None else None
    if q_map and rsm is not None:
        (q0, q1), (z0, z1) = rsm.q_parallel_range, rsm.qz_range
        images.append(figures.write_frame(
            rsm.image, None, destination / f"{stem}_qmap.{suffix}", title=title,
            extent=(q0, q1, z0, z1), origin_upper=True, x_label=rsm.x_label, y_label="qz (Å⁻¹)",
            levels=display.get("qmap"), **style,
        ))
    return images


def keep_written_references(metadata: dict, choices: BatchChoices) -> None:
    """The frame's record in ``<batch>_batch.json`` keeps the reference columns of the curves the batch writes frame
    by frame (curve files, NXcanSAS, curves for Fitting), not of the others: the batch tables are compared through
    their own reference (x and I of every frame), and σ and the pixel counts of a curve that is only tabled are not
    written. The recipe (inputs with SHA-256, settings, geometry, mask) and ``curve_keys`` stay whole, so a replay
    recomputes every tabled curve. Without this a frame of a 2000-point detector carried about 160 kB, a long series
    hundreds of MB held in memory until the end."""
    recipe = metadata.get("reproduction")
    if not recipe or choices.per_frame or choices.nxcansas:
        return
    recipe["reference"] = {name: columns for name, columns in (recipe.get("reference") or {}).items()
                           if choices.fit_input and name.startswith("fit_input")}


def step_time(step_s: Optional[float], number: Optional[int]) -> Optional[dict]:
    """The time of frame ``number`` (from 1) of a run taken every ``step_s`` seconds, as a Fitting input records it
    (``frame_time_s`` and where it comes from); ``None`` without a step or a place in the list."""
    if step_s is None or number is None or not (math.isfinite(float(step_s)) and float(step_s) > 0):
        return None
    return {"frame_time_s": (int(number) - 1) * float(step_s),
            "frame_time_from": f"constant time step of {float(step_s):g} s (Series ▸ Time Step…)"}


def run_frame_job(tools: FrameTools, job: FrameJob) -> FrameOutcome:
    """Reduce the frame, write what the choices ask for, and return the outcome (thread- and process-safe)."""
    started = time.perf_counter()
    choices = job.choices
    request = replace(job.request, with_map=choices.needs_map, with_record=choices.writes_anything or bool(job.series_spool))
    source = job.folder_source
    if source and source.selected:
        request = replace(request, batch_poni=source.path, profile_name=None, forced_shapes=())
    info: dict = {}
    if job.series is None or job.series.is_identity:
        analysis = tools.analyze_frame(request)
    else:
        analysis, info = CorrectSeriesFrame(tools.analyze_frame)(request, job.series, factor=job.series_factor)
    if analysis.reduction is None and not (analysis.geometry is None and choices.detector_only):
        raise ValueError(analysis.messages[0] if analysis.messages else "No geometry.")
    if source and source.path:
        profile = analysis.resolution.profile
        reference = (profile.poni_reference if profile else None) or {}
        if (not source.digest or source.digest != reference.get("sha256")
                or str(source.target or source.path.resolve()) != str(reference.get("path"))):
            raise ValueError("The calibration used does not match the batch preview. Check this folder separately.")
    if choices.detector_image or choices.q_map_image:
        if tools.figures is None:
            raise ValueError("Picture export is unavailable.")
        if choices.image_scale == "screen":
            display = job.display or {}
            for key, selected in (("detector", choices.detector_image), ("qmap", choices.q_map_image)):
                if selected:
                    limits = display.get(key)
                    if (limits is None or not all(map(math.isfinite, limits)) or limits[0] >= limits[1]
                            or (display.get("log", True) and limits[0] <= 0)):
                        raise ValueError("Set valid colour limits on screen first or use each frame’s own limits.")
    if job.batch_suffix:
        analysis = replace(analysis, batch_suffix=job.batch_suffix)
    giwaxs = analysis.kind != GISAXS
    cake = tools.analyze_frame.cake(analysis) if choices.cake and giwaxs else None
    frame_record = {}
    written = export_frame(
        tools.export, analysis, Path(job.destination), choices, cake=cake,
        extra_metadata={"series": info} if info else None, frame_record=frame_record,
        frame_time=step_time(job.time_step_s, job.number),
    )
    if (choices.detector_image or choices.q_map_image) and tools.figures is not None:
        written.extend(write_frame_images(
            tools.figures, analysis, Path(job.destination) / FOLDERS["detector_image"],
            detector=choices.detector_image, q_map=choices.q_map_image, suffix=choices.image_format,
            display=job.display,
        ))
    selected = chosen_curves(analysis, choices.curves)
    keys = [curve.key for curve in selected]
    if choices.fit_input and fit_input_curve(analysis) is not None:
        keys.append("fit_input")
    metadata = analysis_metadata(analysis, curve_keys=keys) if choices.writes_anything else {}
    keep_written_references(metadata, choices)
    if frame_record:
        metadata["converted_frame"] = frame_record
    if choices.detector_image and choices.image_scale == "screen":
        low, high = job.display["detector"]
        valid = analysis.valid
        values = analysis.data
        if job.display.get("log", True):
            valid = valid & (values > 0)
        metadata["detector_colour_clipping"] = {
            "below": int(np.count_nonzero(valid & (values < low))),
            "above": int(np.count_nonzero(valid & (values > high))),
        }
    outcome = FrameOutcome(
        index=job.index, label=frame_name(analysis), stem=export_stem(analysis), written=written,
        metadata=metadata, series_info=info, number=job.number, cuts=frame_cuts(metadata),
        summed=analysis.frame_total, header_checks=geometry_checks(analysis),
    )
    if choices.tables:
        outcome.curves = selected
    if choices.fit == FIT_PEAKS and giwaxs and analysis.geometry is not None:
        outcome.peak_inputs = peak_inputs(analysis, maps=tools.analyze_frame.maps_of(analysis))
    elif choices.fit == FIT_MODEL:
        outcome.model_curve = fit_input_curve(analysis)
        outcome.model_geometry = cut_geometry(analysis)
    elif choices.fit == FIT_WINDOW and job.window_curve:
        outcome.window_curve = window_curve_of(analysis, job.window_curve)
        outcome.window_saturated = saturated_bins(analysis, job.window_curve)
        outcome.window_sectors = window_sectors(analysis, job.window_curve)
    elif choices.fit == FIT_ORIENTATION and job.orientation is not None:
        outcome.orientation = frame_orientation(analysis, job.orientation, outcome.label)
    elif choices.fit == FIT_NUMBERS:
        outcome.gisaxs_numbers = numbers_row(analysis, outcome.label)
    if job.live_key:
        try:
            x, intensity, x_label = series_row(analysis, job.live_key)
        except ValueError:
            pass  # this frame lacks the live curve: the map skips it, the files are written
        else:
            # the row's name as the Series map names its rows (``series_map.row_label``)
            label = spool_row(job.series_spool, analysis, job.live_key, row_label(analysis, job.live_key),
                              metadata or None)
            outcome.live_row = (x, intensity, x_label, label, (Path(analysis.path), int(analysis.frame_index)))
    outcome.seconds = time.perf_counter() - started
    return outcome


__all__ = [
    "BALANCED", "BYTES_PER_PIXEL", "FAST", "GENTLE", "SPEEDS", "FrameJob", "FrameOutcome", "FrameTools",
    "batch_cost", "frames_at_once", "keep_written_references", "run_frame_job", "watch_frames_at_once",
    "write_frame_images",
]
