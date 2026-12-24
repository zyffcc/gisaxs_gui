"""What a batch says of itself: its state while it runs (``BatchRun``) and, when it has ended, its record
``<batch>_batch.json`` (``batch_record``) and the ``README.txt`` of its folder (``readme_text``).

Both describe the batch as it went, not as it was asked for: the files that were written (every one of them
in ``"files"``; a kind that was chosen and has no file is named as such), the frames that failed with their
reasons, a batch that was stopped and how far it got, where the cut of every frame was taken, sums of
different sizes, and what became of an earlier export in the same folder.

Keys of the record (``RECORD_FORMAT``): ``title``, ``format``, ``software_version`` (the release that wrote
it, ``shared.version.SOFTWARE``; the README says it too), ``started``, ``finished``, ``seconds``,
``choices``, ``requested``, ``frames``, ``frame_numbers``, ``failed`` (``[{frame, why}]``), ``stopped``,
``not_started``, ``summary`` (``{requested, exported, failed, fits_failed, stopped, seconds, files}``), ``files``,
``cuts`` (one entry per frame), ``series_cut`` and ``series_cut_text`` (what was held for every frame),
``sums`` (frames summed into each frame, when any), ``sources``, ``earlier_export``,
``settings_of_first_frame`` — and, as before, ``model_fit`` / ``window_fit`` / ``orientation_fit`` / ``gisaxs_numbers`` /
``fit_failed``, ``series_correction``, ``pictures``.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import RLock
from typing import Any, Collection, Mapping, Optional, Sequence

from src.gimap.shared.export_text import export_text
from src.gimap.shared.methods_text import methods_text
from src.gimap.shared.signed_cut import fit_halves
from src.gimap.shared.reproduction import replay_header
from src.gimap.shared.version import SOFTWARE as RELEASE

from ..domain import GISAXS
from .batch_export import BATCH_TITLE, FOLDERS, BatchChoices, CurveTables, output_names
from .batch_fit import (
    poor_frames,
    FIT_MODEL,
    FIT_NONE,
    FIT_NUMBERS,
    FIT_ORIENTATION,
    FIT_PEAKS,
    FIT_WINDOW,
    HALVES_WORDS,
    FitStarts,
    FitTable,
    model_fit_record,
)
from .batch_folder import RECORD_FORMAT
from .batch_gisaxs_numbers import numbers_plot_text, numbers_record, yoneda_lines
from .batch_orientation_methods import orientation_methods
from .export_record import provenance_lines
from .geometry_checks import check_record, conflict_lines
from .series_map import frame_key
from .peak_window_follow import followed_line, moved_windows
from .peak_window_table import SCATTERED_CHI2
from .peak_window_texture import texture_change_line
from .window_methods import batch_window_text

FAILED_LISTED = 30
"""The README lists at most this many failed frames with their reasons (the record has every one)."""


SHARES_PANEL = "share of crystallites"
"""The trend panel of the shares of a ring with two directions (``presentation/batch_model._share_trend``)."""
ORIENTATION_PLOT_SHARES = ("the fitted values against the frame number; the shares of crystallites (parallel, "
                           "perpendicular, random) have points only in the frames that two directions describe")

FRAME_GEOMETRY = {
    "Sample roll": ("sample_roll_deg", 1.0, 3, "°"),
    "Incidence angle": ("incidence_deg", 1.0, 4, "°"),
    "Beam centre x": ("beam_center_x_px", 1.0, 1, " px"),
    "Beam centre y": ("beam_center_y_px", 1.0, 1, " px"),
    "Distance": ("distance_m", 1000.0, 1, " mm"),
    "Wavelength": ("wavelength_angstrom", 1.0, 5, " A"),
}
"""The geometry of each frame the README compares with the first frame's (``differing_geometry_lines``): label →
(record field, scale, decimals, unit)."""


def _finite(value) -> Optional[float]:
    """``value`` as a finite number, else ``None`` (not set: missing, NaN or not a number)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def side_inputs(first: Mapping[str, Any]) -> list[dict]:
    """The input files of the first frame's record (``input_sha256``) besides its frames: the calibration, a mask, a
    flat field."""
    frames = {Path(str(first.get("source_file") or "")).name,
              *(Path(str(item.get("file") or "")).name for item in first.get("summed_frames") or ()
                if isinstance(item, Mapping))}
    return [dict(item) for item in first.get("input_sha256") or () if item.get("file") not in frames]


def table_provenance_lines(first: Optional[Mapping[str, Any]], record_name: str,
                           frame_geometry: Sequence[tuple] = ()) -> list[str]:
    """The lines a table of every frame carries about where it came from (without their ``#``), as a table of one
    frame does (``provenance_lines``): the release and the batch's record, the files besides the frames (the
    calibration, a mask, a flat field) with their SHA-256, the geometry and the mask and intensity corrections —
    those of the first frame, and the quantities in which the frames differ."""
    if not first:
        return []
    lines = provenance_lines({**first, "input_sha256": side_inputs(first)}, "Analyze batch", record_name, frame=False)
    lines[0] = lines[0].replace("; settings and decisions in ", "; settings, geometry and each frame's decisions in ")
    differ = differing_geometry_lines(frame_geometry, f'"frame_geometry" of {record_name}')
    if differ:
        lines = [line.replace("geometry: ", "geometry of the first frame: ", 1) if line.startswith("geometry: ")
                 else line for line in lines]
        lines += [line.rstrip(".") for line in differ]
    return lines


def differing_geometry_lines(frame_geometry: Sequence[tuple], where: str = "its record") -> list[str]:
    """One line for each quantity of ``FRAME_GEOMETRY`` not the same in every frame (at the digits shown): a roll
    measured on one sample by the automatic analysis, a centre or αi of another frame. Up to three values with
    their frames; more, as a range."""
    lines = []
    for label, (_field, scale, digits, unit) in FRAME_GEOMETRY.items():
        groups: dict[str, list[str]] = {}
        for frame, values in frame_geometry:
            value = _finite(values.get(label))
            text = "not set" if value is None else f"{value * scale:.{digits}f}".rstrip("0").rstrip(".")
            groups.setdefault(text.replace("-0", "0") if text in ("-0", "-0.") else text, []).append(frame)
        if len(groups) < 2:
            continue
        if len(groups) > 3:
            numbers = [float(text) for text in groups if text != "not set"]
            span = f"{min(numbers):g}–{max(numbers):g}{unit}" + (", not set in some" if "not set" in groups else "")
            lines.append(f"{label}: {span}, not the same in every frame (each frame's is in {where}).")
            continue
        parts = []
        for text, frames in sorted(groups.items(), key=lambda item: len(item[1])):
            value = text if text == "not set" else f"{text}{unit}"
            named = ", ".join(frames[:3]) + (f" and {len(frames) - 3} more" if len(frames) > 3 else "")
            parts.append(f"{value} in {named}")
        lines.append(f"{label}: " + "; ".join(parts) + ".")
    return lines


@dataclass
class BatchRun:
    """One batch: what to write, where, and what the frames done so far gave."""

    choices: BatchChoices
    destination: Path
    stem: str
    series: Any = None
    series_state: dict = field(default_factory=dict)
    tables: CurveTables = field(default_factory=CurveTables)
    fit_table: Optional[FitTable] = None
    starts: Optional[FitStarts] = None
    frames: list = field(default_factory=list)
    failures: list = field(default_factory=list)
    """``name (reason)`` of every frame that failed (``failed``: the two apart)."""
    folder_sources: dict = field(default_factory=dict)
    frame_conditions: list = field(default_factory=list)
    first_metadata: Optional[dict] = None
    frame_geometry: list = field(default_factory=list)
    """``(frame, {quantity: value})`` of every frame done (``FRAME_GEOMETRY``): the README says where the frames
    differ from the first one, whose Methods paragraph it gives."""
    incidence: dict = field(default_factory=dict)
    """αi in degrees of every frame done, by ``frame_key`` (``batch_fit.incidence_axis``)."""
    incidence_measured: Optional[tuple[str, dict]] = None
    """What the live map found of αi measured in each frame, where it differs from the angle entered: the ``#`` line
    and the record (``IncidenceOffsets.line`` / ``record``; never applied)."""
    check_series: Any = None
    """The live map of every frame at the end of the batch, read (not changed) when the tables are written."""
    map_checks: list = field(default_factory=list)
    """What that map says needs a look (``batch_series_checks.map_checks``): README CHECK lines and table notes."""
    detector_clipping: list[dict] = field(default_factory=list)
    converted_frames: list[dict] = field(default_factory=list)
    frame_normalisations: list[dict] = field(default_factory=list)
    frame_error_models: list[dict] = field(default_factory=list)
    first_frame: str = ""
    curve_titles: dict = field(default_factory=dict)
    started: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M"))
    live_key: Optional[str] = None
    """The curve whose rows are shown live as the frames are done."""
    last_fit: str = ""
    """The latest fit in a few words (shown while the batch runs)."""
    fit_frames: list = field(default_factory=list)
    """The model fit of every frame done (``model_fit_frame``): fitted on which halves and points, or why not."""
    fit_panels: list = field(default_factory=list)
    """The labels of the panels the trend figure drew (empty before it is written, or when none was)."""
    fit_previews: list = field(default_factory=list)
    """Frame metadata and best-fit previews for Series Results; temporary curve-cache keys are never exported."""
    preview_cache: Any = None
    """Bounded curve-array cache; neither its files nor its keys enter the exported batch record."""
    preview_lock: Any = field(default_factory=RLock, repr=False)
    """Coordinate a worker publishing a preview with Clear/dispose releasing the same batch."""
    display: Optional[dict] = None
    """How the pictures are drawn (``FrameJob.display``)."""
    time_step_s: Optional[float] = None
    """Series ▸ Time Step…: the frames' constant interval (``FrameJob.time_step_s``)."""
    requested: int = 0
    """The frames the batch was to export (every n-th of the listed ones)."""
    stopped: bool = False
    """The person stopped it before every frame was started."""
    not_started: list = field(default_factory=list)
    """The frames a stop left out."""
    failed: list = field(default_factory=list)
    """``{"frame", "why"[, "file"]}`` of every frame that failed (``why`` without the file's name in front)."""
    written: list = field(default_factory=list)
    """Every file written for the frames done so far."""
    files: list = field(default_factory=list)
    """Every file of the batch, once it has ended (the tables, ``README.txt`` and the record included)."""
    cuts: list = field(default_factory=list)
    """``{"frame", …}``: where the automatic cuts of every frame done were taken (``frame_cuts``)."""
    sums: list = field(default_factory=list)
    """How many frames were summed into each frame done."""
    header_checks: list = field(default_factory=list)
    numbers: list = field(default_factory=list)
    """The place of each frame done among the listed frames, from 1."""
    fit_keys: list = field(default_factory=list)
    """The curve keys of the peaks fitted (for the names of their files)."""
    window_setup: Any = None
    """What a window fit fits in every frame (``peak_window.WindowSetup``; ``FIT_WINDOW``)."""
    window_first_fit: Optional[dict] = None
    window_follower: Any = None
    """The window that moves with the peak (``peak_window_follow.WindowFollower``), or ``None``: one fixed window."""
    """The record of the first frame whose window fit succeeded (``WindowResult.record``): the README's paragraph."""
    orientation_setup: Any = None
    """The ring and pole model of an orientation fit (``batch_orientation.OrientationSetup``; ``FIT_ORIENTATION``)."""
    series_cut: Optional[dict] = None
    """What was held the same for every frame (the view model's ``series_cut()``); ``None``: nothing."""
    series_cut_text: str = ""
    """The same in one English sentence (``series_cut_text()``)."""
    sources: list = field(default_factory=list)
    """``{"name", "summary", "files", "frames", "complete", "warnings"}`` of every listed source of several
    files (module files of a detector, a master with its data files)."""
    earlier: dict = field(default_factory=dict)
    """What became of an earlier export in the folder: ``{"action": replaced | kept, "when", "removed",
    "complete", "record"}``."""
    write_error: str = ""
    """Why the folder stopped taking files (the batch was ended for it)."""
    seconds: float = 0.0
    replay_records: list[dict] = field(default_factory=list)
    table_frames: dict[str, list[int]] = field(default_factory=dict)
    suffixes: dict[Path, str] = field(default_factory=dict)
    """Sources whose output names would be the same, and the suffix after their name (``batch_names``)."""

    def fail(self, frame: str, why: str, file: str = "") -> None:
        """A frame that gave nothing: its name, the reason in English, and the file it was to be read from."""
        self.failed.append({"frame": str(frame), "why": str(why), **({"file": str(file)} if file else {})})
        self.failures.append(f"{frame} ({why})")

    def record_frame_statistics(self, frame: str, metadata: dict) -> None:
        geometry = metadata.get("geometry") or {}
        self.frame_geometry.append((frame, {key: _finite(geometry.get(field_name))  # (NaN: not set)
                                            for key, (field_name, _scale, _digits, _unit) in FRAME_GEOMETRY.items()}))
        source = frame_key(Path(metadata.get("source_file") or frame), int(metadata.get("frame_index") or 0))
        self.incidence[source] = _finite(geometry.get("incidence_deg"))  # (as ``batch_preview.outcome_ref``)
        if "converted_frame" in metadata:
            self.converted_frames.append({"frame": frame, **metadata["converted_frame"]})
        if "detector_colour_clipping" in metadata:
            self.detector_clipping.append({"frame": frame, **metadata["detector_colour_clipping"]})
        corrections = metadata.get("corrections") or {}
        if metadata.get("error_model"):
            response = {key: corrections.get(key) for key in (
                "counts_per_adu", "offset_adu", "sigma_path", "pooled_scatter", "poisson_variance", "reference_dark")}
            self.frame_error_models.append({"frame": frame, "error_model": metadata["error_model"], **response})
        norm = metadata.get("normalisation") or {}
        if not norm.get("standard_calibration"):
            return
        # One complete standard record for this set-up; t and M can differ even in a batch with fixed settings.
        first = (self.first_metadata or {}).get("normalisation") or {}
        if first.get("standard_calibration") == norm["standard_calibration"]:
            norm = {**norm, "standard_calibration": {"$ref": "#/settings_of_first_frame/normalisation/standard_calibration"}}
        entry = {"frame": frame, "source_file": metadata["source_file"], "frame_index": metadata["frame_index"],
                 "normalisation": norm, "output_intensity_unit": metadata["output_intensity_unit"]}
        if "reference_peak_scale" in metadata:
            entry["reference_peak_scale"] = metadata["reference_peak_scale"]
        self.frame_normalisations.append(entry)


_KINDS = ("tables", "per_frame", "nxcansas", "fit_input", "q_map", "cake", "detector_image", "q_map_image", "frames")
MODEL_PLOT = ("the fitted values against the frame number: chi2 of each frame, then R, D (and h) with their 68 % "
              "intervals as bars; hollow points are poor fits (fit column), whose values are not measurements")
"""What the trend plot of a particle-model batch shows (README)."""
PEAKS_PLOT = ("the fitted values against the frame number: the position of each peak (of several peaks, the change "
              "of d in %, Δd/d₀, d₀ the peak's first frame fitted), FWHM and area (with a halo fitted, Xc first), "
              "with the errors of the fit as bars (a bar shorter than its marker is hidden by it)")
"""What the trend plot of a batch of peak fits shows (README)."""

_MEANING = {
    "tables": "one table per curve: x in the first column, then one column per frame (mean intensity per pixel; "
              "blank = no data); its header says how the frames were put on one x",
    "per_frame": "one file per frame and curve: x, I, sigma (standard error) and the pixels in each point; "
                 "a _analysis.json per frame records the settings",
    "nxcansas": "per frame: its curves against q (not I(chi), not 2theta) as NXcanSAS (HDF5, for SasView and other "
                "NeXus programs), one SASentry per curve: Q in 1/angstrom, I, Idev = sigma, the wavelength, distance "
                "and alpha_i, and the frame's record as a note of SASprocess",
    "fit_input": "per frame: q (1/A), I, sigma, pixels for Fitting (Fitting > In-situ series), with a JSON "
                 "reduction record beside the curve",
    "q_map": "per frame: the intensity on a regular q_par-qz grid (qy-qz for GISAXS); first row = x axis, "
             "first column = qz",
    "cake": "per frame: the intensity unwrapped onto chi (rows) and q (columns)",
    "detector_image": "per frame: a picture of the detector image with a colour bar",
    "q_map_image": "per frame: a picture of the q map with a colour bar",
    "frames": "per frame: the detector data in another format, values as read (modules stitched, frames summed)",
    "fit": "the fit of every frame, one row per frame (values, errors, reduced chi2, and a note when a fit failed)",
    "fit_plot": "the fitted values against the frame number",  # (FIT_ORIENTATION with shares: ORIENTATION_PLOT_SHARES)
    "fit_curves": "per frame and fitted peak: q (1/A), the data and the fit",
    "window_fit": "the peaks of one q window fitted in every frame, one row per frame: with an amorphous halo Xc "
                  "(the apparent crystallinity, the peaks' share of the area inside the window) and its error, then "
                  "q, d, FWHM, area and the Scherrer size L of every peak, eta, the reduced chi2 and a note; NaN: "
                  "not determined (the note says why); its header gives the window, the model and how to read Xc "
                  "and L; a window that moved with its peak gives each frame's window",
    "window_curves": "per frame: q (1/A), the data, the fit and each part of it (each peak and the halo without the "
                     "background, then the background) inside the window",
    "orientation_fit": "the orientation of the I(chi) ring in every frame, one row per frame: f measured (the "
                       "Hermans moment of the measured chi bins) with its statistical error and its systematic range, "
                       "f_iso (an isotropic ring over the same chi), rDoC (the relative degree of crystallinity of the "
                       "ring) with its error and with the fitted missing wedge, then the pole model's f, oriented "
                       "fraction, FWHM and direction; NaN: not determined (the note says why); its header says when rDoC "
                       "of these frames cannot be compared",
    "orientation_curves": "per frame: chi (deg), the measured pole density N(chi) of the ring and the pole model",
    "gisaxs_numbers": "the numbers without a model of the GISAXS cuts of every frame, one row per frame: alpha_i, the "
                      "thickness or height d_perp from the fringes of the vertical cut (one value with the film's "
                      "critical angle, a range d_perp low to d_perp high without it), the in-plane length 2pi/q* of the "
                      "horizontal cut with its kind, and the exit angle of the Yoneda band (with alpha_i measured on "
                      "the frame also the critical angle and the electron density); NaN: not determined, the note "
                      "says why; its header says how to read each number",
    "gisaxs_numbers_plot": "d_perp (or both ends of its range), 2pi/q* and the Yoneda band's exit angle against "
                           "frame, with 1 sigma bars where they have them",
    "model_curves": "per frame: |q| in 1/nm (q in 1/A = q in 1/nm / 10), the points fitted, their sigma and the model",
    "model_fit": "the model fit of every frame (Predict parameters), one row per frame: the halves and points it was "
                 "fitted on, the most probable model ((S): with a paracrystal distance D), chi2 = the reduced chi2 "
                 "(sum((I - model)^2 / sigma^2) / (N - number of free values) over the points Predict parameters "
                 "fitted, which leaves out those below the network's q window; the number Fitting shows), log RMSE, its probability, each component's weight and parameters in nm, and "
                 "a note (its warnings, or the reason when a frame has no solution)",
    "record": "the choices, every frame with its cuts, the frames that failed, every file written and the full "
              "settings of the first frame",
}
NAMES = ('Names: <frame> is the name of the frame\'s source (a set of module files: its scan, without "_mNN"). '
         '"_frameNNNN" is the index of the frame in a source that holds several, counted from 0; headers, tables '
         'and titles count from 1 ("frame 4 of 12" is _frame0003). "_sumK": K frames summed.')


def written_kinds(files: Sequence[Path], destination: Path, names: Mapping[str, str]) -> set[str]:
    """Which kinds of file (the keys of ``output_names``) are among ``files``."""
    by_folder = {"per_frame": FOLDERS["per_frame"], "nxcansas": FOLDERS["nxcansas"], "fit_input": FOLDERS["fit_input"],
                 "frames": FOLDERS["frames"], "fit_curves": FOLDERS["fit_curves"]}
    kinds: set[str] = set()
    for path in files:
        try:
            parts = Path(path).relative_to(destination).parts
        except ValueError:
            continue
        name = parts[-1]
        if len(parts) == 1:
            if name in (names["fit"], names["fit_plot"], names["record"], names["readme"]):
                kinds.add(next(key for key in ("fit", "fit_plot", "record", "readme") if names[key] == name))
            elif "_frames." in name:
                kinds.add("tables")
            continue
        folder = parts[0]
        kinds.update(key for key, value in by_folder.items() if value == folder)
        if folder == FOLDERS["q_map"]:
            kinds.add("cake" if "_cake." in name else "q_map")
        elif folder == FOLDERS["detector_image"]:
            kinds.add("q_map_image" if "_qmap." in name else "detector_image")
    return kinds


def _span(pairs: Sequence[Sequence[float]], digits: Optional[int] = None) -> str:
    """``a-b`` when every frame has the same pair, else ``a-b to c-d`` (the lowest and the highest)."""
    def text(pair) -> str:
        return "-".join(f"{value:.{digits}f}" if digits is not None else f"{int(value)}" for value in pair)

    unique = sorted({tuple(pair) for pair in pairs})
    return text(unique[0]) if len(unique) == 1 else f"{text(unique[0])} to {text(unique[-1])}"


def geometry_lines(run: BatchRun, per_frame: bool = True) -> list[str]:
    """The geometry of the first frame in one line: distance, wavelength and the incidence angle with where it came
    from (a 0° preview said as such); where every frame's own is: its ``_analysis.json`` in ``curves/`` when those
    were written (``per_frame``), else the batch record."""
    meta = run.first_metadata or {}
    geometry, resolution = meta.get("geometry") or {}, meta.get("geometry_resolution") or {}
    if not geometry.get("wavelength_angstrom") or not geometry.get("distance_m"):
        return []
    parts = [f"distance {1000 * float(geometry['distance_m']):.1f} mm", f"wavelength {float(geometry['wavelength_angstrom']):g} A"]
    calibrations = [item["file"] for item in side_inputs(meta) if str(item.get("file", "")).lower().endswith(".poni")]
    if calibrations:  # (its SHA-256: in the tables' # lines and the batch record)
        parts.insert(0, "from " + ", ".join(calibrations))
    if resolution.get("incidence_preview"):
        parts.append("incidence angle NOT KNOWN: 0 deg used, a preview; qz and the Yoneda band are not to be used")
    elif meta.get("measurement") in ("gisaxs", "giwaxs") and geometry.get("incidence_deg") is not None:
        used, nominal = float(geometry["incidence_deg"]), resolution.get("nominal_incidence_deg")
        source = resolution.get("nominal_incidence_source")
        source = {"profile": "instrument profile"}.get(source, source)
        if source and nominal is not None and abs(float(nominal) - used) > 1e-6:  # Run Analysis took the frame's
            source = f"from the frame; {source} value {float(nominal):g} deg"
        parts.append(f"incidence angle {used:g} deg" + (f" ({source})" if source else ""))
    where = ("Every frame's settings are in its _analysis.json (curves/) and the first frame's in the batch record."
             if per_frame else "The first frame's settings and each frame's cuts are in the batch record.")
    return [f"Geometry of the first frame: {', '.join(parts)}. {where}"]


def cut_lines(run: BatchRun, record_name: str) -> list[str]:
    """Where the cuts were taken, for the README: what was held for every frame (the sentence of the dialog);
    and, where the frames were not all cut at the same place, between which rows or q — every frame's own cut
    is in the record."""
    lines = [f"Cuts: {export_text(run.series_cut_text)}."] if run.series_cut_text else []
    rows = [(cut["horizontal_rows"][0], max(cut["horizontal_rows"][0], cut["horizontal_rows"][1] - 1))
            for cut in run.cuts  # (both ends included, as the Cuts step names them; the record keeps [start, stop))
            if cut.get("horizontal_rows") and not cut.get("horizontal_qz_edges_A_inv")]
    qz = [cut["horizontal_qz_edges_A_inv"] for cut in run.cuts if cut.get("horizontal_qz_edges_A_inv")]
    qy = [cut["vertical_qy_edges_A_inv"] for cut in run.cuts if cut.get("vertical_qy_edges_A_inv")]
    windows = [cut["chi_q_window"] for cut in run.cuts if cut.get("chi_q_window")]
    where = f'every frame\'s is under "cuts" in {record_name}'
    for found, name, digits, unit in ((rows, "Horizontal cut: detector rows", None, ""),
                                      (qz, "Horizontal cut: qz", 5, " 1/A"), (qy, "Vertical cut: qy", 5, " 1/A"),
                                      (windows, "I(chi) ring: q", 3, " 1/A")):
        if not found:
            continue
        if len({tuple(pair) for pair in found}) > 1:
            lines.append(f"{name} {_span(found, digits)}{unit}, not the same in every frame ({where}).")
        elif not run.series_cut_text:
            scope = "every frame" if len(found) == len(run.cuts) else f"{len(found)} frames"
            lines.append(f"{name} {_span(found, digits)}{unit} in {scope}.")
    return lines


def sum_lines(run: BatchRun) -> list[str]:
    """Frames that are sums: said, and louder when the sums are not all of the same size."""
    if not run.sums or max(run.sums) <= 1:
        return []
    sizes = Counter(run.sums)
    usual = max(sizes, key=lambda size: (sizes[size], size))
    line = f"Sums: every frame here is the sum of {usual} frames of the source; its intensities are sums over them."
    odd = [f"{frame} ({size})" for frame, size in zip(run.frames, run.sums) if size != usual]
    if odd:
        line += (f" Not of {usual} frames: {', '.join(odd[:6])}{' ...' if len(odd) > 6 else ''} - the number in brackets is "
                 "how many were summed; the intensities differ by that ratio.")
    return [line]


SCATTERED_LINE = ("CHECK: the peak shape and the straight background do not follow the cut closely in {k} of {n} "
                  "fitted frames ({frames}; reduced chi2 above {limit:g}, up to {top:.0f}): their errors are scaled by "
                  "sqrt(chi2) and include how far each peak moves with the window's edges. Narrow the window around "
                  "the peak, or fit the series in Fitting (Analyze > Send Series to Fitting...).")
SCATTERED_LINE_GISAXS = ("CHECK: the peak shape and the straight background do not follow the cut closely in {k} "
                         "of {n} fitted frames ({frames}; reduced chi2 above {limit:g}, up to {top:.0f}): a GISAXS cut "
                         "is the product of the particles' form factor and their structure factor, not a peak on a "
                         "straight line, and chi2 grows with the counts. The errors are scaled by sqrt(chi2); fit the "
                         "series in Fitting for R and D (Analyze > Send Series to Fitting...), or narrow the window if "
                         "the beam tail entered it.")
"""A window fit whose points scatter about it far more than their σ in some frames (``peak_window.SCATTERED``)."""
SCATTERED_NOTE = ("check: reduced chi2 above {limit:g} in {k} of {n} fitted frames ({frames}; up to {top:.0f}): the "
                  "peak shape and the straight background do not follow the cut closely there (README.txt, CHECK)")


def number_ranges(numbers: Sequence[int]) -> str:
    """“1, 3–5, 9”: the frame numbers, runs of consecutive numbers joined."""
    found = sorted({int(number) for number in numbers})
    parts, start = [], None
    for index, number in enumerate(found):
        start = number if start is None else start
        if index + 1 == len(found) or found[index + 1] != number + 1:
            parts.append(str(start) if start == number else f"{start}–{number}")
            start = None
    return ", ".join(parts)


def scattered_frames(frames: Sequence[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    """The window-fitted frames whose reduced χ² is above ``SCATTERED_CHI2``: ``k`` of ``n`` fitted, their
    ``frames`` (numbers, or labels without numbers), the highest χ²ᵣ ``top``; ``None`` when there are none."""
    fitted = [frame for frame in frames if frame.get("state") == "ok"]
    high = [frame for frame in fitted if (frame.get("chi2") or 0.0) > SCATTERED_CHI2]
    if not high:
        return None
    numbers = [frame.get("number") for frame in high]
    named = (number_ranges(numbers) if all(isinstance(number, int) for number in numbers)
             else ", ".join(str(frame.get("frame")) for frame in high[:5]) + (" …" if len(high) > 5 else ""))
    return {"k": len(high), "n": len(fitted), "frames": named, "limit": SCATTERED_CHI2,
            "top": max(float(frame["chi2"]) for frame in high),
            "gisaxs": all(frame.get("small_angle") for frame in high)}


def result_lines(run: BatchRun, names: Mapping[str, str]) -> list[str]:
    """How the batch went: frames exported, a stop, the frames that failed and why, fits that gave nothing."""
    requested = run.requested or len(run.frames) + len(run.failed)
    lines = [f"Result: {len(run.frames)} of {requested} frames exported"
             + (f" in {run.seconds:.0f} s." if run.seconds else ".")]
    lines.extend(conflict_lines(run.header_checks))
    if run.write_error:
        lines.append(f"The batch was ended because the folder took no more files: {run.write_error}.")
    elif run.stopped:
        lines.append(f"Stopped by the user: {len(run.not_started)} frames were not started.")
    if run.failed:
        lines.append(f"{len(run.failed)} frames failed:")
        lines += [f"  {item['frame']}: {item['why']}" for item in run.failed[:FAILED_LISTED]]
        if len(run.failed) > FAILED_LISTED:
            lines.append(f"  ... and {len(run.failed) - FAILED_LISTED} more: \"failed\" in {names['record']} has every one.")
    unfitted = [frame for frame in run.fit_frames if frame.get("state") != "ok"]
    if unfitted:
        lines.append(f"{len(unfitted)} of {len(run.fit_frames)} frames were not fitted: their reasons are in the note "
                     f"column of {names['fit']}.")
    poor = poor_frames(run.fit_frames)
    if poor:
        lines.append(f"CHECK: {poor} of {len(run.fit_frames)} fitted frames fit poorly (the fit column of "
                     f"{names['fit']}: poor fit, systematic misfit or not converged): their values are not "
                     "measurements. Leave them out of a trend, or fit the series frame by frame in Fitting "
                     "(Analyze > Send Series to Fitting...).")
    below = sum(bool(frame.get("below_horizon")) for frame in run.fit_frames)
    if below:  # (the numbers without a model: a Yoneda row below the horizon puts the geometry in doubt)
        lines.append(f"CHECK: in {below} of {len(run.fit_frames)} frames the brightest diffuse row lies at or below the "
                     f"sample horizon: alpha_i or the beam centre is likely off, so the exit angles and d_perp of those "
                     f"frames are in doubt. Check them (Geometry > Measure from frame) and export again.")
    scattered = scattered_frames(run.fit_frames)
    if scattered:  # (peaks in a window: χ²ᵣ above 10 in some frames)
        lines.append((SCATTERED_LINE_GISAXS if scattered["gisaxs"] else SCATTERED_LINE).format(**scattered))
    followed = followed_line(run.fit_frames)
    if followed:  # (peaks in a window: the window moved with the one peak)
        lines.append(followed[0].upper() + followed[1:] + ".")
    texture = texture_change_line([frame.get("texture") for frame in run.fit_frames])
    if texture:  # (peaks in a window: Xc of the full ring follows a texture that changes)
        lines.append(texture)
    if run.incidence_measured is not None:  # (the angle the numbers were converted with differs in some frames)
        lines.append(f"CHECK: Incidence angle measured in each frame (specular spot, shadow edge): "
                     f"{run.incidence_measured[0]}. The cuts and numbers use the angle entered; check the logbook "
                     "for these frames.")
    lines += [f"CHECK: {line}" for line in run.map_checks]  # (the map of every frame: a band, odd frames)
    return lines


def earlier_lines(run: BatchRun, names: Mapping[str, str]) -> list[str]:
    earlier = run.earlier or {}
    when = f" ({earlier['when']})" if earlier.get("when") else ""
    if earlier.get("action") == "replaced":
        line = (f"An earlier export of the same data in this folder{when} was replaced: {int(earlier.get('removed', 0))} "
                "of its files were removed first.")
        if not earlier.get("complete", True):
            line += (" It was written by an earlier version of GIMaP, whose record lists only its tables: files of "
                     f"single frames from it may still be here; \"files\" in {names['record']} lists the files of this export.")
        return [line]
    if earlier.get("action") == "kept":
        return [f"This folder held an earlier export of the same data{when}. Files of it that this export did not write "
                f"again are still here; \"files\" in {names['record']} lists the files of this export."]
    return []


def readme_text(choices: BatchChoices, *, batch: str, frame: str, frames: int, curves: Sequence[tuple[str, str]],
                started: str = "", halves: Optional[str] = None, written: Optional[Collection[str]] = None,
                run: Optional[BatchRun] = None, fit_key: str = "<region>") -> str:
    """What every file of the batch folder is (written as ``README.txt``).

    ``halves``: the halves a fit takes of the cut, for a batch of GISAXS frames (``None``: curves without
    halves); said when the batch writes fit inputs or fits a model — and of each of the two only what this
    batch wrote: the table of fits, the fit-input files. ``written``: the kinds of file there are (``None``:
    every one chosen); a kind that was chosen and has no file is listed apart. ``run``: how the batch went."""
    names = output_names(choices, batch=batch, frame="<frame>", curve="<curve>", fit_key=fit_key)
    chosen = [key for key in _KINDS if getattr(choices, key)]
    if choices.fit != FIT_NONE:
        chosen += ["fit", "fit_plot"] + (["fit_curves"] if choices.writes_fit_curves else [])
    there = [key for key in chosen if written is None or key in written]
    missing = [key for key in chosen if key not in there]
    there.append("record")
    meaning = dict(_MEANING)
    if choices.fit == FIT_MODEL:
        meaning["fit_curves"] = meaning["model_curves"]
        meaning["fit"] = meaning["model_fit"]  # its chi2 is chi2/N, not a reduced chi2 (batch_model.py's header)
        meaning["fit_plot"] = MODEL_PLOT
    elif choices.fit == FIT_PEAKS:
        meaning["fit_plot"] = PEAKS_PLOT
    elif choices.fit == FIT_WINDOW:
        meaning["fit_curves"] = meaning["window_curves"]
        meaning["fit"], meaning["fit_plot"] = meaning["window_fit"], PEAKS_PLOT
    elif choices.fit == FIT_ORIENTATION:
        meaning["fit_curves"] = meaning["orientation_curves"]
        meaning["fit"] = meaning["orientation_fit"]
        if run is not None and SHARES_PANEL in run.fit_panels:
            meaning["fit_plot"] = ORIENTATION_PLOT_SHARES
    elif choices.fit == FIT_NUMBERS:
        meaning["fit"], meaning["fit_plot"] = meaning["gisaxs_numbers"], meaning["gisaxs_numbers_plot"]
        if run is not None and run.fit_panels:  # the panels drawn, and the quantities no frame gave
            meaning["fit_plot"] = numbers_plot_text(run.fit_panels)
    axis = run.fit_table.x_label() if run is not None and run.fit_table is not None else ""
    if axis:  # drawn against the frame axis of the Series map (a time, a logged value), not the frame number
        meaning["fit_plot"] = meaning["fit_plot"].replace("against the frame number", f"against {axis}")
    lines = [f"{BATCH_TITLE} - {batch}" + (f" - {started}" if started else ""), f"{frames} frames.",
             f"Written by {RELEASE}."]
    if run is not None:
        lines += result_lines(run, names) + earlier_lines(run, names)
        if run.suffixes:
            lines.append("Sources of the same name: their files carry the folder (or a number) after the name; "
                         "source_suffixes in " + names["record"] + " says which source each suffix stands for.")
    lines += ["", "Files (<frame> is the name of each frame, <curve> the curve key):",
              "For a multi-frame source, _frame0000 means frame 1 in that file. "
              "For example, _frame0004 means frame 5. Check the frame line in each CSV.", ""]
    width = max(len(names[key]) for key in there)
    for key in there:
        lines.append(f"{names[key]:<{width}}  {export_text(meaning[key])}")
    if missing:
        lines += ["", "Chosen, but nothing of it could be written (no frame gave it):"]
        lines += [f"  {names[key]}" for key in missing]
    if curves and (choices.tables or choices.per_frame or choices.nxcansas):
        # Compare reads these named curves back; keep their titles exactly.
        lines += ["", "Curves:"] + [f"  {key}: {title}" for key, title in curves]
    unit = (run.first_metadata or {}).get("output_intensity_unit") if run is not None else None
    quantity = "intensity = mean counts per pixel"
    if unit == "relative":
        quantity = "curve and q-map intensities are relative after reference-peak scaling; cake intensity is in cm^-1"
    elif unit:
        quantity = f"absolute intensity in {export_text(unit)}"
    lines += ["", f"Units: q in 1/A (Angstrom^-1), angles in degrees, {quantity}.", NAMES]
    if run is not None:
        lines += geometry_lines(run, choices.per_frame) + cut_lines(run, names["record"]) + sum_lines(run)
        if choices.fit == FIT_NUMBERS and run.fit_table is not None:  # how the band moved along the frames
            lines += yoneda_lines(run.fit_table)
        methods = methods_text(run.first_metadata or {})
        where = "its _analysis.json" if choices.per_frame else f'"frame_geometry" of {names["record"]}'
        differ = differing_geometry_lines(run.frame_geometry, where)
        if methods:  # one paragraph, the first frame's: where the frames differ, the lines after it say so
            heading = (f"Methods (from the record of the first of the {frames} frames"
                       + (f", {run.first_frame}" if run.first_frame else "")
                       + ("; the geometry below is not the same in every frame" if differ else "")
                       + ("; each frame's settings are in its _analysis.json" if choices.per_frame else "") + "):")
            lines += ["", heading, methods] + (["", "Not the same in every frame:"] + differ if differ else []) + [""]
        elif differ:
            lines += ["", "Not the same in every frame:"] + differ + [""]
        if choices.fit == FIT_ORIENTATION:  # how the ring's orientation was measured in every frame
            ring = orientation_methods(run.orientation_setup, run.fit_frames)
            lines += ["Orientation of the ring in every frame:", ring, ""] if ring else []
        if run.window_setup is not None and choices.fit == FIT_WINDOW:  # how the window was fitted in every frame
            window = batch_window_text(run.window_first_fit, run.fit_frames, start=choices.fit_start,
                                       time_step_s=run.time_step_s)
            lines += ["Fit of the window in every frame:", window, ""] if window else []
        for source in run.sources:
            # Reader warnings can quote source filenames; retain their exact spelling.
            lines.append(f"Source {source.get('name', '')}: {export_text(source.get('summary', ''))}"
                         + "".join(f"; {warning}" for warning in source.get("warnings") or ()))
    if halves is not None and (choices.fit_input or choices.fit == FIT_MODEL):
        said = [f"Halves of the horizontal cut: a fit takes the {HALVES_WORDS[fit_halves(halves)]}."]
        if choices.fit == FIT_MODEL:
            said.append(f"The columns halves and points of {names['fit']} say what each frame was fitted on.")
        if choices.fit_input:
            said.append("The fit-input files hold both halves, with signed qy; the choice is the \"halves\" of their "
                        "\"# observation:\" line.")
        lines += ["", " ".join(said)]
    lines.append("")
    return "\n".join(lines)


def batch_record(run: BatchRun, files: Sequence[Path]) -> dict[str, Any]:
    """``<batch>_batch.json``: the batch as it went (the keys: module docstring). ``files``: every file written,
    the record itself and the README included."""
    choices, destination = run.choices, run.destination
    requested = run.requested or len(run.frames) + len(run.failed)
    unfitted = [frame for frame in run.fit_frames if frame.get("state") != "ok"]
    listed = list(dict.fromkeys(
        path.relative_to(destination).as_posix() if path.is_relative_to(destination) else str(path) for path in files))
    record: dict[str, Any] = {
        "title": BATCH_TITLE,
        "format": RECORD_FORMAT,
        "software_version": RELEASE,
        "started": run.started,
        "finished": time.strftime("%Y-%m-%d %H:%M"),
        "seconds": round(float(run.seconds), 1),
        "choices": choices.to_dict(),
        "requested": requested,
        "frames": list(run.frames),
        "header_checks": [{"number": number, "frame": label, **check_record(checks)}
                          for label, (number, checks) in zip(run.frames, run.header_checks)],
        "frame_numbers": list(run.numbers) if all(number is not None for number in run.numbers) else [],
        "failed": [dict(item) for item in run.failed],
        "stopped": bool(run.stopped),
        "not_started": list(run.not_started),
        "summary": {
            "requested": requested, "exported": len(run.frames), "failed": len(run.failed),
            "fits_failed": len(unfitted), "stopped": bool(run.stopped), "seconds": round(float(run.seconds), 1),
            "files": len(listed),
        },
        "files": listed,
        "cuts": [dict(cut) for cut in run.cuts],
        "series_cut": run.series_cut,
        "series_cut_text": run.series_cut_text,
        "settings_of_first_frame": run.first_metadata or {},
    }
    if differing_geometry_lines(run.frame_geometry):  # (each frame's geometry, where the frames differ)
        record["frame_geometry"] = [{"frame": frame,
                                     **{FRAME_GEOMETRY[label][0]: value for label, value in values.items()}}
                                    for frame, values in run.frame_geometry]
    if run.incidence_measured is not None:
        record["incidence_measured_in_frames"] = run.incidence_measured[1]
    if run.map_checks:
        record["map_checks"] = list(run.map_checks)
    if run.converted_frames:
        record["converted_frames"] = run.converted_frames
    if run.suffixes:
        record["source_suffixes"] = {str(path): suffix for path, suffix in run.suffixes.items()}
    if run.write_error:
        record["write_error"] = run.write_error
    if run.frame_normalisations:
        record["frame_normalisations"] = run.frame_normalisations
    if run.frame_error_models:
        record["frame_error_models"] = run.frame_error_models
    if run.sums and max(run.sums) > 1:
        record["sums"] = [{"frame": frame, "frames_summed": int(size)} for frame, size in zip(run.frames, run.sums)]
    if run.sources:
        record["sources"] = [dict(source) for source in run.sources]
    if run.earlier:
        record["earlier_export"] = dict(run.earlier)
    if run.window_setup is not None and choices.fit == FIT_WINDOW:
        record["window_fit"] = run.window_setup.record()
        first, last = moved_windows(run.fit_frames)
        if first is not None:  # (GISAXS, one peak: each frame's window is in the table)
            record["window_fit"]["moved_with_peak"] = {"first_window_q_A^-1": list(first),
                                                       "last_window_q_A^-1": list(last)}
    if run.orientation_setup is not None and choices.fit == FIT_ORIENTATION:
        record["orientation_fit"] = run.orientation_setup.record()
    if run.fit_frames:  # what every frame's model fit was made of, and the frames it failed on with the reason
        if choices.fit == FIT_MODEL:
            record["model_fit"] = model_fit_record(choices.fit_halves, run.fit_frames)
        if choices.fit == FIT_NUMBERS:
            record["gisaxs_numbers"] = numbers_record(run.fit_frames)
        record["fit_failed"] = [{"frame": frame["frame"], "why": frame["reason"]} for frame in unfitted]
    if run.replay_records:
        tables = {key: run.tables.reference_columns(key) for key in run.table_frames}
        record["reproduction"] = {**replay_header("batch", tables), "records": run.replay_records,
                                  "table_frames": run.table_frames}
    if run.series is not None and not run.series.is_identity:
        record["series_correction"] = asdict(run.series)
    if run.display is not None and (choices.detector_image or choices.q_map_image):
        record["pictures"] = {
            "colour_limits": "the same for every frame" if choices.image_scale == "screen" else "each frame its own (1-99.7 %)",
            **run.display,
        }
        if run.detector_clipping:
            record["pictures"]["detector_pixels_outside_limits"] = run.detector_clipping
    if run.frame_conditions:
        record["frame_conditions"] = run.frame_conditions
    return record


def is_gisaxs(run: BatchRun) -> bool:
    return (run.first_metadata or {}).get("measurement") == GISAXS


__all__ = [
    "BatchRun", "FAILED_LISTED", "NAMES", "SCATTERED_LINE", "SCATTERED_LINE_GISAXS", "SCATTERED_NOTE", "batch_record",
    "cut_lines", "earlier_lines", "is_gisaxs", "readme_text", "result_lines", "scattered_frames", "sum_lines",
    "written_kinds",
]
