"""Fitting every frame of a batch (optional): peaks of the ring regions (GIWAXS), with the starting values
chosen by the person, or a particle model of the horizontal cut (GISAXS) by Predict parameters.

* **Peaks** — every cut region with a q window (a ring or a spot picked in Cuts) is one peak: the
  I(q) of the region's χ range is fitted with ``fit_peak`` (Gaussian, Lorentzian or pseudo-Voigt on a
  straight background) in the region's window widened by its own width on each side
  (``FIT_MARGIN``), at the detector's q step — a window of only ± FWHM leaves too little background
  to tell it from the tails of a pseudo-Voigt. The table has, per frame and peak, the centre q, d = 2π/q, FWHM, area,
  height, η, χ²ᵣ and their errors (that of d: σ_d = d σ_q / q, ``domain/spacing_change.py``).
* **Model** — the curve that would be sent to Fitting (``fit_input_curve``: the whole horizontal cut,
  both halves with signed qy) goes to Predict parameters of Fitting (injected, since Analyze does not
  own it): GIMaP's network proposes the composition — one or two populations of spheres and upright
  cylinders, with or without a paracrystal distance D — or takes the one chosen (``MODEL_COMPONENTS``),
  and each solution is refined by least squares; it needs no starting values, so every frame is
  predicted from its own data. Like Send to Fitting, the fit is given the cut's geometry (``cut_geometry``:
  αi and λ of the frame, αf of the cut), so that the model is that of Fitting and Run Automatic Analysis
  (the Born term at the cut's q_z and the exit-reflected path); a frame without αi is fitted without it
  and its row says so (``NO_CUT_GEOMETRY``). The fit gets the halves to fit (``halves``: ``mean`` / ``positive`` /
  ``negative`` — a model is a function of |q| and a fit takes one curve, never both halves together),
  prepares the curve itself (``shared/signed_cut``: the mean without drawing across holes, neighbouring
  points merged above 1000) and says what it fitted. The table has the most probable solution per frame
  with its probability, the halves and the number of points it was fitted on; a frame without the
  chosen half is a failed fit with that reason, never the other half in its place. A cut that holds no
  intensity above zero on what was to be fitted (a closed shutter) is not given to the fit: its row says
  so (``NO_INTENSITY``).

Starting values of the peaks (``start``):

* ``previous`` — each frame starts from the previous frame's result (a series that changes slowly:
  the fit follows the peak);
* ``first`` — every frame starts from the first frame's result (the same start for all);
* ``fresh`` — every frame is fitted on its own, the starting values found in its own data.

A frame whose fit fails is kept in the table with its reason; the next frame then starts from the
last good result.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from src.gimap.shared.signed_cut import fit_halves

from ..domain import GISAXS, PeakFit, fit_peak, q_from_two_theta
from ..domain.regions import window_profile
from ..domain.spacing_change import spacing_error
from .export_record import horizontal_exit_angle
from .reduction_errors import reduction_errors
from .models import FrameAnalysis
from .ports import CurveWriter
from .series_map import frame_key
from .use_cases import SOFTWARE, fit_input_curve

FIT_NONE, FIT_PEAKS, FIT_MODEL, FIT_WINDOW = "none", "peaks", "model", "window"
FIT_ORIENTATION = "orientation"
"""The ring of Analyze's I(χ) window in every GIWAXS frame: Hermans f, rDoC and the pole model
(``batch_orientation``)."""
FIT_NUMBERS = "gisaxs_numbers"
"""The numbers without a model of every GISAXS frame's cuts: d⊥, 2π/q*, the Yoneda band (``batch_gisaxs_numbers``)."""
"""No fit; a peak per ring region; the particle model; the peaks (and halo) of Curves ▸ Fit Peaks in a Window."""
FIT_MARGIN = 1.0
"""The fit window is the region's q window widened by this many times its width on each side."""
START_PREVIOUS, START_FIRST, START_FRESH = "previous", "first", "fresh"
STARTS = (START_PREVIOUS, START_FIRST, START_FRESH)
MODEL_COMPONENTS = {"auto": (), "sphere": (1,), "random_cylinder": (2,), "vertical_cylinder": (3,)}
"""The composition Predict parameters is given (each with a paracrystal); ``auto``: the network chooses."""
HALVES_WORDS = {"mean": "mean of both halves", "positive": "q > 0 half", "negative": "q < 0 half"}
"""The halves a fit takes of the cut, in the words of the tables and the README (plain ASCII)."""
NO_CURVE = "This frame has no curve to fit."
NO_FITTER = "no particle-model fit in this session"
NO_SOLUTION = "no solution"
NO_CUT_GEOMETRY = ("fitted without the cut's geometry (no incidence angle or no exit angle of the cut): the effective "
                   "interface at q_z = 0, not the model of Fitting")
"""Why a frame has no model fit, besides the reasons the fit itself gives (a ``ValueError``'s text)."""
NO_INTENSITY = {
    "mean": "The horizontal cut has no intensity above zero",
    "positive": "No intensity above zero on the q > 0 half",
    "negative": "No intensity above zero on the q < 0 half",
}
"""A frame without counts on what was to be fitted: the whole cut (``mean``: a closed shutter; said for any
choice of halves) or the chosen half alone (behind an absorber). Said by the batch before the fit is asked —
the fit's own words for it name a requirement of its algorithm."""


@dataclass(frozen=True)
class PeakTarget:
    key: str
    name: str
    window: tuple[float, float]
    chi_range: tuple[float, float] = (0.0, 90.0)
    both_sides: bool = True

    @property
    def fit_window(self) -> tuple[float, float]:
        low, high = self.window
        margin = FIT_MARGIN * (high - low)
        return max(0.0, low - margin), high + margin


def peak_targets(analysis: FrameAnalysis) -> list[PeakTarget]:
    """The regions of the frame with a q window (their I(q) curves ``regionN``), in order."""
    reduction = analysis.reduction
    if reduction is None or reduction.kind == GISAXS:
        return []
    targets = []
    for curve in reduction.curves:
        region = curve.region or {}
        if curve.key.endswith("_chi") or "cut_region" not in region or curve.is_empty:
            continue
        low, high = region.get("q") or (None, None)
        if low is None or high is None:
            continue
        chi = region.get("chi_deg") or (0.0, 90.0)
        targets.append(PeakTarget(
            curve.key, str(region["cut_region"]), (float(low), float(high)), (float(chi[0]), float(chi[1])),
            bool(region.get("both_sides", True)),
        ))
    return targets


def _in_q(analysis: FrameAnalysis, curve) -> np.ndarray:
    x = np.asarray(curve.x, dtype=float)
    if curve.x_label.startswith("2θ") and analysis.geometry is not None:
        x = q_from_two_theta(x, analysis.geometry.wavelength_angstrom)
    return x


class FitStarts:
    """The starting values of the next frame, per peak (or for the model), for one batch."""

    def __init__(self, start: str = START_PREVIOUS):
        if start not in STARTS:
            raise ValueError(f"Unknown start {start!r}.")
        self.start = start
        self._first: dict[str, dict] = {}
        self._previous: dict[str, dict] = {}

    def for_key(self, key: str) -> Optional[dict]:
        if self.start == START_PREVIOUS:
            return self._previous.get(key)
        if self.start == START_FIRST:
            return self._first.get(key)
        return None

    def remember(self, key: str, values: dict) -> None:
        self._first.setdefault(key, dict(values))
        self._previous[key] = dict(values)

    def copy(self, start: Optional[str] = None) -> "FitStarts":
        """These starts as they stand now (before a frame), under the rule ``start`` (default: this one's)."""
        copied = FitStarts(start or self.start)
        copied._first, copied._previous = dict(self._first), dict(self._previous)
        return copied


CHAINED_FRAMES = 20_000
"""At most this many frames of a batch keep the starts they were fitted from (``ChainedStarts``)."""


def chain_frame(path, index, summed=()) -> tuple:
    """A frame as ``ChainedStarts`` knows it: its file (absolute, case as the system compares it), its index and how
    many frames were added to it (a sum is not the single frame it starts with)."""
    return os.path.normcase(os.path.abspath(str(path))), int(index or 0), len(summed or ())


class ChainedStarts:
    """The starts each frame of the batches of one setup and one start rule was fitted from, by frame
    (``chain_frame``): a trial fit of such a frame then starts where the batch started it, and gives the batch's
    answer rather than a fit from the setup's own values far from where it was made."""

    def __init__(self, setup: Any, start: str):
        self.setup, self.start = setup, start
        self._starts: dict = {}
        self._windows: dict = {}
        """The set-up a batch fitted a frame in, when its window moved with the peak (``peak_window_follow``)."""

    def matches(self, setup: Any, start: str) -> bool:
        return setup is self.setup and start == self.start

    def remember(self, frame: tuple, starts: FitStarts, window: Any = None) -> None:
        if frame in self._starts or len(self._starts) < CHAINED_FRAMES:
            self._starts[frame] = starts.copy()
            if window is not None:
                self._windows[frame] = window
            else:
                self._windows.pop(frame, None)

    def window_for(self, frame: tuple, setup: Any, start: str) -> Any:
        """The set-up a batch fitted ``frame`` in when its window moved with the peak; ``None`` otherwise."""
        return self._windows.get(frame) if self.matches(setup, start) else None

    def for_frame(self, frame: tuple, setup: Any, start: str) -> Optional[FitStarts]:
        """The starts a batch fitted ``frame`` from; ``None`` for another setup or start rule, each frame found anew
        (``START_FRESH``), or a frame no batch of these fitted."""
        if not self.matches(setup, start) or start == START_FRESH:
            return None
        found = self._starts.get(frame)
        return None if found is None else found.copy()


@dataclass(frozen=True)
class PeakInput:
    """What one peak fit needs: the target and the I(q) in its fit window (small; crosses processes)."""

    target: PeakTarget
    x: np.ndarray
    y: np.ndarray
    sigma: Optional[np.ndarray]
    window: tuple[float, float]


def peak_inputs(analysis: FrameAnalysis, *, maps=None) -> list[PeakInput]:
    """The data of every peak target of the frame, ready to fit.

    With the frame's q ``maps`` the widened window (``PeakTarget.fit_window``) straight from the pixels;
    without them, the region's own I(q) curve.
    """
    inputs = []
    counts = reduction_errors(analysis.corrections, vars(analysis))
    for target in peak_targets(analysis):
        if maps is not None:
            usable = np.asarray(analysis.valid, dtype=bool) & maps.above_horizon
            x, y, sigma = window_profile(maps, analysis.data, usable, target.fit_window, target.chi_range,
                                         target.both_sides, counts=counts)
            inputs.append(PeakInput(target, x, y, sigma, target.fit_window))
        else:
            curve = analysis.reduction.curve(target.key)
            inputs.append(PeakInput(target, _in_q(analysis, curve), np.asarray(curve.intensity, dtype=float),
                                    None if curve.sigma is None else np.asarray(curve.sigma, dtype=float), target.window))
    return inputs


def fit_peak_inputs(
    inputs: Sequence[PeakInput], profile: str, starts: Optional[FitStarts] = None,
) -> list[tuple[PeakTarget, PeakFit]]:
    """Fit every input in turn (``starts`` supplies and records the starting values)."""
    results = []
    for item in inputs:
        start = starts.for_key(item.target.key) if starts is not None else None
        fit = fit_peak(item.x, item.y, item.sigma, item.window, profile=profile, start=start)
        if fit.ok and starts is not None:
            starts.remember(item.target.key, fit.as_start())
        results.append((item.target, fit))
    return results


def fit_peaks(
    analysis: FrameAnalysis, profile: str, starts: Optional[FitStarts] = None, *, maps=None,
) -> list[tuple[PeakTarget, PeakFit]]:
    """Every peak target of the frame fitted (``peak_inputs`` then ``fit_peak_inputs``)."""
    return fit_peak_inputs(peak_inputs(analysis, maps=maps), profile, starts)


def peak_row(label: str, fits: Sequence[tuple[PeakTarget, PeakFit]]) -> dict[str, Any]:
    """One row of the peak table: per peak ``<name> q``, ``… q err``, d, ``… d err``, FWHM, area, height, η, χ²ᵣ,
    note."""
    row: dict[str, Any] = {"frame": label}
    for target, fit in fits:
        name = target.name
        d = 2.0 * math.pi / fit.center if fit.ok and fit.center > 0 else math.nan
        d_err = float(spacing_error(fit.center, fit.center_err)) if fit.ok and fit.center > 0 else math.nan
        values = (
            ("q (1/A)", fit.center), ("q err", fit.center_err), ("d (A)", d), ("d err", d_err), ("FWHM (1/A)", fit.fwhm),
            ("FWHM err", fit.fwhm_err), ("area", fit.area), ("area err", fit.area_err), ("height", fit.height),
            ("eta", fit.eta), ("chi2 red", fit.chi2_red),
        )
        for column, value in values:
            row[f"{name} {column}"] = float(value) if fit.ok else math.nan
        row[f"{name} note"] = fit.message
    return row


def _made_of(rows: Sequence[dict], halves: str) -> tuple[str, Any, dict]:
    """``(halves, points, preparation)``: what the best solution was fitted on, as the fit says it
    (``preparation`` of its rows) — under ``mean`` the one half of a cut that has only one. Without a
    solution: the halves asked for and no point; a fit that does not say: the halves asked for, points blank."""
    made_of = dict(rows[0].get("preparation") or {}) if rows else {}
    points = made_of.get("points")
    return (str(made_of.get("halves") or fit_halves(halves)),
            int(points) if points is not None else ("" if rows else 0), made_of)


def model_name(row: dict) -> str:
    """The composition of a solution as Predict parameters names it ("sphere (S) + upright cylinder"; "(S)": with
    a paracrystal), else its particle types."""
    return str(row.get("composition") or row.get("combination") or "")


COLUMN_TYPES = {"vertical_cylinder": "upright cylinder", "cylinder": "random cylinder"}
"""The particle types as the model column and Fitting name them (``c1 upright cylinder R``)."""


def column_prefix(index: int, component: dict) -> str:
    """``c<n> <type>``: the start of the columns of population ``index`` (from 1) in the model table."""
    kind = str(component.get("type", ""))
    return f"c{index} {COLUMN_TYPES.get(kind, kind)}"


def component_intervals(solution):
    """The reported 68% intervals of Predict, keyed by their columns in the batch parameter table."""
    intervals = {}
    posterior = solution.get("posterior") or {}
    for index, component in enumerate(solution.get("components") or (), 1):
        prefix = column_prefix(index, component)
        for key in component.get("params") or {}:
            source = "sigma_nn" if key == "sigma_D" else key
            values = posterior.get(f"{source}_{index}") or ()
            if len(values) < 4 or values[2] is None or values[3] is None:
                continue
            low, high = values[2:4]
            if math.isfinite(low) and math.isfinite(high) and low <= high:
                scale = 1 / math.sqrt(2 * math.pi) if key == "sigma_D" else 1
                intervals[f"{prefix} {key}"] = (low * scale, high * scale)
    return intervals


MISFIT_WORDS = {"": "ok", "poor": "poor fit", "systematic": "systematic misfit", "precise": "precise data"}
"""The column ``fit`` of the model table: what Fitting's Results would say of the solution (``misfit`` of its row)."""
NOT_CONVERGED = "not converged"
POOR_VERDICTS = ("poor fit", "systematic misfit", NOT_CONVERGED)
"""The verdicts of a fit whose values are not measurements: the batch counts them and its trend marks them."""


def fit_verdict(best: Optional[dict]) -> str:
    """What Fitting's Results would say of a solution, in the words of the ``fit`` column (``""``: not known, the
    curve's σ was estimated)."""
    if not best:
        return ""
    if not best.get("converged", True):
        return NOT_CONVERGED
    misfit = best.get("misfit")
    return "" if misfit is None else MISFIT_WORDS.get(str(misfit), str(misfit))


def poor_frames(rows: Sequence[dict]) -> int:
    """How many rows (of the model table or of the batch record) carry a verdict of ``POOR_VERDICTS``."""
    return sum(1 for row in rows if row.get("fit") in POOR_VERDICTS)


def model_row(label: str, rows: Sequence[dict], *, error: str = "", halves: str = "mean") -> dict[str, Any]:
    """One row of the model table: the halves and the number of points the frame was fitted on, then the most
    probable solution (model, χ²ᵣ as ``chi2``, log RMSE, its probability, parameters in nm); without a solution
    the reason as the note."""
    used, points, _ = _made_of(rows, halves)
    row: dict[str, Any] = {"frame": label, "halves": used, "points": points}
    if not rows:
        row["note"] = error or NO_SOLUTION
        return row
    best = rows[0]
    row["model"] = model_name(best)
    row["chi2"] = float(best.get("best_chi2_weighted", math.nan))
    row["log rmse"] = float(best.get("best_log_rmse", math.nan))
    for key in ("probability", "bic_weight"):
        if best.get(key) is not None:
            row[key] = float(best[key])
    if fit_verdict(best):
        row["fit"] = fit_verdict(best)
    intervals = component_intervals(best)
    for index, component in enumerate(best.get("components") or (), start=1):
        prefix = column_prefix(index, component)
        row[f"{prefix} weight"] = float(component.get("weight", math.nan))
        if component.get("intensity_share") is not None:
            row[f"{prefix} share"] = float(component["intensity_share"])
        for key, value in (component.get("params") or {}).items():
            try:
                row[f"{prefix} {key}"] = float(value)
            except (TypeError, ValueError):
                continue
            if key in ("R", "h", "D") and f"{prefix} {key}" in intervals:
                row[f"{prefix} {key} low68"], row[f"{prefix} {key} high68"] = intervals[f"{prefix} {key}"]
    row["note"] = "; ".join(str(item) for item in best.get("warnings") or ())
    return row


def model_table_lines(rows: Sequence[dict]) -> list[str]:
    """The ``#`` lines that say what the columns of the model table hold beyond the parameters, and — when the most
    probable composition is not the same in every frame — how often each was chosen: a size is then comparable only
    between frames of one composition."""
    lines = ["fit: what Fitting's Results would say of the solution (ok, poor fit, systematic misfit, precise data, "
             "not converged; blank: the curve's sigma was estimated); c<n> <type> share: the population's mean "
             "share of the model's intensity over the fitted points; weight: its normalised amplitude; <value> "
             "low68, high68: the 68 % interval of Predict parameters (nm)"]
    poor = poor_frames(rows)
    if poor:
        lines.append(f"{poor} of {len(rows)} frames fit poorly (fit column: poor fit, systematic misfit or not "
                     "converged): their values are not measurements; leave them out of a trend, or fit the series "
                     "frame by frame in Fitting (Analyze > Send Series to Fitting...)")
    counts: dict[str, int] = {}
    for row in rows:
        if row.get("model"):
            counts[str(row["model"])] = counts.get(str(row["model"]), 0) + 1
    if len(counts) > 1:
        chosen = ", ".join(f"{name} ({count} frame{'' if count == 1 else 's'})"
                           for name, count in sorted(counts.items(), key=lambda item: -item[1]))
        lines.append(f"the most probable composition differs between frames: {chosen}; compare a size only between "
                     "frames of one composition, or choose the model of the batch fit")
    return lines


def model_fit_frame(label: str, rows: Sequence[dict], *, error: str = "", halves: str = "mean") -> dict[str, Any]:
    """What the batch record keeps of one frame's model fit: ``state`` (``ok`` / ``failed``), the ``halves``
    and ``points`` fitted, the note of the preparation as the fit gave it (``prepared``) with its numbers
    (``averaged``: points with two measurements, ``one_half``: with one, ``merged``: neighbouring points per
    point of the fit), and ``fit``, the verdict of the most probable solution (``fit_verdict``) — or the ``reason``
    there is no solution."""
    used, points, made_of = _made_of(rows, halves)
    if not rows:
        return {"frame": label, "state": "failed", "reason": error or NO_SOLUTION, "halves": used, "points": 0,
                "prepared": ""}
    return {
        "frame": label, "state": "ok", "halves": used, "points": points, "prepared": str(rows[0].get("prepared") or ""),
        "averaged": int(made_of.get("averaged") or 0), "one_half": int(made_of.get("one_half") or 0),
        "merged": int(made_of.get("merged") or 1), "fit": fit_verdict(rows[0]),
    }


def model_fit_curve(label: str, rows: Sequence[dict], *, halves: str = "mean") -> tuple[list[str], list[str], list[list[float]]]:
    """``(comments, header, rows)`` of one frame's fitted curve: the points the most probable solution was fitted
    on — |q| in nm⁻¹, I and σ of the mean of the halves or of the one half, after merging — and the model at
    them, so the file shows what was compared with what. A fit that does not return its points: the model alone,
    on its own q grid."""
    best = rows[0]
    name = model_name(best)
    q, data, fit = best.get("native_q") or (), best.get("observed") or (), best.get("native_fit") or ()
    if len(q) and len(q) == len(data) == len(fit):
        used = _made_of(rows, halves)[0]
        sigma = best.get("sigma") or ()
        sigma = sigma if len(sigma) == len(q) else [math.nan] * len(q)
        comments = [f"{label}: the points fitted ({HALVES_WORDS.get(used, used)}, {len(q)} points) and the most "
                    f"probable model ({name}) at them; q in 1/nm"]
        if best.get("prepared"):
            comments.append(f"points: {best['prepared']}")
        return comments, ["q (1/nm)", "I", "sigma", "fit"], [
            [abs(float(a)), float(b), float(c), float(d)] for a, b, c, d in zip(q, data, sigma, fit)]
    grid, curve = best.get("display_q") or (), best.get("display_fit") or ()
    return ([f"{label}: the most probable model ({name}) on its own q grid"], ["q (1/nm)", "fit"],
            [[abs(float(a)), float(b)] for a, b in zip(grid, curve)])


def model_fit_record(halves: str, frames: Sequence[dict]) -> dict[str, Any]:
    """The model fits of a batch for its record: the halves chosen, how many frames were fitted, every frame."""
    return {
        "halves": fit_halves(halves), "frames": len(frames),
        "fitted": sum(1 for frame in frames if frame.get("state") == "ok"), "per_frame": [dict(frame) for frame in frames],
    }


def _no_intensity(curve, halves: str) -> str:
    """Why the cut cannot be fitted for want of counts (``NO_INTENSITY``), or ``""``: its points (finite, off the
    beam) are there and none of them is above zero — the whole cut, said whichever halves were chosen, since
    the other half would not help; else the chosen half. A half without any point is the fit's to say."""
    q, intensity = np.asarray(curve.x, dtype=float), np.asarray(curve.intensity, dtype=float)
    measured = np.isfinite(q) & np.isfinite(intensity) & (q != 0)
    lit = measured & (intensity > 0)
    if measured.any() and not lit.any():
        return NO_INTENSITY["mean"]
    half = {"positive": q > 0, "negative": q < 0}.get(halves)
    if half is not None and (measured & half).any() and not (lit & half).any():
        return NO_INTENSITY[halves]
    return ""


def cut_geometry(analysis: Optional[FrameAnalysis]) -> dict[str, Any]:
    """What the fit of a GISAXS frame's horizontal cut takes of its geometry, as Send to Fitting records it: the
    vacuum q_z of the cut, k(sin αi + sin αf) in nm⁻¹ (``cut_qz``), and ``grazing`` (λ in nm, αi and αf in degrees),
    so that Predict fits the Born term at the cut and the exit-reflected path (``create_curve_fit``, level 3).
    ``{}`` when αi, λ or the cut's αf is not known: nothing is guessed."""
    geometry = getattr(analysis, "geometry", None)
    if analysis is None or geometry is None:
        return {}
    exit_angle = horizontal_exit_angle(analysis)
    try:
        incidence, wavelength = float(geometry.incidence_deg), float(geometry.wavelength_angstrom)
    except (TypeError, ValueError):
        return {}
    if exit_angle is None or not (0 < incidence < 90 and 0 < exit_angle < 90 and 0 < wavelength < math.inf):
        return {}
    k = 2.0 * math.pi / (wavelength / 10.0)
    return {"cut_qz": k * (math.sin(math.radians(incidence)) + math.sin(math.radians(exit_angle))),
            "grazing": {"wavelength": wavelength / 10.0, "alpha_i": incidence, "alpha_f": float(exit_angle)}}


def fit_model(
    analysis: FrameAnalysis, fitter: Callable, model: str = "auto",
    cancelled: Optional[Callable[[], bool]] = None, *, halves: str = "mean",
) -> list[dict]:
    """The solutions of Predict parameters for the frame's fit curve, most probable first."""
    return fit_model_curve(fit_input_curve(analysis), fitter, model, cancelled, halves=halves,
                           geometry=cut_geometry(analysis))


def fit_model_curve(
    curve, fitter: Callable, model: str = "auto",
    cancelled: Optional[Callable[[], bool]] = None, *, halves: str = "mean",
    geometry: Optional[dict] = None,
) -> list[dict]:
    """The solutions of Predict parameters for one curve (the frame's ``fit_input_curve``), most probable first.

    ``model``: a key of ``MODEL_COMPONENTS`` (``auto``: the network chooses the composition). No start is
    passed: every frame is predicted from its own data. ``halves``: what the fit takes of the signed cut —
    ``mean``, ``positive`` or ``negative`` (anything else, like the display choice ``both_abs``, is the mean).
    The fitter gets the whole cut and this choice, and raises ``ValueError`` with the reason when the chosen
    half has no points or too few. A cut whose points to fit hold no intensity above zero is not given to the
    fitter: ``ValueError`` with one of ``NO_INTENSITY``. ``geometry``: the cut's (``cut_geometry``); without it
    every row is told so in its ``warnings`` (``NO_CUT_GEOMETRY``)."""
    if curve is None or curve.is_empty:
        raise ValueError(NO_CURVE)
    halves = fit_halves(halves)
    blank = _no_intensity(curve, halves)
    if blank:
        raise ValueError(blank)
    components = MODEL_COMPONENTS.get(model, ())
    rows = list(fitter(curve.x, curve.intensity, curve.sigma, components=tuple(components), cancelled=cancelled,
                       halves=halves, **(geometry or {})) or ())
    if not geometry:
        for row in rows:
            row["warnings"] = [NO_CUT_GEOMETRY, *(row.get("warnings") or ())]
    return rows


NUMBER_COLUMN = "frame number"
"""The column of a fit table with the place of each frame among the listed frames, counted from 1: the x of
the trend plot (``frame`` is the frame's name)."""



INCIDENCE_COLUMN = "alpha_i (deg)"
DEPTH_SCAN_ANGLES = 3
"""Different incidence angles a batch needs to draw its trend against αi (``incidence_axis``)."""


def incidence_axis(table, incidence: dict):
    """The incidence angle of each row as the x of the trend (``FrameAxis``, not of a map) when the frames are a depth
    scan: every row has αi, they take at least ``DEPTH_SCAN_ANGLES`` values (at 0.0001°) and run one way along the
    frames (αi switching back and forth, or the same αi throughout, is no axis: the frame number stays). ``incidence``:
    αi in degrees by ``frame_key``. ``None`` otherwise."""
    from .series_map import FrameAxis

    values = [incidence.get(ref) if ref is not None else None for ref in table.refs]  # (None: αi not set)
    if not values or not all(value is not None and math.isfinite(value) for value in values):
        return None
    order = np.argsort(table.frame_numbers(), kind="stable")
    steps = np.diff(np.round(np.asarray(values, dtype=float)[order], 4))
    if len(set(np.round(values, 4))) < DEPTH_SCAN_ANGLES or not ((steps >= 0).all() or (steps <= 0).all()):
        return None
    return FrameAxis(INCIDENCE_COLUMN, "the incidence angle of each frame (a depth scan)",
                     dict(zip(table.refs, (float(value) for value in values))), of_map=False)


class FitTable:
    """Rows of a fit table (one per frame), written at the end of the batch."""

    def __init__(self, kind: str):
        self.kind = kind
        self.rows: list[dict[str, Any]] = []
        self.numbers: list[Optional[int]] = []
        """The place of each row's frame among the listed frames, from 1 (``None``: not known)."""
        self.refs: list[Optional[tuple[str, int]]] = []
        """The frame of each row: ``(path as text, frame index)`` (``None``: not known)."""
        self.axis: Any = None
        """The Series map's frame axis (``series_map.FrameAxis``): a column of the table and the x of its trend."""

    def add(self, row: dict[str, Any], number: Optional[int] = None, ref=None) -> None:
        self.rows.append(row)
        self.numbers.append(None if number is None else int(number))
        self.refs.append(None if ref is None else frame_key(*ref))

    def axis_values(self) -> Optional[np.ndarray]:
        """The frame axis at every row (NaN: the frame is not a row of the map), ``None`` without one."""
        if self.axis is None:
            return None
        values = np.array([math.nan if ref is None else self.axis.values.get(ref, math.nan) for ref in self.refs],
                          dtype=float)
        return values if np.isfinite(values).any() else None

    def x_label(self) -> str:
        """The frame axis's column when the trend is drawn against it (every row has a value on it), else empty."""
        values = self.axis_values()
        return self.axis.column if values is not None and np.isfinite(values).all() else ""

    def trend_x(self) -> np.ndarray:
        """The x of a trend: the frame axis when every row has a value on it, else ``frame_numbers``."""
        values = self.axis_values()
        return values if values is not None and np.isfinite(values).all() else self.frame_numbers()

    def columns(self) -> list[str]:
        """Every column of the rows, in the order they first appear; the model's ``note`` last — also when the
        first frame has no fit and its row holds nothing but the note."""
        columns: list[str] = []
        for row in self.rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
        if "note" in columns:
            columns.append(columns.pop(columns.index("note")))
        return columns

    def frame_numbers(self) -> np.ndarray:
        """The x of a trend: the frames' places in the list (every n-th frame: 1, n + 1, …; a frame that failed
        to be read leaves its number out), or 1, 2, … when a row came without its number."""
        if self.numbers and all(number is not None for number in self.numbers):
            return np.asarray(self.numbers, dtype=float)
        return np.arange(1, len(self.rows) + 1, dtype=float)

    def write(self, writer: CurveWriter, path: Path, comments: Sequence[str] = ()) -> Path:
        columns = self.columns()
        title = {FIT_PEAKS: "peaks of the ring regions fitted in every frame",
                 FIT_WINDOW: "the peaks (and the amorphous halo) of one q window fitted in every frame",
                 FIT_ORIENTATION: "the orientation of the I(chi) ring in every frame (Hermans f, rDoC, pole model)",
                 FIT_NUMBERS: "the numbers without a model of the GISAXS cuts of every frame (d_perp, 2pi/q*, "
                              "Yoneda band)",
                 }.get(
            self.kind, "a particle model fitted to the horizontal cut of every frame")
        what = "batch" if self.kind == FIT_NUMBERS else "batch fit"  # (the numbers without a model fit nothing)
        lines = [f"GIMaP Analyze {what} ({SOFTWARE}): {title}", *comments]
        body = [[row.get(column, "") for column in columns] for row in self.rows]
        lead = []  # (column, its cell in each row, its line in the header): after the frame's name
        if self.numbers and all(number is not None for number in self.numbers):
            lead.append((NUMBER_COLUMN, list(self.numbers),
                         f"{NUMBER_COLUMN}: the place of the frame among the listed frames, counted from 1"))
        axis = self.axis_values()
        if axis is not None:
            said = (f"{self.axis.column}: the frame axis of the Series map ({self.axis.line or 'as set there'})"
                    "; blank: the frame is not a row of the map" if getattr(self.axis, "of_map", True)
                    else f"{self.axis.column}: {self.axis.line}; the x of the trend plot")
            lead.append((self.axis.column, [float(value) if math.isfinite(value) else "" for value in axis], said))
        if lead and columns[:1] == ["frame"]:
            columns = ["frame", *(name for name, _, _ in lead), *columns[1:]]
            body = [[cells[0], *(values[index] for _, values, _ in lead), *cells[1:]]
                    for index, cells in enumerate(body)]
            lines.extend(line for _, _, line in lead)
        return writer.write_table(Path(path), lines, columns, body)

    def _values(self, column: str) -> np.ndarray:
        return np.array([float(row.get(column, math.nan)) if row.get(column, "") != "" else math.nan
                         for row in self.rows], dtype=float)

    def interval(self, column: str) -> Optional[np.ndarray]:
        """Two rows, the distances below and above the values of ``column`` to ``<column> low68`` and ``high68`` (bars
        of a trend), or ``None`` without those columns. The value is the least-squares one and the interval Predict's
        posterior: a skewed posterior can leave the value outside it, and that side's bar is then 0, not negative."""
        columns = self.columns()
        if f"{column} low68" not in columns or f"{column} high68" not in columns:
            return None
        values = self._values(column)
        with np.errstate(invalid="ignore"):  # (NaN stays NaN: no bar)
            below = np.maximum(values - self._values(f"{column} low68"), 0.0)
            above = np.maximum(self._values(f"{column} high68") - values, 0.0)
        return np.vstack([below, above])

    def poor(self) -> np.ndarray:
        """Per row: the fit's verdict is one of ``POOR_VERDICTS`` (its values are not measurements)."""
        return np.array([row.get("fit") in POOR_VERDICTS for row in self.rows], dtype=bool)

    def trend(self, column_suffix: str, error_suffix: str = "") -> list[tuple]:
        """``(name, x, value, error or None)`` of every column ending in ``column_suffix`` that holds a value (for
        a trend plot; x: ``trend_x``); the error is the column ``<name><error_suffix>`` when there is one."""
        curves = []
        columns = self.columns()
        for column in columns:
            if not column.endswith(column_suffix):
                continue
            values = self._values(column)
            if not np.isfinite(values).any():
                continue  # a peak that was fitted in no frame: no empty entry in the legend
            name = column[: -len(column_suffix)].strip()
            error = f"{name}{error_suffix}" if error_suffix else ""
            curves.append((name or column, self.trend_x(), values, self._values(error) if error in columns else None))
        return curves


__all__ = [
    "FIT_MARGIN", "FIT_MODEL", "FIT_NONE", "FIT_NUMBERS", "FIT_ORIENTATION", "FIT_PEAKS", "FIT_WINDOW", "FitStarts",
    "FitTable", "HALVES_WORDS", "MODEL_COMPONENTS", "NO_CURVE", "NO_CUT_GEOMETRY", "NO_FITTER", "NO_INTENSITY",
    "NO_SOLUTION", "NUMBER_COLUMN", "PeakInput", "PeakTarget", "START_FIRST", "START_FRESH", "START_PREVIOUS",
    "STARTS", "cut_geometry", "fit_model", "fit_model_curve", "fit_peak_inputs", "fit_peaks", "model_fit_curve",
    "MISFIT_WORDS", "COLUMN_TYPES", "column_prefix", "NOT_CONVERGED", "POOR_VERDICTS", "component_intervals",
    "fit_verdict", "poor_frames", "model_fit_frame", "model_fit_record", "model_name", "model_row",
    "model_table_lines", "peak_inputs", "peak_row", "peak_targets",
]
