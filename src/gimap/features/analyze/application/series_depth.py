"""A map of frames at different incidence angles read for depth (Physics and Methods 11.16): the film the depth is
computed in, and the incidence angle and penetration depth of every row as quantities of the frame axis."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from src.gimap.shared.material_formula import formula_optics, without_f2
from src.gimap.shared.quantity_log import FRAME, Matched, QuantityLog
from src.gimap.shared.series_stages.peak_ridge import strongest_peak

from ..domain.corrections import CRITICAL_ENTERED
from ..domain.crystal.film_optics import film_optics
from ..domain.depth_scan import (
    DETECTED, LEAST_CHANGE, LEAST_RANK, LEAST_RANK_MANY, MIN_ANGLES, SIGMAS, DepthTrend, area_errors,
    critical_angle_deg, depth_trend, penetration_depth_nm, ratio,
)
from ..domain.series_map import peak_rows, track_peak
from .indexing import phase_from_cif
from .ports import CurveWriter
from .series_map import _with_record, series_header
from .series_quantity import RowQuantity

ASSUMED_RATIO = 0.01
"""β = δ / 100 when only the critical angle is known: right below αc, a guess above it (Λ ∝ 1/β there)."""
ANGLE, DEPTH = "alpha", "depth"
ANGLE_NAME = "Incidence angle αi (°)"
DEPTH_NAME = "Penetration depth Λ (nm)"
FROM_FRAMES = "the frames' incidence angles"


@dataclass(frozen=True)
class DepthFilm:
    """n = 1 − δ + iβ of the film, at the wavelength of the map."""
    delta: float
    beta: float
    source: str
    """``cif``, ``entered``, ``composition`` or ``critical angle``."""
    detail: str = ""
    """The CIF file, or how δ and β were found."""
    beta_assumed: bool = False
    formula: str = ""
    density_g_cm3: float = 0.0
    """The chemical formula and mass density of a film given by its composition (``film_from_formula``)."""
    mixture: tuple = ()
    """A film of two materials mixed by volume (``film_mixture``): ``((percent, formula, density), (…))``."""
    f1_as_z: tuple = ()
    """The elements of the composition without a table row: f₁ taken as Z, no f₂ (so β is assumed)."""

    @property
    def critical_angle_deg(self) -> float:
        return critical_angle_deg(self.delta)

    def record(self) -> dict:
        return {"delta": self.delta, "beta": self.beta, "source": self.source, "detail": self.detail,
                "beta_assumed": self.beta_assumed, "critical_angle_deg": self.critical_angle_deg,
                **({"assumption": f"beta = {ASSUMED_RATIO:g} delta"} if self.beta_assumed else {}),
                **({"formula": self.formula, "density_g_cm3": self.density_g_cm3} if self.formula else {}),
                **({"f1_as_atomic_number": list(self.f1_as_z)} if self.f1_as_z else {}),
                **({"mixture": [{"volume_percent": percent, "formula": formula, "density_g_cm3": density}
                                for percent, formula, density in self.mixture]} if self.mixture else {})}


def composition_source(film: DepthFilm) -> str:
    """Where an αc computed for ``film`` came from, for the record (``Corrections.critical_angle_source``)."""
    # (an element without a table row says so: Methods carries the approximation)
    light = f" (f1 of {', '.join(film.f1_as_z)} taken as the atomic number)" if film.f1_as_z else ""
    if film.mixture:
        (p1, f1, d1), (p2, f2, d2) = film.mixture
        return (f"computed from the compositions of a mixture of {p1:g} vol% {f1} at {d1:g} g/cm³ and {p2:g} vol% "
                f"{f2} at {d2:g} g/cm³{light}")
    if film.formula:
        return f"computed from the composition {film.formula} at {film.density_g_cm3:g} g/cm³{light}"
    if film.source == "cif":
        return f"computed from the composition and crystal density of a CIF: {film.detail}"
    return CRITICAL_ENTERED


def film_entered(delta: float, beta: float) -> DepthFilm:
    if not (math.isfinite(delta) and delta > 0 and math.isfinite(beta) and beta > 0):
        raise ValueError("The film needs δ > 0 and β > 0.")
    return DepthFilm(float(delta), float(beta), "entered")


def film_from_formula(formula: str, density_g_cm3: float, wavelength_angstrom: float) -> DepthFilm:
    """δ and β of a film of ``formula`` and mass density at ``wavelength_angstrom`` (``material_formula``: Henke's
    f₁ and f₂ of the elements GIMaP holds)."""
    delta, beta = formula_optics(formula, float(density_g_cm3), float(wavelength_angstrom) / 10.0)
    text = str(formula).strip()
    light = without_f2(text)
    if light:  # (f₁ = Z for those, and no f₂: β assumed, and said so)
        named = ", ".join(light)
        return DepthFilm(delta, ASSUMED_RATIO * delta, "composition",
                         f"{text}, {float(density_g_cm3):g} g/cm3 (Henke f1 and f2; f1 = Z and no f2 for {named})",
                         beta_assumed=True, formula=text, density_g_cm3=float(density_g_cm3), f1_as_z=light)
    return DepthFilm(delta, beta, "composition", f"{text}, {float(density_g_cm3):g} g/cm3 (Henke f1 and f2)",
                     formula=text, density_g_cm3=float(density_g_cm3))


MIXTURE_NEEDS_FORMULAS = "A mixture needs the formula and density of both materials."
MIXTURE_FRACTION = "The volume fraction of the first material must lie between 0 and 1."


def film_mixture(first: DepthFilm, second: DepthFilm, fraction: float) -> DepthFilm:
    """A film of two materials mixed by volume, ``fraction`` of it ``first`` (Physics and Methods 2.6): the numbers of
    atoms per volume, and so δ and β, add in proportion to the volumes (no change of volume on mixing); αc = √(2δ) of
    the mixture, not a mean of the two critical angles."""
    if not (first.formula and second.formula):
        raise ValueError(MIXTURE_NEEDS_FORMULAS)
    fraction = float(fraction)
    if not (math.isfinite(fraction) and 0 < fraction < 1):
        raise ValueError(MIXTURE_FRACTION)
    delta = fraction * first.delta + (1 - fraction) * second.delta
    beta = fraction * first.beta + (1 - fraction) * second.beta
    first_percent = float(f"{100 * fraction:.4g}")
    mixture = ((first_percent, first.formula, first.density_g_cm3),
               (float(f"{100 - first_percent:.4g}"), second.formula, second.density_g_cm3))
    detail = " and ".join(f"{p:g} vol% {f}, {d:g} g/cm3" for p, f, d in mixture)
    light = tuple(dict.fromkeys((*first.f1_as_z, *second.f1_as_z)))
    return DepthFilm(delta, beta, "composition", f"{detail} (Henke f1 and f2"
                     + (f"; f1 = Z and no f2 for {', '.join(light)})" if light else ")"),
                     beta_assumed=first.beta_assumed or second.beta_assumed, mixture=mixture, f1_as_z=light)


def film_from_critical_angle(alpha_c_deg: float) -> DepthFilm:
    if not (math.isfinite(alpha_c_deg) and 0 < alpha_c_deg < 2):
        raise ValueError("The film's critical angle must lie between 0 and 2°.")
    delta = 0.5 * math.radians(alpha_c_deg) ** 2
    return DepthFilm(delta, ASSUMED_RATIO * delta, "critical angle", f"alpha_c {alpha_c_deg:g} deg",
                     beta_assumed=True)


def film_from_cif(path, wavelength_angstrom: float) -> DepthFilm:
    """δ and β of the CIF's composition (sum formula × Z, else its atom sites) at ``wavelength_angstrom``."""
    return _film_of(phase_from_cif(str(path)).phase(), Path(str(path)).name, wavelength_angstrom)


def film_from_phase(spec, wavelength_angstrom: float) -> DepthFilm:
    """δ and β of a phase shown in Phases (``PhaseSpec``), from its CIF's composition and cell: a bulk crystal's."""
    return _film_of(spec.phase(), str(spec.name), wavelength_angstrom)


def _film_of(phase, name: str, wavelength_angstrom: float) -> DepthFilm:
    optics = film_optics(phase, wavelength_angstrom)
    if optics.get("delta") is None:
        raise ValueError(optics.get("reason") or "The CIF gives no composition for δ.")
    if optics.get("beta") is None:  # absorption factors not tabulated for an element: β guessed, and said so
        delta = float(optics["delta"])
        return DepthFilm(delta, ASSUMED_RATIO * delta, "cif", f"{name}: {optics.get('reason', '')}".strip(),
                         beta_assumed=True)
    return DepthFilm(float(optics["delta"]), float(optics["beta"]), "cif", f"{name} ({optics['composition_source']})")


def row_angles(series) -> np.ndarray:
    """The nominal αi of every row (NaN where a frame has none)."""
    facts = getattr(series, "facts", ())
    if len(facts) != series.rows:
        return np.full(series.rows, np.nan)
    return np.array([np.nan if fact.incidence_deg is None else float(fact.incidence_deg) for fact in facts])


def angle_scan(series) -> bool:
    """The rows hold at least ``MIN_ANGLES`` different incidence angles: a map that can be read for depth."""
    angles = row_angles(series)
    return np.unique(np.round(angles[np.isfinite(angles)], 6)).size >= MIN_ANGLES


def depth_quantity(series, kind: str, film: Optional[DepthFilm], wavelength_nm: Optional[float]) -> RowQuantity:
    """``ANGLE``: every row's αi; ``DEPTH``: its Λ in ``film`` at ``wavelength_nm`` — as a quantity of the frame axis
    (the axis of the map when it only rises, as in a scan)."""
    angles = row_angles(series)
    if kind == DEPTH:
        if film is None or not wavelength_nm:
            raise ValueError("The penetration depth needs the film and the wavelength.")
        values = np.where(np.isfinite(angles), penetration_depth_nm(np.nan_to_num(angles), film.delta, film.beta,
                                                                     wavelength_nm), np.nan)
        name, unit = DEPTH_NAME, "nm"
    else:
        values, name, unit = angles, ANGLE_NAME, "°"
    numbers = np.asarray(series.numbers, dtype=float)
    log = QuantityLog(FROM_FRAMES, FRAME, "frame", numbers, {name: values}, {name: unit})
    untimed = int((~np.isfinite(values)).sum())
    return RowQuantity(name, unit, log, 0.0, Matched(np.asarray(values, dtype=float), untimed=untimed))


def critical_side(angles, film: Optional[DepthFilm]) -> Optional[str]:
    """Where the angles lie against the film's αc: ``across``, ``above``, ``below``; ``None`` without a film."""
    angles = np.asarray(angles, dtype=float)
    angles = angles[np.isfinite(angles)]
    if film is None or not angles.size:
        return None
    alpha_c = film.critical_angle_deg
    if angles.min() < alpha_c < angles.max():
        return "across"
    return "above" if angles.min() >= alpha_c else "below"


def depth_axis_record(quantity: RowQuantity, film: Optional[DepthFilm], wavelength_nm: Optional[float]) -> dict:
    """What the exports say of an incidence angle or a depth on the frame axis (``built_with["depth_axis"]``)."""
    record = {"column": quantity.name, "unit": quantity.unit, "from": FROM_FRAMES,
              "values": [None if not math.isfinite(value) else float(value) for value in quantity.values]}
    if quantity.name == DEPTH_NAME:
        record.update(film=None if film is None else film.record(), wavelength_nm=wavelength_nm,
                      formula="Lambda = 1 / (2 k Im sqrt(sin^2 alpha_i - 2 delta + 2 i beta)), k = 2 pi / lambda")
    return record


@dataclass(frozen=True)
class RatioTable:
    """The areas of the peaks in two windows of every row, their errors and their ratio A / B."""
    window_a: tuple[float, float]
    window_b: tuple[float, float]
    area_a: np.ndarray
    sigma_a: np.ndarray
    area_b: np.ndarray
    sigma_b: np.ndarray
    value: np.ndarray
    sigma: np.ndarray
    angles: np.ndarray
    trend: DepthTrend
    edge_points: tuple[int, int]
    peaks_a: Optional[np.ndarray] = None
    """Per row, whether window A holds a peak (``peak_rows``); likewise ``peaks_b``."""
    peaks_b: Optional[np.ndarray] = None

    @property
    def empty_windows(self) -> tuple[str, ...]:
        """The windows ("A", "B") that hold a peak in no row: their area is that of a flank or of noise."""
        return tuple(name for name, rows in (("A", self.peaks_a), ("B", self.peaks_b))
                     if rows is not None and rows.size and not rows.any())

    @property
    def b_missing(self) -> np.ndarray:
        """Rows with an angle whose peak B is not above ``DETECTED`` errors (no ratio there)."""
        with np.errstate(invalid="ignore"):
            measured = np.isfinite(self.area_b) & (self.area_b > DETECTED * np.nan_to_num(self.sigma_b, nan=np.inf))
        return np.flatnonzero(np.isfinite(self.angles) & ~measured)

    @property
    def a_alone(self) -> bool:
        """Peak A is measured (above three errors) at every row where B is not."""
        rows = self.b_missing
        return bool(rows.size) and bool(np.all(np.nan_to_num(self.area_a[rows]) > 3.0 * self.sigma_a[rows]))

    def record(self) -> dict:
        trend = self.trend
        return {
            "window_a": list(self.window_a), "window_b": list(self.window_b),
            "area": "intensity above a straight background through the means of the edge points, integrated over x",
            "edge_points": list(self.edge_points),
            "area_error": "noise of each row from its second differences (1.4826 MAD / sqrt 6), propagated through "
                          "the area and its background",
            "ratio_error": "A / B sqrt((sA / A)^2 + (sB / B)^2)",
            "depth_rule": f"shallowest and deepest angle differ by more than {SIGMAS:g} errors and by at least "
                          f"{LEAST_CHANGE:.0%} of the larger, and |Spearman rank correlation with alpha_i| >= "
                          + ", ".join(f"{least:g} for {n}" for n, least in LEAST_RANK.items())
                          + f", {LEAST_RANK_MANY:g} for more rows, with the same sign; at least {MIN_ANGLES} angles; "
                          f"a ratio only where area B exceeds {DETECTED:g} of its errors",
            "b_not_detected_rows": [int(row) for row in self.b_missing],
            "windows_without_a_peak": list(self.empty_windows),
            "depth_verdict": trend.verdict, "angles": trend.angles,
            "change_shallow_to_deep": None if not math.isfinite(trend.change) else trend.change,
            "difference_in_errors": None if not math.isfinite(trend.sigmas) else trend.sigmas,
            "rank_correlation": None if not math.isfinite(trend.rank) else trend.rank,
        }


def ratio_table(series, window_a, window_b) -> RatioTable:
    first, second = track_peak(series, *window_a), track_peak(series, *window_b)
    sigma_a, sigma_b = area_errors(series, first), area_errors(series, second)
    value, sigma = ratio(first.area, sigma_a, second.area, sigma_b)
    angles = row_angles(series)
    return RatioTable(tuple(first.window), tuple(second.window), first.area, sigma_a, second.area, sigma_b, value,
                      sigma, angles, depth_trend(angles, value, sigma), (first.edge_points, second.edge_points),
                      peak_rows(series, first), peak_rows(series, second))


PEAK_WINDOW_WIDTHS = 3.0
"""A default ratio window spans this many FWHM of its peak: a width of background on each side for the straight line
under it (a window as narrow as the peak puts that line across the peak's flanks and keeps only its top)."""


def peak_window(series, exclude=None, points: int = 11) -> Optional[tuple[float, float]]:
    """A window ``PEAK_WINDOW_WIDTHS`` FWHM (at least ``points`` grid points) wide on the most prominent peak of the
    mean curve of all rows (``strongest_peak``), outside ``exclude`` (the other window, which it then stops at), or
    ``None`` when there is no such peak or no frame holds it (``peak_rows``: a maximum of the noise is none)."""
    x = np.asarray(series.x, dtype=float)
    half = max(2, points // 2)
    if x.size < 2 * half + 1:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns without data: NaN, left out
        mean = np.nanmean(np.asarray(series.image, dtype=float), axis=0)
    if exclude is not None:
        low, high = sorted(exclude)
        mean = np.where((x >= low) & (x <= high), np.nan, mean)
    found = strongest_peak(mean, keep_from_ends=half)
    if found is None:
        return None
    grid = np.arange(x.size, dtype=float)
    reach = max(0.5 * PEAK_WINDOW_WIDTHS * found.width, float(half))
    low, high = (float(np.interp(found.centre + side * reach, grid, x)) for side in (-1.0, 1.0))
    if exclude is not None:
        other_low, other_high = sorted(exclude)
        centre = float(np.interp(found.centre, grid, x))
        low, high = (max(low, other_high), high) if centre > other_high else (low, min(high, other_low))
    if int(((x >= low) & (x <= high)).sum()) < points or not peak_rows(series, track_peak(series, low, high)).any():
        return None
    return low, high


def default_window_b(series, window_a) -> Optional[tuple[float, float]]:
    """A window on the most prominent peak outside ``window_a`` (``peak_window``); without one, as wide as
    ``window_a`` round the highest point of the mean curve outside it; ``None`` when there is neither."""
    found = peak_window(series, exclude=window_a)
    if found is not None:
        return found
    low, high = sorted(window_a)
    width = high - low
    finite = np.isfinite(series.image)
    counts = finite.sum(axis=0)
    mean = np.where(counts > 0, np.where(finite, series.image, 0.0).sum(axis=0) / np.maximum(counts, 1), np.nan)
    x = series.x
    outside = np.isfinite(mean) & ((x < low - width) | (x > high + width)) & (x - 0.5 * width >= x[0]) & (
        x + 0.5 * width <= x[-1])
    if width <= 0 or not outside.any():
        return None
    centre = float(x[np.flatnonzero(outside)[np.argmax(mean[outside])]])
    return centre - 0.5 * width, centre + 0.5 * width


def export_series_ratio(writer: CurveWriter, series, table: RatioTable, path, *, depth: Optional[np.ndarray] = None,
                        film: Optional[DepthFilm] = None, wavelength_nm: Optional[float] = None, what: str = "") -> Path:
    """Every row's αi (and Λ), both areas with their errors and the ratio A / B with its error, as a table."""
    unit = series.x_label[series.x_label.find("("):] if "(" in series.x_label else ""
    comments = ["GIMaP Analyze series: the ratio of the peak areas in two windows of every frame",
                *series_header(series), what,
                f"window A: {table.window_a[0]:.6g} - {table.window_a[1]:.6g} {unit}".rstrip(),
                f"window B: {table.window_b[0]:.6g} - {table.window_b[1]:.6g} {unit}".rstrip(),
                "sigma: 1 standard deviation from the noise of each row; blank = no peak above the background"]
    if film is not None and depth is not None:
        comments.append(f"depth_nm: penetration depth of the incident wave in the film (delta {film.delta:.4g}, "
                        f"beta {film.beta:.4g}{', beta assumed' if film.beta_assumed else ''}; wavelength "
                        f"{wavelength_nm:.6g} nm)")
    header = ["frame", "file", "incidence_deg"] + (["depth_nm"] if depth is not None else []) + [
        "area_A", "sigma_area_A", "area_B", "sigma_area_B", "ratio_A_B", "sigma_ratio"]
    rows = []
    for row, label in enumerate(series.labels):
        cells = [series.number(row), label, float(table.angles[row])]
        if depth is not None:
            cells.append(float(depth[row]))
        cells += [float(value[row]) for value in (table.area_a, table.sigma_a, table.area_b, table.sigma_b,
                                                  table.value, table.sigma)]
        rows.append(cells)
    return _with_record(writer, series, Path(path), comments, header, rows, table="peak-area ratio per frame",
                        what=what, ratio=table.record(), film=None if film is None else film.record(),
                        wavelength_nm=wavelength_nm)


__all__ = ["ANGLE", "ANGLE_NAME", "ASSUMED_RATIO", "DEPTH", "DEPTH_NAME", "DepthFilm", "RatioTable", "angle_scan",
           "composition_source", "critical_side",
           "default_window_b", "depth_axis_record", "depth_quantity", "export_series_ratio", "film_entered",
           "film_from_cif", "film_from_critical_angle", "film_from_formula", "film_from_phase", "film_mixture",
           "ratio_table", "row_angles"]
