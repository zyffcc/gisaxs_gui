"""Automatic GIWAXS reduction: I(q), in-/out-of-plane sectors, I(χ) and a q∥–qz map.

Polar angle convention: ``χ = atan2(q∥, qz)`` in degrees, so χ = 0° points
along the surface normal (out of plane) and χ = ±90° lies in the sample
plane; the sign follows q∥ (and therefore qy).  Pixels below the sample
horizon (αf < 0, the substrate shadow) are excluded from every profile.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from src.gimap.shared.amorphous_halo import find_halos
from src.gimap.shared.geometry import DetectorGeometry
from src.gimap.shared.geometry.q_mapping import grazing_q_region

from .binning import BinnedMean, binned_mean_2d, map_grid_shape, pixel_step
from .curve_errors import PixelErrors, pixel_errors
from .regions import region_curves, region_key
from .corrections import Corrections
from .orientation_reduction import THICK_FILM, ring_profiles
from .models import (
    GIWAXS,
    X_AXIS_TWO_THETA,
    Curve,
    GiwaxsSettings,
    QBox,
    ReciprocalSpaceMap,
    Reduction,
    Sector,
)

BLOCK_ROWS = 256
MAX_RADIAL_BINS = 3000
CHI_BIN_DEG = 1.0
MAP_SHAPE = (800, 800)
"""Most cells (qz, q∥) of the q map; fewer when the detector samples q more coarsely (``map_grid_shape``)."""


@dataclass(frozen=True)
class GiwaxsMaps:
    """Per-pixel q quantities in float32 (the frame can have > 10⁷ pixels)."""

    q: np.ndarray
    q_parallel: np.ndarray
    qz: np.ndarray
    chi_deg: np.ndarray
    above_horizon: np.ndarray
    q_step: float = 0.0
    """q spanned by one pixel where the pixels are coarsest (99th percentile of |∇q|, Å⁻¹)."""

    def every(self, step: int) -> "GiwaxsMaps":
        """Every ``step``-th row and column, with the q step of the full maps (so the curves keep their bins)."""
        if step <= 1:
            return self
        return replace(self, q=self.q[::step, ::step], q_parallel=self.q_parallel[::step, ::step],
                       qz=self.qz[::step, ::step], chi_deg=self.chi_deg[::step, ::step],
                       above_horizon=self.above_horizon[::step, ::step])


def giwaxs_maps(shape: tuple[int, int], geometry: DetectorGeometry) -> GiwaxsMaps:
    """Exact q maps computed in row blocks so no full float64 temporary exists."""
    rows, columns = int(shape[0]), int(shape[1])
    q = np.empty((rows, columns), dtype=np.float32)
    q_parallel = np.empty_like(q)
    qz = np.empty_like(q)
    chi = np.empty_like(q)
    # αf >= 0  <=>  qz >= k·sin(αi) in the exact model; with refraction, αf >= αc (below it q_z tells no angle).
    horizon_qz = geometry.wavevector_inv_angstrom * math.sin(geometry.incidence_rad)
    above = np.empty((rows, columns), dtype=bool) if geometry.refraction else None
    for start in range(0, rows, BLOCK_ROWS):
        stop = min(rows, start + BLOCK_ROWS)
        block = grazing_q_region(geometry, (start, stop), (0, columns))
        q[start:stop] = block.q
        q_parallel[start:stop] = block.q_parallel
        qz[start:stop] = block.qz
        chi[start:stop] = np.degrees(np.arctan2(block.q_parallel, block.qz))
        if above is not None:
            above[start:stop] = block.sin_exit >= math.sin(geometry.critical_rad)
    if above is None:
        above = qz >= np.float32(horizon_qz)
    return GiwaxsMaps(q, q_parallel, qz, chi, above, _pixel_q_step(q))


_pixel_q_step = pixel_step
"""The largest q change from one pixel to the next (99th percentile; ``binning.pixel_step``)."""


def _radial_bins(maps: GiwaxsMaps, usable: np.ndarray, q_low: float, q_high: float) -> int:
    """No bin narrower than a pixel: bins finer than the detector's q sampling alternate between more
    and fewer pixels (a comb of noise). Without a pixel step, one bin per pixel of the diagonal."""
    if maps.q_step > 0:
        return int(min(MAX_RADIAL_BINS, max(100, math.ceil((q_high - q_low) / maps.q_step))))
    rows, columns = usable.shape
    return int(min(MAX_RADIAL_BINS, max(100, math.hypot(rows, columns))))


def two_theta_deg(q: np.ndarray, wavelength_angstrom: float) -> np.ndarray:
    """Scattering angle 2θ (degrees) of momentum transfer q (Å⁻¹): q = 4π sin θ / λ."""
    ratio = np.clip(np.asarray(q, dtype=np.float64) * wavelength_angstrom / (4.0 * math.pi), -1.0, 1.0)
    return np.degrees(2.0 * np.arcsin(ratio))


def q_from_two_theta(two_theta: np.ndarray, wavelength_angstrom: float) -> np.ndarray:
    return 4.0 * math.pi * np.sin(np.radians(np.asarray(two_theta, dtype=np.float64)) / 2.0) / wavelength_angstrom


def _in_two_theta(curve: Curve, wavelength_angstrom: float) -> Curve:
    return Curve(
        curve.key, curve.title.replace("I(q)", "I(2θ)"), two_theta_deg(curve.x, wavelength_angstrom),
        curve.intensity, curve.sigma, curve.pixels, "2θ (°)", curve.y_label, dict(curve.region),
    )


def _sector_curves(sector: Sector, maps, values, usable, *, low, high, bins, counts: bool | np.ndarray | PixelErrors = True) -> list[Curve]:
    chi_low, chi_high = sorted((float(sector.chi_min_deg), float(sector.chi_max_deg)))
    in_chi = usable & (maps.chi_deg >= chi_low) & (maps.chi_deg <= chi_high)
    q_low = low if sector.q_min is None else max(low, float(sector.q_min))
    q_high = high if sector.q_max is None else min(high, float(sector.q_max))
    region = {"chi_deg": (chi_low, chi_high), "q": (q_low, q_high)}
    curves = [
        _profile(
            "sector", f"Sector I(q), χ = {chi_low:g}…{chi_high:g}°", "q (Å⁻¹)", maps.q, values,
            in_chi & (maps.q >= q_low) & (maps.q <= q_high),
            low=q_low, high=max(q_high, q_low + 1e-9), bins=bins, region=region, counts=counts,
        )
    ]
    if sector.q_min is not None or sector.q_max is not None:
        in_q = usable & (maps.q >= q_low) & (maps.q <= q_high)
        curves.append(
            _profile(
                "sector_chi", f"Sector I(χ), q = {q_low:.3f}–{q_high:.3f} Å⁻¹", "χ (°)",
                maps.chi_deg, values, in_q & (maps.chi_deg >= chi_low) & (maps.chi_deg <= chi_high),
                low=chi_low, high=max(chi_high, chi_low + 1e-9),
                bins=max(1, int(round((chi_high - chi_low) / CHI_BIN_DEG))), region=region, merge=False, counts=counts,
            )
        )
    return curves


def box_angles(q_parallel, qz) -> tuple[float, float, float, float]:
    """Where a q box lies: |q| and χ (°, from the surface normal) of its centre, and the largest angle (°) between
    |q| and its cut along q_z, and along q∥ (90 when the box reaches 0 along the cut). Over the whole box, so at
    least the angle Fit Peaks in a Window finds in a window of the cut."""
    (par_low, par_high), (z_low, z_high) = sorted(map(float, q_parallel)), sorted(map(float, qz))
    par, z = 0.5 * (par_low + par_high), 0.5 * (z_low + z_high)

    def across(other, low, high):
        nearest = 0.0 if low <= 0.0 <= high else min(abs(low), abs(high))
        reach = max(abs(other[0]), abs(other[1]))
        return 90.0 if nearest <= 0.0 else math.degrees(math.atan2(reach, nearest))

    return (math.hypot(par, z), math.degrees(math.atan2(abs(par), z)),
            across((par_low, par_high), z_low, z_high), across((z_low, z_high), par_low, par_high))


def _range(low: float, high: float) -> str:
    """A box edge range in a curve title: “0.100–0.200”, or “−0.140 to −0.060” with a negative end."""
    if low >= 0.0:
        return f"{low:.3f}–{high:.3f}"
    return f"{low:.3f} to {high:.3f}".replace("-", "−")


def _box_curves(box: QBox, maps, values, usable, *, counts: bool | np.ndarray | PixelErrors = True) -> list[Curve]:
    par_low, par_high = sorted(float(value) for value in box.q_parallel)
    z_low, z_high = sorted(float(value) for value in box.qz)
    inside = (
        usable
        & (maps.q_parallel >= par_low) & (maps.q_parallel <= par_high)
        & (maps.qz >= z_low) & (maps.qz <= z_high)
    )
    region = {"q_parallel": (par_low, par_high), "qz": (z_low, z_high)}
    bins = max(20, min(MAX_RADIAL_BINS, int(math.sqrt(max(1, int(inside.sum()))))))
    q_inside = maps.q[inside]
    q_low, q_high = (float(q_inside.min()), float(q_inside.max())) if q_inside.size else (0.0, 1.0)
    return [
        _profile(
            "box_q", "q box I(q)", "q (Å⁻¹)", maps.q, values, inside,
            low=q_low, high=max(q_high, q_low + 1e-9), bins=bins, region=region, counts=counts,
        ),
        _profile(
            "box_qz", f"Box I(qz), q∥ = {_range(par_low, par_high)} Å⁻¹", "qz (Å⁻¹)",
            maps.qz, values, inside, low=z_low, high=max(z_high, z_low + 1e-9), bins=bins, region=region,
            counts=counts,
        ),
        _profile(
            "box_qpar", f"Box I(q∥), qz = {_range(z_low, z_high)} Å⁻¹", "q∥ (Å⁻¹)",
            maps.q_parallel, values, inside,
            low=par_low, high=max(par_high, par_low + 1e-9), bins=bins, region=region, counts=counts,
        ),
    ]


def _profile(
    key, title, x_label, x_values, image, mask, *, low, high, bins, region, merge: bool = True,
    counts: bool | np.ndarray | PixelErrors = True,
) -> Curve:
    """Mean per bin; sparse bins joined (``merge_sparse_bins``) except for I(χ), whose 1° bins the
    orientation analysis relies on (an empty or thin χ bin is how the missing wedge shows)."""
    accumulator = BinnedMean.linear(low, high, bins)
    errors = pixel_errors(counts).subset(mask)
    accumulator.add(x_values[mask], image[mask], errors=errors)
    x, mean, sigma, pixels = accumulator.result(counts=errors, merge=merge)
    return Curve(key, title, x, mean, sigma, pixels, x_label, region=region)


def strongest_ring(curve: Curve, *, skip_fraction: float = 0.05) -> tuple[float, float] | None:
    """q window ``(low, high)`` around the most prominent peak of I(q).

    The low-q end (direct beam tail) is skipped; prominence is measured on
    log intensity against a running median so a sloping background does not
    win, and one-bin spikes (hot pixels) are removed first and peaks narrower
    than three bins ignored.  The window is ±max(3 bins, 1.5 % of q).
    """
    from scipy.ndimage import median_filter
    from scipy.signal import find_peaks

    if curve.is_empty or len(curve.x) < 16:
        return None
    x, y = curve.x, curve.intensity
    start = int(len(x) * skip_fraction)
    x, y = x[start:], y[start:]
    positive = y > 0
    if positive.sum() < 16:
        return None
    x, log_y = x[positive], np.log(y[positive])
    despiked = median_filter(log_y, size=3, mode="nearest")
    baseline = median_filter(despiked, size=max(5, len(log_y) // 10) | 1, mode="nearest")
    residual = despiked - baseline
    peaks, properties = find_peaks(residual, prominence=0.05, width=3)
    if peaks.size == 0:
        return None
    best = peaks[int(np.argmax(properties["prominences"]))]
    step = float(np.median(np.diff(x))) if len(x) > 1 else 0.0
    half = max(3.0 * step, 0.015 * float(x[best]))
    return float(x[best] - half), float(x[best] + half)


def radial_sector_curves(image, usable, maps, settings, counts, corrections):
    """Integrate radial, in-plane and out-of-plane I(q) on the supplied map, in Å⁻¹."""
    values = image
    q_low = float(maps.q[usable].min())
    q_high = float(maps.q[usable].max())
    bins = int(settings.bins) if settings.bins else _radial_bins(maps, usable, q_low, q_high)
    radial = _profile(
        "radial", "I(q)", "q (Å⁻¹)", maps.q, values, usable,
        low=q_low, high=q_high, bins=bins, region={"sector": "full"}, counts=counts, merge=not corrections.lorentz,
    )
    if corrections.lorentz:
        radial = replace(radial, intensity=radial.intensity * radial.pixels, sigma=radial.sigma * radial.pixels,
                         y_label="I (summed counts)",
                         region={**radial.region, "aggregation": "sum of Lorentz-weighted pixels"})
    absolute_chi = np.abs(maps.chi_deg)
    in_plane_limit = 90.0 - float(settings.in_plane_half_width_deg)
    out_limit = float(settings.out_of_plane_half_width_deg)
    in_plane = _profile(
        "in_plane", "In-plane sector I(q)", "q (Å⁻¹)", maps.q, values,
        usable & (absolute_chi >= in_plane_limit),
        low=q_low, high=q_high, bins=bins, region={"chi_deg": (in_plane_limit, 90.0)}, counts=counts,
    )
    out_of_plane = _profile(
        "out_of_plane", "Out-of-plane sector I(q)", "q (Å⁻¹)", maps.q, values,
        usable & (absolute_chi <= out_limit),
        low=q_low, high=q_high, bins=bins, region={"chi_deg": (0.0, out_limit)}, counts=counts,
    )
    return radial, in_plane, out_of_plane, q_low, q_high, bins


def q_curves(image: np.ndarray, valid: np.ndarray, maps: GiwaxsMaps, settings: GiwaxsSettings | None = None) -> list:
    """The I(q) curves ``reduce_giwaxs`` gives of any pixel image, as bin means: the radial curve, the in-plane and
    out-of-plane sectors, and the sector, box and regions drawn (``correction_spread`` bins a correction so)."""
    settings = settings or GiwaxsSettings()
    usable = valid & maps.above_horizon
    if not usable.any():
        return []
    radial, in_plane, out_of_plane, q_low, q_high, bins = radial_sector_curves(
        image, usable, maps, settings, False, Corrections())
    curves = [radial, in_plane, out_of_plane]
    if settings.sector is not None:
        curves.extend(_sector_curves(settings.sector, maps, image, usable, low=q_low, high=q_high, bins=bins,
                                     counts=False))
    if settings.box is not None:
        curves.extend(_box_curves(settings.box, maps, image, usable, counts=False))
    for index, region in enumerate(settings.regions):
        if not region.transmission:
            curves.extend(region_curves(region, region_key(index), maps, image, usable, q_low=q_low, q_high=q_high,
                                        bins=bins, counts=False))
    return [curve for curve in curves if curve.x_label == radial.x_label and not curve.is_empty]


def reduce_giwaxs(
    image: np.ndarray,
    valid: np.ndarray,
    geometry: DetectorGeometry,
    settings: GiwaxsSettings | None = None,
    *,
    maps: GiwaxsMaps | None = None,
    with_map: bool = True,
    counts: bool | np.ndarray | PixelErrors = True,
    corrections: Corrections = Corrections(),
    orientation_pixels: tuple | None = None,
) -> Reduction:
    """The GIWAXS curves; the q∥–qz map too unless ``with_map`` is ``False``.

    ``counts`` takes the frame's PixelErrors, a counting flag or a per-pixel
    scale for Poisson counts. For ring orientation, ``orientation_pixels`` can
    supply measured intensities, their validity mask and their own uncertainties.
    """
    settings = settings or GiwaxsSettings()
    maps = maps or giwaxs_maps(image.shape, geometry)
    usable = valid & maps.above_horizon
    warnings_out: list[str] = []
    if not usable.any():
        if orientation_pixels is not None and settings.chi_q_window is not None:
            # A user-selected Lorentz band may span all of a small detector/crop. The measured
            # orientation channel can still have pixels in the explicitly selected ring.
            profiles, indices = ring_profiles(maps, *orientation_pixels, geometry, settings.chi_q_window,
                                             maps.q_step, corrections)
            thick = profiles.pop(THICK_FILM, None)
            return Reduction(GIWAXS, (profiles[1.0],), {"chi_q_window": settings.chi_q_window},
                             ("No valid pixels for the corrected map or radial curve.",),
                             orientation_profiles=profiles, orientation_indices=indices, thick_film_profile=thick)
        return Reduction(GIWAXS, (), {}, ("No valid pixels above the sample horizon.",))
    values = image
    radial, in_plane, out_of_plane, q_low, q_high, bins = radial_sector_curves(
        image, usable, maps, settings, counts, corrections)
    window = settings.chi_q_window or strongest_ring(radial)
    curves = [radial, in_plane, out_of_plane]
    profiles, indices, halos = {}, None, ()
    if window is None:
        warnings_out.append("No diffraction ring found for I(χ); drag a q window to choose one.")
    else:
        if corrections.lorentz and orientation_pixels is None:
            raise ValueError("The ring orientation needs pixels before the Lorentz correction.")
        orientation = orientation_pixels or (image, valid, counts)
        if not corrections.lorentz:  # (with it the radial curve is a sum: the broad peaks' shapes are not those of b)
            halos = find_halos(radial.x, radial.intensity, radial.sigma,
                               others=[(curve.x, curve.intensity, curve.sigma) for curve in (in_plane, out_of_plane)])
        profiles, indices = ring_profiles(maps, *orientation, geometry, window,
                                         maps.q_step or (q_high - q_low) / bins, corrections, halos=halos)
        curves.append(profiles[1.0])
    thick = profiles.pop(THICK_FILM, None)
    if settings.sector is not None:
        curves.extend(_sector_curves(settings.sector, maps, values, usable, low=q_low, high=q_high, bins=bins, counts=counts))
    if settings.box is not None:
        curves.extend(_box_curves(settings.box, maps, values, usable, counts=counts))
    for index, region in enumerate(settings.regions):
        if region.transmission:
            continue
        curves.extend(region_curves(
            region, region_key(index), maps, values, usable, q_low=q_low, q_high=q_high, bins=bins, counts=counts,
        ))
    for curve in curves:
        if curve.is_empty:
            warnings_out.append(f"{curve.title}: no valid pixels in this sector.")
    if settings.x_axis == X_AXIS_TWO_THETA:
        radial_keys = {"radial", "in_plane", "out_of_plane", "sector", "box_q"} | {
            region_key(index) for index in range(len(settings.regions))
        }
        curves = [
            _in_two_theta(curve, geometry.wavelength_angstrom) if curve.key in radial_keys else curve
            for curve in curves
        ]
    rsm = None
    if with_map:
        q_par = maps.q_parallel[usable]
        qz = maps.qz[usable]
        grid = binned_mean_2d(
            q_par, qz, image[usable],
            x_range=(float(q_par.min()), float(q_par.max()) + 1e-12),
            y_range=(float(qz.min()), float(qz.max()) + 1e-12),
            shape=map_grid_shape(  # no finer than the detector samples q (cells between pixels would stay empty)
                maps.q_parallel, maps.qz, usable, float(q_par.max() - q_par.min()), float(qz.max() - qz.min()), MAP_SHAPE,
            ),
        )
        rsm = ReciprocalSpaceMap(
            image=np.flipud(grid),
            q_parallel_range=(float(q_par.min()), float(q_par.max())),
            qz_range=(float(qz.min()), float(qz.max())),
        )
    horizon = geometry.horizon_row()
    markers = {
        "beam_center": (geometry.beam_center_x_px, geometry.beam_center_y_px),
        "horizon_row": horizon if math.isfinite(horizon) else None,
        "chi_q_window": window,
        # the bins of every I(q) before sparse ones are joined (the records' ``binning``): edges low…high in q, Å⁻¹
        "radial_bins": {"bins": bins, "q_range": (q_low, q_high), "chosen": "set" if settings.bins else "auto"},
    }
    return Reduction(GIWAXS, tuple(curves), markers, tuple(warnings_out), rsm, profiles, indices, thick, halos)


__all__ = [
    "GiwaxsMaps",
    "giwaxs_maps",
    "q_from_two_theta",
    "reduce_giwaxs",
    "strongest_ring",
    "two_theta_deg",
]
