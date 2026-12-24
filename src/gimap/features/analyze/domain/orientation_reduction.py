"""Detector pixel means for ring orientation, with the same intensity units for the radial background."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from src.gimap.shared.geometry.conventions import index_center_from_canonical
from src.gimap.shared.geometry.q_mapping import exit_directions, lab_rays, refracted_qz
from src.gimap.shared.refraction_notes import CRITICAL_DEG_PER_A
from src.gimap.shared.ring_profile import HORIZON_FRACTION, fold_ring

from .binning import BinnedMean
from .curve_errors import pixel_errors
from .intensity import assumed_polarization, film_absorption_on, polarization_factor
from .models import Curve
from .refracted_film import internal_qz
from .ring_background import BACKGROUND_FLANKS, BACKGROUND_PEAK, RING_FITS, local_background, ring_excess, sector_radial
from .ring_sampling import radial_sampling, resampled, sampling_record
from .ring_side_bands import band_range, chi_background

"""Background sources with a line fitted to the ring (its tails go to the side bands)."""
THICK_FILM = "thick_film"
"""Key of the I(χ) a thick, strongly absorbing film would give (``measured_ring_profiles``): the absorption of the
incident and exit paths, relative to αf = αi, divided out of the nominal ring. With no film absorption entered, the
nominal I(χ) is the thin-film limit and this one the other end of the range f can take."""


EXIT_FLOOR = "2 × αc of the least dense films"
"""The source of the least automatic exit angle without an αc: twice the critical angle of the least dense common
films (``refraction_notes.CRITICAL_DEG_PER_A``), at the frame's wavelength."""


def minimum_exit(geometry, override):
    """The least exit angle of the pixels a ring's orientation uses, and where it comes from. Within about 2 αc of the
    sample horizon the exit wave's transmission through the film surface and the Yoneda band of the diffuse scattering
    raise the intensity near χ = 90°; without an αc, twice the critical angle of the least dense common films keeps
    them out at an αi below it."""
    if override is not None:
        return float(override), "user setting"
    if geometry.refraction:
        return 2 * geometry.critical_angle_deg, "2 × αc"
    floor = 2 * CRITICAL_DEG_PER_A[0] * float(geometry.wavelength_angstrom)
    if 2 * geometry.incidence_deg < floor:
        return floor, EXIT_FLOOR
    return 2 * geometry.incidence_deg, "2 × αi"


def _background(q, chi, intensity, errors, low, high, step, halos=()):
    """The background at the ring from the radial means of these pixels over three window widths, each χ sector with
    one weight at all q (``ring_background``; ``halos``: the broad peaks of the frame's I(q)), and those sectors' χ and
    weights."""
    half = 0.5 * (high - low)
    left, right = low - 2*half, high + 2*half
    bins = min(3000, max(1, round((right-left) / max(step, 1e-10))))
    radial = sector_radial(q, chi, intensity, errors, left, right, bins)
    return local_background(radial.x, radial.y, radial.sigma, low, high, halos=halos), radial


def ring_profiles(maps, image, valid, counts, geometry, window, step, corrections, *, halos=()):
    profiles, indices, _, _ = measured_ring_profiles(maps, image, valid, counts, geometry, window, step, corrections,
                                                     halos=halos)
    return profiles, indices


def measured_ring_profiles(maps, image, valid, counts, geometry, window, step, corrections, *, film_index=None,
                           halos=()):
    """Reduce actual pixels inside the ring at each exit-angle threshold. Image excludes L and mirror fill. ``halos``:
    the broad peaks of the frame's radial I(q) (``Reduction.halos``), for the background of a ring on one."""
    low, high = sorted(window)
    width = high - low
    # The side bands of a background that changes around the ring, for the widest ring the background fit allows
    start, stop = band_range(low, high, step=step)
    near = valid & maps.above_horizon & (maps.q >= min(low - width, start)) & (maps.q <= max(high + width, stop))
    row, column = np.nonzero(near)
    q, chi = maps.q[near], maps.chi_deg[near]
    cx, cy = index_center_from_canonical(geometry.beam_center_x_px, geometry.beam_center_y_px)
    along, x, y = lab_rays(geometry, (column - cx) * geometry.pixel_size_x_m,
                           (cy - row) * geometry.pixel_size_y_m)
    _, _, sin_exit = exit_directions(x, y, along, geometry.incidence_rad, sample_roll_rad=geometry.sample_roll_rad)
    if film_index is not None:
        chi = np.degrees(np.arctan2(maps.q_parallel[near], internal_qz(geometry, sin_exit, *film_index)))
    signal = image[near]
    errors = pixel_errors(counts).subset(near)
    polar, polar_source, polar_line = corrections.polarization, "frame", None
    factor = None
    if polar is None and corrections.orientation_polarization:
        polar, polar_source, polar_line = assumed_polarization(geometry.wavelength_angstrom)
        factor = polarization_factor(along, x, y, polar)
    # A tilted detector sees the ring at other distances around it. A pixel's solid angle is ∝ L/|t|³ (L its
    # perpendicular distance, L = D cos τ with D the distance to the direct beam and τ the tilt); a detector
    # perpendicular to the beam at D gives ∝ D/|t′|³ = cos³2θ/D² at the same 2θ. The ratio, cos τ (D/along)³, is 1
    # when the detector is not tilted.
    tilt_solid_angle = bool(geometry.rot1_rad or geometry.rot2_rad) and not corrections.solid_angle
    if tilt_solid_angle:
        tilt = math.cos(geometry.rot1_rad) * math.cos(geometry.rot2_rad) * (float(geometry.distance_m) / along) ** 3
        factor = tilt if factor is None else factor * tilt
    if factor is not None:
        signal = signal / factor
        if errors.model != "scatter":
            scale = errors.scale
            if errors.model == "poisson":
                scale = (1.0 if scale is None else scale) / factor
            errors = replace(errors, scale=scale,
                             variance=None if errors.variance is None else errors.variance / factor**2,
                             extra_variance=None if errors.extra_variance is None else errors.extra_variance / factor**2)
    threshold, source = minimum_exit(geometry, corrections.orientation_min_exit_deg)
    nominal = sin_exit >= math.sin(math.radians(min(90.0, threshold)))
    found, sectors = _background(q[nominal], chi[nominal], signal[nominal], errors.subset(nominal), low, high, step,
                                 halos)
    background, method, error = found.value, found.source, found.sigma
    excess = ring_excess(q[nominal], np.abs(chi[nominal]), signal[nominal], errors.subset(nominal), low, high)
    centre = float(found.centre) if np.isfinite(found.centre) else None
    profiles = {}
    ring = (q >= low) & (q <= high) & (np.abs(chi) <= 90)
    # A bin whose pixels sample only part of the window (beside a module gap, the missing wedge or the exit-angle cut)
    # holds the baseline's mean over those q, not b: each pixel of the window gives up B(q) − b, its counting variance
    # still that of its counts.
    flat, flat_errors = signal, errors
    if found.baseline is not None and errors.model != "scatter":
        under = found.baseline(q[ring])  # (inside the window, where the fit over three window widths holds it)
        departure = np.zeros_like(signal, dtype=float)
        departure[ring] = under - background
        if np.all(np.isfinite(under)) and (background <= 0 or np.all(under >= 0)):
            variance = errors.variance
            if variance is None and errors.model == "poisson":
                variance = signal * (1.0 if errors.scale is None else errors.scale)
            flat = signal - departure
            flat_errors = replace(errors, variance=variance)
    around = chi_background(q[nominal], chi[nominal], signal[nominal], errors.subset(nominal), low, high,
                            background=background, centre=centre, fwhm=found.fwhm, ring_chi=chi[ring & nominal],
                            step=step, eta=found.eta if found.source in RING_FITS else None,
                            anchor_chi=sectors.sector_chi, anchor_weights=sectors.sector_weights)
    varying = around if around.active else None
    propagated = errors.scale is not None or errors.extra_variance is not None
    error_model = {"sigma": "sigma_frame", "scatter": "pixel_scatter",
                   "poisson": "scaled_poisson" if propagated else "poisson"}[errors.model]
    shadow = None
    # (the line fitted to I(q) under the window: how each bin's pixels sample the ring across it, ring_sampling)
    radial = (float(found.centre), float(found.fwhm))

    def sampled(chosen, azimuth, means, sigma):
        if not corrections.orientation_radial_sampling:
            return means, sigma, None
        factor = radial_sampling(q[chosen], chi[chosen], *radial, low, high, azimuth, eta=found.eta)
        level = background if varying is None else varying.at(azimuth)
        return (*resampled(means, sigma, level, factor), sampling_record(factor))

    for multiplier in (0.5, 1.0, 2.0):
        limit = multiplier * threshold
        selected = ring & (sin_exit >= math.sin(math.radians(min(90.0, limit)))) & (limit <= 90.0)
        acc = BinnedMean.linear(-90.0, 90.0, 180)
        acc.add(chi[selected], flat[selected], errors=flat_errors.subset(selected))
        azimuth, means, sigma, pixels = acc.result(counts=flat_errors)
        means, sigma, sampling = sampled(selected, azimuth, means, sigma)
        min_qz = float(refracted_qz(math.sin(math.radians(min(90.0, limit))), math.sin(geometry.incidence_rad),
                                    geometry.critical_rad, geometry.wavevector_inv_angstrom))
        # At the outer edge of the q window, cos χ = qz / q gives the largest accessible |χ|.
        horizon_chi = math.degrees(math.acos(np.clip(min_qz / high, 0., 1.))) if high > 0 else None
        if film_index is not None:
            parallel = math.sqrt(max(0., high**2 - min_qz**2))
            min_qz = float(internal_qz(geometry, math.sin(math.radians(min(90., limit))), *film_index))
            horizon_chi = math.degrees(math.atan2(parallel, min_qz))
        levels = background if varying is None else varying.at(azimuth)
        *_, shadowed, horizon = fold_ring(azimuth, means, sigma, levels, horizon_chi_deg=horizon_chi,
                                          level=background)
        if multiplier == 1.0:
            shadow = shadowed
        region = {"q_window": (low, high), "min_exit_deg": limit, "exit_angle_source": source,
                  "min_qz": min_qz, "horizon_chi_deg": horizon_chi, "horizon_excluded_deg": horizon,
                  "horizon_fraction": HORIZON_FRACTION,
                  "polarization": polar, "polarization_source": polar_source if polar is not None else "",
                  "polarization_line": polar_line, "tilt_solid_angle": tilt_solid_angle,
                  "lorentz": False, "mirror_fill": False, "background": background,
                  "background_source": method, "background_sigma": error, "error_model": error_model,
                  "background_halo": None if found.halo is None else found.halo.record(),
                  "background_chi": around.record(), "ring_excess": excess, "ring_centre_q": centre,
                  "radial_sampling": sampling}
        region["pole_angle_coordinate"] = "inside film" if film_index is not None else "active q map"
        profiles[multiplier] = Curve("azimuthal", f"I(χ), q = {low:.3f}–{high:.3f} Å⁻¹",
                                     azimuth, means, sigma, pixels, "χ (°)", region=region)
    selected = ring & nominal
    if film_index is None and not film_absorption_on(corrections):
        # A changing background is taken at the centre of each pixel's 1° bin, so a bin's mean of it is its level.
        pixel_background = background if varying is None else varying.at(np.floor(np.clip(chi, -90, 89.999)) + 0.5)
        profiles[THICK_FILM] = _thick_film(profiles[1.0], shadow, chi, flat, flat_errors, pixel_background, sin_exit,
                                           math.sin(geometry.incidence_rad), selected, sampled)
    indices = np.ravel_multi_index((row[selected], column[selected]), image.shape)
    return profiles, indices, sin_exit[selected], chi[selected]


def _thick_film(nominal, shadow, chi, signal, errors, background, sin_exit, sin_in, selected, sampled):
    """The nominal I(χ) with the thick-film absorption 2 / (1 + sin αi / sin αf) divided out of the net intensity of
    every pixel with αf ≥ αi; |χ| bins shadowed in the nominal ring stay unmeasured. ``None`` at αi = 0.
    ``background``: b, or b at each pixel; ``sampled`` corrects the bins for their pixels' radial sampling."""
    if sin_in <= 0.0:
        return None
    usable = selected & (sin_exit >= sin_in)
    factor = np.ones_like(sin_exit)
    factor[usable] = 2.0 / (1.0 + sin_in / sin_exit[usable])
    values = background + (signal - background) / factor
    if errors.model != "scatter":
        variance = errors.variance
        if variance is None and errors.model == "poisson":
            variance = signal * (1.0 if errors.scale is None else errors.scale)
        errors = replace(errors, scale=None if errors.scale is None else errors.scale / factor,
                         variance=None if variance is None else variance / factor**2,
                         extra_variance=None if errors.extra_variance is None else errors.extra_variance / factor**2)
    acc = BinnedMean.linear(-90.0, 90.0, 180)
    acc.add(chi[usable], values[usable], errors=errors.subset(usable))
    azimuth, means, sigma, pixels = acc.result(counts=errors)
    means, sigma, _ = sampled(usable, azimuth, means, sigma)
    if shadow is not None and np.any(shadow):
        folded = np.clip(np.floor(np.abs(azimuth)), 0, 89).astype(int)
        dark = shadow[folded]
        means, sigma, pixels = (np.where(dark, np.nan, means), np.where(dark, np.nan, sigma),
                                np.where(dark, 0, pixels))
    region = dict(nominal.region, film_absorption="thick-film limit, 2 / (1 + sin αi / sin αf), αf ≥ αi")
    return Curve("azimuthal", nominal.title, azimuth, means, sigma, pixels, "χ (°)", region=region)
