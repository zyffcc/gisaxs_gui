"""Use case: the pole figure of the ring in Analyze's I(χ) window and the fit of its orientation distribution.

The ring is the I(χ) window of the frame (the purple band over I(q); ``set_chi_window``). The background under it is
the one given or the baseline of a Gaussian or pseudo-Voigt line fitted to radial pixel means with the orientation
corrections and exit-angle threshold: straight, or quadratic where that fits better (``domain/ring_background.py``).
The flank mean is the fallback. Profiles and fit errors are defined in
``domain/crystal/pole_figure.py``; the sensitivity to the threshold, baseline and wedge is in ``pole_systematics.py``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from ....shared.orientation_notes import (NO_EXCESS, NO_RING, NO_RING_BELOW, NO_RING_GIVEN, RING_STANDS,
                                          crystallinity_text, given_share_ranges, measured_f_text,
                                          orientation_notes)
from ..domain.crystal import GAUSSIAN, MAIER_SAUPE, MODELS, PoleFit, fit_pole_figure, fold_profile
from ..domain.crystal.pole_figure import CHI_MAX, automatic_direction, crystallinity, over_band
from ..domain.crystal.pole_systematics import orientation_systematics
from ..domain.crystal.pole_two_directions import TwoDirections, fit_two_directions
from ..domain.giwaxs import q_from_two_theta
from ..domain.ring_background import (BACKGROUND_FLANKS, BACKGROUND_FLANKS_CURVED, BACKGROUND_FLANKS_LINE,
                                      BACKGROUND_NONE, RING_FITS)
from ..domain.ring_background import SECTOR_DEG, local_background
from ....shared.ring_sectors import ChiBackground
from .models import FrameAnalysis

FOLD_EDGE_DEG = 1.0
"""A free direction that ends this close to 0° or 90° is fixed there and fitted again (the fold makes its error
undefined: the profile does not change to first order when the direction moves off a fold)."""
BACKGROUND_GIVEN = "given"
"""A ring stands above the background of its frame when its measured rDoC is more than this many times its
statistical error and the mean pixel of the window stands this many standard errors above the bands beside it in q,
over all χ or in one sector of |χ| (``ring_background.ring_excess``); otherwise the measured f and the pole fit are
not determined and rDoC is kept (Physics and Methods 7.7, 11.19)."""
BACKGROUND_SOURCES = (*RING_FITS, BACKGROUND_FLANKS, BACKGROUND_FLANKS_LINE, BACKGROUND_FLANKS_CURVED,
                      BACKGROUND_NONE, BACKGROUND_GIVEN)


@dataclass(frozen=True)
class PoleFigure:
    fit: PoleFit
    window: tuple[float, float]
    background: float
    background_source: str
    lorentz: bool
    chi0_request: Optional[float]
    chi_max: float = CHI_MAX
    min_exit_deg: Optional[float] = None
    exit_angle_source: str = ""
    polarization: Optional[float] = None
    background_sigma: Optional[float] = None
    systematics: dict = field(default_factory=dict)
    polarization_source: str = ""
    polarization_line: Optional[str] = None
    tilt_solid_angle: bool = False
    ring_excess: Optional[dict] = None
    """How far the window stands above I(q) beside it (``ring_background.ring_excess``; ``None`` when not measured)."""
    ring_centre_q: Optional[float] = None
    """The q (Å⁻¹) of the Gaussian fitted to I(q) for the background, when there is one."""
    background_chi: Optional[dict] = None
    """The sector levels of a background that changes around the ring (``ring_side_bands``), when subtracted."""
    herman_constant_background: Optional[float] = None
    """The measured f with b constant in χ instead, when the background changes around the ring."""
    two_directions: Optional[TwoDirections] = None
    """The ring read as crystallites along the film normal, in the plane and random (``pole_two_directions``)."""
    direction_from_bins: bool = False
    """χ0 was chosen from the strongest measured bins (``AUTO_DIRECTION``); ``chi0_request`` holds the choice."""

    @property
    def background_range(self) -> Optional[tuple[float, float]]:
        """The lowest and highest sector level of a background that changes around the ring."""
        values = (self.background_chi or {}).get("values")
        return (min(values), max(values)) if values else None

    @property
    def ring_note(self) -> Optional[str]:
        """Why the measured f is not determined (no ring above the background: ``ring_stands``), or ``None``."""
        crystallinity = self.relative_crystallinity or {}
        if crystallinity.get("measured") is None:  # no rDoC (no pole fit): the I(q) beside the ring alone can say
            excess = self.ring_excess
            return NO_EXCESS.format(sector=f"{SECTOR_DEG:g}") if excess and not _finite(
                excess.get("sigmas")) > RING_STANDS else None
        note = ring_stands(crystallinity.get("measured"), crystallinity.get("measured_err"), self.ring_excess)
        given = note in (NO_RING, NO_RING_BELOW) and self.background_source == BACKGROUND_GIVEN
        return NO_RING_GIVEN if given else note

    @property
    def q_center(self) -> float:
        return 0.5 * (self.window[0] + self.window[1])

    @property
    def relative_crystallinity(self) -> Optional[dict]:
        """rDoC integrated over the ring's q band (Physics and Methods 7.13), the unmeasured χ filled by the model that
        describes the ring: two directions when they are found, else one."""
        fit, two = self.fit, self.two_directions
        record = fit.relative_crystallinity
        if two is not None and two.found and fit.profile is not None:
            record = crystallinity(fit.profile, fit.measured_bins, fit.chi_max, (two.curve_chi, two.curve_value))
        return over_band(record, abs(self.window[1] - self.window[0]))

    def record(self) -> dict:
        return {
            **self.fit.record(),
            "ring": {"q_window": list(self.window), "q": self.q_center},
            "relative_crystallinity": self.relative_crystallinity,
            "background": {"value": self.background, "source": self.background_source, "sigma": self.background_sigma,
                           "around_ring": self.background_chi,
                           "herman_measured_constant": self.herman_constant_background},
            "min_exit_deg": self.min_exit_deg, "exit_angle_source": self.exit_angle_source,
            "polarization": self.polarization, "polarization_source": self.polarization_source,
            "polarization_line": self.polarization_line, "tilt_solid_angle": self.tilt_solid_angle,
            "systematics": self.systematics,
            "ring_excess": self.ring_excess, "ring_centre_q": self.ring_centre_q, "ring_not_determined": self.ring_note,
            "lorentz_corrected_input": self.lorentz,
            "direction_requested_deg": self.chi0_request, "fitted_up_to_chi_deg": self.chi_max,
            "two_directions": None if self.two_directions is None else self.two_directions.record(),
        }


def _radial_in_q(analysis: FrameAnalysis):
    curve = analysis.reduction.curve("radial") if analysis.reduction is not None else None
    if curve is None or curve.is_empty:
        return None
    x = np.asarray(curve.x, dtype=float)
    if str(curve.x_label).startswith("2θ") and analysis.geometry is not None:
        x = q_from_two_theta(x, analysis.geometry.wavelength_angstrom)
    return x, np.asarray(curve.intensity, dtype=float), np.asarray(curve.sigma, dtype=float)


def ring_background(analysis: FrameAnalysis, window: tuple[float, float]) -> tuple[float, str]:
    """The background under the ring of ``window`` from I(q) (see the module docstring)."""
    curve = analysis.reduction.curve("azimuthal") if analysis.reduction is not None else None
    region = curve.region if curve is not None else {}
    if "background" in region and tuple(sorted(window)) == tuple(region["q_window"]):
        return region["background"], region["background_source"]
    if getattr(analysis.corrections, "lorentz", False):
        raise ValueError("Select the ring again to measure its background before the Lorentz correction.")
    radial = _radial_in_q(analysis)
    if radial is None:
        return 0.0, BACKGROUND_NONE
    x, y, sigma = radial
    found = local_background(x, y, sigma, *sorted(float(value) for value in window),
                             halos=getattr(getattr(analysis, "reduction", None), "halos", ()))
    return found.value, found.source


def _finite(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def ring_stands(rdoc, rdoc_err, excess: Optional[dict]) -> Optional[str]:
    """``None`` when the ring stands above the background of its frame (``RING_STANDS``), else the note that says
    why f is not determined. Without a measured excess (an older reduction) rDoC alone decides."""
    rdoc, rdoc_err = _finite(rdoc), _finite(rdoc_err)
    if not (math.isfinite(rdoc) and math.isfinite(rdoc_err) and rdoc_err >= 0.0 and rdoc > RING_STANDS * rdoc_err
            and rdoc > 0.0):
        below = math.isfinite(rdoc) and math.isfinite(rdoc_err) and rdoc_err > 0.0 and rdoc < -RING_STANDS * rdoc_err
        return NO_RING_BELOW if below else NO_RING
    if excess and not _finite(excess.get("sigmas")) > RING_STANDS:
        return NO_EXCESS.format(sector=f"{SECTOR_DEG:g}")
    return None


AUTO_DIRECTION = "from the strongest bins"
"""``chi0_deg`` of ``pole_figure`` that chooses the direction from the ring's strongest measured bins."""


def pole_figure(analysis: Optional[FrameAnalysis], *, model: str = GAUSSIAN, chi0_deg: Optional[float] | str = 0.0,
                background: Optional[float] = None, fraction_iso: Optional[float] = None,
                chi_max: float = CHI_MAX) -> PoleFigure:
    """The pole figure of the I(χ) ring of ``analysis`` and its fit (ValueError without a GIWAXS ring)."""
    if analysis is None or analysis.reduction is None:
        raise ValueError("Open a GIWAXS frame with a geometry first.")
    curve = analysis.reduction.curve("azimuthal")
    window = analysis.reduction.markers.get("chi_q_window")
    if curve is None or curve.is_empty or window is None:
        raise ValueError("No ring is selected for I(χ): drag the purple band over I(q) onto a ring.")
    window = tuple(sorted(float(value) for value in window))
    settings = curve.region
    background_sigma = varying = None
    if background is None:
        if "background" in settings:
            value, source = settings["background"], settings["background_source"]
            background_sigma = settings["background_sigma"]
            varying = ChiBackground.from_record(settings.get("background_chi"))
        else:
            value, source = ring_background(analysis, window)
    else:
        value, source = float(background), BACKGROUND_GIVEN
    if varying is None:
        profile = fold_profile(curve.x, curve.intensity, curve.sigma, value,
                               horizon_chi_deg=settings.get("horizon_chi_deg"))
        constant = None
    else:
        profile = fold_profile(curve.x, curve.intensity, curve.sigma, varying.at(curve.x),
                               horizon_chi_deg=settings.get("horizon_chi_deg"), modes=varying.modes(curve.x),
                               level=value)
        constant = fold_profile(curve.x, curve.intensity, curve.sigma, value,
                                horizon_chi_deg=settings.get("horizon_chi_deg"))
        constant = replace(constant, measured=constant.measured & (constant.chi <= chi_max)).herman_measured()
    if background_sigma is not None:
        profile = replace(profile, background_sigma=float(background_sigma))
    automatic = chi0_deg == AUTO_DIRECTION
    if automatic:
        chi0_deg = automatic_direction(profile)
    fit = fit_pole_figure(profile, model, chi0_deg=chi0_deg, fraction_iso=fraction_iso, chi_max=chi_max)
    if fit.ok and chi0_deg is None:
        direction = fit.values.get("chi0_deg", 45.0)
        for edge in (0.0, 90.0):
            if abs(direction - edge) < FOLD_EDGE_DEG:
                refit = fit_pole_figure(profile, model, chi0_deg=edge, fraction_iso=fraction_iso, chi_max=chi_max)
                if refit.ok:
                    note = f"the direction fitted at the fold ({edge:g}°) was fixed there"
                    fit = replace(refit, message="; ".join(m for m in (refit.message, note) if m))
    two = fit_two_directions(profile, fit, chi_max=chi_max) if fit.ok else None
    variants = getattr(analysis.reduction, "orientation_profiles", {}) or {1.0: curve}
    profiles = {multiplier: (item.x, item.intensity, item.sigma) for multiplier, item in variants.items()}
    horizons = {multiplier: item.region.get("horizon_chi_deg") for multiplier, item in variants.items()}
    fill = two if two is not None and two.found else None
    systematic = orientation_systematics(profiles, value, background_sigma=background_sigma, nominal_fit=fit,
                                         chi_max=chi_max, horizon_angles=horizons, varying=varying, fill_fit=fill)
    if two is not None:  # (every report reads f with its systematics: the mixture of two directions goes with them)
        systematic["two_directions"] = two_directions_summary(
            two, given_share_ranges(systematic), systematic.get("share_refits"), systematic.get("share_refits_failed"))
    return PoleFigure(fit, window, value, source, False, chi0_deg, float(chi_max),
                      settings.get("min_exit_deg"), settings.get("exit_angle_source", ""),
                      settings.get("polarization"), background_sigma, systematic,
                      polarization_source=settings.get("polarization_source", ""),
                      polarization_line=settings.get("polarization_line"),
                      tilt_solid_angle=bool(settings.get("tilt_solid_angle")),
                      ring_excess=settings.get("ring_excess"), ring_centre_q=settings.get("ring_centre_q"),
                      background_chi=None if varying is None else varying.record(),
                      herman_constant_background=constant, two_directions=two, direction_from_bins=automatic)


def two_directions_summary(two: TwoDirections, ranges: Optional[dict] = None, refits: Optional[int] = None,
                           refits_failed: Optional[int] = None) -> dict:
    """What a report says of a ring with two directions: the three shares and f with their 1σ, and whether found;
    ``ranges``: the shares given as their range over the selections of the systematic range
    (``orientation_notes.given_share_ranges``); ``refits`` and ``refits_failed``: how many of those selections were
    refitted, and how many did not fit."""
    names = ("along_normal", "in_plane", "random", "herman", "fwhm_normal", "fwhm_plane")
    return {"found": two.found, **{name: two.values.get(name) for name in names},
            **{f"{name}_err": two.errors.get(name) for name in names}, "bic_gain": two.bic_gain,
            "reduced_chi2": two.chi2_red, "reasons": list(two.reasons),
            **{f"{name}_range": (ranges or {}).get(name) for name in ("along_normal", "in_plane", "random")},
            "refits": refits, "refits_failed": refits_failed}


def pole_figure_csv(result: PoleFigure, header: Optional[dict] = None) -> str:
    """The folded profile and the fitted curve as a table; the source, settings and fit in ``#`` lines."""
    fit, profile = result.fit, result.fit.profile
    lines = ["# GIMaP pole figure (N proportional to background-subtracted pixel mean times sin(chi))"]
    for key, value in (header or {}).items():
        lines.append(f"# {key}: {value}")
    lines.append("# pole figure: " + json.dumps(_plain(result.record()), ensure_ascii=False, sort_keys=True))
    measured, sigma, _ = fit.measured_moment
    if result.ring_note:
        lines.append("# pole figure summary: " + result.ring_note)
    elif measured is not None:
        summary = measured_f_text(measured, sigma, result.systematics.get("range"), isotropic=fit.herman_isotropic)
        lines.append("# pole figure summary: measured f = " + summary)
        lines.extend("# " + note for note in orientation_notes(result.systematics, result.systematics))
    crystallinity = crystallinity_text(result.relative_crystallinity)
    if crystallinity:
        lines.append("# " + crystallinity)
    varies = profile is not None and profile.background_bins is not None
    # With a background that changes around the ring, the b subtracted in each |χ| bin is the last column.
    lines.append("# columns: chi_deg  N  sigma  measured  model" + ("  background" if varies else ""))
    if profile is None:
        return "\n".join(lines) + "\n"
    model = np.interp(profile.chi, fit.curve_chi, fit.curve_value) if fit.ok and fit.curve_chi.size else \
        np.full(profile.chi.shape, np.nan)
    levels = profile.background_bins if varies else np.full(profile.chi.shape, np.nan)
    for chi, value, sigma, measured, fitted, level in zip(profile.chi, profile.value, profile.sigma, profile.measured,
                                                          model, levels):
        line = f"{chi:.2f}  {_number(value)}  {_number(sigma)}  {int(bool(measured))}  {_number(fitted)}"
        lines.append(line + (f"  {_number(level)}" if varies else ""))
    return "\n".join(lines) + "\n"


def _number(value) -> str:
    return "nan" if value is None or not np.isfinite(value) else f"{float(value):.10g}"


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return None if not math.isfinite(float(value)) else float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


__all__ = ["AUTO_DIRECTION", "CHI_MAX", "GAUSSIAN", "MAIER_SAUPE", "MODELS", "PoleFigure", "pole_figure",
           "pole_figure_csv", "ring_background", "two_directions_summary"]
