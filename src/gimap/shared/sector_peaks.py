"""Peaks that the in-plane or out-of-plane sector curve shows and the full-ring I(q) does not resolve (Physics and
Methods 7.3, *Peaks seen only in a sector*).

A reflection that lies in one direction of a textured film (the π–π stacking of an edge-on polymer, in the plane) is
diluted in the average over the whole ring, and on a broad halo it can leave there no more than a shoulder that the
peak search fits as the halo or as a narrow bump beside it. On the sector curve it stands out. Such a peak is added
to the peaks of the frame, with its q, FWHM and size from the sector curve it was found on."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

SECTOR_PEAK_SNR = 5.0
"""A sector peak is added only when it stands this many standard errors above its background: a weak peak (3–5σ) on
one of two extra curves searched is too often noise."""

SECTOR_PEAK_CAP = 4
"""At most this many peaks are added from each sector curve, the most significant: more are a sign that the curves
differ in their background, not in their peaks."""

NOT_ADDED = ("weak", "spike", "step_edges", "broad", "fit_failed", "at_edge", "resolution_limited")
"""Flags that keep a sector peak out: noise, an artefact, a halo, a peak whose shape was not fitted, one cut off at
the end of the data or narrower than a bin."""

SAME_WIDTH = 3.0
"""Two fits are of one peak only when their widths are within this factor of each other (as in the peak search: a
sharp reflection on a halo is another peak, however close)."""

SAME_PLACE = 0.75
"""Two fits are of one peak when their centres lie within this fraction of the sum of their FWHM (or three standard
errors of the difference, when larger): refraction moves a ring by up to a few hundredths of an Å⁻¹ between the
in-plane and the out-of-plane sector when the film's critical angle is not set."""

SPECULAR_REACH = 2.0
"""An out-of-plane sector peak below the specular q = 4π sin αi / λ, or within this many of its FWHM (at least
0.01 Å⁻¹) above it, is the reflected beam or the Yoneda band on the specular rod, which the out-of-plane sector
(|χ| ≤ its half width) holds, not a reflection of the film."""

REFRACTION_ANGLE = 0.2
"""The incidence angle (°) taken for the refraction allowance when αi is not known: refraction of the incident beam
moves a ring along q_z, and so between the out-of-plane sector and the rest of the ring, by up to k sin αi (about
0.02 Å⁻¹ at 0.2° and 1 Å)."""

SECTOR_NAMES = {"in_plane": "in-plane", "out_of_plane": "out-of-plane"}


@dataclass(frozen=True)
class Feature:
    """A maximum of the full-ring curve that was not fitted (a candidate beyond the cap of the search)."""

    q: float
    fwhm: float
    q_err: float = math.nan


@dataclass(frozen=True)
class SectorPeak:
    """A peak of a sector curve that the full-ring I(q) does not resolve."""

    curve: str
    """The sector curve it was fitted on (``in_plane`` or ``out_of_plane``)."""
    peak: object
    """Its ``Peak`` on that curve."""
    also_in: tuple[str, ...] = ()
    """The other sector curve, when the same peak stands out there too (less significantly)."""

    @property
    def seen_in(self) -> tuple[str, ...]:
        return (self.curve, *self.also_in)


def same_peak(first, second, allowance: float = 0.0) -> bool:
    """Whether two fitted peaks (``Peak``) are one peak seen on two curves (``SAME_PLACE``, ``SAME_WIDTH``); with
    ``allowance`` (Å⁻¹, ``refraction_allowance``) for a pair that refraction can move apart."""
    wide, narrow = max(first.fwhm, second.fwhm), min(first.fwhm, second.fwhm)
    if not (narrow > 0) or wide > SAME_WIDTH * narrow:
        return False
    errors = [value for value in (first.q_err, second.q_err) if math.isfinite(value)]
    reach = max(SAME_PLACE * (first.fwhm + second.fwhm), 3.0 * math.hypot(*errors) if errors else 0.0, allowance)
    return abs(first.q - second.q) <= reach


def refraction_allowance(incidence_deg, wavelength_a) -> float:
    """k sin αi (Å⁻¹), with αi = ``REFRACTION_ANGLE`` when it is not known; 0 without a wavelength."""
    try:
        wavelength = float(wavelength_a)
    except (TypeError, ValueError):
        return 0.0
    try:
        alpha = float(incidence_deg)
    except (TypeError, ValueError):
        alpha = math.nan
    if not (wavelength > 0):
        return 0.0
    alpha = alpha if alpha > 0 else REFRACTION_ANGLE
    return 2.0 * math.pi * math.sin(math.radians(alpha)) / wavelength


def addable(peak) -> bool:
    """Whether a sector peak is significant and clean enough to be added (``SECTOR_PEAK_SNR``, ``NOT_ADDED``)."""
    return (math.isfinite(peak.q) and peak.q > 0 and peak.fwhm > 0 and peak.snr >= SECTOR_PEAK_SNR
            and not set(peak.flags) & set(NOT_ADDED))


def specular_q(incidence_deg, wavelength_a) -> Optional[float]:
    """q = 4π sin αi / λ (Å⁻¹) of the specular reflection, or ``None`` without a positive αi and λ."""
    try:
        alpha, wavelength = float(incidence_deg), float(wavelength_a)
    except (TypeError, ValueError):
        return None
    if not (alpha > 0 and wavelength > 0):
        return None
    return 4.0 * math.pi * math.sin(math.radians(alpha)) / wavelength


def on_specular(curve: str, peak, specular: Optional[float]) -> bool:
    """Whether a peak of the out-of-plane sector lies below the specular q or at it (``SPECULAR_REACH``)."""
    return (curve == "out_of_plane" and specular is not None
            and peak.q - specular <= max(SPECULAR_REACH * peak.fwhm, 0.01))


def sector_only_peaks(radial_peaks, sectors: dict, specular: Optional[float] = None,
                      unfitted=(), allowance: float = 0.0) -> tuple[SectorPeak, ...]:
    """The peaks of the sector searches (``{curve: PeakSearch}``) that are ``addable``, are not the reflected beam
    (``on_specular``, with ``specular`` from ``specular_q``) and are not ``same_peak`` as any peak of the full-ring
    search nor as any of its candidates beyond the cap (``unfitted``, ``PeakSearch.unfitted``: the full ring shows
    those, the cap left them out), at most ``SECTOR_PEAK_CAP`` per sector, the most significant first; one peak found
    on both sectors is kept once, from the sector where it stands out more. A peak of the out-of-plane sector is
    matched with ``allowance`` (``refraction_allowance``). Sorted by q."""
    radial_peaks = [*radial_peaks, *(Feature(q, fwhm) for q, fwhm in unfitted)]
    candidates = []
    for curve, search in sectors.items():
        if search is None:
            continue
        moved = allowance if curve == "out_of_plane" else 0.0
        own = [peak for peak in search.peaks if addable(peak) and not on_specular(curve, peak, specular)
               and not any(same_peak(peak, other, moved) for other in radial_peaks)]
        candidates += [(curve, peak) for peak in sorted(own, key=lambda peak: -peak.snr)[:SECTOR_PEAK_CAP]]
    kept: list[SectorPeak] = []
    for curve, peak in sorted(candidates, key=lambda item: -item[1].snr):
        index = next((number for number, item in enumerate(kept) if same_peak(item.peak, peak, allowance)), None)
        if index is None:
            kept.append(SectorPeak(curve, peak))
        elif curve not in kept[index].seen_in:
            kept[index] = SectorPeak(kept[index].curve, kept[index].peak, (*kept[index].also_in, curve))
    return tuple(sorted(kept, key=lambda item: item.peak.q))
