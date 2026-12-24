"""Peaks in a window of one I(q) curve, with or without an amorphous halo: the use case behind Curves ▸ Fit Peaks
in Window… and the batch fit of the same setup.

The fit is ``domain.peak_window.fit_window``. This adds d = 2π/q, the Scherrer size of every resolved peak
(``shared/crystallite_size``: a lower bound while the instrument's width is not given), the curves of the frame
that can be fitted, and the record that a saved fit writes. The starting peaks are found in ``peak_window_seeds``,
the saved table is written by ``peak_window_table`` and the rows of a batch by ``peak_window_batch``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.gimap.shared.crystallite_size import DEFAULT_SHAPE_FACTOR, Footprint
from src.gimap.shared.material_optics import substrate_reflection
from src.gimap.shared.refraction_notes import assumed_critical, near_sample_plane, refraction_matters, refraction_shift
from src.gimap.shared.version import SOFTWARE

from ..domain import GISAXS, GIWAXS, q_from_two_theta
from ....shared.mesophase import ATOMIC, FEW_MAXIMA, Structure, structure
from ..domain.peak_fit import PSEUDO_VOIGT
from ..domain.peak_window import (
    AS_WIDE,
    AT_EDGE,
    HALO_GAUSSIAN,
    HALO_NONE,
    HALO_REFERENCE,
    NO_CRYSTALLINE_PEAK,
    NOT_SIGNIFICANT,
    UNRESOLVED_NOTE,
    WindowFit,
    fit_window,
    not_determined,
)
from ..domain.peak_window_sectors import SectorTexture
from .models import FrameAnalysis
from .peak_window_orders import orders_record
from .peak_window_texture import texture_of
from .peak_window_footprint import (
    ACROSS_MAX_DEG,
    ACROSS_SIZE,
    SLOPE,
    SLOPE_SHARE,
    ring_slope,
    FOOTPRINT_NOT_REMOVED,
    across_angle,
    SENSITIVITY,
    TOO_WIDE,
    footprint_fits,
    footprint_kernel,
    footprint_record,
    peak_size,
)
from .peak_window_calibration import calibration_lines, calibration_of, calibration_record
from .peak_window_narrow import narrow_check, with_narrow_check
from .peak_window_provenance import cut_of, window_source
from ....shared.mesophase_text import IN_PLANE
from .standard_curves import read_standard_curve

HALO_MIN_FWHM = 0.25
"""Å⁻¹: the narrowest Gaussian halo (an amorphous halo of a polymer or a glass is about 0.3–0.6 Å⁻¹ wide)."""
HALO_WORDS = {HALO_NONE: "none", HALO_GAUSSIAN: "broad Gaussian", HALO_REFERENCE: "measured amorphous curve, scaled"}
SHAPE_WORDS = {"gaussian": "Gaussian", "lorentzian": "Lorentzian", "pseudo_voigt": "pseudo-Voigt"}
NO_CURVES = "This frame has no I(q) curve to fit."
SATURATED_PEAK = ("{n} saturated pixels lie under it: its height and area are too small and its FWHM too wide (L too "
                  "small); measure it with a shorter exposure or an attenuator")
XC_SATURATED = "Xc too small: the top of a peak is saturated"
XC_SUBSTRATE = ("The halo includes the scattering of an amorphous substrate (glass, SiO₂) unless a frame of the bare "
                "substrate was subtracted (Mask & corrections ▸ Background): then Xc is not the film's alone.")
"""Said with an Xc of a frame at grazing incidence with no background frame subtracted."""
XC_MEANING = ("1D and not corrected for orientation; the ± is statistical, and the window, the halo's shape and the "
              "texture move Xc too: compare only curves measured, cut and fitted alike")


@dataclass(frozen=True)
class AmorphousCurve:
    """A measured amorphous curve (the halo's shape): q in Å⁻¹, its intensity, and where it comes from."""

    q: np.ndarray
    intensity: np.ndarray
    source: str


def read_amorphous_curve(path: Path) -> AmorphousCurve:
    """q (Å⁻¹) and I of a two- to four-column text file, as GIMaP's own I(q) tables are written."""
    q, intensity, _sigma = read_standard_curve(Path(path), "1/A")
    return AmorphousCurve(np.asarray(q, dtype=float), np.asarray(intensity, dtype=float), str(path))


@dataclass(frozen=True)
class WindowCurve:
    """One I(q) curve of a frame, q in Å⁻¹."""

    key: str
    title: str
    q: np.ndarray
    intensity: np.ndarray
    sigma: Optional[np.ndarray]
    source: str
    """The frame (file, frame number) the curve comes from."""
    wavelength: float = math.nan
    """Å; with ``distance_mm`` and ``incidence_deg``: the frame's geometry, for the footprint."""
    distance_mm: float = math.nan
    incidence_deg: float = math.nan
    lateral: bool = False
    """A GISAXS cut along qy: in-plane spacings; no halo, no footprint, L the lateral coherence length."""
    small_angle: bool = False
    """From a GISAXS frame: its lengths 2π/q are given in nm (``length_unit``), those of the other frames as d in Å."""
    grazing: bool = False
    """From a frame at grazing incidence (GISAXS, GIWAXS): the beam footprint widens its peaks."""
    along_normal: bool = False
    """A GIWAXS curve that can hold peaks along the surface normal (the full ring, the out-of-plane sector, a region
    not confined near the sample plane): refraction in the film moves their q_z."""
    critical_angle_deg: float = 0.0
    """The film's critical angle the q_z of the curve is corrected with (0: the q_z in vacuum)."""
    sector: bool = False
    """A χ sector or region (not the full ring): a reflection matched by |q| may lie in another direction."""
    background_subtracted: bool = False
    """A background frame (the bare substrate, an empty cell) was subtracted from the frame."""
    axis: str = ""
    """``qz`` or ``qpar``: a cut of a GIWAXS q box along q_z or q∥, whose x is that component of q, not |q| (empty: x
    is |q|, or q_y with ``lateral``)."""
    box: Optional[dict] = None
    """The q box a curve is cut from, ``{"q_parallel": (low, high), "qz": (low, high)}`` in Å⁻¹, else ``None``."""
    cut: Optional[dict] = None
    """Where a region or sector was cut (``peak_window_provenance.cut_of``: q, χ, both sides folded), else ``None``."""
    calibration: dict = field(default_factory=dict)
    """The line check of the fitted calibration the frame's geometry is (``peak_window_calibration.calibration_of``);
    empty without one."""

    @property
    def full_ring(self) -> bool:
        """The azimuthal average of a whole ring (a transmission frame's I(q)), on which an error of the beam centre
        cancels to first order as on the standard's rings."""
        return self.key == "radial" and not (self.grazing or self.lateral or self.sector or self.box is not None)


BOX_AXES = {"box_qz": "qz", "box_qpar": "qpar"}
"""The q-box cuts whose x is a component of q (``WindowCurve.axis``)."""
AXIS_NAMES = {"qz": "qz", "qpar": "q∥"}
AXIS_ASCII = {"qz": "qz", "qpar": "qpar"}
SPACING_IS = ("2π/|{axis}|: the spacing of the reflecting planes measured along {axis}, not their spacing "
              "d = 2π/|q| (q box I(q) gives |q|)")
L_ALONG = "L (nm): the coherence length 2πK/FWHM along {axis}"
ACROSS_NOTE = ("the cut runs up to {angle}° from |q| in this window: if a peak is the arc of a ring, 2π/|{axis}| is "
               "not its d but d/cos χ (qz) or d/sin χ (q∥), χ its angle from the surface normal, and its width "
               "along {axis} is not a crystallite size, so L is not given; q box I(q) gives d and L along |q|")
ACROSS_SIZE_START = ACROSS_SIZE.split("{")[0]
BOX_CURVE = "q box: q∥ = {par_low} to {par_high} 1/A, qz = {z_low} to {z_high} 1/A"
SPLIT_WEIGHT = 0.01
"""The share of the beam in the film the substrate reflects from which a cut along q_z says each peak can be two."""
SPLIT_ALONG_QZ = ("The substrate reflects about {weight} % of the beam in the film at αi = {angle}° (silicon or glass; "
                  "more for heavier elements): each reflection can give a second peak up to 2 k_z,i = {shift} Å⁻¹ "
                  "higher in qz, which this fit does not tell from another reflection.")
SPACING_SIGMAS = 3.0
"""A peak of a cut along q∥ (or q_z) within this many σ of 0 has no period along it."""
PLANE_DEG = 15.0
"""A q box whose |q_z| stays within this angle of the sample plane (as seen from q = 0) holds in-plane peaks."""


def _box_near_plane(box: dict) -> bool:
    """Whether every point of a q box lies within ``PLANE_DEG`` of the sample plane (|q_z| ≤ sin 15° · |q|)."""
    def nearest(low, high):
        return 0.0 if low <= 0.0 <= high else min(abs(low), abs(high))
    par, z = (sorted(float(value) for value in box[key]) for key in ("q_parallel", "qz"))
    least = math.hypot(nearest(*par), nearest(*z))
    return least > 0.0 and max(abs(z[0]), abs(z[1])) <= math.sin(math.radians(PLANE_DEG)) * least


REFRACTION_NOTE = ("q is not corrected for refraction in the film: at αi = {angle}° a critical angle up to {critical}° "
                   "(common at this wavelength) can make q_z too large by up to {shift} Å⁻¹, {percent} % of q = {q} Å⁻¹ "
                   "if this peak lies along the surface normal, and d too small by as much. Set the film's αc under "
                   "Mask & corrections ▸ Corrections ▸ Refraction in the film, αc, then Fit again.")
REFRACTION_NOTE_CHI = ("q is not corrected for refraction in the film: at αi = {angle}° a critical angle up to "
                       "{critical}° (common at this wavelength) can make q too large by up to {shift} Å⁻¹ at |χ| = "
                       "{chi}°, the nearest this cut comes to the surface normal, {percent} % of q = {q} Å⁻¹, and d "
                       "too small by as much. Set the film's αc under Mask & corrections ▸ Corrections ▸ Refraction "
                       "in the film, αc, then Fit again.")
REFRACTION_NOTE_QZ = ("qz is not corrected for refraction in the film: at αi = {angle}° a critical angle up to "
                      "{critical}° (common at this wavelength) can make qz too large by up to {shift} Å⁻¹, {percent} % "
                      "of qz = {q} Å⁻¹, and 2π/|qz| too small by as much. Set the film's αc under Mask & corrections ▸ "
                      "Corrections ▸ Refraction in the film, αc, then Fit again.")
REFRACTED = "q_z corrected for refraction in the film (αc = {critical}°)."
REFRACTED_BELOW = ("q_z corrected for refraction in the film (αc = {critical}°). αi = {angle}° is below αc: the "
                   "incident wave is evanescent in the film and reaches only its top nanometres (a few well below αc, "
                   "tens just below it), so these peaks come from the top of the film, and q_z has no incident term.")
"""What a fit says of refraction (English: ``zh_analyze_runtime`` translates them)."""


def refraction_record(curve: "WindowCurve", fit: Optional[WindowFit]) -> dict[str, Any]:
    """Whether the q of a fit is the q_z inside the film, and, where not and it matters, how far refraction can move
    it at the lowest significant peak (Physics and Methods 2.6; the rule of ``shared/refraction_notes``)."""
    if not curve.along_normal:
        return {}
    if curve.critical_angle_deg > 0:
        below = math.isfinite(curve.incidence_deg) and 0.0 < curve.incidence_deg < curve.critical_angle_deg
        return {"corrected": True, "critical_angle_deg": float(curve.critical_angle_deg),
                **({"incidence_deg": float(curve.incidence_deg), "incidence_below_critical": True} if below else {})}
    if not refraction_matters(curve.wavelength, curve.incidence_deg):
        return {"corrected": False}
    peaks = [] if fit is None or not fit.ok else [peak.center for peak in fit.peaks
                                                    if NOT_SIGNIFICANT not in peak.note and peak.center > 0]
    q = min(peaks) if peaks else (fit.window[0] if fit is not None and fit.window[0] > 0 else None)
    critical = assumed_critical(curve.wavelength)
    chi = _nearest_chi(curve.cut)
    if chi is None:
        shift = refraction_shift(curve.wavelength, curve.incidence_deg, critical, q)
    else:  # q_z = q cos χ moves by Δq_z, and |q| by Δq_z cos χ (to first order)
        lean = math.cos(math.radians(chi))
        at = None if q is None else q * lean
        shift = refraction_shift(curve.wavelength, curve.incidence_deg, critical, at) * lean
    return {"corrected": False, "incidence_deg": float(curve.incidence_deg), "critical_assumed_deg": critical,
            "max_shift_A_inv": shift, "at_q_A_inv": q, "percent": None if not q else 100.0 * shift / q,
            **({"along": "qz"} if curve.axis == "qz" else {}), **({"at_chi_deg": chi} if chi is not None else {})}


def _nearest_chi(cut: Optional[dict]) -> Optional[float]:
    """The |χ| (°) nearest the surface normal of a sector or region of a GIWAXS frame, when the cut does not reach
    the normal; ``None`` otherwise (the full ring, a transmission frame, a cut through χ = 0)."""
    chi = (cut or {}).get("chi_deg")
    if not chi or len(chi) != 2 or cut.get("sector") == "full" or cut.get("chi_convention"):
        return None
    low, high = sorted(float(value) for value in chi)
    nearest = 0.0 if low <= 0.0 <= high else min(abs(low), abs(high))
    return nearest if nearest >= 0.5 else None  # (a cut from |χ| < 0.5° reaches the normal for this purpose)


def split_record(curve: "WindowCurve") -> dict[str, Any]:
    """On a cut along q_z with the substrate reflecting ``SPLIT_WEIGHT`` of the beam or more: that share and how much
    higher the second peak of each reflection lies (``substrate_reflection``); else ``{}``."""
    if curve.axis != "qz" or (curve.critical_angle_deg > 0 and curve.incidence_deg <= curve.critical_angle_deg):
        return {}
    weight, shift = substrate_reflection(curve.incidence_deg, curve.wavelength, curve.critical_angle_deg)
    if weight is None or weight < SPLIT_WEIGHT:
        return {}
    return {"substrate_reflects": weight, "second_peak_higher_by_up_to_A^-1": shift,
            "incidence_deg": float(curve.incidence_deg), "substrates": "silicon or glass, the larger"}


def split_values(record: dict[str, Any]) -> Optional[tuple[str, dict[str, str]]]:
    """The template and values of ``split_record``'s line, or ``None``."""
    if not record:
        return None
    weight = record["substrate_reflects"]
    return SPLIT_ALONG_QZ, {"weight": f"{100 * weight:.0f}" if weight >= 0.1 else f"{100 * weight:.1f}",
                            "angle": f"{record['incidence_deg']:g}",
                            "shift": f"{record['second_peak_higher_by_up_to_A^-1']:.3g}"}


def refraction_values(record: dict[str, Any]) -> Optional[tuple[str, dict[str, str]]]:
    """The template and values of what a fit says of refraction, or ``None``."""
    if record.get("corrected"):
        if record.get("incidence_below_critical"):
            return REFRACTED_BELOW, {"critical": f"{record['critical_angle_deg']:.3g}",
                                     "angle": f"{record['incidence_deg']:g}"}
        return REFRACTED, {"critical": f"{record['critical_angle_deg']:.3g}"}
    if record.get("max_shift_A_inv") is None or not record.get("at_q_A_inv"):
        return None
    template = REFRACTION_NOTE_QZ if record.get("along") == "qz" else (
        REFRACTION_NOTE_CHI if record.get("at_chi_deg") else REFRACTION_NOTE)
    return template, {"angle": f"{record['incidence_deg']:g}", "critical": f"{record['critical_assumed_deg']:.2g}",
                      "shift": f"{record['max_shift_A_inv']:.2g}", "percent": f"{record['percent']:.2g}",
                      "q": f"{record['at_q_A_inv']:.4g}", **({"chi": f"{record['at_chi_deg']:.0f}"}
                                                             if record.get("at_chi_deg") else {})}


def window_curves(analysis: Optional[FrameAnalysis]) -> list[WindowCurve]:
    """The I(q) curves of the frame (the full ring, the regions with a q axis; 2θ turned into q; of a GISAXS frame
    the curves along |q| and the cuts along qy), in order."""
    reduction = None if analysis is None else analysis.reduction
    if reduction is None:
        return []
    source = window_source(analysis)
    calibration = calibration_of(analysis)
    geometry = analysis.geometry
    known = {} if geometry is None else {
        "wavelength": float(geometry.wavelength_angstrom), "distance_mm": 1000.0 * float(geometry.distance_m),
        "incidence_deg": float(geometry.incidence_deg), "critical_angle_deg": float(geometry.critical_angle_deg)}
    curves = []
    for curve in reduction.curves:
        label = str(curve.x_label)
        if curve.is_empty or curve.key.endswith("_chi") or not (label.startswith("q") or label.startswith("2θ")):
            continue
        lateral = reduction.kind == GISAXS and label.startswith("qy (")
        if reduction.kind == GISAXS and not (label.startswith("q (") or lateral):
            continue
        q = np.asarray(curve.x, dtype=float)
        if label.startswith("2θ"):
            if analysis.geometry is None:
                continue
            q = q_from_two_theta(q, analysis.geometry.wavelength_angstrom)
        sigma = None if curve.sigma is None else np.asarray(curve.sigma, dtype=float)
        region = curve.region or {}
        chi = region.get("chi_deg")
        normal = reduction.kind == GIWAXS and not near_sample_plane(chi)
        sector = bool(chi) and region.get("sector") != "full"
        box, axis = None, ""
        if str(curve.key).startswith("box_") and region.get("q_parallel") is not None and region.get("qz") is not None:
            box = {key: tuple(float(value) for value in region[key]) for key in ("q_parallel", "qz")}
            axis, sector = BOX_AXES.get(curve.key, ""), True  # (a part of the rings: matched by |q| only)
            # refraction in the film moves q_z, never q∥ (Snell's law keeps the in-plane component)
            normal = axis == "qz" or (not axis and reduction.kind == GIWAXS and not _box_near_plane(box))
        curves.append(WindowCurve(curve.key, str(curve.title), q, np.asarray(curve.intensity, dtype=float), sigma,
                                  source, **known, lateral=lateral, small_angle=reduction.kind == GISAXS,
                                  grazing=reduction.kind in (GISAXS, GIWAXS),
                                  along_normal=normal, sector=sector,
                                  background_subtracted=bool(getattr(analysis, "corrections", None) and
                                                             analysis.corrections.background_path),
                                  axis=axis, box=box, cut=None if box else cut_of(region), calibration=calibration))
    return curves


@dataclass(frozen=True)
class WindowSetup:
    """What to fit: the window (Å⁻¹), the starting peaks, the shape, the halo and the Scherrer settings."""

    window: tuple[float, float]
    seeds: tuple[float, ...] = ()
    profile: str = PSEUDO_VOIGT
    halo: str = HALO_NONE
    amorphous: Optional[AmorphousCurve] = None
    halo_min_fwhm: float = HALO_MIN_FWHM
    shape_factor: float = DEFAULT_SHAPE_FACTOR
    instrument_fwhm: float = 0.0
    """Å⁻¹; 0: not given (the sizes are lower bounds)."""
    instrument_from: Optional[dict] = None
    """The calibrant ``instrument_fwhm`` was taken from (``InstrumentResolution.record`` at the window's centre);
    ``None`` when it was typed or is not given."""
    beam_height_mm: float = 0.0
    """FWHM of the beam at the sample; with ``sample_length_mm`` the footprint (0: not given)."""
    sample_length_mm: float = 0.0
    """The sample's length along the beam (0: not given)."""
    curve: str = ""
    """The key of the curve fitted (``radial``, ``region1``…)."""
    curve_title: str = ""
    sectors: bool = False
    """The full ring of a GIWAXS frame: Xc is also fitted in its out-of-plane and in-plane sectors
    (``peak_window_texture``)."""
    labels: tuple[str, ...] = ()
    """The phase and hkl of each starting peak (``PbI2 001``; empty: not assigned), from the fit the setup was taken
    from: a batch names its peaks by them (the columns keep ``peak k``)."""

    @property
    def footprint(self) -> Footprint:
        return Footprint(self.beam_height_mm or None, self.sample_length_mm or None)

    def record(self) -> dict[str, Any]:
        record = {
            "curve": self.curve, "curve_title": self.curve_title, "window_q_A^-1": list(self.window),
            "starting_peaks_q_A^-1": list(self.seeds), "peak_shape": SHAPE_WORDS.get(self.profile, self.profile),
            "eta": "one for all peaks of the window" if self.profile == PSEUDO_VOIGT else "fixed by the shape",
            "halo": HALO_WORDS[self.halo], "background": "straight line" + (", >= 0" if self.halo != HALO_NONE else ""),
            "scherrer_K": self.shape_factor, "instrument_fwhm_A^-1": self.instrument_fwhm or None,
        }
        if self.instrument_from and self.instrument_fwhm:
            record["instrument_fwhm_from"] = self.instrument_from
        if self.footprint.given:
            record["footprint"] = self.footprint.record()
        if self.halo == HALO_GAUSSIAN:
            record["halo_fwhm_at_least_A^-1"] = self.halo_min_fwhm
        if self.halo == HALO_REFERENCE and self.amorphous is not None:
            record["amorphous_curve"] = self.amorphous.source
        if self.sectors and self.halo != HALO_NONE:
            record["sectors"] = "Xc also of the out-of-plane and the in-plane sector, with the shapes of this fit"
        if any(self.labels):
            record["peak_labels"] = list(self.labels)
        return record

    def peak_name(self, number: int) -> str:
        """``PbI2 001`` for peak ``number`` (from 1) when it was assigned, else ``peak <number>``."""
        label = self.labels[number - 1] if 0 < number <= len(self.labels) else ""
        return label or f"peak {number}"


@dataclass(frozen=True)
class PeakRow:
    number: int
    q: float
    q_err: float
    d: float
    """Å."""
    d_err: float
    fwhm: float
    fwhm_err: float
    area: float
    area_err: float
    area_window: float
    height: float
    size_nm: Optional[float]
    size_err_nm: Optional[float]
    size_lower_bound: bool
    size_note: str
    """Why there is no size, or what bounds it."""
    note: str
    size_range_nm: Optional[tuple[float, float]] = None
    """With a footprint: the sizes for the footprint 10 % shorter and longer (and this one), lowest and highest."""
    broadening: float = 0.0
    """The FWHM the footprint and the instrument add at this peak (Å⁻¹, as a Gaussian); 0 without a footprint."""
    saturated: int = 0
    """Saturated pixels within its FWHM (``with_saturation``)."""
    window_spread: Optional[float] = None
    """The largest |Δq| (Å⁻¹) with one edge of the window moved by ``WINDOW_STEP`` of its width, inward or outward;
    combined with the fit's error in ``q_err`` and ``d_err``. ``None``: not measured (no window to move)."""
    fit_q_err: Optional[float] = None
    """The fit's own statistical error of q (Å⁻¹) when ``q_err`` combines it with ``window_spread``; ``None``: ``q_err``
    is the fit's alone."""


@dataclass(frozen=True)
class WindowResult:
    setup: WindowSetup
    fit: WindowFit
    rows: tuple[PeakRow, ...]
    source: str
    footprint: dict = field(default_factory=dict)
    """The footprint as removed (``footprint_record``), or why it was not; empty when none is given."""
    lateral: bool = False
    """Fitted on a GISAXS cut along qy: in-plane spacings, L the lateral coherence length."""
    small_angle: bool = False
    """Fitted on a curve of a GISAXS frame (``WindowCurve.small_angle``): lengths 2π/q in nm."""
    grazing: bool = False
    """Fitted on a curve of a frame at grazing incidence (``WindowCurve.grazing``)."""
    convolved: str = ""
    """What every peak was fitted convolved with (``footprint``, ``footprint and instrument``; empty: nothing), so
    that its FWHM is its own."""
    refraction: dict = field(default_factory=dict)
    """``refraction_record``: whether q_z is the one inside the film, or how far refraction can move it."""
    reflections: dict = field(default_factory=dict)
    """``window_reflections.assign_window``: the reflection of the phases shown each peak lies on (empty: no phase
    shown, or a cut along qy)."""
    texture: Optional[SectorTexture] = None
    """Xc out of plane and in plane (the full ring of a GIWAXS frame with Xc determined), else ``None``."""
    background_subtracted: bool = False
    """``WindowCurve.background_subtracted``."""
    axis: str = ""
    """``WindowCurve.axis``: the q columns are q_z or q∥ and d is 2π/|x| (``SPACING_IS``)."""
    box: Optional[dict] = None
    """``WindowCurve.box``."""
    across_deg: Optional[float] = None
    """A cut along q_z or q∥ running more than ``ACROSS_MAX_DEG`` from |q| in the window (``across_angle``): neither
    the footprint nor the instrument's width was removed; else ``None``."""
    split: dict = field(default_factory=dict)
    """``split_record``: on a cut along q_z, how much the substrate reflects and how far the second peak lies."""
    cut: Optional[dict] = None
    """``WindowCurve.cut``."""
    slope: dict = field(default_factory=dict)
    """On a cut along q_z or q∥: the largest spread of a ring across the box (``ring_slope``) of the peaks it makes
    ``SLOPE``, in Å⁻¹ and as a share of their FWHM; empty when it makes none."""
    calibration: dict = field(default_factory=dict)
    """``WindowCurve.calibration``."""
    full_ring: bool = False
    """``WindowCurve.full_ring``."""
    narrow: dict = field(default_factory=dict)
    """``peak_window_narrow.narrow_check``: a poor fit in a wide window fitted again in a narrower one (its window,
    χ²ᵣ, FWHM and the peaks whose width changed); empty when it was not tried."""

    @property
    def calibration_lines(self) -> list[tuple[str, dict]]:
        """(template, values) of what the calibration's line check means for these peaks (``calibration_lines``)."""
        significant = [row.q for row in self.rows
                       if NOT_SIGNIFICANT not in row.note.split("; ") and "q" not in not_determined(row.note)]
        return calibration_lines(self.calibration, significant, self.full_ring)

    @property
    def in_plane(self) -> bool:
        """The peaks' positions are in-plane components (a GISAXS cut along qy, a q box along q∥)."""
        return self.lateral or self.axis == "qpar"

    @property
    def across_note(self) -> str:
        """``ACROSS_NOTE`` in English (empty: the cut is along |q|, or near it)."""
        return "" if self.across_deg is None else ACROSS_NOTE.format(angle=f"{self.across_deg:.0f}",
                                                                      axis=AXIS_NAMES.get(self.axis, "q"))

    @property
    def split_note(self) -> str:
        """``SPLIT_ALONG_QZ`` in English (empty: not a cut along q_z, or the substrate reflects little)."""
        said = split_values(self.split)
        return "" if said is None else said[0].format(**said[1])

    @property
    def axis_name(self) -> str:
        """What the q columns are: ``q``, ``qy`` or ``qz``, ``q∥``."""
        return AXIS_NAMES.get(self.axis, "qy" if self.lateral else "q")

    @property
    def substrate_note(self) -> str:
        """``XC_SUBSTRATE`` for an Xc of a frame at grazing incidence without a background frame, else empty."""
        determined = self.fit.halo is not None and math.isfinite(self.fit.crystallinity)
        return XC_SUBSTRATE if determined and self.grazing and not self.lateral and not self.background_subtracted \
            else ""

    @property
    def refraction_note(self) -> str:
        """What the fit says of refraction, in English (empty: nothing to say)."""
        said = refraction_values(self.refraction)
        return "" if said is None else said[0].format(**said[1])

    @property
    def footprint_note(self) -> str:
        """Why a given footprint is not removed (empty when it is, or none is given)."""
        why = self.footprint.get("why_not")
        return FOOTPRINT_NOT_REMOVED.format(why=why) if why else ""

    @property
    def ok(self) -> bool:
        return self.fit.ok

    @property
    def structure(self) -> Structure:
        """The ordered structure the centres of the significant, resolved peaks are consistent with (three or more
        of them below ``mesophase.MESOSCALE_Q``; δ: twice the largest σ of a centre). None on a cut of a q box far
        from |q|, whose peaks are not along one direction of q."""
        if not self.fit.ok or self.across_deg is not None:
            return Structure()
        unresolved = UNRESOLVED_NOTE.split("{")[0]
        peaks = [peak for peak in self.fit.peaks if NOT_SIGNIFICANT not in peak.note and unresolved not in peak.note
                 and "q" not in not_determined(peak.note)]  # (a centre at the window's edge has no position)
        errors = [peak.center_err for peak in peaks if math.isfinite(peak.center_err)]
        return structure([peak.center for peak in peaks], 2.0 * max(errors, default=0.0))

    @property
    def structure_said(self) -> bool:
        """Whether the structure is worth a line: named, or three or more mesoscale peaks that name none."""
        return self.structure.ok or self.structure.reason not in (ATOMIC, FEW_MAXIMA, "")

    def record(self) -> dict[str, Any]:
        fit = self.fit
        record: dict[str, Any] = {
            "software": SOFTWARE, "source": self.source, "setup": self.setup.record(), "ok": fit.ok,
            "message": fit.message, "points": fit.points, "chi2_reduced": fit.chi2_red, "weighted": fit.weighted,
            "eta": fit.eta, "eta_err": fit.eta_err,
            "background_at_window_ends": list(fit.background), "background_err": list(fit.background_err),
            "peaks": [dict(vars(row), not_determined=list(not_determined(row.note))) for row in self.rows],
            "areas": "integrated intensity of the unit-area shape; area_window: the part inside the window",
            "units": "q, q_err, fwhm, fwhm_err in 1/A; d, d_err = 2 pi / q in A (the tables of a GISAXS frame give it "
                     "in nm); size_nm in nm",
        }
        if self.cut:
            record["cut"] = self.cut
        if self.calibration:
            record["calibration_line_check"] = calibration_record(self.calibration, self.full_ring)
        if self.grazing:
            record["grazing"] = True
        if self.slope:
            record["ring_slope"] = self.slope
        if self.narrow:
            record["narrower_window"] = self.narrow
        if self.footprint:
            record["footprint"] = self.footprint
        if self.refraction:
            record["refraction"] = self.refraction
        if self.reflections:
            record["reflections"] = self.reflections
        if self.structure_said:
            record["structure"] = {**self.structure.record(), **({"note": IN_PLANE} if self.in_plane else {})}
        if self.lateral:
            record["size_is"] = "lateral coherence length 2πK/FWHM(qy) (a lower bound without the instrument's width)"
        if self.axis:
            name = AXIS_NAMES[self.axis]
            record["axis"] = name
            record["spacing_is"] = SPACING_IS.format(axis=name)
            record["size_along"] = f"coherence length 2πK/FWHM along {name}"
            record["peak_keys"] = (f"in peaks, q is the peak's {name} (1/A, signed), d is 2π/|{name}| (A) and size_nm "
                                   f"the coherence length along {name}")
        if self.box:
            record["q_box_A^-1"] = {key: list(value) for key, value in self.box.items()}
        if self.across_deg is not None:
            record["across_q_deg"] = self.across_deg
        if self.split:
            record["second_peaks"] = self.split
        orders = orders_record(self)
        if orders:
            record["orders"] = orders
        if fit.halo is not None:
            record["halo"] = {key: value for key, value in vars(fit.halo).items()}
            record["crystallinity"] = {
                "Xc": None if not math.isfinite(fit.crystallinity) else fit.crystallinity,
                "Xc_err": None if not math.isfinite(fit.crystallinity_err) else fit.crystallinity_err,
                "not_determined": fit.crystallinity_note or None, "meaning": XC_MEANING,
                "substrate": self.substrate_note or None,
                "upper_bound_95": None if not math.isfinite(fit.crystallinity_bound) else fit.crystallinity_bound,
                "formula": "Xc = C / (C + H), C and H the peaks' and the halo's areas inside the window",
                "crystalline_area_window": fit.crystalline_area,
            }
        if self.texture is not None:
            record["sectors"] = self.texture.record()
        return record


def _across_row(row: PeakRow) -> PeakRow:
    """A peak of a cut across |q|: no L (``ACROSS_SIZE`` keeps 2πK/FWHM in the note, for a spot)."""
    if row.size_nm is None:
        return row
    return replace(row, size_nm=None, size_err_nm=None, size_lower_bound=False, size_range_nm=None,
                   size_note=ACROSS_SIZE.format(value=f"{row.size_nm:.3g}"))


def _sloped_row(row: PeakRow, curve: WindowCurve) -> PeakRow:
    """A peak of a cut along q_z or q∥ whose L the slope of a ring across the box makes too small (``SLOPE``)."""
    spread = ring_slope(curve, abs(row.q)) if row.q is not None else None
    if row.size_nm is None or spread is None or not (row.fwhm and row.fwhm > 0) or spread < SLOPE_SHARE * row.fwhm:
        return row
    note = SLOPE.format(spread=f"{spread:.2g}", axis=AXIS_NAMES[curve.axis], percent=f"{100 * spread / row.fwhm:.0f}",
                        other=AXIS_NAMES["qpar" if curve.axis == "qz" else "qz"])
    return replace(row, size_lower_bound=True, size_note="; ".join(part for part in (row.size_note, note) if part))


def _slope_record(rows, curve: WindowCurve) -> dict:
    """``WindowResult.slope`` of the rows ``_sloped_row`` gave a ``SLOPE`` note."""
    start = SLOPE.split("{")[0]
    spreads = [(ring_slope(curve, abs(row.q)), row.fwhm) for row in rows
               if row.q is not None and start in row.size_note]
    spreads = [(spread, fwhm) for spread, fwhm in spreads if spread is not None and fwhm]
    if not spreads:
        return {}
    return {"largest_A^-1": max(spread for spread, _ in spreads),
            "largest_share_of_fwhm": max(spread / fwhm for spread, fwhm in spreads),
            "meaning": "how far the arc of a ring through the peak moves along the cut across the box"}


def _rows(fit: WindowFit, setup: WindowSetup, step: float, convolved: str = "",
          variants: Optional[dict] = None, axis: str = "", lateral: bool = False) -> tuple[PeakRow, ...]:
    """The peaks as the table gives them; along a q-box cut (``axis``) d is 2π/|x|, none within 3σ of 0."""
    rows = []
    for number, peak in enumerate(fit.peaks, start=1):
        centre = abs(peak.center) if axis else peak.center
        spaced = centre > 0 and not (axis and math.isfinite(peak.center_err)
                                     and centre <= SPACING_SIGMAS * peak.center_err)
        d = 2.0 * math.pi / centre if spaced else math.nan
        d_err = d * peak.center_err / centre if spaced else math.nan
        size = peak_size(number - 1, fit, setup, step, convolved, variants or {}, lateral)
        rows.append(PeakRow(number, peak.center, peak.center_err, d, d_err, peak.fwhm, peak.fwhm_err, peak.area,
                            peak.area_err, peak.area_window, peak.height, size["size_nm"], size["size_err_nm"],
                            size["lower"], size["note"], peak.note, size["range_nm"], peak.broadening))
    return tuple(rows)


WINDOW_STEP = 0.05
"""Each edge of the window moved alone by this share of its width, inward and outward: how far every peak moves with
the window (``window_spread``), combined with the fit's error in its ± (Physics and Methods 7.14)."""
WINDOW_SPREAD = ("the ± combines the fit's ±{stat} Å⁻¹ with ±{dq} Å⁻¹, how far {axis} moves with each window edge 5 % "
                 "in or out ({spacing} by {dd})")
WINDOW_SPREAD_ONLY = ("the ± combines the fit's ±{stat} Å⁻¹ with ±{dq} Å⁻¹, how far {axis} moves with each window edge "
                      "5 % in or out")
"""A peak's note when the window moves it by more than the fit's error: the window and the background under it then
make most of its ± (not its shape's bias, nor the calibration's); ``WINDOW_SPREAD_ONLY`` when it has no spacing."""
SPREAD_UNKNOWN = ("how far {axis} moves with the window's edges is not known (the fits with an edge moved 5 % failed): "
                  "the ± is the fit's statistical error only")
"""A peak's note when every refit with a window edge moved failed (``_window_spread``: an empty list)."""
_SAID_IN_ERROR = tuple(re.compile(re.sub(r"\\\{\w+\\\}", ".*?", re.escape(template)) + "$")
                       for template in (WINDOW_SPREAD, WINDOW_SPREAD_ONLY, SPREAD_UNKNOWN))


def doubts(note: str) -> list[str]:
    """The parts of a peak's note that put its values in doubt: all but how far the window moves it (``WINDOW_SPREAD``,
    ``WINDOW_SPREAD_ONLY``, ``SPREAD_UNKNOWN``), which its ± already holds or says."""
    return [part for part in (note or "").split("; ")
            if part and not any(pattern.match(part) for pattern in _SAID_IN_ERROR)]
WINDOW_DECIDES_SHARE = 0.15
"""A peak that moves by more than this share of its q with one window edge 5 % in or out: the window decides it."""
WINDOW_DECIDES = ("the window decides this position: {axis} moves by {share} % with one edge 5 % in or out; take a "
                  "window that holds the peak and its flanks, or fit the curve in Fitting")
COMBINED_ERRORS = ("the errors of q and of the spacing (d, 2pi/q) combine the fit's statistical error and the window "
                   "spread in quadrature, sqrt(stat^2 + spread^2); window spread: the largest shift of q with one "
                   "window edge moved by 5 % of the window's width, inward or outward")
"""The ``#`` line of a table of window fits on its errors."""


def _window_spread(curve: WindowCurve, setup: WindowSetup, fit: WindowFit, refit) -> Optional[list[float]]:
    """The largest |Δq| of each peak of ``fit`` over the window with one edge moved by ``WINDOW_STEP`` of its width,
    inward or outward (up to four refits, ``refit(window)``); an edge moved past a starting peak, a window the curve
    cannot widen, or a fit with other peaks is not counted. ``None``: no window to move; ``[]``: every refit failed."""
    low, high = setup.window
    step = WINDOW_STEP * (high - low)
    finite = curve.q[np.isfinite(curve.q) & np.isfinite(np.asarray(curve.intensity, dtype=float))]
    if not finite.size or not step > 0:
        return None
    starts = [float(seed["center"]) if isinstance(seed, dict) else float(seed) for seed in setup.seeds]
    starts += [float(peak.center) for peak in fit.peaks]  # (the refits start from these)
    first, last = float(finite.min()), float(finite.max())
    windows = [(max(low - step, first), high), (low, min(high + step, last))]
    if all(start > low + step for start in starts):
        windows.append((low + step, high))
    if all(start < high - step for start in starts):
        windows.append((low, high - step))
    spread, tried = None, False
    for window in windows:
        if abs(window[0] - low) <= 1e-12 * (high - low) and abs(window[1] - high) <= 1e-12 * (high - low):
            continue  # the window already spans the curve: not moved
        tried = True
        other = refit(window)
        if not other.ok or len(other.peaks) != len(fit.peaks):
            continue
        moved = [abs(a.center - b.center) for a, b in zip(other.peaks, fit.peaks)]
        spread = moved if spread is None else [max(a, b) for a, b in zip(spread, moved)]
    return [] if spread is None and tried else spread


def _with_window_spread(rows: tuple[PeakRow, ...], spread: Optional[list[float]], axis: str = "",
                        small_angle: bool = False):
    """``rows`` with each peak's window spread combined with the fit's error in ``q_err`` and ``d_err`` (the fit's own
    kept in ``fit_q_err``), ``WINDOW_SPREAD`` in the note of a peak that the window moves by more than that error and
    ``WINDOW_DECIDES`` of one it moves by more than ``WINDOW_DECIDES_SHARE`` of q; along a q-box cut (``axis``) named by
    its axis and 2π/|axis|, of a GISAXS frame as 2π/q in nm; none for a peak below its significance, and no combined
    ± without the fit's error."""
    if spread is None:
        return rows
    name = AXIS_NAMES.get(axis, "q")
    if not spread:  # every refit failed: said, not left as a small ±
        return tuple(row if {NOT_SIGNIFICANT, AT_EDGE} & set(row.note.split("; "))
                     else replace(row, note="; ".join(part for part in (row.note, SPREAD_UNKNOWN.format(axis=name))
                                                      if part)) for row in rows)
    spacing = f"2π/|{name}|" if axis else ("2π/q" if small_angle else "d")
    scale, unit = (0.1, "nm") if small_angle and not axis else (1.0, "Å")
    marked = []
    for row, moved in zip(rows, spread):
        if {NOT_SIGNIFICANT, AT_EDGE} & set(row.note.split("; ")) or not (math.isfinite(moved) and moved >= 0):
            marked.append(row)
            continue
        centre, stat = abs(row.q), row.q_err
        parts = [row.note]
        if not (stat is not None and math.isfinite(stat) and stat >= 0):  # no error of the fit: nothing to combine
            changed = {"window_spread": moved}
        else:
            total = math.hypot(stat, moved)
            known = centre > 0 and math.isfinite(row.d)
            changed = {"window_spread": moved, "fit_q_err": stat, "q_err": total,
                       "d_err": row.d * total / centre if known else row.d_err}
            if moved > stat:
                dd = f"{scale * row.d * moved / centre:.2g} {unit}" if known else ""
                parts.append(WINDOW_SPREAD.format(axis=name, stat=f"{stat:.2g}", dq=f"{moved:.2g}", spacing=spacing,
                                                  dd=dd) if known else
                             WINDOW_SPREAD_ONLY.format(axis=name, stat=f"{stat:.2g}", dq=f"{moved:.2g}"))
        if centre > 0 and moved > WINDOW_DECIDES_SHARE * centre:
            parts.append(WINDOW_DECIDES.format(axis=name, share=f"{100 * moved / centre:.0f}"))
        marked.append(replace(row, **changed, note="; ".join(part for part in parts if part)))
    return tuple(marked)


def clean(fit: WindowFit) -> bool:
    """A fit good enough to start the next frame from: fitted, Xc determined (with a halo), and no peak at a limit
    of its width or position or below its significance (an amorphous frame's peaks would lead the next astray)."""
    return fit.ok and (fit.halo is None or math.isfinite(fit.crystallinity)) and not any(
        word in peak.note for peak in fit.peaks for word in (AS_WIDE, AT_EDGE, NOT_SIGNIFICANT))


def clean_start(result: "WindowResult") -> Optional[dict]:
    """The start for the next frame of a series (``WindowFit.as_start()``), or ``None`` when ``clean`` says no."""
    return result.fit.as_start() if clean(result.fit) else None


def no_peak_note(fit: WindowFit) -> str:
    """``no crystalline peak detected (Xc < … at 95 %)`` when no peak of the window is significant, else ``""``."""
    if not math.isfinite(fit.crystallinity_bound):
        return ""
    return NO_CRYSTALLINE_PEAK.format(bound=f"{fit.crystallinity_bound:.2g}")


def fit_peaks_in_window(curve: WindowCurve, setup: WindowSetup, *, start: Optional[dict] = None,
                        sectors: Optional[dict] = None) -> WindowResult:
    """``setup`` fitted to ``curve``. ``start``: an earlier frame's ``clean_start``; when the fit from it is not
    ``clean``, the frame is fitted afresh too and the better of the two kept (a clean one, else the lower χ²ᵣ).
    ``sectors``: the frame's ``window_sectors``, whose Xc is fitted with the shapes of this fit."""
    if curve.box is not None:  # (a halo is a ring in |q|, and a box no full ring: the dialog offers neither here)
        setup = replace(setup, halo=HALO_NONE, amorphous=None, sectors=False)
    reference = None
    if setup.halo == HALO_REFERENCE and setup.amorphous is not None:
        reference = (setup.amorphous.q, setup.amorphous.intensity)
    across = across_angle(curve, setup.window)
    across = across if across is not None and across > ACROSS_MAX_DEG else None
    kernel_at, why = footprint_kernel(curve, setup)

    def fitted(begin, kernel=kernel_at, window=setup.window):
        return fit_window(curve.q, curve.intensity, curve.sigma, window, setup.seeds, profile=setup.profile,
                          halo=setup.halo, reference=reference, halo_min_fwhm=setup.halo_min_fwhm, start=begin,
                          kernel_at=kernel)

    fit = fitted(start)
    if start is not None and not clean(fit):
        fresh = fitted(None)
        if clean(fresh) or (fresh.ok and (not fit.ok or fresh.chi2_red < fit.chi2_red)):
            fit = fresh
    if kernel_at is not None and fit.ok:  # a footprint longer than the lit length fits worse than none
        plain = fitted(start, None)
        if not footprint_fits(fit, plain):
            why = TOO_WIDE.format(length=f"{setup.footprint.fwhm_mm(curve.incidence_deg):.3g}",
                                  with_it=f"{fit.chi2_red:.3g}", without=f"{plain.chi2_red:.3g}")
            fit, kernel_at = plain, None
    convolved, variants = "", {}
    if kernel_at is not None and fit.ok:  # the footprint 10 % shorter and longer: how much L depends on it
        convolved = "footprint and instrument" if setup.instrument_fwhm > 0 else "footprint"
        for factor in (1.0 - SENSITIVITY, 1.0 + SENSITIVITY):
            variants[factor] = fitted(fit.as_start(), footprint_kernel(curve, setup, factor)[0])
    step = float(np.median(np.diff(fit.x))) if fit.x.size > 1 else math.nan
    sizing = setup if across is None else replace(setup, instrument_fwhm=0.0, instrument_from=None)
    rows = _rows(fit, sizing, step, convolved, variants, curve.axis, bool(curve.lateral)) if fit.ok else ()
    if rows:  # how far each peak moves with the window's edges, in its ±
        rows = _with_window_spread(rows, _window_spread(curve, setup, fit, lambda window: fitted(
            fit.as_start(), kernel_at, window)), curve.axis, bool(curve.small_angle))
    narrow = {}
    if rows and setup.halo == HALO_NONE and across is None:  # a poor fit in a wide window: does the window decide it?
        narrow = narrow_check(fit, setup.window, setup.seeds, lambda window, begin: fitted(begin, kernel_at, window))
        rows = with_narrow_check(rows, narrow, not curve.small_angle and curve.box is None)
    if across is not None:  # the width of an arc across |q| is no size: L only in the note, for a spot
        rows = tuple(_across_row(row) for row in rows)
    elif curve.axis:
        rows = tuple(_sloped_row(row, curve) for row in rows)
    return WindowResult(setup, fit, rows, f"{curve.source}, {curve.title}", footprint_record(curve, setup, why),
                        lateral=bool(curve.lateral), small_angle=bool(curve.small_angle),
                        grazing=bool(curve.grazing), convolved=convolved,
                        refraction=refraction_record(curve, fit),
                        texture=texture_of(fit, sectors) if setup.sectors else None,
                        background_subtracted=bool(curve.background_subtracted), axis=curve.axis, box=curve.box,
                        across_deg=across, split=split_record(curve), cut=curve.cut,
                        slope=_slope_record(rows, curve), calibration=curve.calibration, full_ring=curve.full_ring,
                        narrow=narrow)


__all__ = [
    "ACROSS_NOTE", "BOX_CURVE", "L_ALONG", "SPACING_IS", "SPLIT_ALONG_QZ", "split_record", "split_values",
    "AmorphousCurve", "HALO_MIN_FWHM", "HALO_WORDS", "NO_CURVES", "PeakRow", "SHAPE_WORDS", "WindowCurve",
    "WindowResult", "WindowSetup", "XC_MEANING", "clean", "clean_start", "no_peak_note", "COMBINED_ERRORS",
    "SPREAD_UNKNOWN", "doubts", "WINDOW_DECIDES", "WINDOW_DECIDES_SHARE", "fit_peaks_in_window", "read_amorphous_curve",
    "window_curves",
]
