"""Batch Export ▸ Fitting ▸ Orientation of the I(χ) ring: the ring of Analyze's I(χ) window in every GIWAXS frame, as
Results ▸ Orientation gives it for the frame on screen (``pole_figure``; Physics and Methods 7.7, 7.11, 7.13).

One row per frame: the measured Hermans f with its statistical error and its systematic range, f_iso of an isotropic
ring over the same χ, the relative crystallinity rDoC of the ring (measured part, and with the fitted wedge), and the
pole model's f, oriented fraction, width and direction, or the shares of a ring with two directions (planes
parallel and perpendicular to the substrate, and random; Physics and Methods 7.11). The q window is the same in every frame; the background under
the ring is found in each frame. A frame whose ring does not stand above that background (an amorphous or a molten
film) gives rDoC near 0 and no f: the moment of a ring that is not there is not an orientation. Neither is an f
outside [−0.5, 1]: it is NaN, and the note says why."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np

from ....shared.orientation_notes import given_share_ranges, outside_physical_range
from ..domain.crystal import GAUSSIAN
from ..domain.crystal.pole_figure import CHI_MAX
from ..domain.ring_background import SECTOR_DEG
from .models import FrameAnalysis
from .peak_pixels import saturated_in_ring
from .pole_figure import NO_EXCESS, NO_RING, RING_STANDS, PoleFigure, pole_figure, ring_stands

EDGE_SHARE = 0.25
"""A ring whose centre in I(q) lies farther than this share of the window's width from its middle, or outside it,
lies partly outside the window."""
SPREAD = 0.01
"""Exposure times or αi that differ by more than this share between frames make their rDoC not comparable."""

COLUMNS = (
    "f measured", "f measured err", "f sys low", "f sys high", "f_iso", "rDoC", "rDoC err", "rDoC filled",
    "filled share", "unmeasured chi (deg)", "f pole model", "oriented fraction", "oriented fraction err",
    "FWHM (deg)", "FWHM err", "direction (deg)", "direction err", "chi2_red", "fraction parallel",
    "fraction parallel err", "fraction parallel sys low", "fraction parallel sys high", "fraction perpendicular",
    "fraction perpendicular err", "fraction perpendicular sys low", "fraction perpendicular sys high",
    "fraction random", "fraction random err", "fraction random sys low", "fraction random sys high", "background",
    "alpha_i (deg)", "exposure (s)", "saturated pixels",
)
"""The columns of a row after ``frame`` and before ``background source`` and ``note`` (the CSV writes them in this
order; a value that was not determined is NaN, and the note says why)."""

NO_RING_CURVE = "This frame has no I(χ) ring."
POLE_NOT_DETERMINED = "pole fit not determined: {reasons}"
AT_EDGE = ("the ring's centre in I(q), q = {q} 1/A, is near or past the edge of the q window: part of the ring "
           "lies outside it, and rDoC is too low")
SATURATED = "{n} saturated pixels in the ring: rDoC is too low and f is biased toward an isotropic ring"
OUTSIDE = ("f not determined: the moment of the measured chi bins, {f}, is outside [-0.5, 1] (the ring is too weak "
           "for its orientation)")
TEMPLATES = (NO_EXCESS, POLE_NOT_DETERMINED, AT_EDGE, SATURATED, OUTSIDE)
"""The notes of a row that carry values, for the interface language (``presentation/texts.py``)."""
INCOMPLETE = "the systematic range of f is incomplete"
TWO_DIRECTIONS = ("two directions: these planes parallel and perpendicular to the substrate (the fraction columns); f "
                  "averages them")
"""The note of a frame whose ring two directions describe (``pole_two_directions``)."""
TWO_COLUMNS = {"fraction parallel": "along_normal", "fraction perpendicular": "in_plane", "fraction random": "random"}


@dataclass(frozen=True)
class OrientationSetup:
    """What is fitted in every frame: the ring's q window (Å⁻¹) and the pole model, as Results ▸ Orientation has
    them (``direction``: χ0 in degrees, ``None`` fitted)."""

    window: tuple[float, float]
    model: str = GAUSSIAN
    direction: Optional[float] = 0.0
    chi_max: float = CHI_MAX

    def record(self) -> dict[str, Any]:
        low, high = sorted(float(value) for value in self.window)
        return {
            "q_window_A^-1": [low, high], "model": self.model,
            "direction_deg": "fitted" if self.direction is None else float(self.direction),
            "fitted_up_to_chi_deg": float(self.chi_max),
            "background": "per frame: the baseline of a Gaussian or pseudo-Voigt line fitted to I(q) at the ring "
                          "(straight, or quadratic where that fits better), else the mean of I(q) beside the window",
            "ring_present_when": f"rDoC > {RING_STANDS:g} x its error and I(q) in the window > {RING_STANDS:g} "
                                 f"standard errors above I(q) beside it, over all chi or in {SECTOR_DEG:g} deg of chi",
        }


def _number(value) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _span(intervals) -> float:
    """The degrees of χ that ``unmeasured_deg`` covers (0 when every bin was measured)."""
    return float(sum(high - low for low, high in intervals or ()))


def edge_centre(centre, window: Sequence[float]) -> Optional[float]:
    """``centre`` (the q of the Gaussian fitted to I(q) at the ring) when it lies near or past an edge of ``window``
    (``EDGE_SHARE``), else ``None``."""
    centre = _number(centre)
    low, high = sorted(float(value) for value in window)
    if not math.isfinite(centre) or high <= low:
        return None
    return centre if abs(centre - 0.5 * (low + high)) > EDGE_SHARE * (high - low) else None


def _ring_region(analysis) -> dict:
    curve = analysis.reduction.curve("azimuthal") if getattr(analysis, "reduction", None) is not None else None
    return dict(curve.region or {}) if curve is not None else {}


def frame_orientation(analysis: Optional[FrameAnalysis], setup: OrientationSetup, label: str) -> dict[str, Any]:
    """The row of one frame (``orientation_row``) and the points of its pole figure: ``{"row", "points",
    "exposure_divided", "corrections"}``, plain values that a worker process sends back (``points``: measured χ and
    N(χ), and the model's curve; ``None`` without a ring; ``corrections``: the polarisation and tilt of the ring's
    pixels)."""
    geometry = getattr(analysis, "geometry", None)
    checks = {
        "alpha_i": _number(getattr(geometry, "incidence_deg", None)),
        "exposure": _number((getattr(analysis, "header_values", None) or {}).get("exposure_time_s")),
    }
    use = getattr(analysis, "normalisation", None)
    divided = use is not None and use.term("exposure_time_s") is not None
    try:
        result = pole_figure(analysis, model=setup.model, chi0_deg=setup.direction, chi_max=setup.chi_max)
    except ValueError as error:
        return {"row": orientation_row(label, None, error=str(error) or NO_RING_CURVE, **checks), "points": None,
                "exposure_divided": divided, "corrections": {}}
    region = _ring_region(analysis)
    checks.update(edge_q=edge_centre(region.get("ring_centre_q"), setup.window), excess=region.get("ring_excess"),
                  saturated=saturated_in_ring(analysis, setup.window))
    corrections = {"polarization": result.polarization, "polarization_source": result.polarization_source,
                   "tilt_solid_angle": bool(result.tilt_solid_angle), "min_exit_deg": region.get("min_exit_deg"),
                   "exit_angle_source": region.get("exit_angle_source"),
                   "background_chi": bool((region.get("background_chi") or {}).get("active")),
                   "radial_sampling": region.get("radial_sampling") is not None}
    profile, fit = result.fit.profile, result.fit
    row = orientation_row(label, result, **checks)
    points = None
    if profile is not None:
        shown = profile.measured & np.isfinite(profile.value) & (profile.chi <= result.chi_max)
        two = result.two_directions
        drawn = two if two is not None and two.found else fit  # (the model the row gives)
        model = math.isfinite(row["f pole model"]) and drawn.curve_chi.size  # (no model where the row has none)
        points = {"chi": profile.chi[shown].tolist(), "value": profile.value[shown].tolist(),
                  "model_chi": drawn.curve_chi.tolist() if model else [],
                  "model_value": drawn.curve_value.tolist() if model else []}
    return {"row": row, "points": points, "exposure_divided": divided, "corrections": corrections}


AROUND_RING = "{source}; changes around the ring ({low:.4g}-{high:.4g}), subtracted at each chi"
"""The background source of a frame whose background changes around the ring (``PoleFigure.background_range``)."""


def orientation_row(label: str, result: Optional[PoleFigure] = None, *, error: str = "", alpha_i=None,
                    exposure=None, edge_q: Optional[float] = None, excess: Optional[dict] = None,
                    saturated: Optional[int] = None) -> dict[str, Any]:
    """The row of one frame: every column of ``COLUMNS``, NaN where not determined, and a note that says why."""
    row: dict[str, Any] = {"frame": label, **{column: math.nan for column in COLUMNS}, "background source": ""}
    notes: list[str] = []
    row["alpha_i (deg)"], row["exposure (s)"] = _number(alpha_i), _number(exposure)
    if saturated is not None:
        row["saturated pixels"] = int(saturated)
    if result is None:
        row["note"] = error or NO_RING_CURVE
        return row
    fit = result.fit
    crystallinity = result.relative_crystallinity or {}
    rdoc, rdoc_err = _number(crystallinity.get("measured")), _number(crystallinity.get("measured_err"))
    source, spread = result.background_source, getattr(result, "background_range", None)
    if spread is not None:  # (b is then the mean level; each chi had its own)
        source = AROUND_RING.format(source=source, low=spread[0], high=spread[1])
    row.update({"rDoC": rdoc, "rDoC err": rdoc_err, "unmeasured chi (deg)": _span(crystallinity.get("unmeasured_deg")),
                "background": _number(result.background), "background source": source,
                "f_iso": _number(fit.herman_isotropic)})
    if saturated:
        notes.append(SATURATED.format(n=int(saturated)))
    missing = ring_stands(rdoc, rdoc_err, excess)
    if missing:
        row["note"] = "; ".join([missing, *notes])
        return row
    if edge_q is not None:
        notes.append(AT_EDGE.format(q=f"{float(edge_q):.4g}"))
    measured, measured_err = fit.measured_moment[:2]
    if outside_physical_range(measured, measured_err):
        row["note"] = "; ".join([OUTSIDE.format(f=f"{float(measured):.3g}"), *notes])
        return row
    row["f measured"], row["f measured err"] = _number(measured), _number(measured_err)
    systematics = result.systematics or {}
    span = systematics.get("range")
    if span:
        row["f sys low"], row["f sys high"] = _number(span[0]), _number(span[1])
    if systematics.get("incomplete"):
        notes.append(INCOMPLETE)
    two = result.two_directions if result.two_directions is not None and result.two_directions.found else None
    if two is not None:  # the shares, f and χ²_red of the model with two directions, which describes the ring
        ranges = given_share_ranges(systematics)
        for column, name in TWO_COLUMNS.items():
            row[column], row[column + " err"] = _number(two.values.get(name)), _number(two.errors.get(name))
            limits = ranges.get(name) or (None, None)
            row[column + " sys low"], row[column + " sys high"] = _number(limits[0]), _number(limits[1])
        row["f pole model"], row["chi2_red"] = _number(two.values.get("herman")), _number(two.chi2_red)
        row["rDoC filled"], row["filled share"] = (_number(crystallinity.get("filled")),
                                                   _number(crystallinity.get("filled_share")))
        notes.append(TWO_DIRECTIONS)
    elif fit.ok and not fit.quality_reasons:
        values, errors = fit.values, fit.errors
        row.update({
            "f pole model": _number(values.get("herman")),
            "oriented fraction": _number(values.get("oriented_fraction")),
            "oriented fraction err": _number(errors.get("oriented_fraction")),
            "FWHM (deg)": _number(values.get("fwhm_deg")), "FWHM err": _number(errors.get("fwhm_deg")),
            "direction (deg)": _number(values.get("chi0_deg")), "direction err": _number(errors.get("chi0_deg")),
            "chi2_red": _number(fit.chi2_red), "rDoC filled": _number(crystallinity.get("filled")),
            "filled share": _number(crystallinity.get("filled_share")),
        })
    else:
        reasons = ", ".join(fit.quality_reasons) or fit.message or "no fit"
        notes.append(POLE_NOT_DETERMINED.format(reasons=reasons))
    row["note"] = "; ".join(notes)
    return row


def orientation_fit_curve(label: str, points: Optional[dict]) -> tuple[list[str], list[str], list[list[float]]]:
    """The file of one frame's pole figure: χ (deg), the measured pole density N(χ) and the model at the same χ
    (NaN where the pole fit is not determined): ``(comments, columns, rows)`` for ``write_table``."""
    points = points or {}
    chi = np.asarray(points.get("chi") or (), dtype=float)
    value = np.asarray(points.get("value") or (), dtype=float)
    model_chi = np.asarray(points.get("model_chi") or (), dtype=float)
    model = (np.interp(chi, model_chi, np.asarray(points.get("model_value"), dtype=float)) if model_chi.size
             else np.full(chi.shape, math.nan))
    comments = [f"pole figure of the ring of {label}: N(chi), crystallites per degree (relative units), the measured "
                "chi bins up to the chi fitted, and the pole model at the same chi (NaN: no determined fit)"]
    return comments, ["chi (deg)", "N measured", "N model"], [[float(a), float(b), float(c)]
                                                              for a, b, c in zip(chi, value, model)]


def orientation_comments(setup: OrientationSetup, rows: Sequence[dict], *, exposure_divided: bool,
                         corrections: Optional[dict] = None) -> list[str]:
    """The ``#`` lines of the table: what was fitted and how, how many frames need a look, and when rDoC of these
    frames cannot be compared."""
    low, high = sorted(float(value) for value in setup.window)
    direction = "fitted" if setup.direction is None else f"{float(setup.direction):g} deg"
    lines = [
        f"ring: q = {low:.4g} to {high:.4g} 1/A, the same window in every frame; pole model {setup.model}, direction "
        f"{direction}, fitted up to chi = {float(setup.chi_max):g} deg",
        "f measured: the Hermans moment of the measured chi bins (model-free), f err its statistical error, f sys low/"
        "high its systematic range (background, exit-angle cut, missing wedge); f_iso: an isotropic ring over the "
        "same chi bins",
        "rDoC: the integral of the ring's pole density over chi and its q band, in the frames' intensity units x 1/A x "
        "rad (relative: compare frames of one run), measured part with its statistical error; rDoC filled adds the "
        "fitted missing wedge",
        f"f is NaN, and rDoC kept, where the ring does not stand above the background: rDoC <= {RING_STANDS:g} x "
        f"rDoC err, or I(q) in the window not {RING_STANDS:g} standard errors above I(q) beside it in any "
        f"{SECTOR_DEG:g} deg of chi; and where the moment is outside [-0.5, 1]. The note says which",
        "background: in each frame, the baseline of a Gaussian or pseudo-Voigt line fitted to I(q) at the ring "
        "(straight, or quadratic where that fits better), else the mean of I(q) beside the window; background source "
        "says which, and where the background changed around the ring the range of its levels, subtracted at each chi",
        "fraction parallel / perpendicular / random: where two directions describe the ring (Physics and Methods "
        "7.11), the shares of the crystallites with these planes parallel to the substrate (chi near 0), "
        "perpendicular to it (chi near 90 deg) and random, each with its 1 sigma; sys low/high give a share's "
        "systematic range where the model refitted with the exit-angle cut halved and doubled and the background "
        "+- 1 sigma moves it by more than its 1 sigma (those fits with their 1 sigma), else they are empty; f pole "
        "model, chi2_red and rDoC filled are then those of that model. Empty unless the ring has two directions",
    ]
    corrections = corrections or {}
    polarization = _number(corrections.get("polarization"))
    pixels = (f"ring pixels divided by the polarisation factor (P = {polarization:g}, "
              f"{corrections.get('polarization_source') or 'frame'})" if math.isfinite(polarization)
              else "ring pixels not divided by a polarisation factor")
    if corrections.get("tilt_solid_angle"):
        pixels += " and by the solid angle of the tilted detector"
    lines.append(pixels)
    edge = sum(1 for row in rows if AT_EDGE.split(",")[0] in str(row.get("note") or ""))
    if edge:
        lines.append(f"{edge} of {len(rows)} frames: the ring's centre in I(q) is near or past the edge of the q "
                     "window (note); its rDoC is too low")
    two = sum(1 for row in rows if math.isfinite(_number(row.get("fraction parallel"))))
    if two:
        lines.append(f"{two} of {len(rows)} frames: two directions (fraction columns); their f averages the two and "
                     "does not tell this mixture from a random or a weak orientation")
    saturated = sum(1 for row in rows if _number(row.get("saturated pixels")) > 0)
    if saturated:
        lines.append(f"{saturated} of {len(rows)} frames have saturated pixels in the ring (saturated pixels): their "
                     "rDoC is too low and f is biased toward an isotropic ring")
    lines += rdoc_cautions(rows, exposure_divided=exposure_divided)
    return lines


def rdoc_cautions(rows: Sequence[dict], *, exposure_divided: bool) -> list[str]:
    """Why rDoC of these frames is not directly comparable: exposure times that differ while the frames are not
    divided by them, or incidence angles that differ (another depth and Fresnel enhancement). f is not affected."""
    cautions = []

    def spread(column: str) -> bool:
        values = np.array([_number(row.get(column)) for row in rows], dtype=float)
        values = values[np.isfinite(values)]
        if values.size < 2:
            return False
        middle = float(np.median(np.abs(values)))
        return middle > 0 and float(np.max(values) - np.min(values)) > SPREAD * middle

    if not exposure_divided and spread("exposure (s)"):
        cautions.append("rDoC is not directly comparable across these frames: their exposure times differ and the "
                        "frames are not divided by them (Mask & corrections > Normalisation); f is not affected")
    if spread("alpha_i (deg)"):
        cautions.append("rDoC is not directly comparable across these frames: their incidence angles differ (another "
                        "depth and Fresnel enhancement); f is not affected")
    return cautions


__all__ = [
    "AT_EDGE", "COLUMNS", "EDGE_SHARE", "NO_EXCESS", "NO_RING", "NO_RING_CURVE", "OUTSIDE", "OrientationSetup",
    "RING_STANDS", "SATURATED", "SPREAD", "TEMPLATES", "TWO_DIRECTIONS", "edge_centre", "frame_orientation", "orientation_comments",
    "orientation_fit_curve", "orientation_row", "rdoc_cautions", "ring_stands",
]
