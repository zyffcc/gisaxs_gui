"""External incidence angle from observed detector features and a calibrated direct beam."""

from dataclasses import asdict, dataclass
from itertools import combinations
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d, label
from scipy.signal import find_peaks, peak_widths

from src.gimap.shared.geometry.detector_geometry import roll_transverse
from src.gimap.shared.geometry.q_inverse import positions_of_rays
from src.gimap.shared.geometry.sample_roll import fit_horizon_trace

from .gisaxs import locate_yoneda


FRINGE_SHARE = 0.35
FRINGE_FAR = 0.2
FRINGE_EVEN = 0.25
"""A maximum on the specular axis with maxima at nearly even distances (within ``FRINGE_EVEN`` of them) is one of a
series of fringes (``_in_fringes``): one on each side, each at least ``FRINGE_SHARE`` as prominent, or two on one side,
the nearer at least ``FRINGE_SHARE`` and the next at least ``FRINGE_FAR`` as prominent (fringes fade by about half
from one to the next)."""


@dataclass(frozen=True)
class IncidenceEstimate:
    deg: float
    error_deg: float
    position_px: tuple[float, float]
    details: dict


@dataclass(frozen=True)
class IncidenceMeasurement:
    horizon: IncidenceEstimate | None
    specular: IncidenceEstimate | None
    yoneda: IncidenceEstimate | None
    deg: float | None
    error_deg: float | None
    method: str
    used_estimators: tuple[str, ...]
    roll_deg: float
    critical_angle_deg: float | None
    yoneda_material: str | None = None
    material_wavelength_angstrom: float | None = None
    material_optics_error: str | None = None
    specular_on_band: dict | None = None
    """A spot that passed as the specular beam at the row of the Yoneda band (``_on_band``); ``used``: with no αc
    given it stays the specular estimate (it is the reflected beam when αi = αc), with one the band gives that row."""
    yoneda_alternatives: dict | None = None
    """αi from the Yoneda band for each critical angle given (``alternatives``): which layer makes the band decides."""

    def as_dict(self):
        record = asdict(self)
        precision = {name: getattr(self, name).error_deg ** -2 for name in self.used_estimators}
        total = sum(precision.values())
        weights = {name: p / total for name, p in precision.items()}
        record["estimator_weights"] = weights
        record["dominant_estimator"] = next((name for name, fraction in weights.items() if fraction >= .90), None)
        if self.yoneda_material:
            record.update(critical_angle_source="material optical constants",
                          material_optics_source="Henke, Gullikson & Davis (CXRO), tabulated bulk density")
        return record


def _arc_contrast(frame, valid, geometry, scattering_angle, radial_fwhm, angular_pixel):
    """Peak above radial background along a cone of constant |q|, relative to its axis.

    A Bragg arc can have a sharp axial peak and exceed the straight side strips
    simply because the ring curves away from those strips. Sample its actual cone
    on both sides, 1.5–3 radial widths from the specular ray.
    """
    transverse = max(radial_fwhm, 2*angular_pixel)
    sectors = np.array([np.linspace(-1., 1., 9)*angular_pixel,
                        np.linspace(-3., -1.5, 9)*transverse,
                        np.linspace(1.5, 3., 9)*transverse])
    phi = sectors[None, :, :] / math.sin(scattering_angle)
    # Three radial samples at the peak and on each side for a local linear background.
    offsets = np.array([-1.75, -1.5, -1.25, -.25, 0., .25, 1.25, 1.5, 1.75])
    angles = (scattering_angle+offsets*radial_fwhm)[:, None, None]
    across, up = roll_transverse(np.sin(angles)*np.sin(phi), np.sin(angles)*np.cos(phi),
                                 -geometry.sample_roll_rad)
    x, y = positions_of_rays(geometry, np.array([np.broadcast_to(np.cos(angles), up.shape), across, up]))
    keep = (x >= 0) & (x < frame.shape[1]) & (y >= 0) & (y < frame.shape[0])
    i, j = np.where(keep, y, 0.).astype(int), np.where(keep, x, 0.).astype(int)
    keep &= valid[i, j]
    if np.any(keep.reshape(3, 3, 3, 9).sum(axis=(1, 3)) < 14):
        return None
    profiles = np.nanmedian(np.where(keep, frame[i, j], np.nan).reshape(3, 3, 3, 9), axis=(1, 3))
    net = profiles[1] - (profiles[0]+profiles[2])/2
    if net[0] <= 0.:
        return None
    return float(max(net[1:])/net[0])


RING_AZIMUTHS_DEG = (20.0, 45.0)
"""Azimuths, from the specular axis to either side, at which ``_on_ring`` looks for a ring at the spot's |q|. Were the
spot the reflected beam, the cone at its scattering angle would meet the sample horizon at 60°."""
RING_SIGMAS = 5.0
RING_REACH = 0.2
"""``_on_ring`` looks only when its samples beside the cone lie within this share of the scattering angle: closer to
the direct beam the inner ones would meet the horizon well inside 45°."""


def _on_ring(frame, valid, geometry, scattering_angle, radial_fwhm, angular_pixel) -> bool:
    """Whether a ring stands at the candidate's scattering angle away from the specular axis: the median intensity on
    the cone 20–45° to either side, at the candidate's radius, above the mean of the medians 1.25–1.75 radial widths
    inside and outside it (each side measured, so that a falling background seen on one side only does not pass as a
    ring) by ``RING_SIGMAS`` errors. Each pixel counts once; the spread is that of the side pixels about their medians,
    or their standard deviation where most of them hold one count value, and in counts not below √max(level, 1), the
    counting noise (a one-count step in a sparse frame is no ring). A textured film's reflection on the surface
    normal (the (100) of edge-on layers) sits on the specular axis like the reflected beam, but its ring, however weak
    its isotropic part, goes on around the detector; the reflected beam has no ring."""
    width = max(radial_fwhm, 2 * angular_pixel)
    if 1.75 * width > RING_REACH * scattering_angle:
        return False
    phi = np.radians(np.r_[np.linspace(-RING_AZIMUTHS_DEG[1], -RING_AZIMUTHS_DEG[0], 16),
                           np.linspace(RING_AZIMUTHS_DEG[0], RING_AZIMUTHS_DEG[1], 16)])
    offsets = np.array([-1.75, -1.5, -1.25, -.25, 0., .25, 1.25, 1.5, 1.75])
    angles = (scattering_angle + offsets * width)[:, None]
    across, up = roll_transverse(np.sin(angles) * np.sin(phi), np.sin(angles) * np.cos(phi), -geometry.sample_roll_rad)
    x, y = positions_of_rays(geometry, np.array([np.broadcast_to(np.cos(angles), up.shape), across, up]))
    keep = (x >= 0) & (x < frame.shape[1]) & (y >= 0) & (y < frame.shape[0])
    i, j = np.where(keep, y, 0.).astype(int), np.where(keep, x, 0.).astype(int)
    keep &= valid[i, j]

    def pixels(rows):  # (each pixel once: the radial steps are finer than a pixel on a narrow ring)
        chosen = keep[rows].ravel()
        flat = np.unique(np.ravel_multi_index((i[rows].ravel()[chosen], j[rows].ravel()[chosen]), frame.shape))
        found = np.asarray(frame, dtype=float).ravel()[flat]
        return found[np.isfinite(found)]

    ring, inner, outer = pixels(slice(3, 6)), pixels(slice(0, 3)), pixels(slice(6, 9))
    if ring.size < 20 or inner.size < 20 or outer.size < 20:
        return False
    deviations = np.r_[inner - np.median(inner), outer - np.median(outer)]
    spread = 1.4826 * float(np.median(np.abs(deviations)))
    if not spread > 0:  # (most side pixels hold one count value)
        spread = float(np.std(deviations))
    level = 0.5 * (float(np.median(inner)) + float(np.median(outer)))
    found = np.r_[ring, inner, outer]
    if found.min() >= 0 and np.all(found == np.round(found)):  # counts: not below their counting noise
        spread = max(spread, math.sqrt(max(level, 1.0)))
    # (the error of a median is 1.2533 σ/√n; the sides enter as the mean of two medians)
    error = 1.2533 * spread * math.sqrt(1.0 / ring.size + 0.25 / inner.size + 0.25 / outer.size)
    return bool(error > 0 and float(np.median(ring)) - level > RING_SIGMAS * error)


def _resolved_spot(patch, noise):
    """Whether a candidate has the extent of a reflected beam: resolved along the specular axis, present across it.

    The spot's row gives αi. The reflected beam is the image of the incident beam, spread by its height and
    divergence, the sample's curvature and the detector's point spread. A maximum that stays above half of itself
    in a single pixel row — a hot pixel, a read-out spike, a one-row streak — has no such extent, and its centre is
    not resolved along the axis. The height is that of the connected region around the maximum above half of it: a
    lower threshold lets a streak or a step in the neighbouring rows pass as the spot's height. Across the axis a
    narrow synchrotron beam may fill one large pixel at half maximum, so two columns above 15 % of the peak suffice;
    the peak pixel may hold at most 55 % of the excess.
    """
    peak = float(patch.max())
    if peak <= 0.:
        return False
    half, _count = label(patch > max(2*noise, .5*peak))
    core = half == half.flat[int(np.argmax(patch))]
    support = patch > max(2*noise, .15*peak)
    return bool(core.any(axis=1).sum() >= 2 and support.any(axis=0).sum() >= 2 and peak <= .55*patch.sum())


def _specular(frame, valid, g, rings=True):
    """Look for an isolated peak on the calculated specular ray above both side strips.

    A candidate must have the extent of a reflected beam (``_resolved_spot``) and stand alone on the axis
    (``_in_fringes``), brighter than the nearest fringe found below it on the axis (``_fringe_below``: the top
    fringe of a series, alone in a stretch between detector gaps, has no neighbours there). A shadow below it (a
    beamstop that also covers the lower part of the spot) does not disqualify it: only its visible maximum is
    located. ``rings`` (GIWAXS): a candidate on a ring (``_on_ring``) is a film reflection; at small angles (GISAXS)
    the cone of that test crosses the Yoneda band and the horizon, so it is not made there.
    """
    pitch = min(g.pixel_size_x_m, g.pixel_size_y_m) / g.distance_m
    # 0–3° incidence, with at most one sample per pixel and a bounded working array.
    theta = np.linspace(0., math.radians(6), max(2, min(4*max(frame.shape), int(math.radians(6)/pitch))+1))
    across, up = roll_transverse(np.zeros_like(theta), np.sin(theta), -g.sample_roll_rad)
    x, y = positions_of_rays(g, np.array([np.cos(theta), across, up]))
    dx, dy = x[1]-x[0], y[1]-y[0]
    norm = math.hypot(dx, dy)
    if not np.isfinite(norm) or norm <= 0.:
        return None
    offsets = np.arange(-18, 19)
    xx, yy = x[:, None]-dy/norm*offsets, y[:, None]+dx/norm*offsets
    rows, cols = frame.shape
    inside = (xx >= 0.) & (xx < cols) & (yy >= 0.) & (yy < rows)
    i = np.where(inside, yy, 0.).astype(int)
    j = np.where(inside, xx, 0.).astype(int)
    usable = inside & valid[i, j]
    samples = frame[i, j]

    def strip(region):
        mask = usable[:, region]
        count = mask.sum(axis=1)
        intensity = np.where(mask, samples[:, region], 0.).sum(axis=1, dtype=float)/count.clip(min=1)
        intensity[count < .7*region.sum()] = np.nan
        return intensity

    centre = strip(abs(offsets) <= 2)
    flank = np.maximum(strip(offsets <= -8), strip(offsets >= 8))
    excess = centre - flank
    # Search continuous stretches only. A detector gap cannot create half a spot.
    finite = np.isfinite(excess)
    bounds = np.flatnonzero(np.diff(np.r_[False, finite, False])).reshape(-1, 2)
    candidates, fringes = [], []
    for start, stop in bounds:
        if stop-start < 11:
            continue
        profile = excess[start:stop]
        smoothed = gaussian_filter1d(profile, 1.)
        beside = gaussian_filter1d(flank[start:stop], 1.)
        differences = np.diff(profile)
        noise = 1.4826*np.median(abs(differences-np.median(differences)))/math.sqrt(2)
        peaks, props = find_peaks(smoothed, prominence=max(6*noise, 1e-12))
        widths = peak_widths(smoothed, peaks)[0]
        for peak, width, prominence in zip(peaks, widths, props["prominences"]):
            index = start+peak
            if (index*norm < 5 or width > .45*index or smoothed[peak] < max(6*noise, 1e-12)
                    or min(peak, stop-index-1) < max(width, 2)):
                continue
            if prominence < 6*_local_noise(differences, peak, width):
                continue  # the stretch's noise can come from a quiet shadow or beam stop below a bright band
            if _crest(beside, peak, width) >= prominence:
                continue  # the crest of a band across the axis, brightest at qy = 0 (a Yoneda band), not a spot
            if _in_fringes(peak, peaks, props["prominences"], prominence):
                fringes.append((index, float(prominence)))
                continue  # a film's thickness fringe on the rod at qy = 0, its reflected beam behind a stop
            # The brightest transverse column must lie on the predicted specular axis.
            line = np.where(usable[index], samples[index], -np.inf)
            if np.max(line[abs(offsets) <= 3]) < np.max(line[abs(offsets) >= 5]):
                continue
            # Count distinct detector pixels before axial smoothing. An isolated hot
            # pixel or a one-row spike has an apparent width after interpolation and smoothing.
            row, column = int(y[index]), int(x[index])
            region = np.s_[max(0, row-3):row+4, max(0, column-3):column+4]
            patch = np.where(valid[region], frame[region]-flank[index], 0.).clip(min=0.)
            if not _resolved_spot(patch, noise):
                continue
            arc_ratio = _arc_contrast(frame, valid, g, theta[index], width*theta[1], theta[1])
            if arc_ratio is None or arc_ratio >= .5:
                continue  # the half-height contour extends around a diffraction arc
            if rings and _on_ring(frame, valid, g, theta[index], width*theta[1], theta[1]):
                continue  # a ring goes on at this |q| away from the axis: a film reflection, not the reflected beam
            candidates.append((float(prominence), index, width, arc_ratio))
    candidates = [candidate for candidate in candidates if candidate[0] > _fringe_below(fringes, candidate[1])]
    candidates.sort(reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[1][0] >= .75*candidates[0][0]):
        return None
    prominence, index, width, arc_ratio = candidates[0]
    step_deg = math.degrees(theta[1])/2
    error = step_deg * max(1., width/2.355)
    # Store the measured signal around the chosen spot before smoothing and background removal.
    span = max(5, math.ceil(2 * width))
    trace = [{"position_px": (float(x[k]), float(y[k])), "centre_mean": float(centre[k]),
              "brighter_flank_mean": float(flank[k])}
             for k in range(max(0, index-span), min(len(theta), index+span+1)) if finite[k]]
    return IncidenceEstimate(math.degrees(theta[index])/2, error, (float(x[index]), float(y[index])),
                             {"scattering_angle_deg": math.degrees(theta[index]), "prominence": prominence,
                              "fwhm_scattering_deg": width*step_deg*2, "arc_to_axis_ratio": arc_ratio,
                              "axial_profile": trace, "direct_beam_px": (g.beam_center_x_px, g.beam_center_y_px)})


def _fringe_below(fringes, index: int) -> float:
    """The prominence of the nearest fringe ``(index, prominence)`` at a smaller scattering angle than ``index``
    (``0`` without one). Fringes fade towards larger angles, so a weaker maximum above them is one more fringe; the
    nearest one below, the weakest of them, is the bar: a reflected beam weakened by a stop above bright fringes near
    the Yoneda band is still found."""
    below = [(other, prominence) for other, prominence in fringes if other < index]
    return max(below)[1] if below else 0.


def _in_fringes(peak: int, peaks, prominences, prominence: float) -> bool:
    """Whether the maximum at ``peak`` is one of a series of nearly evenly spaced maxima along the axis — one on each
    side at nearly the same distance, or two on one side at about d and 2d (the shares of ``FRINGE_SHARE``): a film's
    thickness fringes along the rod at q_y = 0, or the maxima of a layered film along q_z. The reflected beam
    outshines the diffuse scattering around it by orders of magnitude; with it behind a stop, the brightest visible
    fringe would otherwise pass for it."""

    def sides(share: float) -> tuple[list[int], list[int]]:
        chosen = [int(other) - peak for other, size in zip(peaks, prominences)
                  if other != peak and size >= share * prominence]
        return sorted(-other for other in chosen if other < 0), sorted(other for other in chosen if other > 0)

    def even(first: float, second: float) -> bool:
        return abs(second - first) <= FRINGE_EVEN * max(first, second)

    near_below, near_above = sides(FRINGE_SHARE)
    if near_below and near_above and even(near_below[0], near_above[0]):
        return True
    for near, far in zip((near_below, near_above), sides(FRINGE_FAR)):
        beyond = [other for other in far if other > near[0]] if near else []
        if beyond and even(near[0], beyond[0] - near[0]):
            return True
    return False


def _crest(beside, peak: int, width: float) -> float:
    """How far the side strips rise at a candidate above their lowest level within two of its widths and three
    samples on either side (as a prominence): a band that crosses the axis rises there too, a reflected beam does not."""
    reach = int(math.ceil(2*max(width, 2.)))+3
    left, right = beside[max(0, peak-reach):peak+1], beside[peak:peak+reach+1]
    if not (np.isfinite(left).any() and np.isfinite(right).any()):
        return 0.
    return float(beside[peak]-max(np.nanmin(left), np.nanmin(right)))


def _local_noise(differences, peak: int, width: float, reach: int = 15) -> float:
    """The noise of the axial excess beside a candidate: the robust spread of its sample-to-sample differences within
    ``reach`` samples on either side of the peak's own width (0 when too few remain)."""
    half = int(math.ceil(max(width, 2.)))
    beside = np.r_[differences[max(0, peak-half-reach):max(0, peak-half)],
                   differences[min(len(differences), peak+half):min(len(differences), peak+half+reach)]]
    beside = beside[np.isfinite(beside)]
    if beside.size < 6:
        return 0.
    return float(1.4826*np.median(abs(beside-np.median(beside)))/math.sqrt(2))


def _incidence_at_band(g, row, critical_deg):
    # n·r̂=sin αc. The beam column of a tilted/rolled detector can have a transverse component.
    dy = (g.beam_center_y_px-row)*g.pixel_size_y_m
    along, across, up = g.rolled_detector_axes()[1]
    along, across, up = g.distance_m + dy*along, dy*across, dy*up
    plane = math.hypot(along, up)
    sine = math.hypot(plane, across)*math.sin(math.radians(critical_deg))/plane
    if abs(sine) > 1.:
        return math.nan
    return math.degrees(math.atan2(up, along)-math.asin(sine))


def _on_band(spot: IncidenceEstimate, band, g) -> bool:
    """A spot on the specular axis at the row of the Yoneda band found beside the axis, within two of their combined
    row errors: the band's crest at qy = 0 (a film with long lateral correlations is brightest there) can pass every
    test of a reflected beam, and a beamstop that hides the true specular spot leaves it the brightest thing on the
    axis. With αc known it gives no αi of its own: where the specular beam does fall on the band (αi = αc), the band
    gives the same angle, and the one row would count as two features."""
    spot_rows = math.radians(2*spot.error_deg)*g.distance_m/g.pixel_size_y_m  # (its error is in αi: half the angle)
    band_rows = band.error_rows if band.error_rows is not None and math.isfinite(band.error_rows) else 1.
    return abs(spot.position_px[1]-band.row) <= 2*math.hypot(band_rows, spot_rows)


def _combine(estimates):
    present = [(name, e) for name, e in estimates.items() if e is not None and e.deg > 0.]
    if not present:
        return None, None, "unavailable", ()
    if any(e is not None and e.deg < -3*e.error_deg for e in estimates.values()):
        # A sharp edge on the wrong side of the calibrated direct beam conflicts
        # with a positive-angle assignment. Preserve both observations for review.
        return None, None, "disagreement", ()
    # A unique largest mutually agreeing group. A tied choice requires a human assignment.
    for size in range(len(present), 0, -1):
        groups = [group for group in combinations(present, size)
                  if all(abs(a.deg-b.deg) <= 3*math.hypot(a.error_deg, b.error_deg)
                         for (_, a), (_, b) in combinations(group, 2))]
        if not groups:
            continue
        if len(groups) != 1:
            return None, None, "disagreement", ()
        names, values = zip(*groups[0])
        angles = np.array([e.deg for e in values])
        errors = np.array([e.error_deg for e in values])
        deg = float(np.average(angles, weights=errors**-2))
        # Same calibrated beam for all features. Preserve the best individual uncertainty;
        # inflate for excess inter-method scatter without assigning a weak edge equal weight.
        variance_factor = np.sum(((angles-deg)/errors)**2)/max(1, size-1)
        error = max(float(min(errors)), float(np.sqrt(variance_factor/np.sum(errors**-2))))
        if deg <= 3*error:
            return None, None, "unavailable", ()
        return deg, error, names[0] if size == 1 else "combined", names


def measure_incidence(data, geometry, *, valid, technique="giwaxs", roll_deg=None, critical_angle_deg=None,
                      alternatives=None):
    """Measure independently of the typed incidence, using positive αc only when specified. ``alternatives``:
    ``{name: αc}``, for each of which the αi the Yoneda band would give is reported (the layer is the person's
    choice)."""
    frame = np.asarray(data)
    if frame.ndim != 2 or np.shape(valid) != frame.shape:
        raise ValueError("Incidence measurement needs a two-dimensional frame and matching validity mask.")
    keep = np.asarray(valid, dtype=bool) & np.isfinite(frame)
    g = geometry.with_incidence(0.).with_sample_roll(geometry.sample_roll_deg if roll_deg is None else roll_deg)
    critical = g.critical_angle_deg if critical_angle_deg is None else float(critical_angle_deg)
    if not 0. <= critical < 90.:
        raise ValueError("The critical angle must be in [0, 90) degrees.")
    trace = fit_horizon_trace(frame, keep, g)
    horizon = None
    if trace is not None:
        horizon = IncidenceEstimate(trace.incidence_deg, trace.incidence_error_deg, trace.intercept_px,
                                    {"roll_deg": trace.roll.deg, "roll_error_deg": trace.roll.error_deg,
                                     "near_beam_deg": trace.near_beam_incidence_deg,
                                     "strip_edges_px": trace.strip_edges_px})
    specular = _specular(frame, keep, g, rings=technique == "giwaxs")
    yoneda = on_band = options = None
    if technique == "gisaxs" and min(frame.shape) >= 32:
        band = locate_yoneda(frame, keep, g, search_max_deg=3.+critical, require_peak=True)
        if band is not None:
            row = band.row
            if specular is not None and not band.at_end and _on_band(specular, band, g):
                on_band = {"deg": specular.deg, "error_deg": specular.error_deg, "position_px": specular.position_px,
                           "band_row_px": float(row), "used": not critical > 0}
                if critical > 0:
                    specular = None
            options = {}
            for name, angle in (alternatives or {}).items():
                if 0. < float(angle) < 90. and band.error_rows is not None and not band.at_end:
                    value = _incidence_at_band(g, row, float(angle))
                    spread = abs(_incidence_at_band(g, row+band.error_rows, float(angle))-value)
                    if math.isfinite(value) and math.isfinite(spread) and value > 0.:  # (αc above the band: not it)
                        options[name] = {"deg": value, "error_deg": spread, "critical_angle_deg": float(angle)}
            options = options or None
            if horizon is not None:
                # A Yoneda peak's illuminated flank supplies a roll direction but does
                # not locate the surface. Exclude edges within the peak and its smoothing span.
                edge = g.with_incidence(horizon.deg).with_sample_roll(trace.roll.deg).horizon_row()
                if abs(edge-row) <= 3*band.error_rows + 2*max(1.3, frame.shape[0]/200):
                    horizon = None
            if critical > 0:
                measured = _incidence_at_band(g, row, critical)
                error = abs(_incidence_at_band(g, row+band.error_rows, critical)-measured)
                if math.isfinite(measured) and math.isfinite(error) and error > 0:
                    yoneda = IncidenceEstimate(measured, error, (g.beam_center_x_px, row),
                        {"critical_angle_deg": critical, "row_error_px": band.error_rows,
                         "side_columns": band.side_columns, "search_rows": band.search_rows})
    result = _combine(dict(horizon=horizon, specular=specular, yoneda=yoneda))
    return IncidenceMeasurement(horizon, specular, yoneda, *result, g.sample_roll_deg, critical or None,
                                specular_on_band=on_band, yoneda_alternatives=options)
