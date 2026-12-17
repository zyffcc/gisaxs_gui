"""Tilt seeds from a narrow, bright, nearly complete ellipse in a transmission standard.

An ellipse is only a proposal. It neither identifies the standard nor determines
the order, beam centre or tilt sign by itself.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .guided_rings import N_SECTORS
from .models import CalibrationCandidate
from .standards import STANDARDS
from .tilt_fit import TILT_LIMIT_DEG


def _bright_ellipse(analysis, px, py):
    """Centre, semiaxes and major direction, in units of mean pitch, +y down."""
    signal, valid = analysis.signal, analysis.valid
    level = np.percentile(signal[valid], 99.94)
    bright = valid & (signal >= level)
    if not 120 <= np.count_nonzero(bright) <= 50000:
        return None
    rows, cols = np.nonzero(bright)
    pitch = .5 * (px + py)
    xy = np.column_stack([cols * (px / pitch), rows * (py / pitch)])
    mid = xy.mean(axis=0)
    x, y = (xy - mid).T
    design = np.column_stack([x*x, 2*x*y, y*y, x, y])
    guess, _, rank, _ = np.linalg.lstsq(design, np.ones(len(x)), rcond=None)
    if rank < 5:
        return None
    fit = least_squares(lambda v: design @ v - 1., guess, loss="cauchy", f_scale=.04, x_scale="jac",
                        max_nfev=60)
    if not fit.success:
        return None
    a, b, c, d, e = fit.x
    h = np.array([[a, b], [b, c]])
    vals, axes = np.linalg.eigh(h)
    if vals[0] <= 0 or vals[0] < .5 * vals[1]:
        return None
    shift = -.5 * np.linalg.solve(h, [d, e])
    radii = np.sqrt((1 + shift @ h @ shift) / vals)
    if radii[1] < 40 or radii[0] < 1.03 * radii[1]:
        return None
    mid += shift
    unit = (xy - mid) @ axes / radii
    close = np.abs(np.linalg.norm(unit, axis=1) - 1) * radii[1] <= 1.5
    if np.mean(close) < .9:
        return None
    angles = np.arctan2(unit[close, 1], unit[close, 0])
    if np.count_nonzero(np.histogram(angles, 36, range=(-np.pi, np.pi))[0]) < 32:
        return None
    return mid, radii, axes[:, 0]


def agbh_proposals(analysis, wavelength, px, py, rot3_deg, distance_range_mm):
    ellipse = _bright_ellipse(analysis, px, py)
    if ellipse is None:
        return
    mid, (major, minor), axis = ellipse
    pitch = .5 * (px + py)
    ratio = (minor / major)**2
    # In-plane offset u from the direct beam, g the projection of the incident direction.
    # A cone cuts the plane at |u|² - (g.u)² = t² (L + g.u)².
    for q in STANDARDS["agbh"].q_values_inv_angstrom[:3]:
        sine = wavelength * q / (4 * np.pi)
        if not 0 < sine < np.sqrt(.5):
            continue
        t = np.tan(2 * np.arcsin(sine))
        g2 = (1 - ratio) / (1 + t*t)
        length = minor / t * np.sqrt(ratio / (1 - g2))
        distance = float(length * pitch * 1000)
        if not distance_range_mm[0] <= distance <= distance_range_mm[1]:
            continue
        for sign in (1, -1):
            g = sign * np.sqrt(g2) * axis
            beta = np.arcsin(g[1])
            alpha = np.arcsin(-g[0] / np.cos(beta))
            rot1, rot2 = np.degrees([alpha, beta])
            if max(abs(rot1), abs(rot2)) > TILT_LIMIT_DEG:
                continue
            center = (mid - t*t * length * g / ratio) * pitch / [px, py]
            yield CalibrationCandidate("agbh", *map(float, center), distance, rot1_deg=float(rot1),
                                       rot2_deg=float(rot2), rot3_deg=rot3_deg, center_method="bright ellipse",
                                       valid_data_fraction=analysis.valid_fraction)


def supported_sequence(evidence):
    """Require the fundamental and three consecutive harmonics, each visible over half a turn."""
    return {0, 1, 2, 3} <= {item.theoretical_index for item in evidence
                           if item.match is not None and item.supporting_sectors >= N_SECTORS // 2}
