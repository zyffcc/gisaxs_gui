"""Align curves without manufacturing intensity across a detector gap."""

import numpy as np


def interpolate_curve(grid, x, y):
    """Linear in I between adjacent measurements, retaining both sides of every gap."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x)
    if not finite.all():
        x, y = x[finite], y[finite]
    if x.size < 2:
        return np.full_like(grid, np.nan, dtype=float)
    if not np.isfinite(y).all():
        y = np.where(np.isfinite(y), y, np.nan)
    if np.array_equal(grid, x):
        return y.copy()
    if np.any(np.diff(x) < 0):
        order = np.argsort(x, kind="stable")
        x, y = x[order], y[order]
    # Keep explicit NaNs in the interpolation input. Dropping them joins the edges of a hole.
    values = np.interp(grid, x, y, left=np.nan, right=np.nan)
    steps = np.diff(x)
    positive = steps[steps > 0]
    if positive.size < 2:
        return values
    # Missing rows have no NaN marker. Retain the ten-step database rule while allowing
    # the local spacing to grow, e.g. along a logarithmic grid.
    typical = np.median(positive)
    for i in np.flatnonzero(steps > 10 * typical):
        neighbours = [steps[j] for j in (i - 1, i + 1) if 0 <= j < steps.size and steps[j] > 0]
        if steps[i] > 10 * max(typical, min(neighbours, default=typical)):
            values[(grid > x[i]) & (grid < x[i + 1])] = np.nan
    return values
