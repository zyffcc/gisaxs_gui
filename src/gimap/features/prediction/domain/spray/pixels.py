"""Which pixels of a frame count (Physics and Methods 13.4).

Besides the gaps and codes the reader knows, the isolated hot and dead pixels and defective lines of Analyze
(``shared/bad_pixels``), three things are left out, because a model that fits every cell would follow them:

* a pixel at the counter's limit or holding an overflow code (``COUNTER_LIMIT``): one such pixel can outweigh a frame;
* the specular spot, a disc around the place where α_f = α_i (it is not scattering, and often saturated);
* a shadow — the beamstop in front of the specular spot, its holder, a detector corner behind a flange. Along a row
  (one exit angle) the scattering changes slowly, so a block of pixels far darker than the median of its
  surroundings in the same rows lies in a shadow (``shadow``, found in the sum of the frames of the bare substrate).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

from src.gimap.shared.bad_pixels import find_bad_pixels

COUNTER_LIMIT = 1.0e6
"""Counts of one pixel in one frame: 20-bit counters end at 1 048 575 and write larger numbers as codes."""
SPECULAR_RADIUS_PX = 12.0
BLOCK_PX, REACH_PX = 4, 150
"""A shadow is looked for in blocks of 4 × 4 pixels, each compared with its rows up to 150 pixels to both sides."""
SHADOW_SHARE = 0.3
"""A block darker than this share of the median of its surroundings is in a shadow."""
SHADOW_COUNTS = 12.0
"""Counts a block of unshadowed surroundings must hold: fewer, and a dark block may be chance."""


def counted(data: np.ndarray, mask: np.ndarray | None, *, counting: bool) -> np.ndarray:
    """Pixels of one frame with a usable value. ``counting``: integer counts (negative values are codes)."""
    values = np.asarray(data)
    valid = np.isfinite(values) & (values < COUNTER_LIMIT)
    if counting:
        valid &= values >= 0
    if mask is not None:
        valid &= ~np.asarray(mask, bool)
    return valid & ~find_bad_pixels(values, valid, counts=counting).mask


def specular_spot(shape: tuple[int, int], sin_exit: np.ndarray, q_y: np.ndarray, alpha_deg: float) -> np.ndarray:
    """The disc around the specular spot: α_f = α_i, q_y = 0 (empty when it lies beside the detector)."""
    distance = np.abs(np.asarray(sin_exit, float) - math.sin(math.radians(alpha_deg)))
    column = int(np.argmin(np.abs(np.asarray(q_y, float)[shape[0] // 2])))
    row = int(np.argmin(distance[:, column]))
    if distance[row, column] > 1e-3 or abs(float(q_y[row, column])) > 0.05:
        return np.zeros(shape, bool)
    rows, columns = np.ogrid[: shape[0], : shape[1]]
    return (rows - row) ** 2 + (columns - column) ** 2 <= SPECULAR_RADIUS_PX**2


def shadow(total: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Pixels behind the beamstop, its holder or a flange, from the summed counts of frames at one angle."""
    rows, columns = (size // BLOCK_PX for size in total.shape)
    if rows < 3 or columns < 3:
        return np.zeros(total.shape, bool)
    cut = (slice(0, rows * BLOCK_PX), slice(0, columns * BLOCK_PX))
    shape = (rows, BLOCK_PX, columns, BLOCK_PX)
    count = valid[cut].reshape(shape).sum(axis=(1, 3))
    summed = np.where(valid, total, 0.0)[cut].reshape(shape).sum(axis=(1, 3))
    mean = np.divide(summed, count, out=np.full(summed.shape, np.nan), where=count > 0)
    around = _row_median(mean, REACH_PX // BLOCK_PX)
    dark = (count > 0) & (mean < SHADOW_SHARE * around) & (around * BLOCK_PX**2 >= SHADOW_COUNTS)
    dark = ndimage.binary_opening(dark, structure=np.ones((2, 2), bool))  # a single dark block is chance
    dark = ndimage.binary_dilation(dark, iterations=1)
    out = np.zeros(total.shape, bool)
    out[cut] = np.kron(dark, np.ones((BLOCK_PX, BLOCK_PX), bool))
    return out


def _row_median(blocks: np.ndarray, reach: int) -> np.ndarray:
    """Median of each block's rows (its own and the two next to it) over ``reach`` blocks to both sides; blocks
    without a valid pixel do not count."""
    padded = np.pad(blocks, ((1, 1), (reach, reach)), constant_values=np.nan)
    step = max(1, reach // 12)  # every third block or so is enough for a median, and much faster
    offsets = range(-reach, reach + 1, step)
    stack = [padded[1 + dr : padded.shape[0] - 1 + dr, reach + dc : reach + dc + blocks.shape[1]]
             for dr in (-1, 0, 1) for dc in offsets]
    values = np.sort(np.stack(stack, axis=-1), axis=-1)  # nan comes last: twice as fast as numpy.nanmedian
    count = values.shape[-1] - np.isnan(values).sum(axis=-1)
    below, above = np.maximum(count - 1, 0) // 2, np.minimum(count // 2, values.shape[-1] - 1)
    middle = (np.take_along_axis(values, below[..., None], axis=-1) + np.take_along_axis(values, above[..., None], axis=-1))
    return np.where(count > 0, 0.5 * middle[..., 0], 0.0)


__all__ = ["COUNTER_LIMIT", "counted", "shadow", "specular_spot"]
