"""How far each frame of a series lies from the frame before it and from a reference frame: the timeline of a
Series map, where a transition shows as a peak (as Xi-cam's Timeline draws the χ² of neighbouring frames).

The rows of a map are mean intensities without their σ, so the noise of every x column is taken from the series
itself: from the second differences of the column along the frames, ``s = 1.4826 · median|I[i+1] − 2 I[i] +
I[i−1]| / √6`` (a steady rise or fall cancels in them, and a jump of a few frames hardly moves the median), and no
column counts as quieter than the usual one (``column_noise``; below four frames: the square root of the level).
A series of at least ``2 · NOISE_BLOCK`` frames takes it in blocks of consecutive frames (``block_noise``): the noise
of a run whose intensity grows (or falls) grows with it, and one noise for the whole run puts the χ² of its quiet
first frames below 1 and of its last above. The difference of frames ``a`` and ``b`` is then

    χ² = Σₖ (I_a(k) − I_b(k))² / (s_a(k)² + s_b(k)²) / n

over the ``n`` columns where both have a value: about 1 for two frames that differ by noise alone, large where the
sample changed. A *jump* is a frame whose χ² to the
frame before is a local maximum above ``JUMP_LEAST`` and above the median of the series by more than
``JUMP_SPREAD`` robust deviations (at most ``MOST_JUMPS``, the largest).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

JUMP_SPREAD = 5.0
"""A jump stands above the median χ² of neighbouring frames by this many robust deviations (1.4826 × MAD)."""
JUMP_LEAST = 3.0
"""… and is at least this χ² (three times what noise alone gives): a quiet series has no jumps."""
MOST_JUMPS = 10
NOISE_SERIES = "second differences along the frames"
NOISE_BLOCK = 50
"""A block of consecutive frames whose noise is taken apart (``block_noise``): at least this many frames."""
MOST_BLOCKS = 20
NOISE_LEVEL = "square root of the level (fewer than four frames)"


def column_noise(image: np.ndarray) -> tuple[np.ndarray, str]:
    """``(noise of every column, how it was found)`` (module docstring): never below the usual column's."""
    image = np.asarray(image, dtype=float)
    rows = image.shape[0]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns without data: NaN
        if rows >= 4:
            noise = 1.4826 * np.nanmedian(np.abs(np.diff(image, n=2, axis=0)), axis=0) / math.sqrt(6.0)
            how = NOISE_SERIES
        else:
            noise = np.sqrt(np.abs(np.nanmean(image, axis=0)))
            how = NOISE_LEVEL
    usual = noise[np.isfinite(noise) & (noise > 0)]
    floor = float(np.median(usual)) if usual.size else 1.0
    return np.where(np.isfinite(noise), np.maximum(noise, floor), np.nan), how


def block_noise(image: np.ndarray) -> tuple[np.ndarray, str]:
    """``(noise of every row and column, how it was found)``: ``column_noise`` of each block of consecutive frames
    (``min(MOST_BLOCKS, rows // NOISE_BLOCK)`` blocks of nearly equal size) for the rows of that block, the whole
    series' where a block gives none (too few frames with values in it); below ``2 · NOISE_BLOCK`` frames, one
    block."""
    image = np.asarray(image, dtype=float)
    blocks = min(MOST_BLOCKS, image.shape[0] // NOISE_BLOCK)
    if blocks < 2:
        noise, how = column_noise(image)
        return np.broadcast_to(noise, image.shape), how
    whole = column_noise(image)[0]  # (for a column a block cannot give: frames without beam fill most of it)
    noise = np.empty(image.shape)
    for rows in np.array_split(np.arange(image.shape[0]), blocks):
        part = column_noise(image[rows])[0]
        noise[rows] = np.where(np.isfinite(part), part, whole)
    return noise, f"{NOISE_SERIES}, in {blocks} blocks of consecutive frames"


def difference_chi2(image: np.ndarray, rows_a: Sequence[int], rows_b: Sequence[int], noise: np.ndarray,
                    columns: Optional[np.ndarray] = None) -> np.ndarray:
    """χ² between row ``rows_a[i]`` and ``rows_b[i]`` of ``image`` for every i (NaN without a common column).
    ``noise``: of every column (one row), or of every row and column (``block_noise``)."""
    image = np.asarray(image, dtype=float)
    noise = np.broadcast_to(np.asarray(noise, dtype=float), image.shape)
    rows_a, rows_b = np.asarray(rows_a, dtype=int), np.asarray(rows_b, dtype=int)
    keep = np.ones(image.shape[1], dtype=bool) if columns is None else np.asarray(columns, dtype=bool)
    a, b = image[rows_a][:, keep], image[rows_b][:, keep]
    with np.errstate(all="ignore"):
        variance = noise[rows_a][:, keep] ** 2 + noise[rows_b][:, keep] ** 2
        terms = np.where(variance > 0, (a - b) ** 2 / variance, np.nan)
        both = np.isfinite(terms)
        count = both.sum(axis=1)
        total = np.where(both, terms, 0.0).sum(axis=1)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def jump_rows(values, *, spread: float = JUMP_SPREAD, least: float = JUMP_LEAST, most: int = MOST_JUMPS) -> tuple:
    """The rows whose value is a local maximum standing out of the others (module docstring), in row order."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size < 3:
        return ()
    median = float(np.median(finite))
    deviation = 1.4826 * float(np.median(np.abs(finite - median)))
    limit = max(median + spread * deviation, float(least))
    padded = np.concatenate([[-np.inf], np.where(np.isfinite(values), values, -np.inf), [-np.inf]])
    peaks = [row for row in range(values.size)
             if padded[row + 1] > limit and padded[row + 1] >= padded[row] and padded[row + 1] >= padded[row + 2]]
    chosen = sorted(peaks, key=lambda row: -values[row])[: int(most)]
    return tuple(sorted(chosen))


@dataclass(frozen=True)
class Timeline:
    """The χ² of every frame to the frame before it and to the reference frame (module docstring)."""

    neighbour: np.ndarray
    """χ² of row i to row i − 1 (NaN for the first row)."""
    reference: np.ndarray
    """χ² of every row to ``reference_row`` (0 there)."""
    reference_row: int
    jumps: tuple
    """Rows where the series jumps (``jump_rows`` of ``neighbour``)."""
    noise_from: str
    columns: int
    """How many x columns were compared."""
    frame_noise: bool = True
    """``False``: the frames show no noise from one to the next (``noiseless``), and χ² is not in units of noise."""


NOISELESS_RATIO = 1.0e-5
"""The usual column's noise from the series at most this share of its intensity: the frames show no noise from one to
the next (synthetic, interpolated or smoothed data: rounding alone), and χ² is not in units of noise. Counted
frames: the noise is 1/√I of the intensity, above this share up to 10¹⁰ counts."""


def noiseless(timeline: "Timeline") -> bool:
    """Whether the series shows no frame-to-frame noise (``NOISELESS_RATIO``): χ² is then not in units of noise."""
    return not timeline.frame_noise


def _frame_noise(image: np.ndarray, how: str) -> bool:
    """Whether the frames differ by noise from one to the next (``NOISELESS_RATIO``; always so below four rows, where
    the noise is the square root of the level)."""
    if not how.startswith(NOISE_SERIES):
        return True
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        typical = float(np.nanmedian(np.nanmedian(np.abs(np.diff(image, n=2, axis=0)), axis=0)))
        level = float(np.nanmedian(np.abs(image)))
    # (a NaN typical difference, every frame masked there: not taken as a series without noise)
    return not (math.isfinite(level) and level > 0 and math.isfinite(typical) and typical <= NOISELESS_RATIO * level)


def series_timeline(x: np.ndarray, image: np.ndarray, *, reference_row: int = 0,
                    x_range: Optional[Sequence[float]] = None) -> Timeline:
    """The timeline of the rows of ``image`` (on the columns ``x``; ``x_range``: only those inside it)."""
    image = np.asarray(image, dtype=float)
    rows = image.shape[0]
    if rows < 2:
        raise ValueError("A timeline needs at least two frames.")
    reference_row = int(np.clip(reference_row, 0, rows - 1))
    columns = np.ones(image.shape[1], dtype=bool)
    if x_range is not None:
        low, high = sorted(float(value) for value in x_range)
        x = np.asarray(x, dtype=float)
        columns = (x >= low) & (x <= high)
    compared = image[:, columns] if columns.any() else image
    noise, how = block_noise(compared)
    full = np.full(image.shape, np.nan)
    full[:, columns if columns.any() else slice(None)] = noise
    neighbour = np.full(rows, np.nan)
    neighbour[1:] = difference_chi2(image, range(1, rows), range(rows - 1), full)
    reference = difference_chi2(image, range(rows), [reference_row] * rows, full)
    return Timeline(neighbour, reference, reference_row, jump_rows(neighbour), how,
                    int(np.count_nonzero(np.isfinite(full).any(axis=0))), _frame_noise(compared, how))


__all__ = ["JUMP_LEAST", "JUMP_SPREAD", "MOST_BLOCKS", "MOST_JUMPS", "NOISE_BLOCK", "NOISE_LEVEL", "NOISE_SERIES",
           "NOISELESS_RATIO", "Timeline", "block_noise", "noiseless", "column_noise",
           "difference_chi2", "jump_rows", "series_timeline"]
