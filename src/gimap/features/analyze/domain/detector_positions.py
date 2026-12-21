"""Frames of one sample taken with the detector at several positions, put on the pixel grid of one of them (the
reference) so that another frame fills the module gaps of the reference (Physics and Methods 4.13).

The detector moves; the beam, the sample and the beam stop stay. A frame taken with the detector moved by
(Δrow, Δcol) pixels shows what reference pixel (i, j) shows at its own pixel (i − Δrow, j − Δcol). The shift is applied
in whole pixels: no pixel is interpolated, counts stay counts, and the fraction left over is reported with the shift.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

MIN_OVERLAP = 0.05
"""A shift is considered only where the two frames overlap on at least this share of the reference's valid pixels:
at the edges of the search a few pixels correlate by chance."""
COARSE_PIXELS = 1_500_000
"""Frames larger than this are searched binned first (2×2, 3×3 … to below it) and the shift refined at full
resolution around the binned one: a 16-megapixel frame padded for the FFT would need gigabytes."""
DISTINCT_PX = 3
"""Another match is a local maximum of the match farther than this from the best (in the searched grid)."""

ALIKE = 0.05
"""Separate matches (farther than ``DISTINCT_PX``) within this share of the best are equal; of those, the one with the
largest overlap (the smallest move) is taken: a regular pattern (a lattice of spots, fringes) matches at every period,
the smaller overlaps a few % better by chance."""

REPEATS = 0.9
"""Another match at least this share of the best: the pattern repeats and the shift may be off by a period."""
BRIGHT_COUNTS = 20.0
"""Pixels compared for the agreement of two frames: at least this many counts in both (dose-scaled). Pixels of a
few counts give ratios of 0, 2 or ∞ that say nothing about the sample."""
BLOCK_PX = 16
"""The agreement compares blocks of this many pixels square, so that a shift rounded by a fraction of a pixel (a ring
or a Yoneda band moved by 0.3 px) does not look like a change of the sample."""
BLOCK_MIN_PIXELS = 32
"""Bright pixels a block needs to give a ratio."""


@dataclass(frozen=True)
class FoundShift:
    """The shift that best puts ``other`` on the reference: other(i − rows, j − cols) ≈ reference(i, j)."""

    rows: float
    """Δrow in pixels, with the sub-pixel estimate of a parabola through the best match and its neighbours."""
    cols: float
    score: float
    """Normalised cross-correlation of log(1 + I) over the overlap at the best whole-pixel shift (1: identical)."""
    second: float
    """The best other local maximum farther than ``DISTINCT_PX`` from it, in the searched grid."""
    overlap: int
    """Pixels valid in both frames at that shift."""
    repeat: Optional[tuple[int, int]] = None
    """(Δrow, Δcol) of another match at least ``REPEATS`` as good (the pattern repeats); ``None`` when there is none."""

    @property
    def whole(self) -> tuple[int, int]:
        return int(round(self.rows)), int(round(self.cols))

    @property
    def residual(self) -> float:
        """The larger fraction of a pixel the whole shift leaves (0 to 0.5)."""
        return residual(self.rows, self.cols)


def residual(rows: float, cols: float) -> float:
    """The larger of |Δrow − round(Δrow)| and |Δcol − round(Δcol)|: how far applied pixels are off."""
    return max(abs(rows - round(rows)), abs(cols - round(cols)))


def _transform(data: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """log(1 + I) on valid pixels, 0 elsewhere: rings and bands of very different brightness count alike."""
    return np.where(valid, np.log1p(np.maximum(np.nan_to_num(data, nan=0.0), 0.0)), 0.0)


def _bin(image: np.ndarray, valid: np.ndarray, factor: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean of the valid pixels of each ``factor``×``factor`` block; a block is valid with half of them valid."""
    if factor == 1:
        return image, valid
    rows, cols = (image.shape[0] // factor) * factor, (image.shape[1] // factor) * factor
    shape = (rows // factor, factor, cols // factor, factor)
    weight = valid[:rows, :cols].reshape(shape).sum(axis=(1, 3))
    total = np.where(valid, image, 0.0)[:rows, :cols].reshape(shape).sum(axis=(1, 3))
    kept = weight >= factor * factor / 2
    return np.where(kept, total / np.maximum(weight, 1), 0.0), kept


def _correlations(fixed, fixed_valid, moving, moving_valid):
    """Normalised cross-correlation of ``moving`` shifted by every (Δrow, Δcol) against ``fixed``, only over the
    pixels valid in both (Padfield, IEEE Trans. Image Process. 21, 2706 (2012)), and the overlap counts; index
    (Δrow mod size, Δcol mod size). Gaps and masks carry no weight, so the stationary gaps of the two frames cannot
    pull the match to (0, 0)."""
    shape = tuple(2 * n for n in fixed.shape)  # zero padding: no wrap-around
    fft, ifft = np.fft.rfft2, np.fft.irfft2
    m_f, m_m = fixed_valid.astype(float), moving_valid.astype(float)
    f, m = fixed * m_f, moving * m_m
    F, F2, Mf = fft(f, shape), fft(f * f, shape), fft(m_f, shape)
    M, M2, Mm = fft(m, shape), fft(m * m, shape), fft(m_m, shape)

    def corr(a, b):  # Σ_x a(x) b(x − u): the moving frame shifted by u
        return ifft(a * np.conj(b), shape)

    overlap = np.rint(corr(Mf, Mm))
    with np.errstate(invalid="ignore", divide="ignore"):
        n = np.maximum(overlap, 1.0)
        sum_f, sum_m = corr(F, Mm), corr(Mf, M)
        numerator = corr(F, M) - sum_f * sum_m / n
        var_f = corr(F2, Mm) - sum_f ** 2 / n
        var_m = corr(Mf, M2) - sum_m ** 2 / n
        flat = (var_f <= 1e-7 * n) | (var_m <= 1e-7 * n)  # a featureless overlap, or FFT rounding left over
        score = numerator / np.sqrt(np.maximum(var_f, 1e-300) * np.maximum(var_m, 1e-300))
    score = np.where(np.isfinite(score) & ~flat & (score <= 1.0 + 1e-3), score, -np.inf)
    return score, overlap


def _local_maxima(score: np.ndarray) -> np.ndarray:
    """Where ``score`` is at least each of its 8 neighbours (the grid of shifts wraps around)."""
    top = np.isfinite(score)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                top &= score >= np.roll(np.roll(score, dr, axis=0), dc, axis=1)
    return top


def _signed(index: int, size: int) -> int:
    return index - size if index > size // 2 else index


def _direct_score(fixed, fixed_valid, moving, moving_valid, rows: int, cols: int) -> tuple[float, int]:
    """The normalised correlation at one whole shift, summed directly (the refinement at full resolution)."""
    h, w = fixed.shape
    r0, r1 = max(0, rows), min(h, h + rows)
    c0, c1 = max(0, cols), min(w, w + cols)
    if r1 <= r0 or c1 <= c0:
        return -math.inf, 0
    a = fixed[r0:r1, c0:c1]
    b = moving[r0 - rows:r1 - rows, c0 - cols:c1 - cols]
    both = fixed_valid[r0:r1, c0:c1] & moving_valid[r0 - rows:r1 - rows, c0 - cols:c1 - cols]
    count = int(both.sum())
    if count < 2:
        return -math.inf, count
    a, b = a[both], b[both]
    a, b = a - a.mean(), b - b.mean()
    scale = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    return (float(np.dot(a, b)) / scale if scale > 0 else -math.inf), count


def _parabola(left: float, centre: float, right: float) -> float:
    """The offset (−0.5 to 0.5) of the top of a parabola through three equally spaced values."""
    curvature = left - 2.0 * centre + right
    if not all(math.isfinite(v) for v in (left, centre, right)) or curvature >= 0:
        return 0.0
    return float(np.clip(0.5 * (left - right) / curvature, -0.5, 0.5))


def find_shift(reference: np.ndarray, reference_valid: np.ndarray, other: np.ndarray, other_valid: np.ndarray,
               *, max_shift: Optional[int] = None) -> Optional[FoundShift]:
    """The shift of ``other`` against ``reference`` (frames of one detector, same shape), from the overlap of their
    valid pixels; ``None`` when no shift overlaps enough. ``max_shift``: the largest |Δrow| and |Δcol| searched."""
    if reference.shape != other.shape:
        raise ValueError("The frames must come from the same detector (the same shape).")
    reference_valid = np.asarray(reference_valid, bool) & np.isfinite(reference)
    other_valid = np.asarray(other_valid, bool) & np.isfinite(other)
    fixed, moving = _transform(reference, reference_valid), _transform(other, other_valid)
    least = max(16, int(MIN_OVERLAP * reference_valid.sum()))
    factor = max(1, math.ceil(math.sqrt(reference.size / COARSE_PIXELS)))
    small_f, small_fv = _bin(fixed, reference_valid, factor)
    small_m, small_mv = _bin(moving, other_valid, factor)
    score, overlap = _correlations(small_f, small_fv, small_m, small_mv)
    score[overlap * factor * factor < least] = -np.inf
    size_r, size_c = score.shape
    rows_grid = np.array([_signed(i, size_r) for i in range(size_r)])[:, None]
    cols_grid = np.array([_signed(j, size_c) for j in range(size_c)])[None, :]
    if max_shift is not None:
        limit = max(1, int(max_shift) // factor + 1)
        score[(np.abs(rows_grid) > limit) | (np.abs(cols_grid) > limit)] = -np.inf
    highest = float(np.max(score))
    if not np.isfinite(highest):
        return None
    peaks = _local_maxima(score)
    at = np.unravel_index(int(np.argmax(score)), score.shape)
    separate = ((np.abs(rows_grid - rows_grid[at[0], 0]) > DISTINCT_PX)
                | (np.abs(cols_grid - cols_grid[0, at[1]]) > DISTINCT_PX))
    alike = peaks & separate & (score >= highest - ALIKE * abs(highest))
    alike[at] = True
    best = np.unravel_index(int(np.argmax(np.where(alike, overlap, -1.0))), score.shape)
    coarse_r, coarse_c = int(rows_grid[best[0], 0]), int(cols_grid[0, best[1]])
    far = (np.abs(rows_grid - coarse_r) > DISTINCT_PX) | (np.abs(cols_grid - coarse_c) > DISTINCT_PX)
    others = np.where(far & peaks, score, -np.inf)
    second_at = np.unravel_index(int(np.argmax(others)), score.shape)
    second = float(others[second_at])
    repeat = None
    if math.isfinite(second) and second >= REPEATS * float(score[best]):
        repeat = (int(rows_grid[second_at[0], 0]) * factor, int(cols_grid[0, second_at[1]]) * factor)
    # refine at full resolution around the binned shift
    results = {}

    def at(r, c):
        if (r, c) not in results:
            value, count = _direct_score(fixed, reference_valid, moving, other_valid, r, c)
            results[(r, c)] = (value if count >= least else -math.inf, count)
        return results[(r, c)][0]

    centre = (coarse_r * factor, coarse_c * factor)
    reach = factor if factor > 1 else 0
    candidates = [(centre[0] + dr, centre[1] + dc)
                  for dr in range(-reach, reach + 1) for dc in range(-reach, reach + 1)]
    rows_best, cols_best = max(candidates, key=lambda rc: at(*rc))
    top = at(rows_best, cols_best)
    if not math.isfinite(top):
        return None
    sub_r = _parabola(at(rows_best - 1, cols_best), top, at(rows_best + 1, cols_best))
    sub_c = _parabola(at(rows_best, cols_best - 1), top, at(rows_best, cols_best + 1))
    return FoundShift(rows_best + sub_r, cols_best + sub_c, top, second, results[(rows_best, cols_best)][1], repeat)


def shifted(data: np.ndarray, valid: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """``data`` moved onto the reference grid by whole pixels: out(i, j) = data(i − rows, j − cols); what falls outside
    the grid is dropped, what nothing covers is invalid (NaN)."""
    h, w = data.shape
    out = np.full((h, w), np.nan, dtype=np.float64)
    kept = np.zeros((h, w), dtype=bool)
    r0, r1 = max(0, rows), min(h, h + rows)
    c0, c1 = max(0, cols), min(w, w + cols)
    if r1 > r0 and c1 > c0:
        source = (slice(r0 - rows, r1 - rows), slice(c0 - cols, c1 - cols))
        out[r0:r1, c0:c1] = data[source]
        kept[r0:r1, c0:c1] = np.asarray(valid, bool)[source]
    kept &= np.isfinite(out)
    out[~kept] = np.nan
    return out, kept


def shifted_valid(valid: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """The pixels with data of a frame moved as ``shifted`` moves it."""
    valid = np.asarray(valid, bool)
    h, w = valid.shape
    out = np.zeros((h, w), dtype=bool)
    r0, r1 = max(0, rows), min(h, h + rows)
    c0, c1 = max(0, cols), min(w, w + cols)
    if r1 > r0 and c1 > c0:
        out[r0:r1, c0:c1] = valid[r0 - rows:r1 - rows, c0 - cols:c1 - cols]
    return out


@dataclass(frozen=True)
class Combined:
    """Frames on the reference grid combined pixel by pixel."""

    data: np.ndarray
    """Î = d_ref · Σ_k I_k / Σ_k d_k over the frames k valid at the pixel (d: the dose, exposure × monitor): counts
    per the reference's dose; NaN where no frame is valid."""
    valid: np.ndarray
    sigma: np.ndarray
    """d_ref · √(Σ_k max(I_k, 1)) / Σ_k d_k: the counting error of Î (one count where a frame has none)."""
    coverage: np.ndarray
    """How many frames are valid at each pixel."""
    filled: int
    """Pixels valid now that were not valid in the reference."""


def combine(frames: Sequence[tuple[np.ndarray, np.ndarray, float]]) -> Combined:
    """``frames``: ``(counts, valid, dose)`` on the reference grid, the reference first. Each pixel is the sum of the
    counts of the frames valid there over the sum of their doses, times the reference's dose — the least-variance
    estimate when doses differ, the mean when they are equal."""
    if not frames:
        raise ValueError("No frames to combine.")
    reference_dose = float(frames[0][2])
    shape = np.shape(frames[0][0])
    counts = np.zeros(shape, dtype=np.float64)
    variance = np.zeros(shape, dtype=np.float64)
    dose = np.zeros(shape, dtype=np.float64)
    coverage = np.zeros(shape, dtype=np.uint16)
    for data, valid, frame_dose in frames:
        if np.shape(data) != shape:
            raise ValueError("The frames must come from the same detector (the same shape).")
        if not (math.isfinite(frame_dose) and frame_dose > 0):
            raise ValueError("Each frame needs a positive dose (exposure × monitor).")
        usable = np.asarray(valid, bool) & np.isfinite(data)
        values = np.where(usable, data, 0.0)
        counts += values
        variance += np.where(usable, np.maximum(values, 1.0), 0.0)
        dose += np.where(usable, float(frame_dose), 0.0)
        coverage += usable.astype(np.uint16)
    valid = coverage > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        data = np.where(valid, reference_dose * counts / dose, np.nan)
        sigma = np.where(valid, reference_dose * np.sqrt(variance) / dose, np.nan)
    first_valid = np.asarray(frames[0][1], bool) & np.isfinite(frames[0][0])
    return Combined(data, valid, sigma, coverage, int(np.count_nonzero(valid & ~first_valid)))


@dataclass(frozen=True)
class Agreement:
    """How a moved frame, on the reference grid and scaled to the reference's dose, compares with the reference
    where both are bright."""

    ratio: float
    """Σ moved / Σ reference over the bright pixels of both (1: the same intensity)."""
    excess: Optional[float]
    """The relative scatter of the block ratios beyond counting statistics (0: none): structure in the ratio, as
    a moved sample, beam damage or another αi leave; ``None`` with fewer than 4 blocks to compare."""
    pixels: int
    blocks: int


def _bright(reference, reference_valid, moved, moved_valid, scale: float):
    """``moved`` times ``scale`` and the pixels where it and the reference both have at least ``BRIGHT_COUNTS``."""
    scaled = np.asarray(moved, float) * float(scale)
    both = (np.asarray(reference_valid, bool) & np.asarray(moved_valid, bool)
            & np.isfinite(reference) & np.isfinite(scaled))
    return scaled, both & (np.nan_to_num(reference) >= BRIGHT_COUNTS) & (np.nan_to_num(scaled) >= BRIGHT_COUNTS)


def agreement(reference: np.ndarray, reference_valid: np.ndarray, moved: np.ndarray, moved_valid: np.ndarray,
              dose_ratio: float) -> Optional[Agreement]:
    """``moved`` (on the reference grid) times ``dose_ratio`` (reference dose / its dose) against ``reference``;
    ``None`` without enough bright pixels in common. The pattern is compared after the overall ratio is taken out:
    with a wrong dose the bright pixels would be chosen by one frame's noise alone, and faint blocks would scatter."""
    scaled, bright = _bright(reference, reference_valid, moved, moved_valid, dose_ratio)
    pixels = int(bright.sum())
    if pixels < BLOCK_MIN_PIXELS:
        return None
    ratio = float(scaled[bright].sum() / np.asarray(reference)[bright].sum())
    scale = float(dose_ratio) / ratio if math.isfinite(ratio) and ratio > 0 else float(dose_ratio)
    scaled, bright = _bright(reference, reference_valid, moved, moved_valid, scale)
    if int(bright.sum()) < BLOCK_MIN_PIXELS:
        return Agreement(ratio, None, pixels, 0)
    a, b = np.where(bright, reference, 0.0), np.where(bright, scaled, 0.0)
    h, w = (reference.shape[0] // BLOCK_PX) * BLOCK_PX, (reference.shape[1] // BLOCK_PX) * BLOCK_PX
    shape = (h // BLOCK_PX, BLOCK_PX, w // BLOCK_PX, BLOCK_PX)
    sum_a = a[:h, :w].reshape(shape).sum(axis=(1, 3))
    sum_b = b[:h, :w].reshape(shape).sum(axis=(1, 3))
    count = bright[:h, :w].reshape(shape).sum(axis=(1, 3))
    use = count >= BLOCK_MIN_PIXELS
    blocks = int(use.sum())
    if blocks < 4:
        return Agreement(ratio, None, pixels, blocks)
    ratios = sum_b[use] / sum_a[use] / float(b.sum() / a.sum())
    spread = float(np.subtract(*np.percentile(ratios, [75, 25])) / 1.349)
    counting = float(np.median(np.sqrt(1.0 / sum_a[use] + scale / sum_b[use])))
    excess = math.sqrt(max(spread ** 2 - counting ** 2, 0.0))
    return Agreement(ratio, excess, pixels, blocks)


__all__ = ["Agreement", "BLOCK_PX", "BRIGHT_COUNTS", "Combined", "FoundShift", "MIN_OVERLAP", "agreement", "combine",
           "find_shift", "residual", "shifted"]
