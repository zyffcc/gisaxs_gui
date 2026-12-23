"""A batch window that moves with its one peak (Physics and Methods 7.14).

While islands grow, the correlation peak of a GISAXS series moves inward and narrows with its q (q ≈ 2π/D, its width
∝ q), so a window set on one frame cuts the peak off in later frames or holds the central tail. With one starting peak
each frame's window is the reference window scaled by the peak's last trusted position, always from the reference
(never multiplied frame by frame):

    s_k = q_trusted / q_ref,   a_k = max(q_floor, s_k · a_ref),   b_k = min(q_ceil, s_k · b_ref)

q_ref is the peak's position in the first frame it was fitted well in (until then s_k = 1): a starting peak placed by
eye is no reference.
q_floor and q_ceil are the lowest and highest measured q > 0 of the frame's cut. q_trusted moves only with a fit that
converged, whose peak stands out (area at least 3 × its error) and is at no limit, and that moved by at most ``JUMP``
and widened or narrowed by at most ``WIDTH_STEP`` from the last trusted frame; otherwise the window stays, and the
frame's note says why when the peak jumped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Optional, Sequence

import numpy as np

from ..domain.peak_window import AS_WIDE, AT_EDGE, HALO_NONE, NOT_SIGNIFICANT
from .peak_window import WindowCurve, WindowResult, WindowSetup

JUMP = 0.25
"""Largest relative move of the peak from the last trusted frame that moves the window (a larger one: another peak)."""
WIDTH_STEP = 2.5
"""Largest factor by which the peak's FWHM may change from the last trusted frame and still move the window."""
LEAST_POINTS = 8
"""Fewest measured points a moved window must hold to be fitted."""
WINDOW_COLUMNS = ("window from (1/A)", "window to (1/A)")
"""The window of each frame, in the rows of a batch whose window moved with the peak."""

CLIPPED_LOW = "the moving window was clipped at the lowest measured q of the cut ({edge} Å⁻¹)"
CLIPPED_HIGH = "the moving window was clipped at the highest measured q of the cut ({edge} Å⁻¹)"
TOO_FEW = ("not fitted: the moving window, {low}–{high} Å⁻¹, holds {n} measured points (at least "
           f"{LEAST_POINTS} needed)")
JUMPED = ("the window stayed: the peak moved by {share} % from the last frame it was followed in (at most 25 %); check "
          "whether another peak entered the window")
WIDENED = ("the window stayed: the peak's FWHM changed {factor}-fold from the last frame it was followed in (at most "
           "2.5-fold)")
FOLLOW_TEMPLATES = (CLIPPED_LOW, CLIPPED_HIGH, TOO_FEW, JUMPED, WIDENED)
"""The notes of a frame whose window moved with the peak (English: they go into the batch table)."""
FOLLOWED = ("window: moved with the peak's q from {first} to {last} 1/A (each frame's window is the reference window "
            "scaled by the peak's q in the last frame it was fitted well in, Physics and Methods 7.14)")
"""The ``#`` line and the README line of a batch whose window moved."""


def can_follow(setup: Optional[WindowSetup]) -> bool:
    """A window that can move with its peak: one starting peak, no halo, the window on the side q > 0."""
    return (setup is not None and len(setup.seeds) == 1 and setup.halo == HALO_NONE and setup.window[0] > 0
            and math.isfinite(_seed_q(setup.seeds[0])) and _seed_q(setup.seeds[0]) > 0)


def _seed_q(seed: Any) -> float:
    try:
        return float(seed["center"]) if isinstance(seed, dict) else float(seed)
    except (TypeError, ValueError, KeyError):
        return math.nan


def _scaled_seed(seed: Any, scale: float, low: float, high: float) -> Any:
    q = min(max(_seed_q(seed) * scale, low), high)
    return dict(seed, center=q) if isinstance(seed, dict) else q


@dataclass
class WindowFollower:
    """The window of every frame of a batch, moved with the peak (``setup_for``) and updated from each fit
    (``update``)."""

    reference: WindowSetup
    q_ref: float = math.nan
    """The peak's position in the first frame it was fitted well in (NaN until then)."""
    trusted_q: float = math.nan
    trusted_fwhm: float = math.nan

    @classmethod
    def start(cls, setup: Optional[WindowSetup]) -> Optional["WindowFollower"]:
        """The follower of ``setup``; ``None`` when its window cannot move (``can_follow``)."""
        return cls(setup) if can_follow(setup) else None

    @property
    def scale(self) -> float:
        """``trusted_q / q_ref``; 1 until a frame was fitted well."""
        return self.trusted_q / self.q_ref if math.isfinite(self.q_ref) and self.q_ref > 0 else 1.0

    def setup_for(self, curve: WindowCurve) -> tuple[Optional[WindowSetup], list[str]]:
        """This frame's set-up: the reference window and starting peak scaled by ``trusted_q / q_ref`` and clipped to
        the cut's measured q > 0, with the notes of a clipped window; ``(None, [TOO_FEW])`` when the window holds
        fewer than ``LEAST_POINTS`` measured points."""
        q = np.asarray(curve.q, dtype=float)
        measured = q[np.isfinite(q) & np.isfinite(np.asarray(curve.intensity, dtype=float)) & (q > 0)]
        scale = self.scale
        wanted = tuple(scale * edge for edge in self.reference.window)
        def too_few(points: int) -> list[str]:  # (the window as it would have been, not clipped past itself)
            return [TOO_FEW.format(low=f"{wanted[0]:.4g}", high=f"{wanted[1]:.4g}", n=points)]

        if not measured.size:
            return None, too_few(0)
        floor, ceil = float(measured.min()), float(measured.max())
        notes = []
        if wanted[0] < floor:
            notes.append(CLIPPED_LOW.format(edge=f"{floor:.4g}"))
        if wanted[1] > ceil:
            notes.append(CLIPPED_HIGH.format(edge=f"{ceil:.4g}"))
        low, high = max(wanted[0], floor), min(wanted[1], ceil)
        points = int(np.count_nonzero((measured >= low) & (measured <= high))) if low < high else 0
        if points < LEAST_POINTS:
            return None, too_few(points)
        seeds = tuple(_scaled_seed(seed, scale, low, high) for seed in self.reference.seeds)
        return replace(self.reference, window=(low, high), seeds=seeds), notes

    def update(self, result: Optional[WindowResult]) -> list[str]:
        """Move ``trusted_q`` with this frame's fit when it can be trusted; the note of a peak that jumped or changed
        its width too much (the window then stays)."""
        if result is None or not result.ok or len(result.rows) != 1:
            return []
        row = result.rows[0]
        said = row.note.split("; ")
        if any(word in said for word in (AT_EDGE, AS_WIDE, NOT_SIGNIFICANT)):
            return []
        if not (math.isfinite(row.q) and row.q > 0):
            return []
        if not math.isfinite(self.q_ref):  # the first frame fitted well is the reference
            self.q_ref = self.trusted_q = float(row.q)
            self.trusted_fwhm = float(row.fwhm) if math.isfinite(row.fwhm) and row.fwhm > 0 else math.nan
            return []
        moved = row.q / self.trusted_q - 1.0
        if abs(moved) > JUMP:
            return [JUMPED.format(share=f"{100 * abs(moved):.0f}")]
        if math.isfinite(self.trusted_fwhm) and math.isfinite(row.fwhm) and row.fwhm > 0 and self.trusted_fwhm > 0:
            factor = max(row.fwhm / self.trusted_fwhm, self.trusted_fwhm / row.fwhm)
            if factor > WIDTH_STEP:
                return [WIDENED.format(factor=f"{factor:.2g}")]
        self.trusted_q = float(row.q)
        if math.isfinite(row.fwhm) and row.fwhm > 0:
            self.trusted_fwhm = float(row.fwhm)
        return []


def with_window(values: dict[str, Any], window: Sequence[float], notes: Sequence[str]) -> dict[str, Any]:
    """A batch row with its frame's window (``WINDOW_COLUMNS``) before its note, and ``notes`` added to the note."""
    row = {key: value for key, value in values.items() if key != "note"}
    row[WINDOW_COLUMNS[0]], row[WINDOW_COLUMNS[1]] = (float(edge) for edge in window)
    row["note"] = "; ".join(part for part in (*notes, values.get("note") or "") if part)
    return row


def moved_windows(frames: Sequence[dict]) -> tuple[Optional[tuple], Optional[tuple]]:
    """The first and the last window of the batch's ``frames`` (each with its ``window``), or ``(None, None)`` when the
    window did not move."""
    windows = [tuple(frame["window"]) for frame in frames if frame.get("window")]
    if len(windows) < 2 or all(np.allclose(window, windows[0], rtol=1e-6) for window in windows):
        return None, None
    if np.allclose(windows[0], windows[-1], rtol=1e-6):  # moved and came back: the two farthest apart
        return min(windows), max(windows)
    return windows[0], windows[-1]


def followed_line(frames: Sequence[dict]) -> str:
    """``FOLLOWED`` with the first and last window of the batch's ``frames`` (each with its ``window``), or ""."""
    first, last = moved_windows(frames)
    if first is None:
        return ""
    return FOLLOWED.format(first=f"{first[0]:.4g}-{first[1]:.4g}", last=f"{last[0]:.4g}-{last[1]:.4g}")


__all__ = [
    "CLIPPED_HIGH", "CLIPPED_LOW", "FOLLOWED", "FOLLOW_TEMPLATES", "JUMP", "JUMPED", "LEAST_POINTS", "TOO_FEW",
    "WIDENED", "WIDTH_STEP",
    "WINDOW_COLUMNS", "WindowFollower", "can_follow", "followed_line", "moved_windows", "with_window",
]
