"""Whether the Yoneda band of a GISAXS series moved during the run (Physics and Methods 11.17).

Each row of a Series map keeps where the frame's Yoneda band lay (``RowFacts.yoneda``: its row and exit angle, as
``locate_yoneda`` finds it with the nominal αi) and the edges of a horizontal cut held for every frame
(``RowFacts.held_rows``). The band lies at αf = αc of the film above the sample horizon, which lies αi above the direct
beam: it moves on the detector when the critical angle of the film changes (a film that forms, grows denser, or whose
band takes over from the substrate's) or when αi does (a stage that tilts as it heats, a sample that bends as it
dries). In the second case the exit angles of those frames are off by as much, and so is qz corrected for refraction;
qz of a pixel in vacuum, about k (αi + αf), is not. A cut held at the rows of one frame (the usual way, so that every
frame is cut alike) then no longer lies on the band: fine for one exit angle in every frame, not for following the
band.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

LEAST_ROWS = 6
"""Rows with a Yoneda band needed to say whether it moved."""
ENDS, MOST_ENDS = 3, 15
"""The rows of each median: a fifth of the rows, at least ``ENDS`` (one frame whose band was found elsewhere does not
move the median) and at most ``MOST_ENDS`` (the first frames are the start of the run, also in a long one)."""
MOVED_ROWS = 2.0
MOVED_DEG = 0.01
"""The band moved when a median of rows lies this many detector rows and this many degrees of exit angle or more from
that of the first rows (the degrees keep the jitter of a small-pixel detector far away from being said)."""
OUTSIDE_SHARE = 0.1
"""A held cut misses the band when the band lies outside it in this share of the rows or more (and at least two)."""
FAR_WIDTHS, FAR_ROWS, LEAST_FAR_ROWS = 1.5, 5.0, 3
"""It also misses the band of a frame whose band lies farther from the cut's centre than ``FAR_WIDTHS`` widths of the
cut and ``FAR_ROWS`` detector rows, also of one such frame and in a series of ``LEAST_FAR_ROWS`` frames with a band or
more (a frame taken at another αi, or whose film differs)."""
MEDIAN_ERRORS = 2.0
"""A running median lies outside the cut when it lies beyond an edge by more than this many of its errors."""
FAR_JITTERS = 5.0
"""… and farther than this many times the scatter of the band's row from frame to frame (1.4826 · median |Δ²row| / √6;
frames of few counts: their band is found several rows apart; five, since three would be crossed by chance in hundreds
of frames)."""

MISSES = ("The Yoneda band lies outside the horizontal cut held at rows {low}–{high} in {n} frames ({frames}): tick "
          "“Find the cut again in every frame” to follow the band, or keep the cut to compare one exit angle in every "
          "frame")
MISSES_ONE = ("The Yoneda band lies outside the horizontal cut held at rows {low}–{high} in frame {frames}: tick "
              "“Find the cut again in every frame” to follow the band, or keep the cut to compare one exit angle in "
              "every frame")
CHANGED = {
    "down": ("The Yoneda band moved down the detector, towards the horizon, by as much as {rows} detector rows "
             "({deg}° of exit angle) from where it lay in the first frames (most at frames {frames}). Three things "
             "move it: a change of the film's critical angle (growth, densification, the film's band taking over "
             "from the substrate's); a change in the size of the particles, whose form factor then falls faster or "
             "slower with qz and moves the band's brightest row below αc by more or less; or a change of αi, which "
             "shifts the exit angles of those frames and qz corrected for refraction by as much. Measure from "
             "frame (Geometry) on a first and a late frame tells the last apart by the reflected beam or the "
             "shadow edge: the same αi on both means the sample changed (an αi from the Yoneda band moves with "
             "the band and tells nothing here)."),
    "up": ("The Yoneda band moved up the detector, away from the horizon, by as much as {rows} detector rows "
           "({deg}° of exit angle) from where it lay in the first frames (most at frames {frames}). Three things "
           "move it: a change of the film's critical angle (growth, densification, the film's band taking over "
           "from the substrate's); a change in the size of the particles, whose form factor then falls faster or "
           "slower with qz and moves the band's brightest row below αc by more or less; or a change of αi, which "
           "shifts the exit angles of those frames and qz corrected for refraction by as much. Measure from "
           "frame (Geometry) on a first and a late frame tells the last apart by the reflected beam or the "
           "shadow edge: the same αi on both means the sample changed (an αi from the Yoneda band moves with "
           "the band and tells nothing here)."),
}
"""Said when the band moved (``YonedaDrift.moved``), by its direction on the detector (+ rows: down)."""


SPECULAR = ("The specular reflection lies in the horizontal cut in {n} frames ({frames}, αi {alpha}°): there the "
            "peak at qy = 0 includes the reflected beam, not lateral structure, and a stage or odd frame may be the "
            "beam crossing the cut")
SPECULAR_ONE = ("The specular reflection lies in the horizontal cut in frame {frames} (αi {alpha}°): there the peak "
                "at qy = 0 includes the reflected beam, not lateral structure, and an odd frame may be the beam "
                "crossing the cut")


@dataclass(frozen=True)
class SpecularRows:
    """The frames of a map of the horizontal cut whose cut holds the specular reflection (Physics and Methods 8.7)."""

    frames: tuple[int, ...]
    alphas: tuple[float, float]
    """The lowest and highest αi of those frames (°)."""

    def alpha_text(self) -> str:
        low, high = self.alphas
        return f"{low:.3g}" if round(low, 4) == round(high, 4) else f"{low:.3g}–{high:.3g}"

    def notice(self) -> tuple[str, dict]:
        if len(self.frames) == 1:
            return SPECULAR_ONE, {"frames": runs(self.frames), "alpha": self.alpha_text()}
        return SPECULAR, {"n": len(self.frames), "frames": runs(self.frames), "alpha": self.alpha_text()}

    def line(self) -> str:
        """The ``#`` line of the exports (English)."""
        alpha = self.alpha_text().replace("–", "-")
        where = "frame" if len(self.frames) == 1 else "frames"
        return (f"in the horizontal cut in {where} {runs(self.frames, 40)} (alpha_i {alpha} deg): the peak at qy = 0 "
                f"there includes the reflected beam")

    def record(self) -> dict:
        """For the JSON record of the map."""
        return {"frames": list(self.frames), "alpha_i_deg_range": [round(value, 6) for value in self.alphas]}


def specular_rows(series) -> Optional[SpecularRows]:
    """The frames of a map of the horizontal GISAXS cut whose cut holds the specular reflection (``None``: none,
    or another curve)."""
    if getattr(series, "curve", "") != "horizontal":
        return None
    found = [fact for fact in getattr(series, "facts", ()) if getattr(fact, "specular", None) is not None]
    if not found:
        return None
    alphas = sorted(float(fact.specular[0]) for fact in found)
    return SpecularRows(tuple(fact.number for fact in found), (alphas[0], alphas[-1]))


@dataclass(frozen=True)
class YonedaDrift:
    """How far the Yoneda band moved, and the frames whose held cut misses it."""

    rows: float
    """The median of rows farthest from that of the first rows, minus it (detector rows; + down the detector)."""
    deg: float
    """The same in exit angle (°), as found with the nominal αi."""
    first: tuple[int, ...]
    """The first frames (as the frame axis counts them)."""
    most: tuple[int, ...]
    """The frames of the median farthest from theirs."""
    held: Optional[tuple[float, float]] = None
    """The edges of a horizontal cut held for every frame (``None``: each frame was cut at its own band)."""
    outside: tuple[int, ...] = ()
    """The frames whose band lies outside the held cut (empty: too few to say so)."""

    @property
    def misses(self) -> bool:
        return bool(self.outside)

    @property
    def moved(self) -> bool:
        return abs(self.rows) >= MOVED_ROWS and abs(self.deg) >= MOVED_DEG

    def held_pixel_rows(self) -> Optional[tuple[int, int]]:
        """The pixel rows of the held cut, both included, as the Cuts step names them (those whose centre lies in)."""
        if self.held is None:
            return None
        first = int(math.ceil(self.held[0] - 0.5))
        return first, max(first, int(math.floor(self.held[1] - 0.5)))

    def notice(self) -> tuple[str, dict]:
        """The sentence for the person: a template and its values."""
        if self.misses:
            low, high = self.held_pixel_rows()
            if len(self.outside) == 1:
                return MISSES_ONE, {"low": low, "high": high, "frames": self.outside[0]}
            return MISSES, {"low": low, "high": high, "n": len(self.outside), "frames": runs(self.outside)}
        return CHANGED["down" if self.rows > 0 else "up"], {
            "rows": f"{abs(self.rows):.1f}", "deg": f"{abs(self.deg):.3f}", "frames": runs(self.most)}

    def line(self) -> str:
        """The ``#`` line of the exports (English)."""
        way = "down" if self.rows > 0 else "up"
        moved = (f"moved {way} the detector by {abs(self.rows):.1f} detector rows ({self.deg:+.3f} deg in exit angle) "
                 f"at frames {runs(self.most)} from frames {runs(self.first)}" if self.moved else
                 f"stayed within {abs(self.rows):.1f} detector rows ({self.deg:+.3f} deg in exit angle) of frames "
                 f"{runs(self.first)}")
        parts = [moved] if self.first else []
        if self.misses:
            low, high = self.held_pixel_rows()
            parts.append(f"outside the held cut (rows {low}-{high}) in frames {runs(self.outside, 40)}")
        return "; ".join(parts)


def runs(numbers, most: int = 6) -> str:
    """12, 13, 14, 20 → “12–14, 20” (at most ``most`` runs, then “…”)."""
    numbers = sorted({int(number) for number in numbers})
    found, start = [], None
    for index, number in enumerate(numbers):
        start = number if start is None else start
        if index + 1 == len(numbers) or numbers[index + 1] != number + 1:
            found.append(str(number) if start == number else f"{start}–{number}")
            start = None
    return ", ".join(found[:most]) + (", …" if len(found) > most else "")


def yoneda_drift(series) -> Optional[YonedaDrift]:
    """The drift of the Yoneda band along a GISAXS map (``None``: too few rows with a band, rows at several
    incidence angles, or a band that stayed put and in the cut)."""
    found = [fact for fact in getattr(series, "facts", ()) if getattr(fact, "yoneda", None) is not None]
    if len(found) < LEAST_FAR_ROWS:
        return None
    angles = {round(float(fact.incidence_deg), 4) for fact in found if fact.incidence_deg is not None}
    if len(angles) > 1:  # (the band moves with αi: a map of all angles says nothing about drift)
        return None
    held = _held_rows(series, found)
    if len(found) < LEAST_ROWS:  # (too few rows for medians: only a band far from the cut is said)
        far = _far(found, held)
        return YonedaDrift(0., 0., (), (), held, far) if far else None
    k = min(MOST_ENDS, max(ENDS, len(found) // 5))
    rows = np.array([float(fact.yoneda[0]) for fact in found])
    degs = np.array([float(fact.yoneda[1]) for fact in found])
    windows = np.lib.stride_tricks.sliding_window_view(np.arange(len(found)), k)
    row_medians = np.median(rows[windows], axis=1)
    deg_medians = np.median(degs[windows], axis=1)
    distance = np.abs(row_medians - row_medians[0])  # (ties, as after a step: the window farthest in all its rows)
    spread = np.abs(rows[windows] - row_medians[0]).min(axis=1)
    farthest = int(np.lexsort((-np.arange(len(distance)), spread, distance))[-1])
    around = row_medians[np.clip(np.arange(len(found)) - k // 2, 0, len(row_medians) - 1)]
    jitter = 1.4826 * float(np.median(np.abs(np.diff(rows, 2)))) / math.sqrt(6.0)  # (a steady drift cancels)
    far = _far(found, held, jitter)
    outside: tuple[int, ...] = ()
    if held is not None:  # (the running median, beyond its own scatter of about 1.25 σ / √k: noise is no miss)
        margin = MEDIAN_ERRORS * 1.2533 * jitter / math.sqrt(k)
        outside = tuple(fact.number for fact, row in zip(found, around)
                        if not held[0] - margin <= row <= held[1] + margin)
        if len(outside) < max(2.0, OUTSIDE_SHARE * len(found)):
            outside = far
    drift = YonedaDrift(float(row_medians[farthest] - row_medians[0]), float(deg_medians[farthest] - deg_medians[0]),
                        tuple(fact.number for fact in found[:k]),
                        tuple(found[index].number for index in windows[farthest]), held, outside)
    return drift if drift.moved or drift.misses else None


def _far(found, held, jitter: float = 0.0) -> tuple[int, ...]:
    """The frames whose band lies far from the centre of the held cut (``FAR_WIDTHS``, ``FAR_ROWS``, ``FAR_JITTERS``
    times ``jitter``, the scatter of the band's row from frame to frame)."""
    if held is None:
        return ()
    centre = (held[0] + held[1]) / 2
    reach = max(FAR_WIDTHS * (held[1] - held[0]), FAR_ROWS, FAR_JITTERS * jitter)
    return tuple(fact.number for fact in found if abs(float(fact.yoneda[0]) - centre) > reach)


def _held_rows(series, found) -> Optional[tuple[float, float]]:
    """The edges of the horizontal cut every row of a map of that cut was held at (``None``: another curve, or the
    frames were cut at their own bands)."""
    if getattr(series, "curve", "") != "horizontal":
        return None
    bands = {tuple(float(edge) for edge in fact.held_rows) for fact in found if getattr(fact, "held_rows", None)}
    return next(iter(bands)) if len(bands) == 1 else None


__all__ = ["CHANGED", "ENDS", "FAR_JITTERS", "FAR_ROWS", "FAR_WIDTHS", "LEAST_FAR_ROWS", "LEAST_ROWS", "MISSES",
           "MEDIAN_ERRORS", "MISSES_ONE",
           "MOST_ENDS", "MOVED_DEG", "MOVED_ROWS", "OUTSIDE_SHARE",
           "SPECULAR", "SPECULAR_ONE", "SpecularRows", "YonedaDrift", "runs", "specular_rows", "yoneda_drift"]
