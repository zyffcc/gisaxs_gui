"""The instrument's resolution FWHM(q) from the rings of a calibrant (Physics and Methods 7.14).

The automatic analysis of a calibrant in transmission (powder rings, §6.13) fits the widths of its rings. For a
calibrant of large crystallites (LaB₆, Si, CeO₂; not silver behenate, whose rings are wider) these widths are the width
a perfect crystal gives in that set-up. Fit Peaks in a Window removes it from the peaks of a sample measured in the
same set-up: the same
distance (within ``DISTANCE_TOLERANCE``), wavelength (``WAVELENGTH_TOLERANCE``) and pixel size
(``PIXEL_TOLERANCE``). Between the calibrant's rings FWHM(q) is interpolated linearly; outside them the width of the
nearest ring is taken, and said. A smooth law fitted to a few rings (Caglioti) could swing far beyond them.

A resolution given is kept between sessions (``stored``, ``from_stored``) with the date it was given; a later session
offers it for frames of its set-up, never takes it unasked: the beam size and the slits, which the set-up values do
not show, change the widths too."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

DISTANCE_TOLERANCE = 0.01
"""Largest relative difference of the sample-detector distance for which a resolution applies."""
WAVELENGTH_TOLERANCE = 0.001
PIXEL_TOLERANCE = 0.001
INTERPOLATED = "interpolated"
NEAREST = "nearest ring"
"""``ResolutionAt.how``: between two of the calibrant's rings, or beyond them (the width of the nearest one)."""
DIFFERENCES = ("distance", "wavelength", "pixel size")


@dataclass(frozen=True)
class ResolutionAt:
    """The resolution at ``q`` (Å⁻¹): ``fwhm`` ± ``fwhm_err`` (Å⁻¹), ``how`` it was taken and the calibrant rings used."""

    q: float
    fwhm: float
    fwhm_err: float
    how: str
    rings: tuple[float, ...]


@dataclass(frozen=True)
class InstrumentResolution:
    """FWHM(q) of a calibrant's rings: ``points`` are (q, FWHM, σ(FWHM)) in Å⁻¹, ascending in q; ``source`` the frame's
    file name (``path`` its full path); the set-up it holds for."""

    source: str
    distance_m: float
    wavelength_A: float
    pixel_m: tuple[float, float]
    points: tuple[tuple[float, float, float], ...]
    path: str = ""
    sha256: str = ""

    @classmethod
    def from_peaks(cls, source: str, distance_m: float, wavelength_A: float, pixel_m: Sequence[float],
                   peaks: Sequence[tuple[float, float, float]], path: str = "",
                   sha256: str = "") -> Optional["InstrumentResolution"]:
        """``None`` without a set-up or without a peak of finite, positive width."""
        points = tuple(sorted((float(q), float(fwhm), float(err) if err is not None and math.isfinite(err) else math.nan)
                              for q, fwhm, err in peaks
                              if q and fwhm and math.isfinite(q) and math.isfinite(fwhm) and fwhm > 0))
        pixel = tuple(float(value) for value in pixel_m)
        if not points or not distance_m or not wavelength_A or len(pixel) != 2 or not all(pixel):
            return None
        return cls(str(source), float(distance_m), float(wavelength_A), (pixel[0], pixel[1]), points, str(path),
                   str(sha256 or ""))

    def stored(self, given: str = "") -> dict:
        """The resolution as the user data keeps it between sessions, with the date it was ``given``."""
        points = [[q, fwhm, err if math.isfinite(err) else None] for q, fwhm, err in self.points]
        return {"source": self.source, "path": self.path, "sha256": self.sha256, "distance_m": self.distance_m,
                "wavelength_A": self.wavelength_A, "pixel_m": list(self.pixel_m), "points": points,
                "given": str(given or "")}

    @classmethod
    def from_stored(cls, item) -> Optional[tuple["InstrumentResolution", str]]:
        """(resolution, the date it was given) from what ``stored`` wrote; ``None`` for anything else."""
        try:
            resolution = cls.from_peaks(item["source"], item["distance_m"], item["wavelength_A"], item["pixel_m"],
                                        [tuple(point) for point in item["points"]], str(item.get("path") or ""),
                                        str(item.get("sha256") or ""))
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
        return None if resolution is None else (resolution, str(item.get("given") or ""))

    def same(self, other: "InstrumentResolution") -> bool:
        """The same calibrant's rings in the same set-up (file, ring widths, distance, wavelength, pixel size), whenever
        given."""
        return ((self.source, self.distance_m, self.wavelength_A, self.pixel_m)
                == (other.source, other.distance_m, other.wavelength_A, other.pixel_m)
                and [point[:2] for point in self.points] == [point[:2] for point in other.points])

    @property
    def q_range(self) -> tuple[float, float]:
        return self.points[0][0], self.points[-1][0]

    def differences(self, distance_m: float, wavelength_A: float, pixel_m: Sequence[float]) -> list[str]:
        """What differs from the set-up of a frame (``DIFFERENCES``); empty when the resolution applies to it."""
        def far(value, reference, tolerance) -> bool:
            return not value or abs(float(value) - reference) > tolerance * reference

        pixel = list(pixel_m or ())
        found = []
        if far(distance_m, self.distance_m, DISTANCE_TOLERANCE):
            found.append("distance")
        if far(wavelength_A, self.wavelength_A, WAVELENGTH_TOLERANCE):
            found.append("wavelength")
        if len(pixel) != 2 or any(far(value, reference, PIXEL_TOLERANCE) for value, reference in zip(pixel, self.pixel_m)):
            found.append("pixel size")
        return found

    def at(self, q: float) -> ResolutionAt:
        """FWHM at ``q``: linear between the two rings about it, the nearest ring's width beyond them."""
        q = float(q)
        first, last = self.points[0], self.points[-1]
        if q <= first[0] or q >= last[0] or len(self.points) == 1:
            nearest = first if abs(q - first[0]) <= abs(q - last[0]) else last
            exact = abs(q - nearest[0]) <= 1e-12 * max(1.0, abs(q))  # on the ring itself
            return ResolutionAt(q, nearest[1], nearest[2], INTERPOLATED if exact else NEAREST, (nearest[0],))
        for low, high in zip(self.points, self.points[1:]):
            if low[0] <= q <= high[0]:
                share = 0.5 if high[0] == low[0] else (q - low[0]) / (high[0] - low[0])  # two peaks at one q: their mean
                fwhm = low[1] + share * (high[1] - low[1])
                err = math.hypot((1 - share) * low[2], share * high[2])
                return ResolutionAt(q, fwhm, err, INTERPOLATED, (low[0], high[0]))
        raise AssertionError("q lies between the first and the last ring")  # (unreachable)

    def record(self, q: Optional[float] = None) -> dict:
        """The resolution as an analysis record states it; with ``q``, the value taken there and how."""
        record = {
            "source": "calibrant", "calibrant_file": self.source, "calibrant_path": self.path,
            "calibrant_geometry": {"distance_m": self.distance_m, "wavelength_A": self.wavelength_A,
                                   "pixel_size_m": list(self.pixel_m)},
            "calibrant_points_q_fwhm_err_A^-1": [list(point) for point in self.points],
        }
        if self.sha256:
            record["calibrant_sha256"] = self.sha256
        if q is not None:
            taken = self.at(q)
            record.update({"at_q_A^-1": taken.q, "instrument_fwhm_A^-1": taken.fwhm,
                           "instrument_fwhm_err_A^-1": taken.fwhm_err if math.isfinite(taken.fwhm_err) else None,
                           "how": taken.how, "calibrant_rings_used_q_A^-1": list(taken.rings)})
        return record


__all__ = ["DIFFERENCES", "DISTANCE_TOLERANCE", "INTERPOLATED", "InstrumentResolution", "NEAREST", "PIXEL_TOLERANCE",
           "ResolutionAt", "WAVELENGTH_TOLERANCE"]
