"""Which technique Auto takes for a frame: GISAXS, GIWAXS, or SAXS/WAXS in transmission.

GISAXS or GIWAXS follows from how far the detector reaches in 2θ (``domain/classification``). A frame is taken as
transmission instead when no incidence angle is known (none given, and the profile's is 0) and either its file name
names a calibration standard (silver behenate, LaB6, CeO2) or, at small angles (where the rule says GISAXS), it shows
at least three complete, sharp rings about the direct beam (``domain/ring_frame``: rings that run through the directions the detector covers, also below the beam,
which a sample surface would shadow) or scatters below the beam about as strongly as above it (``below_beam_ratio``).
An incidence angle above 0 always means grazing incidence. The tests look at every pixel once; their answers are kept
for the frame and beam centre they were made for.

The third value of ``detect`` says whether the guess between grazing incidence and transmission rests on evidence
(an incidence angle, a standard's name, rings, or the lower half seen shadowed or not): a frame whose detector hardly
covers what lies below the beam does not tell, and choosing SAXS for it is then not pointed out as a mismatch.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.gimap.shared.geometry import DetectorGeometry

from ..domain import (GISAXS, GIWAXS, TRANSMISSION, below_beam_ratio, calibrant_name, classify_measurement,
                      rings_about_beam)
from ..domain.ring_frame import SHADOWED, SYMMETRIC

BY_NAME = "Taken as SAXS/WAXS in transmission: the file name names a calibration standard and no incidence angle is known."
BY_RINGS = ("Taken as SAXS/WAXS in transmission: {n} complete rings about the direct beam and no incidence angle is "
            "known.")
BY_SYMMETRY = ("Taken as SAXS/WAXS in transmission: below the beam the frame scatters as strongly as above it (no "
               "sample shadows it) and no incidence angle is known.")
GRAZING_INSTEAD = "A grazing-incidence frame: choose GISAXS or GIWAXS in the command bar, then enter αi."
"""After a frame Auto took as transmission by its rings or its lower half: the αi field is greyed out there, so the
way back is the mode."""
TECHNIQUE_NAMES = {GISAXS: "GISAXS", GIWAXS: "GIWAXS", TRANSMISSION: "SAXS/WAXS (transmission)"}


class TechniqueGuess:
    """``detect(path, frame, data, valid, geometry, incidence_given)`` → (technique, message or None, evidence)."""

    def __init__(self) -> None:
        self._key: Optional[tuple] = None
        self._rings = 0
        self._ratio_key: Optional[tuple] = None
        self._ratio: Optional[tuple[float, float, float]] = None

    def complete_rings(self, key: tuple, data: np.ndarray, valid: np.ndarray, geometry: DetectorGeometry) -> int:
        if key != self._key:
            found = rings_about_beam(data, valid, geometry.beam_center_x_px, geometry.beam_center_y_px)
            self._key, self._rings = key, found.complete_rings if found.is_ring_frame else 0
        return self._rings

    def below_beam(self, key: tuple, data: np.ndarray, valid: np.ndarray, geometry: DetectorGeometry,
                   ) -> Optional[tuple[float, float, float]]:
        if key != self._ratio_key:
            self._ratio_key = key
            self._ratio = below_beam_ratio(data, valid, geometry.beam_center_x_px, geometry.beam_center_y_px)
        return self._ratio

    def detect(
        self, path, frame: tuple, data: np.ndarray, valid: np.ndarray, geometry: DetectorGeometry,
        incidence_given: Optional[float],
    ) -> tuple[str, Optional[str], bool]:
        shape = (int(data.shape[0]), int(data.shape[1]))
        by_angle = classify_measurement(shape, geometry)
        grazing = bool(incidence_given) or bool(geometry.incidence_deg)
        if grazing:
            return by_angle, None, True
        if calibrant_name(path):
            return TRANSMISSION, BY_NAME, True
        if by_angle != GISAXS:  # rings that run round the beam within what a wide-angle detector covers: GIWAXS too
            return by_angle, None, False
        key = (str(path), frame, shape, round(geometry.beam_center_x_px, 3), round(geometry.beam_center_y_px, 3))
        rings = self.complete_rings(key, data, valid, geometry)
        if rings:
            return TRANSMISSION, BY_RINGS.format(n=rings), True
        ratio = self.below_beam(key, data, valid, geometry)
        if ratio is not None and SYMMETRIC[0] <= ratio[0] and ratio[2] <= SYMMETRIC[1]:
            return TRANSMISSION, BY_SYMMETRY, True
        return by_angle, None, ratio is not None and ratio[1] < SHADOWED


__all__ = ["BY_NAME", "BY_RINGS", "BY_SYMMETRY", "GRAZING_INSTEAD", "TECHNIQUE_NAMES", "TechniqueGuess"]
