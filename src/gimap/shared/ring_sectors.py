"""The background under a ring as sector levels around it, as a ring profile records them (Physics and Methods 7.7).

Analyze measures the levels (``features/analyze/domain/ring_side_bands.py``); this is what every user of a ring
profile needs to subtract them: the level at any χ and what each sector's standard error moves there.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class ChiBackground:
    """Sector levels of the background at the ring centre (``active``), or why the constant b stays (``note``)."""

    active: bool
    sectors: tuple = ()
    """(χ low, χ high) in degrees of each sector used, signed χ."""
    values: tuple = ()
    """The background at the ring centre in each sector, shifted so that their pixel-weighted mean is b."""
    sigma: tuple = ()
    """The standard error of each sector's level from its side bands (the shared shift is b's and not in it)."""
    test: dict = field(default_factory=dict)
    """chi2, dof, p, largest deviation and the threshold it was compared with; replaced sectors."""
    note: str = ""
    anchor: tuple = ()
    """Each sector's share of the mean that is held at b (the ring pixels' mean of its interpolation weight)."""

    @property
    def centres(self) -> np.ndarray:
        return np.array([0.5 * (a + b) for a, b in self.sectors], dtype=float)

    def weights(self, chi_deg) -> np.ndarray:
        """(sectors × points): b at ``chi_deg`` is Σ_s w_s b_s, the straight line between neighbouring sector
        centres, constant beyond the first and last."""
        chi = np.asarray(chi_deg, dtype=float)
        centres = self.centres
        out = np.zeros((centres.size, chi.size))
        if centres.size == 1:
            out[0] = 1.0
            return out
        position = np.interp(chi, centres, np.arange(centres.size, dtype=float))
        lower = np.clip(np.floor(position).astype(int), 0, centres.size - 2)
        share = position - lower
        columns = np.arange(chi.size)
        out[lower, columns] = 1.0 - share
        out[lower + 1, columns] += share
        return out

    def at(self, chi_deg) -> np.ndarray:
        """The background at each χ (degrees)."""
        return np.asarray(self.values, dtype=float) @ self.weights(chi_deg)

    def modes(self, chi_deg) -> np.ndarray:
        """(sectors × points): what one standard error of each sector's level adds to the background at ``chi_deg``,
        with the mean held at b. The errors of different sectors are independent; within a sector they move every χ it
        reaches together."""
        anchor = np.asarray(self.anchor, dtype=float) if self.anchor else np.zeros(len(self.sigma))
        return np.asarray(self.sigma, dtype=float)[:, None] * (self.weights(chi_deg) - anchor[:, None])

    def record(self) -> dict:
        return {"active": self.active, "sectors": [list(item) for item in self.sectors],
                "values": list(self.values), "sigma": list(self.sigma), "anchor": list(self.anchor),
                "test": dict(self.test), "note": self.note}

    @classmethod
    def from_record(cls, record) -> Optional["ChiBackground"]:
        if not isinstance(record, dict) or not record.get("active"):
            return None
        try:
            sectors = tuple((float(a), float(b)) for a, b in record["sectors"])
            values = tuple(float(value) for value in record["values"])
            sigma = tuple(float(value) for value in record["sigma"])
            anchor = tuple(float(value) for value in record.get("anchor") or ())
        except (KeyError, TypeError, ValueError):
            return None
        if not sectors or len(values) != len(sectors) or len(sigma) != len(sectors) or len(anchor) not in (
                0, len(sectors)):
            return None
        return cls(True, sectors, values, sigma, dict(record.get("test") or {}), str(record.get("note") or ""), anchor)


def background_at(region: dict, chi_deg):
    """The background of a saved ring profile at each χ: the sector levels when they were used, else the constant b."""
    found = ChiBackground.from_record(region.get("background_chi"))
    if found is None:
        return float(region["background"])
    return found.at(chi_deg)


__all__ = ["ChiBackground", "background_at"]
