"""Peaks seen only in a sector (``shared/sector_peaks``; Physics and Methods 7.3, *Peaks seen only in a sector*).

After the full-ring search, the automatic analysis searches the in-plane and the out-of-plane sector curves too and
adds the significant peaks there that no peak of the full-ring I(q) matches: a reflection that lies in one direction
of a textured film is diluted in the average over the ring, and on a broad halo it is a shoulder there. They join the
phase assignment, the sector comparison and the sizes, with their q, FWHM and size from the sector curve, and are
analysed as rings. The background under such a ring is the shape of the broad peak it lies on (``ring_background``,
*A ring on a broad peak*): a straight background beside the window leaves part of the isotropic halo in I(χ), taken
for crystallites at random (on a synthetic edge-on polymer film the random share of (010) came out at more than
twice the true one).
"""

from __future__ import annotations

from src.gimap.shared.numbers import format_number
from src.gimap.shared.sector_peaks import (
    SECTOR_NAMES, SECTOR_PEAK_SNR, refraction_allowance, sector_only_peaks, specular_q,
)

SECTOR_CURVES = ("in_plane", "out_of_plane")
SECTOR_ITEM = "peaks seen only in a sector"
SECTOR_PEAK = "q = {q} Å⁻¹ (d = {d} Å) on the {sector} sector"
SECTOR_ALSO = ", also on the {other} one"
SECTOR_WHY = ("the in-plane and out-of-plane sector curves were searched too: a peak of {snr:g}σ or more there that "
              "no peak of the full-ring I(q) matches in position and width is added, with its q, FWHM and size from "
              "that sector (in the average over the ring it is diluted, or lies under a broader peak), and analysed "
              "as a ring, with the shape of the broader peak under it as its background")


class SectorPeakStepsMixin:
    """The search of the two sector curves (``_sector_peaks``), for ``StandardPipeline``."""

    def _sector_peaks(self, search) -> tuple:
        """The peaks of the sector curves that ``search`` (the full-ring I(q)) does not resolve, kept in the results
        (``sector_peaks``) and said in the decisions when there are any."""
        results = self.catalog.results
        results.sector_peaks = ()
        sectors = {}
        for curve in SECTOR_CURVES:
            if self._call("find_peaks", {"curve": curve}) is not None:
                sectors[curve] = results.peak_searches.get(curve)
        geometry = (results.status or {}).get("geometry") or {}
        incidence, wavelength = geometry.get("incidence_deg"), geometry.get("wavelength_A")
        found = sector_only_peaks(search.peaks, sectors, specular=specular_q(incidence, wavelength),
                                  unfitted=getattr(search, "unfitted", ()),
                                  allowance=refraction_allowance(incidence, wavelength))
        results.sector_peaks = found
        if found:
            self._decide(SECTOR_ITEM, "; ".join(_peak_text(item) for item in found),
                         SECTOR_WHY.format(snr=SECTOR_PEAK_SNR))
        return found


def _peak_text(item) -> str:
    peak = item.peak
    text = SECTOR_PEAK.format(q=format_number(peak.q, peak.q_err), d=format_number(peak.d, peak.d_err),
                              sector=SECTOR_NAMES.get(item.curve, item.curve))
    for other in item.also_in:
        text += SECTOR_ALSO.format(other=SECTOR_NAMES.get(other, other))
    return text
