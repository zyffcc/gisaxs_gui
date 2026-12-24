"""Peaks that a sector curve shows and the full-ring I(q) does not resolve (Physics and Methods 7.3, *Peaks seen only
in a sector*): a sharp reflection on a halo, diluted in the ring average, is added with its values from the sector
curve; the same ring seen in both, a weak or artefact peak and the reflected beam are not; the row of such a peak
says where it was seen, and a wide neighbour does not take its size. A ring that the full-ring curve shows but whose
search left it beyond its cap is not one of them."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from src.gimap.features.assistant.application.giwaxs_checks import SECTOR_NOTES, peak_notes
from src.gimap.features.assistant.application.pipeline_rows import peak_rows
from src.gimap.shared.radial_peaks import Peak
from src.gimap.shared.sector_peaks import (
    SECTOR_PEAK_CAP, SectorPeak, refraction_allowance, same_peak, sector_only_peaks, specular_q,
)


def _peak(q: float, fwhm: float, snr: float = 40.0, flags: tuple = (), q_err: float = 0.001) -> Peak:
    return Peak(q=q, q_err=q_err, d=2 * math.pi / q, d_err=0.0, fwhm=fwhm, fwhm_err=0.002, height=10.0,
                area=fwhm * 10.0, background=5.0, snr=snr, reduced_chi2=1.0, flags=flags)


def _search(*peaks: Peak):
    return SimpleNamespace(peaks=tuple(peaks))


# The full-ring search of an edge-on polymer: the lamellar orders, a halo at 1.47 and a narrow bump fitted on its
# flank; the π–π peak at 1.65 is not among them.
RADIAL = (_peak(0.386, 0.036), _peak(0.769, 0.038, flags=("poor_fit",)), _peak(1.47, 0.51, flags=("broad",)),
          _peak(1.599, 0.013, snr=6.3, flags=("resolution_limited", "overlap")))


def test_a_sharp_peak_on_a_halo_seen_in_plane_is_added() -> None:
    in_plane = _search(_peak(0.381, 0.036, snr=17), _peak(0.760, 0.047, snr=11), _peak(1.646, 0.125, snr=51))
    found = sector_only_peaks(RADIAL, {"in_plane": in_plane})
    assert [(item.curve, item.peak.q) for item in found] == [("in_plane", 1.646)]


def test_the_same_ring_moved_by_refraction_is_not_added_again() -> None:
    out_of_plane = _search(_peak(0.405, 0.035, snr=200))  # 0.019 Å⁻¹ above the full-ring 0.386
    assert sector_only_peaks(RADIAL, {"out_of_plane": out_of_plane}) == ()
    assert same_peak(RADIAL[0], out_of_plane.peaks[0])


def test_a_ring_the_full_ring_shows_beyond_the_cap_of_its_search_is_not_seen_only_in_a_sector() -> None:
    sector = _search(_peak(2.711, 0.012, snr=30))
    assert len(sector_only_peaks(RADIAL, {"out_of_plane": sector})) == 1
    assert sector_only_peaks(RADIAL, {"out_of_plane": sector}, unfitted=((2.713, 0.011), (3.6, 0.03))) == ()


def test_a_sharp_ring_moved_by_the_refraction_of_the_incident_beam_is_matched_out_of_plane() -> None:
    allowance = refraction_allowance(0.15, 1.0332)  # k sin αi ≈ 0.016 Å⁻¹
    sharp = (_peak(0.386, 0.008),)
    moved = _search(_peak(0.401, 0.008, snr=80))  # 0.015 apart, more than 0.75 of the summed widths (0.012)
    assert len(sector_only_peaks(sharp, {"out_of_plane": moved})) == 1
    assert sector_only_peaks(sharp, {"out_of_plane": moved}, allowance=allowance) == ()
    assert len(sector_only_peaks(sharp, {"in_plane": moved}, allowance=allowance)) == 1  # (q_xy: no such shift)
    assert refraction_allowance(None, 1.0332) == pytest.approx(refraction_allowance(0.2, 1.0332))


def test_a_much_narrower_or_wider_fit_nearby_is_another_peak() -> None:
    assert not same_peak(_peak(1.599, 0.013), _peak(1.646, 0.125))
    assert not same_peak(_peak(1.47, 0.51), _peak(1.646, 0.125))


@pytest.mark.parametrize("peak", [
    _peak(1.30, 0.05, snr=4.0, flags=("weak",)), _peak(1.30, 0.05, snr=4.9), _peak(1.30, 0.004, flags=("spike",)),
    _peak(1.30, 0.40, flags=("broad",)), _peak(1.30, 0.05, flags=("at_edge",)),
    _peak(1.30, 0.05, flags=("fit_failed",)),
])
def test_weak_artefact_halo_edge_or_unfitted_sector_peaks_are_not_added(peak) -> None:
    assert sector_only_peaks(RADIAL, {"in_plane": _search(peak)}) == ()


def test_one_peak_on_both_sectors_is_kept_once_from_where_it_stands_out_more() -> None:
    found = sector_only_peaks(RADIAL, {"in_plane": _search(_peak(1.646, 0.125, snr=51)),
                                       "out_of_plane": _search(_peak(1.652, 0.135, snr=23))})
    assert found == (SectorPeak("in_plane", found[0].peak, ("out_of_plane",)),)
    assert found[0].peak.q == 1.646 and found[0].seen_in == ("in_plane", "out_of_plane")


def test_the_reflected_beam_on_the_specular_rod_is_not_a_peak_of_the_film() -> None:
    specular = specular_q(0.2, 1.0332)
    beam = _peak(specular, 0.01, snr=300)
    assert sector_only_peaks(RADIAL, {"out_of_plane": _search(beam)}, specular=specular) == ()
    yoneda = _peak(0.6 * specular, 0.01, snr=100)  # (below the specular: the Yoneda band, the beam's side)
    assert sector_only_peaks(RADIAL, {"out_of_plane": _search(yoneda)}, specular=specular) == ()
    assert len(sector_only_peaks(RADIAL, {"in_plane": _search(beam)}, specular=specular)) == 1
    assert specular_q(0.0, 1.0) is None and specular_q(None, 1.0) is None


def test_at_most_a_few_peaks_are_added_from_each_sector_the_most_significant() -> None:
    many = _search(*(_peak(2.0 + 0.3 * index, 0.05, snr=10.0 + index) for index in range(SECTOR_PEAK_CAP + 3)))
    found = sector_only_peaks(RADIAL, {"in_plane": many})
    assert len(found) == SECTOR_PEAK_CAP
    assert min(item.peak.snr for item in found) == 10.0 + 3


def test_the_row_says_where_it_was_seen_and_a_halo_does_not_take_its_size() -> None:
    sector = _peak(1.646, 0.125, snr=51)
    size = SimpleNamespace(q=1.646, size=45.1, size_err=None, lower_bound=True, reason="")
    results = SimpleNamespace(
        peak_searches={"radial": _search(*RADIAL), "in_plane": _search(sector)}, status={}, sector_rows=(),
        sizes=[size], rings=[], peak_pixels=[], sector_peaks=(SectorPeak("in_plane", sector, ("out_of_plane",)),))
    rows = peak_rows(results)
    assert [row["q"] for row in rows] == sorted(row["q"] for row in rows)
    added = next(row for row in rows if row.get("seen_in"))
    halo = next(row for row in rows if row["q"] == 1.47)
    assert added["q"] == 1.646 and added["seen_in"] == ["in_plane", "out_of_plane"]
    assert added["size_nm"] == pytest.approx(4.51) and halo["size_nm"] is None
    assert peak_notes(added) == [(SECTOR_NOTES[("in_plane", "out_of_plane")], {})]
    assert all(not peak_notes(row) for row in rows if not row.get("seen_in"))


def test_a_peak_seen_only_in_a_sector_is_analysed_as_a_ring() -> None:
    """With the halo's shape as its background (Physics and Methods 7.7, *A ring on a broad peak*), the ring of a
    peak seen only in a sector is analysed like the others: its orientation is in the report's rings."""
    from src.gimap.features.assistant.application import (
        GOALS, PERMISSION_AUTO, AnalysisGoals, PipelineOptions, RunResults, StandardPipeline, ToolCatalog,
    )
    from tests import assistant_fakes
    from tests.assistant_fakes import FakeWorkbench

    class EdgeOn(FakeWorkbench):  # the π–π peak at 1.65 Å⁻¹ is diluted out of the full-ring I(q)
        def curve(self, key):
            if key == "radial":
                peaks = assistant_fakes.PEAKS
                try:
                    assistant_fakes.PEAKS = tuple(peak if peak[0] != 1.65 else (*peak[:2], 0.0, *peak[3:])
                                                  for peak in peaks)
                    return assistant_fakes.q_curve("radial", 2, pixels=4000.0, seed=1)
                finally:
                    assistant_fakes.PEAKS = peaks
            return super().curve(key)

    workbench = EdgeOn()
    goals = AnalysisGoals(goals=tuple(GOALS), permission=PERMISSION_AUTO, instructions="")
    report = StandardPipeline(ToolCatalog(workbench, goals, RunResults()), PipelineOptions()).run()
    added = [row for row in report["peaks"] if row.get("seen_in")]
    assert len(added) == 1 and abs(added[0]["q"] - 1.65) < 0.01 and added[0]["seen_in"][0] == "in_plane"
    windows = [call[1:] for call in workbench.calls if call[0] == "set_chi_window"]
    assert any(low < added[0]["q"] < high for low, high in windows)  # its ring was cut and analysed
    assert any(abs(ring["q"] - added[0]["q"]) < 0.02 for ring in report["rings"])
