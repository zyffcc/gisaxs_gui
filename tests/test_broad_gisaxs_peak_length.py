"""2π/q of a broad GISAXS correlation peak is a length scale, typically larger than the particles' mean centre
distance (Physics and Methods 8.4): the window fit's note, the batch table's ``#`` line and the Methods paragraph say
so; a Methods paragraph says nothing of sizes the fit did not give; a centre at the window's edge has no position
also when it overlaps another peak."""

from __future__ import annotations

import math

import numpy as np


def test_the_note_of_a_broad_lateral_peak_says_its_length_is_a_scale() -> None:
    from src.gimap.shared.crystallite_size import LATERAL_HALO

    assert "2π/q is an in-plane length scale, typically larger than their mean centre distance" in LATERAL_HALO


def test_the_batch_table_says_it_for_a_broad_peak_only() -> None:
    from src.gimap.features.analyze.application.batch_window_lengths import broad_length_lines

    broad = [{"peak 1 q (1/A)": 0.057, "peak 1 FWHM (1/A)": 0.032, "peak 1 2pi/q (nm)": 11.0} for _ in range(3)]
    lines = broad_length_lines(broad)
    assert len(lines) == 1
    assert lines[0].startswith("peak 1 2pi/q (nm): the peak is broader than 15 % of its q in 3 of 3")
    assert "typically larger than their mean centre distance" in lines[0] and "no L" in lines[0]
    narrow = [{"peak 1 q (1/A)": 0.057, "peak 1 FWHM (1/A)": 0.004, "peak 1 2pi/q (nm)": 11.0}]
    assert broad_length_lines(narrow) == []
    giwaxs = [{"peak 1 q (1/A)": 1.0, "peak 1 FWHM (1/A)": 0.3, "peak 1 d (A)": 6.28}]
    assert broad_length_lines(giwaxs) == []  # (a d in Å: no particles' distance to speak of)


def _record(fwhm: float, size_nm):
    return {"ok": True, "size_is": "lateral coherence length", "weighted": True,
            "setup": {"window_q_A^-1": [0.032, 0.11], "curve_title": "Horizontal cut I(qy)",
                      "peak_shape": "pseudo-Voigt", "scherrer_K": 0.9, "instrument_fwhm_A^-1": None},
            "peaks": [{"q": 0.057, "fwhm": fwhm, "size_nm": size_nm}]}


def test_the_methods_paragraph_of_a_broad_peak() -> None:
    from src.gimap.features.analyze.application.window_methods import window_methods_text

    broad = window_methods_text(_record(0.032, None))
    assert "is given as an in-plane length scale" in broad and "Lateral coherence lengths" not in broad
    narrow = window_methods_text(_record(0.004, 141.0))
    assert "in-plane length scale" not in narrow and "Lateral coherence lengths were estimated" in narrow
    assert "Lateral coherence lengths" not in window_methods_text(_record(0.004, math.nan))


def test_a_centre_at_the_edge_has_no_position_also_when_it_overlaps_another_peak() -> None:
    from src.gimap.features.analyze.application.peak_window import WindowCurve, WindowSetup, fit_peaks_in_window
    from src.gimap.features.analyze.application.peak_window_table import relative_areas
    from src.gimap.features.analyze.domain.peak_window import AT_EDGE

    q = np.linspace(0.02, 0.17, 300)  # (an invented cut: spheres of R = 2.5 nm, 20 % spread, 10 nm apart)
    form = np.zeros_like(q)
    for shift in np.linspace(-2.0, 2.0, 9):
        radius = 25.0 * (1 + 0.2 * shift)
        x = q * radius
        form += math.exp(-0.5 * shift ** 2) * (radius / 25.0) ** 6 * (3 * (np.sin(x) - x * np.cos(x)) / x ** 3) ** 2
    form /= sum(math.exp(-0.5 * shift ** 2) for shift in np.linspace(-2.0, 2.0, 9))
    intensity = 400.0 * form * (1 + 1.6 * np.exp(-0.5 * ((q - 0.0628) / (0.22 * 0.0628)) ** 2)) + 1.5
    curve = WindowCurve("horizontal", "Horizontal cut I(qy)", q, intensity, np.sqrt(intensity) / 3, "film.tif",
                        small_angle=True)
    result = fit_peaks_in_window(curve, WindowSetup((0.026, 0.1605), (0.035, 0.0591), curve="horizontal"))
    edge = [row for row in result.rows if AT_EDGE in row.note.split("; ")]
    assert len(edge) == 1 and edge[0].number == 1 and edge[0].q < 0.0265  # (the broad start below the peak)
    assert "unresolved" in edge[0].note  # (overlapping the peak beside it, and still at the edge)
    shares = relative_areas(result.rows)
    assert all(shares[result.rows.index(row)] is None for row in edge)  # (no "strongest" at an edge)


def test_a_gisaxs_misfit_points_to_fitting_and_a_lone_peak_has_no_share() -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.batch_report import scattered_frames
    from src.gimap.features.analyze.application.peak_window_table import relative_areas
    from src.gimap.features.analyze.domain.peak_window import AT_EDGE
    from src.gimap.features.analyze.presentation.batch_texts import _window_end_text

    frames = [{"frame": f"f{k}", "number": k, "state": "ok", "chi2": 6.0 + 2 * k, "small_angle": True}
              for k in range(1, 7)]
    found = scattered_frames(frames)
    assert found["gisaxs"] and found["frames"] == "3–6"
    assert "form factor times a structure factor" in _window_end_text(frames)
    assert not scattered_frames([{**frame, "small_angle": False} for frame in frames])["gisaxs"]
    rows = [SimpleNamespace(area=129.0, note=AT_EDGE), SimpleNamespace(area=81.0, note="")]
    assert relative_areas(rows) == [None, None]  # (the edge peak took part of the intensity: no 100 %)
    assert relative_areas([SimpleNamespace(area=81.0, note="")]) == [100.0]
