"""Fit Peaks in a Window on the cuts of a GIWAXS q box: along q_z and q∥ the x is a component of q, not |q|, so the
table names its columns by the axis, gives 2π/|x| instead of d, matches no powder reflection by it, offers no halo,
takes off no footprint or instrument width when the cut runs far from |q|, says refraction moves q_z and not q∥,
and on a cut along q_z says when the substrate's reflection can double every peak. Synthetic curves only."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_peak_window_dialog import page  # noqa: F401  (the Analyze page with a GIWAXS frame)

from src.gimap.features.analyze.application.peak_window import (
    ACROSS_NOTE, SPLIT_ALONG_QZ, WindowCurve, WindowSetup, fit_peaks_in_window, window_curves,
)
from src.gimap.features.analyze.application.peak_window_batch import window_comments, window_row
from src.gimap.features.analyze.application.peak_window_table import table_columns, table_comments
from src.gimap.features.analyze.application.peak_window_footprint import ACROSS_Q, ACROSS_SIZE, ring_slope
from src.gimap.features.analyze.application.window_methods import window_methods_text
from src.gimap.features.analyze.domain import GIWAXS
from src.gimap.features.analyze.domain.peak_window import HALO_GAUSSIAN

GEOMETRY = {"wavelength": 1.0, "distance_mm": 200.0, "incidence_deg": 0.2}
"""12.4 keV, 200 mm, αi = 0.2° (the substrate reflects a few % of the beam in the film there)."""


def _peaks(x: np.ndarray, centres, fwhm: float = 0.02, seed: int = 0):
    rng = np.random.default_rng(seed)
    sigma_g = fwhm / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    clean = 20.0 + sum(400.0 * np.exp(-0.5 * ((x - c) / sigma_g) ** 2) for c in centres)
    noisy = rng.poisson(clean).astype(float)
    return noisy, np.sqrt(np.maximum(noisy, 1.0))


def _cut(key: str, x: np.ndarray, centres, box, **known) -> WindowCurve:
    y, sigma = _peaks(x, centres)
    axis = {"box_qz": "qz", "box_qpar": "qpar"}.get(key, "")
    return WindowCurve(key, key, x, y, sigma, "film.tif", **{**GEOMETRY, **known}, grazing=True,
                       along_normal=axis == "qz", sector=True, axis=axis, box=box)


def test_window_curves_know_the_axis_and_where_refraction_acts() -> None:
    """box_qz: q_z, refraction acts; box_qpar: q∥, it does not (Snell's law keeps q∥); box_q: |q|, refraction acts
    unless the whole box lies within 15° of the sample plane. All three are a part of the rings (matched by |q|)."""
    x = np.linspace(0.5, 1.5, 60)

    def analysis(box):
        curves = [SimpleNamespace(key=key, title=key, x=x, intensity=np.ones(60), sigma=None, x_label=label,
                                  is_empty=False, region={"q_parallel": box[0], "qz": box[1]})
                  for key, label in (("box_q", "q (Å⁻¹)"), ("box_qz", "qz (Å⁻¹)"), ("box_qpar", "q∥ (Å⁻¹)"))]
        return SimpleNamespace(reduction=SimpleNamespace(kind=GIWAXS, curves=curves), path="frame.tif",
                               frame_index=0, frame_count=1, geometry=None, corrections=None)

    in_plane = {item.key: item for item in window_curves(analysis(((1.0, 1.4), (0.0, 0.1))))}
    upright = {item.key: item for item in window_curves(analysis(((-0.05, 0.05), (1.0, 1.4))))}
    assert [in_plane[key].axis for key in ("box_q", "box_qz", "box_qpar")] == ["", "qz", "qpar"]
    assert all(item.sector and item.box == {"q_parallel": (1.0, 1.4), "qz": (0.0, 0.1)} for item in in_plane.values())
    assert not in_plane["box_q"].along_normal and upright["box_q"].along_normal
    assert in_plane["box_qz"].along_normal and upright["box_qz"].along_normal
    assert not in_plane["box_qpar"].along_normal and not upright["box_qpar"].along_normal


def test_a_cut_along_qz_far_from_q_names_its_columns_and_gives_no_size() -> None:
    """q∥ = 1.0–1.2 Å⁻¹ and q_z = 0.2–0.6 Å⁻¹: the cut runs up to ~80° from |q|. Across |q| the width of the arc of
    a ring is no crystallite size (a novice quoted "L along qz ≥ 26.6 nm" of a box at 45°, and 2π/|qz| = d/cos 45° as
    a lattice spacing): no L, 2πK/FWHM only in each peak's note, for a spot; the footprint is not taken off."""
    x = np.linspace(0.2, 0.6, 200)
    curve = _cut("box_qz", x, (0.30, 0.45), {"q_parallel": (1.0, 1.2), "qz": (0.2, 0.6)})
    setup = WindowSetup((0.2, 0.6), (0.30, 0.45), instrument_fwhm=0.01, beam_height_mm=0.1, sample_length_mm=10.0,
                        curve="box_qz", curve_title="Box I(qz)")
    result = fit_peaks_in_window(curve, setup)
    assert result.ok and result.axis == "qz" and result.across_deg == pytest.approx(80.5, abs=0.5)
    assert result.footprint["why_not"] == ACROSS_Q.format(angle="81") and not result.convolved
    for row, centre in zip(result.rows, (0.30, 0.45)):
        assert row.q == pytest.approx(centre, abs=0.002)
        assert row.d == pytest.approx(2.0 * math.pi / row.q)
        assert row.size_nm is None and not row.size_lower_bound
        assert row.size_note == ACROSS_SIZE.format(value=f"{2.0 * math.pi * setup.shape_factor / row.fwhm / 10.0:.3g}")
    columns = table_columns(result)
    assert columns[1:6] == ["qz (1/A)", "qz err (1/A)", "qz window spread (1/A)", "2pi/|qz| (A)", "2pi/|qz| err (A)"]
    assert "L along qz (nm)" in columns and "d (A)" not in columns
    comments = "\n".join(table_comments(result))
    assert "window: qz = 0.2 to 0.6 1/A" in comments and "q box: q∥ = 1 to 1.2 1/A, qz = 0.2 to 0.6 1/A" in comments
    assert ACROSS_NOTE.format(angle="81", axis="qz") in comments and "not their spacing d = 2π/|q|" in comments
    assert "L (nm): the coherence length" not in comments  # (no L across |q|)
    assert "d/cos χ (qz)" in comments and "L is not given" in comments
    record = result.record()
    assert record["axis"] == "qz" and record["q_box_A^-1"] == {"q_parallel": [1.0, 1.2], "qz": [0.2, 0.6]}
    assert record["across_q_deg"] == pytest.approx(result.across_deg)
    assert record["peak_keys"].startswith("in peaks, q is the peak's qz (1/A, signed), d is 2π/|qz| (A)")
    text = window_methods_text(record)
    assert "of a cut along qz through the q box q∥ = 1–1.2 Å⁻¹, q_z = 0.2–0.6 Å⁻¹" in text
    assert "No coherence lengths are given along qz: the cut runs up to 81° from |q|" in text
    assert "subtracting" not in text and "footprint" not in text
    row = window_row("frame 1", setup, result)
    assert row["peak 1 d (A)"] == pytest.approx(2.0 * math.pi / result.rows[0].q)
    assert row["peak 1 d err"] == pytest.approx(row["peak 1 d (A)"] * result.rows[0].q_err / result.rows[0].q)
    assert ACROSS_NOTE.format(angle="81", axis="qz") in row["note"] and math.isnan(row["peak 1 L (nm)"])
    batch = "\n".join(window_comments(setup, "fresh", [{"across": result.across_deg}]))
    assert "this curve is a cut of a q box along qz" in batch and "removed in quadrature" not in batch


def test_the_slope_of_a_ring_across_a_wide_box_makes_l_along_qz_a_lower_bound() -> None:
    """A box beside the surface normal, q∥ = −0.14 to −0.06 Å⁻¹: the arc of the ring through q_z ≈ 0.994 Å⁻¹ moves
    by √(q² − 0.06²) − √(q² − 0.14²) ≈ 0.008 Å⁻¹ along q_z across it, 40 % of a 0.02 Å⁻¹ peak (a novice saw L
    along q_z go from 40.6 to 46.6 nm when only the box narrowed). Narrowed to q∥ = −0.09 to −0.06 Å⁻¹ it moves
    0.0023 Å⁻¹, 11 %: no note."""
    x = np.linspace(0.93, 1.06, 130)
    wide = _cut("box_qz", x, (0.994,), {"q_parallel": (-0.14, -0.06), "qz": (0.93, 1.06)})
    q = math.hypot(0.994, 0.10)
    assert ring_slope(wide, 0.994) == pytest.approx(math.sqrt(q * q - 0.06 ** 2) - math.sqrt(q * q - 0.14 ** 2))
    setup = WindowSetup((0.93, 1.06), (0.994,), instrument_fwhm=0.002, curve="box_qz")
    result = fit_peaks_in_window(wide, setup)
    row = result.rows[0]
    assert result.across_deg is None and row.size_nm is not None and row.size_lower_bound
    assert "its slope across the box spreads it over 0.0081 Å⁻¹ along qz, 40 % of the FWHM" in row.size_note
    assert "(narrow the box in q∥)" in row.size_note
    assert result.record()["ring_slope"]["largest_share_of_fwhm"] == pytest.approx(0.4, abs=0.05)
    assert "its slope across the box widens it along qz by up to 4" in window_methods_text(result.record())
    narrow = _cut("box_qz", x, (0.994,), {"q_parallel": (-0.09, -0.06), "qz": (0.93, 1.06)})
    result = fit_peaks_in_window(narrow, setup)
    assert "slope" not in result.rows[0].size_note and "ring_slope" not in result.record()
    assert not result.rows[0].size_lower_bound  # (the instrument's width given: a value)


def test_peaks_along_an_off_axis_rod_are_no_orders_and_name_no_structure() -> None:
    """Peaks at q_z = 0.2, 0.4, 0.6 Å⁻¹ on a rod at q∥ = 1.1 Å⁻¹ stand 1:2:3 in q_z, but their q turn along the cut:
    no Williamson–Hall or paracrystal line, no ordered structure, and the instrument's width is in no record."""
    from src.gimap.features.analyze.application.peak_window_orders import order_series

    x = np.linspace(0.1, 0.7, 300)
    curve = _cut("box_qz", x, (0.2, 0.4, 0.6), {"q_parallel": (1.0, 1.2), "qz": (0.1, 0.7)})
    setup = WindowSetup((0.1, 0.7), (0.2, 0.4, 0.6), instrument_fwhm=0.005, curve="box_qz")
    result = fit_peaks_in_window(curve, setup)
    assert result.ok and result.across_deg is not None and len(result.rows) == 3
    assert not order_series(result).ok and not result.structure.ok and not result.structure_said
    record = result.record()
    assert "orders" not in record and "structure" not in record
    assert not any("peak positions" in line for line in table_comments(result))


def test_a_cut_along_qz_up_the_specular_rod_takes_the_footprint_off() -> None:
    """q∥ within ±0.05 Å⁻¹ and q_z = 0.8–1.2 Å⁻¹: the cut runs within 4° of |q|, and the footprint is removed as on
    the full ring."""
    x = np.linspace(0.8, 1.2, 200)
    curve = _cut("box_qz", x, (1.0,), {"q_parallel": (-0.05, 0.05), "qz": (0.8, 1.2)})
    setup = WindowSetup((0.8, 1.2), (1.0,), beam_height_mm=0.1, sample_length_mm=10.0, curve="box_qz")
    result = fit_peaks_in_window(curve, setup)
    assert result.ok and result.across_deg is None
    assert result.footprint.get("removed") or result.footprint.get("why_not", "").startswith("the peaks are narrower")
    assert "across_q_deg" not in result.record() and not result.across_note


def test_a_cut_along_negative_q_parallel_gives_a_positive_spacing_and_none_at_zero() -> None:
    """q∥ is signed: a peak at q∥ = −1.0 Å⁻¹ has 2π/|q∥| = 2π Å; one within 3σ of 0 has none."""
    x = np.linspace(-1.2, 0.2, 280)
    curve = _cut("box_qpar", x, (-1.0, 0.0), {"q_parallel": (-1.2, 0.2), "qz": (0.0, 0.05)})
    result = fit_peaks_in_window(curve, WindowSetup((-1.2, 0.2), (-1.0, 0.0), curve="box_qpar"))
    assert result.ok and result.axis == "qpar" and result.in_plane and not result.refraction
    far, zero = result.rows
    assert far.q == pytest.approx(-1.0, abs=0.003) and far.d == pytest.approx(2.0 * math.pi / abs(far.q))
    assert math.isnan(zero.d) and math.isnan(zero.d_err)
    assert table_columns(result)[4] == "2pi/|qpar| (A)"
    # a range with a negative end reads "−1.2 to 0.2", not "-1.2–0.2" (a novice could not read "-0.140–-0.060")
    text = window_methods_text(result.record())
    assert "q∥ = −1.2 to 0.2 Å⁻¹ of a cut along q∥ through the q box q∥ = −1.2 to 0.2 Å⁻¹, q_z = 0–0.05 Å⁻¹" in text


def test_a_box_title_with_negative_edges_says_to_in_either_language() -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.analyze.domain.giwaxs import _range
    from src.gimap.features.analyze.presentation.texts import curve_title

    assert _range(0.1, 0.2) == "0.100–0.200" and _range(-0.14, -0.06) == "−0.140 to −0.060"
    apply_language("zh")
    try:
        assert curve_title("Box I(qz), q∥ = −0.140 to −0.060 Å⁻¹") == "框 I(qz), q∥ = −0.140 至 −0.060 Å⁻¹"
    finally:
        apply_language("en")


def test_the_q_box_i_of_q_keeps_d_and_its_columns_and_no_curve_of_a_box_has_a_halo() -> None:
    x = np.linspace(1.0, 2.0, 250)
    curve = _cut("box_q", x, (1.5,), {"q_parallel": (0.0, 0.3), "qz": (1.2, 1.8)})
    result = fit_peaks_in_window(curve, WindowSetup((1.0, 2.0), (1.5,), halo=HALO_GAUSSIAN, curve="box_q"))
    assert result.ok and not result.axis and result.fit.halo is None and result.setup.halo == "none"
    assert result.rows[0].d == pytest.approx(2.0 * math.pi / result.rows[0].q)
    assert table_columns(result)[1:5] == ["q (1/A)", "q err (1/A)", "q window spread (1/A)", "d (A)"]
    assert "q box: q∥ = 0 to 0.3 1/A" in "\n".join(table_comments(result))


def test_a_cut_along_qz_says_when_the_substrate_can_double_every_peak() -> None:
    """At αi = 0.2° and 12.4 keV silicon or glass reflects a few % of the beam in the film: each reflection can give a
    second peak 2 k_z,i higher in q_z. At 2° it reflects far below 1 %, and a cut along q∥ never says it."""
    x = np.linspace(0.2, 0.6, 200)
    box = {"q_parallel": (1.0, 1.2), "qz": (0.2, 0.6)}
    setup = WindowSetup((0.2, 0.6), (0.30, 0.45), curve="box_qz")
    low = fit_peaks_in_window(_cut("box_qz", x, (0.30, 0.45), box), setup)
    assert low.split["substrate_reflects"] >= 0.01
    shift = 2.0 * (2.0 * math.pi / 1.0) * math.sin(math.radians(0.2))
    assert low.split["second_peak_higher_by_up_to_A^-1"] == pytest.approx(shift, rel=1e-6)
    assert low.split_note.startswith(SPLIT_ALONG_QZ.split("{")[0]) and low.split_note in "\n".join(table_comments(low))
    assert "can also appear up to 2k_z,i" in window_methods_text(low.record())
    steep = fit_peaks_in_window(_cut("box_qz", x, (0.30, 0.45), box, incidence_deg=2.0), setup)
    assert not steep.split and not steep.split_note
    along = fit_peaks_in_window(_cut("box_qpar", np.linspace(1.0, 1.2, 100), (1.1,), box),
                                WindowSetup((1.0, 1.2), (1.1,), curve="box_qpar"))
    assert not along.split


def test_the_dialog_names_the_axis_offers_no_halo_and_draws_no_powder_rings_on_a_cut_along_qz(page,
                                                                                            monkeypatch) -> None:
    from tests.test_peak_window_dialog import _fit

    curve = _cut("box_qz", np.linspace(0.2, 0.6, 200), (0.30, 0.45), {"q_parallel": (1.0, 1.2), "qz": (0.2, 0.6)})
    dialog = page.peak_window_dialog()
    monkeypatch.setattr(page, "indexing_overlays", lambda: ("a phase shown",), raising=False)  # (never drawn here)
    dialog.load([curve])
    assert not dialog.halo_combo.isEnabled() and dialog.halo_combo.currentData() == "none"
    assert "part of the rings" in dialog.halo_combo.toolTip()
    headers = [dialog.peak_table.horizontalHeaderItem(column).text() for column in (1, 2, 5)]
    assert headers == ["qz (Å⁻¹)", "2π/|qz| (Å)", "L along qz (nm)"]
    assert dialog._overlays() == ()
    dialog.set_seeds([0.30])
    assert dialog.peaks_label.text() == "1 starting peak at qz = 0.3000 Å⁻¹"
    dialog.low_spin.setValue(0.2)
    dialog.high_spin.setValue(0.6)
    dialog.set_seeds([0.30, 0.45])
    _fit(page, dialog)
    assert dialog._result is not None and dialog._result.ok, dialog.feedback.text()
    assert dialog.crystallinity_label.isHidden() and not dialog._result.reflections
    details = dialog.details_label.text()
    assert "measured along qz" in details and "not drawn on a cut along qz" in details
    assert "the cut runs up to 81° from |q|" in details  # (giving the instrument's width would not change L)
    assert "qz is not corrected for refraction" in details and "2π/|qz| too small" in details
    assert "second peak" in details
    assert "L is not given" in details and "d/cos χ (qz)" in details
    assert dialog.peak_table.item(0, 5).text() == "—"
    assert "a coherence length only if the peak is a spot" in dialog.peak_table.item(0, 7).toolTip()

    along = _cut("box_qpar", np.linspace(-1.2, -0.8, 160), (-1.0,), {"q_parallel": (-1.2, -0.8), "qz": (0.0, 0.05)})
    dialog.load([along])  # q∥ is signed: the window takes negative values
    assert dialog._window() == pytest.approx((-1.2, -0.8), abs=0.01)
    assert dialog.peak_table.horizontalHeaderItem(2).text() == "2π/|q∥| (Å)"
    dialog.set_seeds([-1.0])
    _fit(page, dialog)
    assert dialog._result is not None and dialog._result.ok and dialog._result.rows[0].q < 0
    assert dialog.peak_table.item(0, 2).text().startswith("6.2")  # 2π/|q∥| of a peak at q∥ = −1.0 Å⁻¹
    assert "qz is not corrected" not in dialog.details_label.text()  # (refraction keeps q∥)


def test_below_the_critical_angle_the_fit_says_the_peaks_come_from_the_top_of_the_film() -> None:
    """αi = 0.2° below the film's αc = 0.25°: the incident wave is evanescent in the film, so the peaks come from its
    top few nanometres (a novice had set αi below αc and took the peaks for the whole film's)."""
    x = np.linspace(0.8, 1.2, 200)
    curve = _cut("box_qz", x, (1.0,), {"q_parallel": (-0.05, 0.05), "qz": (0.8, 1.2)}, critical_angle_deg=0.25)
    result = fit_peaks_in_window(curve, WindowSetup((0.8, 1.2), (1.0,), curve="box_qz"))
    assert result.refraction == {"corrected": True, "critical_angle_deg": 0.25, "incidence_deg": 0.2,
                                 "incidence_below_critical": True}
    assert "αi = 0.2° is below αc: the incident wave is evanescent" in result.refraction_note
    assert not result.split  # (no substrate reflection reaches the film below αc)
    above = _cut("box_qz", x, (1.0,), {"q_parallel": (-0.05, 0.05), "qz": (0.8, 1.2)}, critical_angle_deg=0.15)
    note = fit_peaks_in_window(above, WindowSetup((0.8, 1.2), (1.0,), curve="box_qz")).refraction_note
    assert note == "q_z corrected for refraction in the film (αc = 0.15°)."


def test_a_lower_bound_says_what_its_error_is(tmp_path) -> None:
    """Every L a lower bound (no instrument width): the table says the L err is the bound's own statistical error,
    not a range the size lies in; with the instrument's width given and a value, it does not."""
    x = np.linspace(0.8, 1.2, 200)
    curve = _cut("box_q", x, (1.0,), {"q_parallel": (0.0, 0.3), "qz": (0.8, 1.2)})
    bound = fit_peaks_in_window(curve, WindowSetup((0.8, 1.2), (1.0,), curve="box_q"))
    assert bound.rows[0].size_lower_bound and any(line.startswith("L err of a lower bound") for line in
                                                   table_comments(bound))
    valued = fit_peaks_in_window(curve, WindowSetup((0.8, 1.2), (1.0,), instrument_fwhm=0.002, curve="box_q"))
    assert not valued.rows[0].size_lower_bound
    assert not any(line.startswith("L err of a lower bound") for line in table_comments(valued))


def test_another_curve_with_the_window_off_it_gets_a_window_on_it(page) -> None:  # noqa: F811
    """The full ring's window 1.5–2.0 Å⁻¹ kept on a box cut of 0.93–1.06 Å⁻¹ left no point to fit ("only 0 points
    … widen the window"): on the box's curve the window spans it, with the peaks found on it, and it says so.
    Add Peak puts a starting peak at the position typed, and says so when it is outside the window."""
    from src.gimap.features.analyze.presentation.peak_window_dialog import OUTSIDE, WINDOW_RESET

    ring = _cut("radial", np.linspace(0.3, 2.5, 600), (1.0, 1.7), None)
    box = _cut("box_q", np.linspace(0.93, 1.06, 130), (1.0,), {"q_parallel": (0.0, 0.3), "qz": (0.9, 1.1)})
    dialog = page.peak_window_dialog()
    dialog.load([ring, box])
    dialog.curve_combo.setCurrentIndex(0)
    dialog.low_spin.setValue(1.5)
    dialog.high_spin.setValue(2.0)
    dialog.curve_combo.setCurrentIndex(1)
    low, high = dialog._window()
    assert low == pytest.approx(0.93, abs=0.01) and high == pytest.approx(1.06, abs=0.01)
    assert dialog._feedback[0] == WINDOW_RESET
    assert any(abs(seed - 1.0) < 0.01 for seed in dialog._seeds)
    dialog.curve_combo.setCurrentIndex(0)  # 0.93–1.06 lies on the ring's curve: kept
    assert dialog._window() == pytest.approx((low, high), abs=1e-6)

    dialog.set_seeds([])
    dialog.add_peak_spin.setValue(0.97)
    dialog.add_peak_button.click()
    assert dialog._seeds == pytest.approx([0.97])
    dialog.add_peak_spin.setValue(1.30)
    dialog.add_peak_button.click()
    assert dialog._seeds == pytest.approx([0.97]) and dialog._feedback[0] == OUTSIDE


def test_a_sector_away_from_the_normal_gives_the_refraction_shift_at_its_own_chi() -> None:
    """A region |χ| = 40–50°: refraction moves q_z = q cos χ, so |q| by Δq_z(q cos 40°) cos 40° at most (the note said
    "if this peak lies along the surface normal" on a 45° sector, which it does not)."""
    from src.gimap.features.analyze.application.peak_window import refraction_record
    from src.gimap.shared.refraction_notes import assumed_critical, refraction_shift

    x = np.linspace(0.8, 1.2, 200)
    y, sigma = _peaks(x, (1.0,))
    cut = {"cut_region": "ring", "chi_deg": [40.0, 50.0], "both_sides": True}
    curve = WindowCurve("region1", "region1", x, y, sigma, "film.tif", **GEOMETRY, grazing=True, along_normal=True,
                        sector=True, cut=cut)
    result = fit_peaks_in_window(curve, WindowSetup((0.8, 1.2), (1.0,), curve="region1"))
    record = result.refraction
    lean = math.cos(math.radians(40.0))
    expected = refraction_shift(1.0, 0.2, assumed_critical(1.0), record["at_q_A_inv"] * lean) * lean
    assert record["at_chi_deg"] == 40.0 and record["max_shift_A_inv"] == pytest.approx(expected)
    assert "at |χ| = 40°, the nearest this cut comes to the surface normal" in result.refraction_note
    assert "if this peak lies along the surface normal" not in result.refraction_note
    folded_through_normal = replace(curve, cut={**cut, "chi_deg": [0.0, 20.0]})
    assert "at_chi_deg" not in refraction_record(folded_through_normal, result.fit)
