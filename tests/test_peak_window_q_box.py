"""Fit Peaks in a Window on the cuts of a GIWAXS q box: along q_z and q∥ the x is a component of q, not |q|, so the
table names its columns by the axis, gives 2π/|x| instead of d, matches no powder reflection by it, offers no halo,
takes off no footprint or instrument width when the cut runs far from |q|, says refraction moves q_z and not q∥,
and on a cut along q_z says when the substrate's reflection can double every peak. Synthetic curves only."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from tests.test_peak_window_dialog import page  # noqa: F401  (the Analyze page with a GIWAXS frame)

from src.gimap.features.analyze.application.peak_window import (
    ACROSS_NOTE,
    SPLIT_ALONG_QZ,
    WindowCurve,
    WindowSetup,
    fit_peaks_in_window,
    table_columns,
    table_comments,
    window_comments,
    window_curves,
    window_row,
)
from src.gimap.features.analyze.application.peak_window_footprint import ACROSS_LOWER, ACROSS_Q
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


def test_a_cut_along_qz_far_from_q_names_its_columns_and_removes_no_width_along_q() -> None:
    """q∥ = 1.0–1.2 Å⁻¹ and q_z = 0.2–0.6 Å⁻¹: the cut runs up to ~80° from |q|. The footprint and the instrument's
    width, which act along |q|, are not taken off: every L is a lower bound from the FWHM along q_z as fitted."""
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
        assert row.size_lower_bound and ACROSS_LOWER in row.size_note
        assert row.size_nm == pytest.approx(2.0 * math.pi * setup.shape_factor / row.fwhm / 10.0, rel=1e-6)
    columns = table_columns(result)
    assert columns[1:5] == ["qz (1/A)", "qz err (1/A)", "2pi/|qz| (A)", "2pi/|qz| err (A)"]
    assert "L along qz (nm)" in columns and "d (A)" not in columns
    comments = "\n".join(table_comments(result))
    assert "window: qz = 0.2 to 0.6 1/A" in comments and "q box: q∥ = 1 to 1.2 1/A, qz = 0.2 to 0.6 1/A" in comments
    assert ACROSS_NOTE.format(angle="81") in comments and "not their spacing d = 2π/|q|" in comments
    record = result.record()
    assert record["axis"] == "qz" and record["q_box_A^-1"] == {"q_parallel": [1.0, 1.2], "qz": [0.2, 0.6]}
    assert record["across_q_deg"] == pytest.approx(result.across_deg)
    text = window_methods_text(record)
    assert "of a cut along qz through the q box q∥ = 1–1.2 Å⁻¹, q_z = 0.2–0.6 Å⁻¹" in text
    assert "the cut runs up to 81° from |q|" in text and "subtracting" not in text
    row = window_row("frame 1", setup, result)
    assert row["peak 1 d (A)"] == pytest.approx(2.0 * math.pi / result.rows[0].q)
    assert any(ACROSS_NOTE.format(angle="81") in part for part in row["note"].split("; ")) or \
        ACROSS_NOTE.format(angle="81") in row["note"]
    batch = "\n".join(window_comments(setup, "fresh", [{"across": result.across_deg}]))
    assert "this curve is a cut of a q box along qz" in batch and "removed in quadrature" not in batch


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
    assert table_columns(result)[3] == "2pi/|qpar| (A)"


def test_the_q_box_i_of_q_keeps_d_and_its_columns_and_no_curve_of_a_box_has_a_halo() -> None:
    x = np.linspace(1.0, 2.0, 250)
    curve = _cut("box_q", x, (1.5,), {"q_parallel": (0.0, 0.3), "qz": (1.2, 1.8)})
    result = fit_peaks_in_window(curve, WindowSetup((1.0, 2.0), (1.5,), halo=HALO_GAUSSIAN, curve="box_q"))
    assert result.ok and not result.axis and result.fit.halo is None and result.setup.halo == "none"
    assert result.rows[0].d == pytest.approx(2.0 * math.pi / result.rows[0].q)
    assert table_columns(result)[1:4] == ["q (1/A)", "q err (1/A)", "d (A)"]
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
    size = dialog.peak_table.item(0, 5)
    assert size.text().startswith("≥")

    along = _cut("box_qpar", np.linspace(-1.2, -0.8, 160), (-1.0,), {"q_parallel": (-1.2, -0.8), "qz": (0.0, 0.05)})
    dialog.load([along])  # q∥ is signed: the window takes negative values
    assert dialog._window() == pytest.approx((-1.2, -0.8), abs=0.01)
    assert dialog.peak_table.horizontalHeaderItem(2).text() == "2π/|q∥| (Å)"
    dialog.set_seeds([-1.0])
    _fit(page, dialog)
    assert dialog._result is not None and dialog._result.ok and dialog._result.rows[0].q < 0
    assert dialog.peak_table.item(0, 2).text().startswith("6.2")  # 2π/|q∥| of a peak at q∥ = −1.0 Å⁻¹
    assert "qz is not corrected" not in dialog.details_label.text()  # (refraction keeps q∥)
