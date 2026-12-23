"""Analyze ▸ Lattice (GISAXS): the reflections of an ordered film, their T and R positions with refraction, and the
window that draws them on the image and the cuts (Physics and Methods 8.9)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pytest

from src.gimap.features.analyze.application.lattice_overlay import (
    CRITICAL_ANALYZE, CRITICAL_GIVEN, CRITICAL_NONE, EVANESCENT, NO_GEOMETRY, NO_INCIDENCE, POSITIONS_ONLY, VACUUM,
    LatticeSetup, cut_marks, lattice_overlay,
)
from src.gimap.features.analyze.domain.mesophase_lattice import (
    BCC_110, CYLINDERS_LYING, CYLINDERS_STANDING, FCC_111, LAMELLAE_PARALLEL, LAMELLAE_STANDING, RINGS, ROD, SHEET,
    SPOT, STRUCTURES, lattice_features, lattice_length,
)
from src.gimap.shared.geometry import InstrumentProfile
from tests.test_analyze_domain import _gisaxs_geometry

D1_A = 100.0
Q1 = 2 * math.pi / D1_A
MAP = ((-0.06, 0.06), (0.0, 0.16))


def _positions(key: str, **options) -> dict[str, tuple[str, float, float]]:
    """label → (kind, q_∥ / q₁, q_z / q₁)."""
    return {feature.label: (feature.kind, feature.q_parallel / Q1, feature.qz / Q1)
            for feature in lattice_features(key, D1_A, q_max=3.2 * Q1, **options)}


def test_each_structure_puts_its_reflections_where_its_lattice_does() -> None:
    lamellae = _positions(LAMELLAE_PARALLEL)
    assert {label: kind for label, (kind, _, _) in lamellae.items()} == {"1": SHEET, "2": SHEET, "3": SHEET}
    assert lamellae["2"][2] == pytest.approx(2.0)
    standing = _positions(LAMELLAE_STANDING)
    assert standing["1"][0] == ROD and standing["3"][1] == pytest.approx(3.0)
    rods = _positions(CYLINDERS_STANDING)  # hexagonal: 1, √3, 2, √7, 3
    assert [round(value[1] ** 2, 6) for value in rods.values()] == [1, 3, 4, 7, 9]
    lying = _positions(CYLINDERS_LYING)  # (10) on the substrate: 10 on the specular rod, 01 at 60°
    assert lying["10"][1:] == pytest.approx((0.0, 1.0))
    assert lying["01"][1:] == pytest.approx((math.sqrt(3) / 2, 0.5))
    bcc = _positions(BCC_110)
    assert bcc["110"][1:] == pytest.approx((0.0, 1.0))
    assert bcc["101"][1:] == pytest.approx((math.sqrt(3) / 2, 0.5))
    assert bcc["200"][1:] == pytest.approx((1.0, 1.0))
    assert bcc["002"][1:] == pytest.approx((math.sqrt(2), 0.0))
    assert all(kind == SPOT for kind, _, _ in bcc.values())
    fcc = _positions(FCC_111)
    assert fcc["111"][1:] == pytest.approx((0.0, 1.0))
    assert fcc["200"][1:] == pytest.approx((math.sqrt(8 / 9), 2 / 3))
    assert all(math.copysign(1.0, qz) > 0 for _, q, qz in bcc.values() if qz == 0)  # no −0.0 in the table
    assert lattice_length(BCC_110, D1_A) == pytest.approx(D1_A * math.sqrt(2))
    assert lattice_length(FCC_111, D1_A) == pytest.approx(D1_A * math.sqrt(3))
    assert lattice_length(CYLINDERS_LYING, D1_A) == pytest.approx(D1_A * 2 / math.sqrt(3))
    assert {structure.key for structure in STRUCTURES} == {
        LAMELLAE_PARALLEL, LAMELLAE_STANDING, CYLINDERS_LYING, CYLINDERS_STANDING, BCC_110, FCC_111,
        *RINGS.values()}  # (and every lattice in every orientation)


def test_a_film_that_shrank_normal_to_the_substrate_moves_its_spots_up() -> None:
    shrunk = _positions(BCC_110, vertical_scale=0.8)
    assert shrunk["101"][1:] == pytest.approx((math.sqrt(3) / 2, 0.5 / 0.8))
    assert shrunk["002"][1:] == pytest.approx((math.sqrt(2), 0.0))
    with pytest.raises(ValueError):
        lattice_features(BCC_110, D1_A, q_max=1.0, vertical_scale=0.0)
    with pytest.raises(ValueError):
        lattice_features(BCC_110, -1.0, q_max=1.0)


def _dwba(geometry, qz_film: float, critical_deg: float, channel: str) -> tuple[float, float]:
    """The vacuum q_z and exit angle of a reflection at q_z in the film: T is scattered from the refracted incident
    wave (k_f' = q_z − k_i'), R from the one the substrate reflected (k_f' = q_z + k_i'); both leave through the
    film surface."""
    k, incidence = geometry.wavevector_inv_angstrom, math.radians(geometry.incidence_deg)
    critical = math.radians(critical_deg)
    k_in = k * math.sqrt(math.sin(incidence) ** 2 - math.sin(critical) ** 2)
    k_out = qz_film - k_in if channel == "T" else qz_film + k_in
    if k_out <= 0:
        return math.nan, math.nan
    sine = math.sqrt((k_out / k) ** 2 + math.sin(critical) ** 2)
    return k * (sine + math.sin(incidence)), math.degrees(math.asin(sine))


@pytest.mark.parametrize("critical", [0.0, 0.16])
def test_transmitted_and_reflected_positions_follow_the_distorted_wave_approximation(critical) -> None:
    geometry = _gisaxs_geometry()
    overlay = lattice_overlay(LatticeSetup(LAMELLAE_PARALLEL, 15.0, critical_angle_deg=critical), geometry, MAP)
    assert overlay.critical_source == (CRITICAL_GIVEN if critical else CRITICAL_NONE)
    assert (VACUUM in overlay.notes) == (critical == 0) and POSITIONS_ONLY in overlay.notes
    assert len(overlay.rows) >= 3
    for row in overlay.rows:
        for channel, qz, alpha in (("T", row.qz_t, row.alpha_t), ("R", row.qz_r, row.alpha_r)):
            expected_qz, expected_alpha = _dwba(geometry, row.qz, critical, channel)
            assert qz == pytest.approx(expected_qz, abs=1e-9, nan_ok=True)
            assert alpha == pytest.approx(expected_alpha, abs=1e-9, nan_ok=True)
    first = overlay.rows[0]  # q_z = 0.0419 Å⁻¹ < k sin αi: below the horizon in T without refraction
    assert math.isnan(first.qz_t) == (critical == 0)


def test_on_a_map_corrected_for_refraction_T_falls_on_the_film_q_z() -> None:
    geometry = _gisaxs_geometry().with_critical_angle(0.16)
    overlay = lattice_overlay(LatticeSetup(LAMELLAE_PARALLEL, 15.0), geometry, MAP)
    assert overlay.critical_source == CRITICAL_ANALYZE and overlay.critical_deg == pytest.approx(0.16)
    k, incidence = geometry.wavevector_inv_angstrom, math.radians(geometry.incidence_deg)
    k_in = k * math.sqrt(math.sin(incidence) ** 2 - math.sin(math.radians(0.16)) ** 2)
    for row in overlay.rows:
        assert row.qz_t == pytest.approx(row.qz, abs=1e-9)
        assert row.qz_r == pytest.approx(row.qz + 2 * k_in, abs=1e-9)


def test_the_overlay_says_why_it_draws_nothing_and_when_T_and_R_coincide() -> None:
    geometry = _gisaxs_geometry()
    assert lattice_overlay(LatticeSetup(), None, None).reason == NO_GEOMETRY
    assert lattice_overlay(LatticeSetup(), geometry.with_incidence(0.0), MAP).reason == NO_INCIDENCE
    evanescent = lattice_overlay(LatticeSetup(critical_angle_deg=0.5), geometry, MAP)
    assert EVANESCENT in evanescent.notes and not evanescent.reason
    record = lattice_overlay(LatticeSetup(BCC_110, 15.0, transmitted=False), geometry, MAP).record()
    assert record["structure"] == BCC_110 and record["channels"] == ["R"] and record["positions_only"] is True
    assert record["lattice_length_nm"] == pytest.approx(15.0 * math.sqrt(2))
    assert record["film_critical_angle_from"] == CRITICAL_NONE


def test_reflections_with_negative_film_q_z_are_listed_where_R_sees_them() -> None:
    overlay = lattice_overlay(LatticeSetup(BCC_110, 15.0), _gisaxs_geometry(), MAP)
    below = [row for row in overlay.rows if row.qz < 0]
    assert below and all(math.isnan(row.qz_t) and math.isfinite(row.qz_r) for row in below)


def test_rods_mark_I_of_q_y_and_sheets_mark_I_of_q_z() -> None:
    geometry = _gisaxs_geometry()
    rods = lattice_overlay(LatticeSetup(CYLINDERS_STANDING, 15.0), geometry, MAP)
    top, bottom = cut_marks(rods, (0.06, 0.07), (-0.004, 0.004))
    q10 = 2 * math.pi / 150.0
    assert any(abs(x - q10) < 2e-4 and text == "10" for x, text in top)
    assert any(abs(x + q10) < 2e-4 for x, _ in top) and not bottom
    sheets = lattice_overlay(LatticeSetup(LAMELLAE_PARALLEL, 15.0, critical_angle_deg=0.16), geometry, MAP)
    top, bottom = cut_marks(sheets, (0.06, 0.07), (-0.004, 0.004))
    assert not top
    assert [text for _, text in bottom][:3] == ["1 T", "2 T", "1 R"]


def test_spots_on_the_specular_rod_are_drawn_on_the_beam_column_and_listed() -> None:
    """The missing wedge (about 10⁻³ Å⁻¹ here) is narrower than a spot: 110 of BCC is seen at q_y = 0."""
    geometry = _gisaxs_geometry()
    overlay = lattice_overlay(LatticeSetup(BCC_110, 15.0, critical_angle_deg=0.16), geometry, MAP)
    row = next(row for row in overlay.rows if row.label == "110")
    assert row.q_parallel == 0 and math.isfinite(row.qz_t) and math.isfinite(row.qz_r)
    spots = [spot for spot in overlay.spots if overlay.features[spot.feature].label == "110"]
    assert {spot.channel for spot in spots} == {"T", "R"}
    for spot in spots:
        assert spot.qy == 0 and spot.x_px == pytest.approx(geometry.beam_center_x_px, abs=0.5)
        assert 0 < spot.wedge < 2e-3


def test_the_vertical_cut_takes_in_the_column_of_spots_it_lies_on() -> None:
    overlay = lattice_overlay(LatticeSetup(BCC_110, 15.0, critical_angle_deg=0.16), _gisaxs_geometry(), MAP)
    column = math.sqrt(3) / 2 * 2 * math.pi / 150.0  # 101, 0 -1 1, 211 …
    _, off = cut_marks(overlay, None, (column - 5e-4, column + 5e-4))
    assert {text.split()[0] for _, text in off} >= {"101", "211"} and not any("110" in text for _, text in off)
    _, beside = cut_marks(overlay, None, (6e-4, 1.2e-3))  # just beside the specular rod: within a spot's width
    assert any(text.startswith("110 T") for _, text in beside)


def test_when_T_and_R_coincide_the_marks_share_one_label() -> None:
    geometry = _gisaxs_geometry()
    sheets = lattice_overlay(LatticeSetup(LAMELLAE_PARALLEL, 15.0, critical_angle_deg=0.5), geometry, MAP)
    _, bottom = cut_marks(sheets, None, None)
    assert bottom[0][1] == "1 T, 1 R"
    spots = lattice_overlay(LatticeSetup(BCC_110, 15.0, critical_angle_deg=0.5), geometry, MAP)
    in_plane = next(row for row in spots.rows if row.label == "002")  # on the Yoneda band, α_f = α_c
    assert in_plane.alpha_t == pytest.approx(0.5) and in_plane.alpha_r == pytest.approx(0.5)


def test_a_large_period_shows_the_negative_orders_in_R() -> None:
    overlay = lattice_overlay(LatticeSetup(LAMELLAE_PARALLEL, 40.0, critical_angle_deg=0.16), _gisaxs_geometry(), MAP)
    negative = [row for row in overlay.rows if row.qz < 0]
    assert [row.label for row in negative] == ["-1", "-2"]  # −2 q₁ = −0.031 Å⁻¹ > −k_z,i = −0.039 Å⁻¹
    assert all(math.isnan(row.qz_t) and math.isfinite(row.qz_r) for row in negative)
    assert all(feature.qz >= 0 for feature in lattice_features(BCC_110, 150.0, q_max=0.2))  # (default q_z ≥ 0)


def test_without_a_channel_the_window_says_what_to_tick() -> None:
    from src.gimap.features.analyze.application.lattice_overlay import NO_CHANNEL

    geometry = _gisaxs_geometry()
    assert lattice_overlay(LatticeSetup(BCC_110, 15.0, transmitted=False, reflected=False), geometry,
                           MAP).reason == NO_CHANNEL
    rods = lattice_overlay(LatticeSetup(CYLINDERS_STANDING, 15.0, transmitted=False, reflected=False), geometry, MAP)
    assert not rods.reason and rods.lines  # a rod has no channels


def test_labels_join_where_they_coincide_and_make_room_on_a_row() -> None:
    from src.gimap.features.analyze.presentation.bindings.lattice import _place

    placed = []
    _place(placed, 100.0, 50.0, "310", (5.0, 5.0), 3.0)
    _place(placed, 102.0, 51.0, "1 -1 0 R", (5.0, 5.0), 3.0)  # the same spot
    _place(placed, 110.0, 50.0, "002 R", (5.0, 5.0), 3.0)  # would overlap "310, …" on its row
    _place(placed, 110.0, 80.0, "211", (5.0, 5.0), 3.0)  # another row
    assert placed == [(100.0, 50.0, "310, 1 -1 0 R"), (110.0, 80.0, "211")]


# -- the window and the page -------------------------------------------------------------------------------------


@pytest.fixture
def page(tmp_path: Path):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from tests.test_analyze_workspace import _app, _context
    from tests.test_normalisation import _save_edf
    from tests.test_yoneda_bands import SHAPE, _frame

    _app()
    geometry = _gisaxs_geometry()
    path = _save_edf(tmp_path / "film_00001.edf", _frame(geometry, [(0.22, 60)]), {"count_time": "1"})
    profile = InstrumentProfile("synthetic GISAXS", geometry, None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.resize(1400, 900)
    page.show()
    page.choose_mode("gisaxs")
    page.add_paths([str(path)])
    page.tasks.wait(60)
    _app().processEvents()
    yield page
    page.dispose()
    time.sleep(0.05)


def test_the_lattice_window_draws_the_film_reflections_and_records_them(page, tmp_path) -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from tests.test_analyze_workspace import _app

    assert page.lattice_button.isVisibleTo(page)
    dialog = page.open_lattice()
    assert page.lattice_button.isChecked()
    dialog.set_setup(LatticeSetup(BCC_110, 15.0, critical_angle_deg=0.16))
    dialog.changed.emit()
    _app().processEvents()
    assert page.lattice_count() > 0
    assert dialog.table.rowCount() == len(page.lattice_overlay_now().rows) > 5
    assert "a = 21.21 nm" in dialog.length_label.text()
    assert "0.160°" in dialog.note_label.text() and "Positions only" in dialog.note_label.text()
    assert dialog.scale_spin.isEnabled()  # BCC: the out-of-plane scale applies
    top_marks = page._lattice_cuts[0].shown
    assert top_marks > 0

    written = page.view_model.export(tmp_path / "out")
    record = json.loads(next(path for path in written if path.name.endswith("_analysis.json")).read_text(encoding="utf-8"))
    assert record["lattice_overlay"]["structure"] == BCC_110
    assert record["lattice_overlay"]["film_critical_angle_deg"] == pytest.approx(0.16)

    dialog.set_setup(LatticeSetup(LAMELLAE_PARALLEL, 15.0))
    dialog.changed.emit()
    assert not dialog.scale_spin.isEnabled()  # lamellae have no out-of-plane scale
    assert dialog.transmitted_check.isEnabled() and dialog.normal_label.text() == ""
    dialog.set_setup(LatticeSetup(CYLINDERS_STANDING, 15.0))
    assert not dialog.transmitted_check.isEnabled() and not dialog.reflected_check.isEnabled()  # rods
    dialog.set_setup(LatticeSetup(BCC_110, 15.0, vertical_scale=0.8))
    assert "s·d₁ = 12 nm" in dialog.normal_label.text()
    dialog.set_setup(LatticeSetup(LAMELLAE_PARALLEL, 15.0))
    dialog.changed.emit()

    dialog.show_check.setChecked(False)
    _app().processEvents()
    assert page.lattice_count() == 0 and page.view_model.lattice_notes == {}
    dialog.close()
    _app().processEvents()
    assert not page.lattice_button.isChecked()

    try:
        apply_language("zh", [dialog])
        page.refresh_language()
        page.open_lattice()
        _app().processEvents()
        assert dialog.windowTitle() == "有序薄膜的晶格"
        assert dialog.structure_combo.currentText() == "平行于衬底的层状结构"
        assert "只给出位置" in dialog.note_label.text()
    finally:
        apply_language("en", [dialog])


def test_a_saved_figure_keeps_the_lattice_drawn_on_the_frame_and_the_cuts(page, tmp_path, monkeypatch) -> None:
    from src.gimap.features.analyze.infrastructure.adapters import qmap_layers
    from src.gimap.features.analyze.presentation.bindings.lattice import LATTICE_COLOR
    from tests.test_analyze_workspace import _app

    drawn = []
    monkeypatch.setattr(qmap_layers, "draw_layers", lambda axes, layers, font_pt: drawn.append(layers))
    dialog = page.open_lattice()
    dialog.set_setup(LatticeSetup(BCC_110, 15.0, critical_angle_deg=0.16))
    dialog.changed.emit()
    _app().processEvents()
    assert page.view_combo.currentIndex() == 0  # (the frame on its detector axes)
    state = page._shown_image()
    layers = state["layers"]
    assert (layers["arcs"] or layers["spots"]) and layers["region_lines"] == []
    assert any(color == LATTICE_COLOR for _name, color in layers["phases"])
    written = page.view_model.save_image_figure(tmp_path / "detector.png", state.pop("image"), **state)
    assert written.is_file() and drawn and drawn[-1] is layers
    marks, names = page.top_plot.figure_marks()  # (Save Image and Plots: the cut's marks)
    assert any(color == LATTICE_COLOR for color, *_rest in marks) and ("Lattice", LATTICE_COLOR) in names
    dialog.show_check.setChecked(False)
    _app().processEvents()
    assert "layers" not in page._shown_image()  # nothing drawn: the plain frame
    assert not page.top_plot.figure_marks()[0]
    dialog.close()


def test_the_lattice_button_is_for_GISAXS_frames(page) -> None:
    from tests.test_analyze_workspace import _app

    page.choose_mode("giwaxs")
    page.tasks.wait(60)
    _app().processEvents()
    assert not page.lattice_button.isVisibleTo(page)


def test_the_hand_check_of_the_manual() -> None:
    """Physics and Methods 8.9: λ = 1 Å, αi = 0.4°, αc = 0.16°, lamellae of period 15 nm."""
    geometry = _gisaxs_geometry(wavelength_angstrom=1.0, incidence_deg=0.4)
    overlay = lattice_overlay(LatticeSetup(LAMELLAE_PARALLEL, 15.0, critical_angle_deg=0.16), geometry,
                              ((-0.06, 0.06), (0.0, 0.3)))
    first = overlay.rows[0]
    assert first.qz == pytest.approx(0.041888, abs=5e-7)
    assert (first.qz_t, first.alpha_t) == pytest.approx((0.061491, 0.1607), abs=5e-5)
    assert (first.qz_r, first.alpha_r) == pytest.approx((0.127809, 0.7655), abs=5e-5)
    vacuum = lattice_overlay(LatticeSetup(LAMELLAE_PARALLEL, 15.0), geometry, ((-0.06, 0.06), (0.0, 0.3)))
    assert math.isnan(vacuum.rows[0].qz_t)


def test_a_large_spacing_stays_quick_and_finds_the_same_reflections(monkeypatch) -> None:
    from src.gimap.features.analyze.domain import mesophase_lattice

    def labels(key: str, d1_A: float, scale: float) -> list[tuple[str, float, float]]:
        return [(feature.label, round(feature.q_parallel, 9), round(feature.qz, 9))
                for feature in lattice_features(key, d1_A, q_max=0.45, vertical_scale=scale)]

    cases = [(BCC_110, 150.0, 0.3), (FCC_111, 300.0, 0.5), (CYLINDERS_LYING, 600.0, 0.3), (BCC_110, 150.0, 2.0),
             (CYLINDERS_LYING, 300.0, 2.0)]
    limited = [labels(*case) for case in cases]
    monkeypatch.setattr(mesophase_lattice, "CUBIC_INDEX_LIMIT", 10_000)
    monkeypatch.setattr(mesophase_lattice, "HEXAGONAL_INDEX_LIMIT", 10_000)
    assert [labels(*case) for case in cases] == limited
    monkeypatch.undo()
    assert len(lattice_features(BCC_110, 10_000.0, q_max=0.45, vertical_scale=0.3)) == 80  # (d₁ = 1 µm)


def test_a_spacing_too_small_for_the_frame_is_named() -> None:
    from src.gimap.features.analyze.application.lattice_overlay import NONE_ON_FRAME

    overlay = lattice_overlay(LatticeSetup(BCC_110, 1.0), _gisaxs_geometry(), MAP)
    assert not overlay.rows and overlay.reason == NONE_ON_FRAME
