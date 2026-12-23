"""Analyze ▸ Lattice draws the rings of domains in every orientation (Physics and Methods 8.9): each reflection a ring
of radius |q| in the film, seen in T where q_z ≥ k_z,i and in R where q_z ≥ −k_z,i, and the window starts from the
rings Results indexed on the frame (invented frame of hexagonally packed cylinders, d₁₀ = 20 nm, αc = 0.10°)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.analyze.application.lattice_overlay import (
    FROM_RINGS, FROM_RINGS_TENTATIVE, RINGS_TABLE, LatticeSetup, _ring_angles, cut_marks, lattice_overlay,
    setup_from_rings,
)
from src.gimap.features.analyze.domain.crystal import REFLECTED, TRANSMITTED
from src.gimap.features.analyze.domain.mesophase_lattice import (
    CYLINDERS_RINGS, FCC_RINGS, GYROID_RINGS, LAMELLAE_RINGS, RING, lattice_features,
)
from tests.test_analyze_domain import _gisaxs_geometry

MAP = ((-0.06, 0.06), (0.0, 0.16))


def test_each_lattice_gives_its_rings_in_order() -> None:
    q1 = 2 * math.pi / 200.0
    rings = {key: [(f.label, f.q_parallel / q1) for f in lattice_features(key, 200.0, q_max=2.2 * q1)]
             for key in (LAMELLAE_RINGS, CYLINDERS_RINGS, FCC_RINGS, GYROID_RINGS)}
    assert [label for label, _ in rings[LAMELLAE_RINGS]] == ["1", "2"]
    assert rings[CYLINDERS_RINGS] == [("10", pytest.approx(1)), ("11", pytest.approx(math.sqrt(3))),
                                      ("20", pytest.approx(2))]
    assert [label for label, _ in rings[FCC_RINGS]][:4] == ["111", "200", "220", "311"]
    assert [label for label, _ in rings[GYROID_RINGS]][:8] == ["211", "220", "321", "400", "420", "332", "422", "431"]
    assert all(f.kind == RING and math.isnan(f.qz) for f in lattice_features(GYROID_RINGS, 200.0, q_max=0.1))


def _lines(overlay, label):
    index = next(i for i, feature in enumerate(overlay.features) if feature.label == label)
    return {line.channel: line for line in overlay.lines if line.feature == index}


def test_the_two_branches_of_a_ring_follow_the_distorted_wave_approximation() -> None:
    critical = 0.16
    geometry = _gisaxs_geometry().with_critical_angle(critical)  # (the map refracted with the film's αc)
    k, incidence = geometry.wavevector_inv_angstrom, geometry.incidence_deg
    k_in = k * math.sqrt(math.sin(math.radians(incidence)) ** 2 - math.sin(math.radians(critical)) ** 2)
    overlay = lattice_overlay(LatticeSetup(CYLINDERS_RINGS, 15.0), geometry, MAP)
    assert RINGS_TABLE in overlay.notes and overlay.rows[0].label == "10"
    q = overlay.features[0].q_parallel
    assert q > k_in
    lines = _lines(overlay, "10")
    for channel, shift in ((TRANSMITTED, 0.0), (REFLECTED, 2 * k_in)):
        line = lines[channel]
        theta = _ring_angles(q, k_in, channel)
        film = q * np.sin(theta)
        finite = np.isfinite(line.qz)
        assert np.array_equal(finite, film >= (k_in if channel == TRANSMITTED else -k_in))
        # on the refracted map q_z = K_i + K_f: the film's q_z in T, 2 k_z,i higher in R
        assert np.allclose(line.qz[finite], film[finite] + shift, atol=1e-9)
    reflected = lines[REFLECTED]
    theta = _ring_angles(q, k_in, REFLECTED)
    widest = int(np.nanargmax(np.abs(q * np.cos(theta)) * np.isfinite(reflected.qz)))
    assert reflected.qz[widest] == pytest.approx(2 * k_in, abs=1e-9)  # |q_∥| = |q| where K_f = K_i
    # both branches end where K_f = 0, at the same |q_∥| = (|q|² − k_z,i²)^½, on the Yoneda line
    for line in lines.values():
        lowest = np.nanmin(line.qz)
        assert lowest == pytest.approx(k_in, abs=1e-7)  # (the end is drawn)
        end = line.qy[int(np.nanargmin(line.qz))]
        assert abs(end) == pytest.approx(math.sqrt(q ** 2 - k_in ** 2), abs=2e-4)  # (q_y of a q_∥ on the detector)
    small = lattice_overlay(LatticeSetup(CYLINDERS_RINGS, 2 * math.pi / (0.6 * k_in) / 10), geometry, MAP)
    loop = _lines(small, "10")
    assert TRANSMITTED not in loop and np.isfinite(loop[REFLECTED].qz).all()  # |q| < k_z,i: R only, closed


def test_the_rings_mark_where_they_cross_the_cuts() -> None:
    geometry = _gisaxs_geometry().with_critical_angle(0.16)
    overlay = lattice_overlay(LatticeSetup(CYLINDERS_RINGS, 15.0, reflected=False), geometry, MAP)
    q = overlay.features[0].q_parallel
    k, incidence = geometry.wavevector_inv_angstrom, geometry.incidence_deg
    k_in = k * math.sqrt(math.sin(math.radians(incidence)) ** 2 - math.sin(math.radians(0.16)) ** 2)
    centre = 0.5 * (k_in + q)  # (T reaches no q_z below k_z,i)
    assert not cut_marks(overlay, (0.5 * k_in - 0.002, 0.5 * k_in + 0.002), None)[0]
    top, bottom = cut_marks(overlay, (centre - 0.002, centre + 0.002), (0.004, 0.006))
    crossing = math.sqrt(q ** 2 - centre ** 2)
    assert any(text.startswith("10 T") and abs(x - crossing) < 5e-4 for x, text in top)
    assert any(text.startswith("10 T") and abs(x + crossing) < 5e-4 for x, text in top)
    assert any(text.startswith("10 T") and abs(x - math.sqrt(q ** 2 - 0.005 ** 2)) < 5e-4 for x, text in bottom)


def test_the_window_starts_from_the_rings_results_indexed() -> None:
    rings = {"structure": "hexagonal", "q1_inv_A": 2 * math.pi / 220.8, "critical_deg": 0.0973, "tentative": True}
    setup, values, banner = setup_from_rings(rings, LatticeSetup(critical_angle_deg=0.2))
    assert setup.structure == CYLINDERS_RINGS and setup.d1_nm == pytest.approx(22.08, abs=1e-3)
    assert setup.critical_angle_deg == pytest.approx(0.097) and banner == FROM_RINGS_TENTATIVE
    assert values == {"structure": "Cylinders, hexagonally packed, every orientation (rings)", "d": "22.08",
                      "critical": "0.097"}
    assert setup_from_rings({**rings, "tentative": False}, LatticeSetup())[2] == FROM_RINGS
    assert setup_from_rings({}, LatticeSetup()) is None
    assert setup_from_rings({**rings, "structure": "unknown"}, LatticeSetup()) is None


def test_the_window_names_its_start_and_offers_no_refinement_for_rings() -> None:
    from src.gimap.features.analyze.presentation.lattice_dialog import RINGS_NO_REFINE, LatticeDialog
    from tests.test_analyze_workspace import _app

    _app()
    dialog = LatticeDialog()
    try:
        rings = {"structure": "hexagonal", "q1_inv_A": 2 * math.pi / 220.0, "critical_deg": 0.1, "tentative": False}
        dialog.start_from_cut(*setup_from_rings(rings, LatticeSetup()))
        text = dialog.origin_label.text()
        assert dialog.origin_label.isVisibleTo(dialog) and text.startswith("Set from the rings indexed on this frame")
        assert "d₁ = 22 nm, with the film's αc = 0.100°" in text
        assert not dialog.refine_button.isEnabled() and dialog.refine_button.toolTip() == RINGS_NO_REFINE
        dialog.show_overlay(lattice_overlay(dialog.setup(), _gisaxs_geometry(), MAP))
        assert dialog.table.item(0, 0).text() == "10 (ring, top)"
        dialog.critical_spin.setValue(0.12)  # another αc: the banner no longer holds
        assert not dialog.origin_label.isVisibleTo(dialog)
    finally:
        dialog.dispose()
        dialog.close()


def test_the_drawn_ring_lies_on_the_rings_of_the_frame() -> None:
    from src.gimap.features.analyze.application.gisaxs_model_free import gisaxs_model_free_report
    from tests.test_rings_indexed_in_q import CRITICAL, SHAPE, _analysis, _frame

    frame = _frame()
    analysis = _analysis(frame, CRITICAL)
    report = gisaxs_model_free_report(analysis)
    setup = setup_from_rings(report.rod_ring["rings"], LatticeSetup(reflected=False))[0]
    image, valid = frame

    def mean_along(setup_):
        overlay = lattice_overlay(setup_, analysis.geometry, ((-0.1, 0.1), (0.0, 0.12)))
        line = _lines(overlay, "10")[TRANSMITTED]
        x, y = np.asarray(line.x_px), np.asarray(line.y_px)
        kept = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (x < SHAPE[1]) & (y >= 0) & (y < SHAPE[0])
        rows, columns = y[kept].astype(int), x[kept].astype(int)
        good = valid[rows, columns]
        return float(np.mean(image[rows[good], columns[good]]))

    drawn = mean_along(setup)
    for factor in (0.9, 1.1):  # a ring 10 % off lies beside the bright one
        other = LatticeSetup(setup.structure, setup.d1_nm * factor, transmitted=True, reflected=False,
                             critical_angle_deg=setup.critical_angle_deg)
        assert drawn > 1.5 * mean_along(other)


def test_a_cut_on_the_yoneda_band_is_marked_where_the_rings_end() -> None:
    """The cut of a ring frame lies on the Yoneda band, where both branches end (k_z,f = 0) at
    |q_y| = (|q|² − k_z,i²)^½; on a map refracted with α_c the band below α_c has the q_z of α_f = α_c."""
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.lattice_overlay import cut_spans
    from src.gimap.shared.geometry.q_inverse import positions_of_q

    critical = 0.16
    geometry = _gisaxs_geometry().with_critical_angle(critical)
    k, incidence = geometry.wavevector_inv_angstrom, geometry.incidence_deg
    k_in = k * math.sqrt(math.sin(math.radians(incidence)) ** 2 - math.sin(math.radians(critical)) ** 2)
    # rows a little below α_c on the vacuum geometry: no q′_z on the refracted map, held at k_z,i
    vacuum = geometry.with_critical_angle(0.0)
    rows = [float(positions_of_q(vacuum, np.array([0.0]), np.array([k * (math.sin(math.radians(incidence))
                                                                         + math.sin(math.radians(a)))]))[1][0])
            for a in (0.15, 0.12)]
    analysis = SimpleNamespace(geometry=geometry, reduction=SimpleNamespace(markers={"horizontal_band": rows}))
    horizontal, vertical = cut_spans(analysis)
    assert vertical is None and horizontal == pytest.approx((k_in, k_in))
    overlay = lattice_overlay(LatticeSetup(CYLINDERS_RINGS, 15.0), geometry, MAP)
    q = overlay.features[0].q_parallel
    top, _bottom = cut_marks(overlay, horizontal, None)
    end = math.sqrt(q ** 2 - k_in ** 2)
    for sign in (1, -1):
        assert any(abs(x - sign * end) < 2e-4 and "10 T" in text and "10 R" in text for x, text in top)
    lines = _lines(overlay, "10")
    assert np.nanmin(lines[TRANSMITTED].qy) < 0 < np.nanmax(lines[TRANSMITTED].qy)  # both sides of the beam


def test_a_window_still_on_its_rings_follows_new_rings_and_one_changed_by_hand_does_not() -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.presentation.bindings.lattice import LatticeMixin
    from src.gimap.features.analyze.presentation.lattice_dialog import LatticeDialog
    from tests.test_analyze_workspace import _app

    _app()
    analysis = object()
    suggested = {"structure": "hexagonal", "q1_inv_A": 2 * math.pi / 220.8, "critical_deg": 0.0973, "tentative": True}
    indexed = {**suggested, "q1_inv_A": 2 * math.pi / 219.9, "critical_deg": 0.1, "tentative": False}
    dialog = LatticeDialog()
    synced = []
    report = SimpleNamespace(rod_ring={"rings": indexed})
    host = SimpleNamespace(_lattice_dialog=dialog, view_model=SimpleNamespace(state=SimpleNamespace(analysis=analysis)),
                           model_free_panel=SimpleNamespace(report_of=lambda shown: report),
                           _sync_lattice=lambda: synced.append(1), lattice_setup=None)
    try:
        dialog.start_from_cut(*setup_from_rings(suggested, LatticeSetup()))
        overlay = lattice_overlay(dialog.setup(), _gisaxs_geometry(), MAP)
        dialog.show_overlay(overlay)  # its αc came from the frame, not from the field
        assert "αc of the film = 0.097° (set from this frame, as said above)" in dialog.note_label.text()
        LatticeMixin._lattice_follow_rings(host, analysis)  # the film's αc set: Results indexes the rings anew
        assert dialog.setup().d1_nm == pytest.approx(21.99) and dialog.setup().critical_angle_deg == pytest.approx(0.1)
        assert dialog.origin_banner() == FROM_RINGS and synced and host.lattice_setup == dialog.setup()
        dialog.show_overlay(lattice_overlay(dialog.setup(), _gisaxs_geometry(), MAP))  # (the film's αc now)
        assert "αc of the film = 0.100° (the film's αc set in Analyze, as said above)" in dialog.note_label.text()
        dialog.spacing_spin.setValue(25.0)  # changed by hand: the window keeps it
        report.rod_ring["rings"] = suggested
        LatticeMixin._lattice_follow_rings(host, analysis)
        assert dialog.setup().d1_nm == pytest.approx(25.0) and dialog.origin_banner() is None
    finally:
        dialog.dispose()
        dialog.close()


def test_a_window_on_rings_with_q_z_fitted_follows_the_films_critical_angle() -> None:
    """Rings with q′_z fitted keep d₁ when the film's αc is set; the window, drawn at the band's exit angle before,
    is drawn at the film's αc after and names it as its source."""
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.lattice_overlay import FROM_RINGS_FITTED, FROM_RINGS_FITTED_BAND
    from src.gimap.features.analyze.presentation.bindings.lattice import LatticeMixin
    from src.gimap.features.analyze.presentation.lattice_dialog import LatticeDialog
    from tests.test_analyze_workspace import _app

    _app()
    analysis = object()
    band = {"structure": "hexagonal", "q1_inv_A": 2 * math.pi / 220.1, "critical_deg": 0.0973, "tentative": False,
            "qz_cut": "fitted", "critical_from": "band"}
    report = SimpleNamespace(rod_ring={"rings": {**band, "critical_deg": 0.105, "critical_from": "film"}})
    dialog = LatticeDialog()
    host = SimpleNamespace(_lattice_dialog=dialog, view_model=SimpleNamespace(state=SimpleNamespace(analysis=analysis)),
                           model_free_panel=SimpleNamespace(report_of=lambda shown: report),
                           _sync_lattice=lambda: None, lattice_setup=None)
    try:
        dialog.start_from_cut(*setup_from_rings(band, LatticeSetup()))
        assert dialog.origin_banner() == FROM_RINGS_FITTED_BAND
        LatticeMixin._lattice_follow_rings(host, analysis)
        assert dialog.origin_banner() == FROM_RINGS_FITTED and dialog.setup().critical_angle_deg == pytest.approx(0.105)
        assert dialog.setup().d1_nm == pytest.approx(22.01)
        dialog.show_overlay(lattice_overlay(dialog.setup(), _gisaxs_geometry(), MAP))
        assert "(the film's αc set in Analyze, as said above)" in dialog.note_label.text()
    finally:
        dialog.dispose()
        dialog.close()


def test_ring_labels_stacked_closer_than_a_line_are_left_out_and_those_at_one_place_joined() -> None:
    """The tops of rings stand in one column above the beam: a label less than a line above another would cover it."""
    from src.gimap.features.analyze.presentation.bindings.lattice import _place

    placed: list = []
    for y, text in ((780.0, "10 T"), (760.0, "11 T"), (725.0, "20 T"), (724.0, "21 T"), (600.0, "30 T")):
        _place(placed, 490.0, y, text, (5.0, 3.0), char=10.0, line=45.0)
    assert placed == [(490.0, 780.0, "10 T"), (490.0, 725.0, "20 T, 21 T"), (490.0, 600.0, "30 T")]
    beside: list = []  # far enough apart in x: both kept
    for x, text in ((100.0, "10 T"), (300.0, "11 T")):
        _place(beside, x, 780.0, text, (5.0, 3.0), char=10.0, line=45.0)
    assert len(beside) == 2


def test_the_figure_writer_draws_the_t_branch_solid_and_the_r_branch_dashed() -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from src.gimap.features.analyze.infrastructure.adapters.qmap_layers import draw_layers
    from src.gimap.features.analyze.presentation.reflection_layer import SOLID

    figure = Figure()
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    layers = {"limits": ((0.0, 1.0), (0.0, 1.0)), "region_lines": [], "regions": [], "spots": [], "labels": [],
              "arcs": [("#ff5fd2", [0.0, 1.0], [0.0, 1.0], SOLID), ("#ff5fd2", [0.0, 1.0], [1.0, 0.0])],
              "phases": [("Cylinders, rings", "#ff5fd2")], "beam": None, "horizon": None}
    draw_layers(axes, layers, 8)
    assert [line.get_linestyle() for line in axes.lines] == ["-", "--"]
    legend = figure.legends[0]  # (its key says which is which)
    assert [text.get_text() for text in legend.get_texts()] == ["Cylinders, rings, T", "Cylinders, rings, R"]
    assert [line.get_linestyle() for line in legend.get_lines()] == ["-", "--"]
