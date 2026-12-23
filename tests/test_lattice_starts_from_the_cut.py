"""Analyze ▸ Lattice starts from the structure the frame's horizontal cut names (invented counts), and its labels on
the image and the cuts stay readable where reflections lie close (Physics and Methods 8.9)."""

import math
from types import SimpleNamespace

import numpy as np

from src.gimap.features.analyze.application.lattice_overlay import LatticeSetup, setup_from_cut
from src.gimap.features.analyze.domain.mesophase_lattice import CYLINDERS_STANDING, LAMELLAE_STANDING

Q1 = 0.0251


def _cut(ratios, seed=3):
    """A signed horizontal cut with Gaussian maxima at ``ratios`` × Q1 on both sides, over a falling background."""
    q = np.concatenate([-np.linspace(0.12, 0.003, 400), np.linspace(0.003, 0.12, 400)])
    expected = 2000.0 * np.exp(-np.abs(q) / 0.01) + 20.0
    for n, ratio in enumerate(ratios):
        expected = expected + 3000.0 / (n + 1) * np.exp(-0.5 * ((np.abs(q) - ratio * Q1) / 0.0008) ** 2)
    pixels = np.full(q.size, 5.0)
    intensity = np.random.default_rng(seed).poisson(expected * pixels) / pixels
    sigma = np.sqrt(np.maximum(intensity, 1.0 / pixels) / pixels)
    return SimpleNamespace(x=q, intensity=intensity, sigma=sigma, pixels=pixels, is_empty=False)


def test_a_hexagonal_cut_starts_the_window_on_standing_cylinders():
    started = setup_from_cut(_cut([1.0, math.sqrt(3), 2.0, math.sqrt(7)]), LatticeSetup(critical_angle_deg=0.1))
    assert started is not None
    setup, values = started
    assert setup.structure == CYLINDERS_STANDING and abs(setup.d1_nm - 2 * math.pi / Q1 / 10) < 0.1
    assert setup.critical_angle_deg == 0.1 and values["structure"] == "Cylinders standing on the substrate"
    lamellae = setup_from_cut(_cut([1.0, 2.0, 3.0]), LatticeSetup())
    assert lamellae is not None and lamellae[0].structure == LAMELLAE_STANDING


def test_a_cut_without_such_a_structure_leaves_the_window_as_it_is():
    assert setup_from_cut(_cut([1.0]), LatticeSetup()) is None
    assert setup_from_cut(None, LatticeSetup()) is None


def test_the_window_says_where_its_start_came_from_until_it_is_changed():
    from src.gimap.features.analyze.presentation.lattice_dialog import LatticeDialog
    from tests.test_analyze_workspace import _app

    _app()
    dialog = LatticeDialog()
    try:
        dialog.start_from_cut(LatticeSetup(CYLINDERS_STANDING, 25.03),
                              {"structure": "Cylinders standing on the substrate", "d": "25.03"})
        assert dialog.origin_label.isVisibleTo(dialog) and "25.03 nm" in dialog.origin_label.text()
        assert dialog.setup().structure == CYLINDERS_STANDING
        dialog.spacing_spin.setValue(20.0)
        assert not dialog.origin_label.isVisibleTo(dialog) and dialog._origin is None
        dialog.spacing_spin.setValue(25.03)  # (typing the same value back does not bring back the origin)
        assert not dialog.origin_label.isVisibleTo(dialog)
    finally:
        dialog.dispose()
        dialog.close()


def test_close_lines_on_a_cut_get_their_labels_at_different_heights():
    import pyqtgraph as pg

    from src.gimap.features.analyze.presentation.reflection_layer import LINE_LABEL_HEIGHTS, ReflectionLayer
    from tests.test_analyze_workspace import _app

    _app()
    plot = pg.PlotItem()
    layer = ReflectionLayer(plot)
    layer.draw([], lines=[("#e0a000", x, label) for x, label in ((0.030, "11"), (0.025, "10"), (0.034, "20"))])
    heights = [(item.value(), child.orthoPos) for item in layer._items for child in item.childItems()
               if isinstance(child, pg.InfLineLabel)]
    assert heights == list(zip((0.025, 0.030, 0.034), LINE_LABEL_HEIGHTS))  # in order of q, whatever the order given
