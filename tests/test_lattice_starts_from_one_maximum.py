"""A horizontal cut with one maximum names no structure. Analyze ▸ Lattice then starts with d₁ = 2π/q* of that
maximum, says so, and draws nothing until the person chooses the structure and ticks Show: marks of a structure the
frame does not name would look like a finding. Invented counts (the cut of test_lattice_starts_from_the_cut)."""

import math
from types import SimpleNamespace

from src.gimap.features.analyze.application import GISAXS
from src.gimap.features.analyze.application.lattice_overlay import (FROM_CUT_MAXIMUM, LatticeSetup,
                                                                    setup_from_maximum)
from src.gimap.features.analyze.domain.mesophase_lattice import CYLINDERS_STANDING
from tests.test_lattice_starts_from_the_cut import Q1, _cut


def test_one_maximum_gives_d1_and_keeps_the_structure() -> None:
    started = setup_from_maximum(_cut([1.0]), LatticeSetup())
    assert started is not None
    setup, values = started
    assert abs(setup.d1_nm - 2 * math.pi / Q1 / 10) < 0.1 and setup.structure == LatticeSetup().structure
    assert values == {"d": f"{setup.d1_nm:.4g}"}
    assert setup_from_maximum(None, LatticeSetup()) is None


def test_the_window_opened_on_one_maximum_draws_nothing_until_the_structure_is_chosen() -> None:
    from src.gimap.app.presentation.i18n import translate
    from src.gimap.features.analyze.presentation.bindings.lattice import LatticeMixin
    from src.gimap.features.analyze.presentation.lattice_dialog import LatticeDialog
    from tests.test_analyze_workspace import _app

    _app()
    cut = _cut([1.0])
    analysis = SimpleNamespace(kind=GISAXS, reduction=SimpleNamespace(curve=lambda _name: cut))
    page = SimpleNamespace(view_model=SimpleNamespace(state=SimpleNamespace(analysis=analysis)),
                           lattice_setup=LatticeSetup())
    dialog = LatticeDialog()
    try:
        LatticeMixin._lattice_start_from_cut(page, dialog)
        assert not dialog.shown and page.lattice_setup.d1_nm == dialog.setup().d1_nm
        assert dialog.origin_banner() == FROM_CUT_MAXIMUM and "Choose the structure" in dialog.origin_label.text()
        assert translate(FROM_CUT_MAXIMUM, "zh") != FROM_CUT_MAXIMUM
        dialog.spacing_spin.setValue(30.0)  # d₁ alone is no structure: still nothing drawn
        assert not dialog.shown
        dialog.structure_combo.setCurrentIndex(dialog.structure_combo.findData(CYLINDERS_STANDING))
        assert dialog.shown  # the structure chosen: its reflections are drawn
    finally:
        dialog.dispose()
        dialog.close()
