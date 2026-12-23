"""The row of an orientation batch says when the background under the ring changed around it and was subtracted at
each χ: the background column alone gives its mean level, and the frame's f was not found with that constant."""
from __future__ import annotations

from dataclasses import replace

from src.gimap.features.analyze.application.batch_orientation import OrientationSetup, orientation_row
from src.gimap.features.analyze.application.pole_figure import pole_figure
from tests.test_batch_orientation import LAMELLAR, _analysis


def test_a_background_that_changes_around_the_ring_is_said_in_the_row() -> None:
    setup = OrientationSetup(LAMELLAR)
    result = pole_figure(_analysis(1.0), model=setup.model, chi0_deg=setup.direction, chi_max=setup.chi_max)
    constant = orientation_row("frame 1", replace(result, background_chi=None))
    assert "changes around the ring" not in constant["background source"]
    varying = orientation_row("frame 1", replace(result, background_chi={"values": [0.73, 1.2, 3.09]}))
    assert varying["background source"] == f"{constant['background source']}; changes around the ring (0.73-3.09), " \
                                           "subtracted at each chi"
