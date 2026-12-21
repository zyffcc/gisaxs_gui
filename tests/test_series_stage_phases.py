"""The stages of a Series map say which reflection of the listed phases grows or falls, not only its q.

"grows most at q 0.9 (+76 %)" left a materials scientist to look up which phase lies at 0.9 Å⁻¹ (a blind
walkthrough on a humidity series of MAPbI3 turning into PbI2).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.gimap.app.presentation.stage_text import change_text
from src.gimap.features.analyze.application.indexing import phase_from_cif, reflection_names
from src.gimap.features.analyze.presentation.bindings.series_stages import stage_reflections
from tests.test_crystal_indexing import PBI2_CIF


def test_a_stage_change_names_the_reflection_of_a_listed_phase(tmp_path) -> None:
    cif = tmp_path / "PbI2.cif"
    cif.write_text(PBI2_CIF, encoding="utf-8")
    phase = phase_from_cif(cif)
    q001 = 2 * np.pi / 6.98  # PbI2 001 at c = 6.98 Å
    assert reflection_names([q001, 0.7], [phase], 0.004) == ["PbI2 001", ""]
    change = SimpleNamespace(stage=2, rises=[(round(q001, 3), 76.0)], falls=[(0.7, -39.0)])
    names = stage_reflections([phase], np.arange(0.5, 1.2, 0.0025), [change])
    assert change_text(change, "q", names) == (
        f"Stage 1 → 2: grows most at q {round(q001, 3):.4g} (PbI2 001, +76 %); falls most at q 0.7 (-39 %)")
    assert stage_reflections([], np.arange(0.5, 1.2, 0.0025), [change]) is None
    plain = f"Stage 1 → 2: grows most at q {round(q001, 3):.4g} (+76 %); falls most at q 0.7 (-39 %)"
    assert change_text(change) == plain
