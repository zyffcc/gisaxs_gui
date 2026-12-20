"""The cursor readout of Analyze's image: on a GIWAXS frame the spacing under the cursor also as the 2θ a laboratory
diffractometer (Cu Kα) gives it, to compare with a powder pattern; not on a GISAXS frame, whose spacings lie far
below any 2θ of a powder pattern."""

from __future__ import annotations

import math
import re
from pathlib import Path

from src.gimap.app.presentation.i18n import apply_language
from src.gimap.features.analyze.application import lab_two_theta_deg
from tests.test_analyze_workspace import _context, _done, _page
from tests.test_review_analyze_run_and_clear import _frames, _profiles


def test_bragg_gives_the_lab_two_theta_of_a_spacing() -> None:
    assert abs(lab_two_theta_deg(6.302) - 14.05) < 0.01  # a perovskite's 100 near 14°
    assert lab_two_theta_deg(0.5) is None and lab_two_theta_deg(None) is None  # beyond Cu Kα's reach


def _readout_of(page, mode: str, tmp_path: Path) -> str:
    page.set_mode_choice(mode)
    page.add_paths([str(path) for path in _frames(tmp_path, 1)])
    _done(page)
    page.set_view(0)
    _done(page)
    rows, columns = page.detector_view.display_state()["image"].shape[:2]
    return page._readout(0.8 * columns, 0.2 * rows)


def test_a_giwaxs_frame_reads_out_the_lab_two_theta_of_the_spacing(tmp_path: Path) -> None:
    page = _page(_context(_profiles()))
    try:
        text = _readout_of(page, "giwaxs", tmp_path / "giwaxs")
        d = float(re.search(r"d = ([0-9.eE+-]+) Å", text).group(1))
        lab = float(re.search(r"lab XRD \(Cu Kα\): 2θ = ([0-9.]+)°", text).group(1))
        assert abs(lab - math.degrees(2 * math.asin(1.5406 / (2 * d)))) < 0.01
        apply_language("zh")
        try:
            assert "实验室 XRD（Cu Kα）：2θ = " in page._readout(10.0, 10.0)
        finally:
            apply_language("en")
    finally:
        page.dispose()
        page.close()
    page = _page(_context(_profiles()))
    try:
        assert "Cu Kα" not in _readout_of(page, "gisaxs", tmp_path / "gisaxs")
    finally:
        page.dispose()
        page.close()
