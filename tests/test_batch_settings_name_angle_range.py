"""The Batch Export settings line while the file names give the frames their incidence angles (User Manual 4.1).

Each frame then takes the angle of its own name, so the line gives the range of the names, not the angle of the
frame on screen as if it applied to every frame; with one angle in the names, or with a typed αi, it gives that one.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.gimap.app.presentation.i18n import ZH, apply_language
from src.gimap.features.analyze.presentation.bindings.batch_export import FROM_NAMES_RANGE
from src.gimap.shared.detector_io import forget_layout
from tests.test_analyze_workspace import _done, _page
from tests.test_name_incidence import _context_without_angle, _files


@pytest.fixture(autouse=True)
def _english():
    forget_layout()
    apply_language("en")
    yield
    apply_language("en")
    forget_layout()


def _listed(page, paths):
    page.set_mode_choice("gisaxs")
    page.add_paths([str(path) for path in paths])
    _done(page)
    page.use_incidence_from_names(True)
    _done(page)


def test_the_line_gives_the_range_of_the_names(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("src.gimap.features.analyze.presentation.bindings.incidence_names.show_toast",
                        lambda *args, **kwargs: None)
    paths = _files(tmp_path, ["film_ai0.06_0001.tif", "film_ai0.2_0002.tif", "film_ai0.3_0003.tif"])
    page = _page(_context_without_angle())
    try:
        _listed(page, paths)
        line = page.settings_summary()
        assert "αi 0.06–0.3° from the file names, each frame its own" in line
        assert "(file name " not in line  # not the frame on screen's angle as if it were every frame's
        page.view_model.state.incidence_deg = 0.15  # a typed αi takes the place of the names
        assert "αi 0.15°" in page.settings_summary() and "file names" not in page.settings_summary()
    finally:
        page.dispose()


def test_one_angle_in_the_names_is_said_as_the_frame_angle(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("src.gimap.features.analyze.presentation.bindings.incidence_names.show_toast",
                        lambda *args, **kwargs: None)
    paths = _files(tmp_path, ["film_ai0.2_0001.tif", "film_ai0.2_0002.tif"])
    page = _page(_context_without_angle())
    try:
        _listed(page, paths)
        assert "αi 0.2° (file name film_ai0.2_0001.tif: ai0.2)" in page.settings_summary()
    finally:
        page.dispose()


def test_the_range_has_its_chinese() -> None:
    assert ZH[FROM_NAMES_RANGE] != FROM_NAMES_RANGE and "{low}" in ZH[FROM_NAMES_RANGE]
