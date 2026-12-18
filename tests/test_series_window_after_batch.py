"""The window of the Series trace that nobody chose is found on the whole map when a Batch Export ends, not frozen
where its first frames put it; a window chosen by hand stays."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_series_map import _wait
from tests.test_series_names import ROWS, _build, page  # noqa: F401  (the fixture)


def _export(page, target: Path) -> None:  # noqa: F811
    from src.gimap.features.analyze.application import BatchChoices

    page.run_batch(target, BatchChoices(tables=False, per_frame=True), stem="film")
    _wait(page, lambda: not page.batch_running() and (target / "README.txt").exists())


def test_the_default_window_is_found_again_on_the_whole_map(page, monkeypatch, tmp_path: Path) -> None:  # noqa: F811
    from src.gimap.features.analyze.domain import SeriesMap
    from src.gimap.features.analyze.presentation.bindings import batch_live

    original = SeriesMap.default_window
    monkeypatch.setattr(SeriesMap, "default_window",
                        lambda self, points=11: (0.30, 0.35) if self.rows < ROWS else original(self, points))
    monkeypatch.setattr(batch_live, "redraw_wait_s", lambda *_args: 0.0)  # the first frames drawn as they come
    _export(page, tmp_path / "out")
    assert page._series_map.rows == ROWS and not page._series_q_chosen
    assert page._series_q == pytest.approx(original(page._series_map))


def test_a_window_chosen_by_hand_stays_through_a_batch(page, tmp_path: Path) -> None:  # noqa: F811
    _build(page)
    page._series_pick_q(1.05, 1.15, chosen=True)
    _export(page, tmp_path / "out")
    assert page._series_q == pytest.approx((1.05, 1.15)) and page._series_q_chosen
