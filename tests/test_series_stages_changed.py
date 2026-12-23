"""Stages found again on a new map of the same frames (a Batch Export builds the map again with the cut it followed)
are said when they differ from those found before, not changed unseen; a map of other frames or another x range
changes them without a word (the user asked for it)."""

from __future__ import annotations

from types import SimpleNamespace

from src.gimap.features.analyze.presentation.bindings import series_stages
from src.gimap.features.analyze.presentation.bindings.series_stages import STAGES_CHANGED, ranges_text


def _stages(*ranges):
    return SimpleNamespace(ranges=lambda: list(ranges))


def test_the_same_frames_with_other_stages_are_said_once(monkeypatch) -> None:
    said = []
    monkeypatch.setattr(series_stages, "show_toast", lambda _window, text, level="info": said.append((text, level)))
    mixin = series_stages.SeriesStagesMixin
    page = SimpleNamespace(window=lambda: None)
    refs = tuple(("a.tif", index) for index in range(12))
    first = SimpleNamespace(refs=refs, number=lambda row: row + 1)
    mixin._say_stages_changed(page, first, _stages((0, 4), (5, 11)), None)
    assert said == [] and ranges_text(first, _stages((0, 4), (5, 11))) == "1–5, 6–12"
    again = SimpleNamespace(refs=refs, number=lambda row: row + 1)  # built anew from other curves
    mixin._say_stages_changed(page, again, _stages((0, 4), (5, 11)), None)
    assert said == []
    mixin._say_stages_changed(page, again, _stages((0, 5), (6, 11)), None)
    assert said == [(STAGES_CHANGED.format(now="1–6, 7–12", before="1–5, 6–12"), "info")]
    # another x range, or a map of more frames: no word
    mixin._say_stages_changed(page, again, _stages((0, 4), (5, 11)), (0.01, 0.05))
    grown = SimpleNamespace(refs=refs + (("a.tif", 12),), number=lambda row: row + 1)
    mixin._say_stages_changed(page, grown, _stages((0, 6), (7, 12)), (0.01, 0.05))
    assert len(said) == 1
