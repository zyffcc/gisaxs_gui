"""Series ▸ Export ▸ Shown Frames as q Maps…: the q maps of the frames pinned and picked side by side, on the same
q limits and one colour scale (the limits on screen when fixed, else 1–99.7 % of every panel together, above zero on a
log scale), with a record of the frames, the scale and the settings."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tests.test_batch_export import batch_page  # noqa: F401  (the fixture)
from tests.test_series_map_display import _build


def _ring(shift: float = 0.0, *, size: int = 60) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """A ring at q = 1.1 Å⁻¹ on a q∥–qz grid (row 0 the largest qz), with a missing wedge left NaN around q∥ = 0."""
    q = np.linspace(-2.0, 2.0, size) + shift
    qz = np.linspace(2.0, 0.0, size // 2)
    x, z = np.meshgrid(q, qz)
    image = 10.0 + 1000.0 * np.exp(-((np.hypot(x, z) - 1.1) / 0.05) ** 2)
    image[np.abs(x) < 0.1 * z] = np.nan
    return image, (float(q[0]), float(q[-1]), 0.0, 2.0)


def _panel(index: int, *, exposure: float = 1.0, shift: float = 0.0):
    from src.gimap.features.analyze.application.qmap_gallery import GalleryPanel

    image, extent = _ring(shift)
    return GalleryPanel(f"frame {index}", image * (index + 1), extent, "q∥ (Å⁻¹)",
                        {"file": f"film_{index:02d}.tif", "frame_index": 0, "number": index}, exposure)


def test_the_panels_fill_rows_of_up_to_four_then_three_by_three() -> None:
    from src.gimap.features.analyze.application.qmap_gallery import gallery_grid

    assert [gallery_grid(n) for n in (1, 2, 4, 5, 6, 7, 9)] == [(1, 1), (1, 2), (1, 4), (2, 3), (2, 3), (3, 3), (3, 3)]
    for count in (0, 10):
        with pytest.raises(ValueError):
            gallery_grid(count)


def test_one_colour_scale_from_the_screen_or_from_every_panel_together() -> None:
    from src.gimap.features.analyze.application.qmap_gallery import (
        NO_INTENSITY, SCALE_COMMON, SCALE_SCREEN, gallery_levels,
    )

    dim = np.array([[0.0, -5.0, np.nan], [1.0, 2.0, 3.0]])
    bright = np.array([[10.0, 100.0, 1000.0]])
    assert gallery_levels([dim, bright], log=True, screen=(2.0, 500.0)) == ((2.0, 500.0), SCALE_SCREEN)
    (low, high), rule = gallery_levels([dim, bright], log=True, screen=(0.0, 500.0))  # not a log scale: common
    pooled = np.array([1.0, 2.0, 3.0, 10.0, 100.0, 1000.0])  # (zero and below left out on a log scale)
    assert rule == SCALE_COMMON and low > 0
    np.testing.assert_allclose((low, high), np.percentile(pooled, (1.0, 99.7)))
    (low, _high), _rule = gallery_levels([dim, bright], log=False)
    assert low < 0  # a linear scale keeps them
    with pytest.raises(ValueError, match=NO_INTENSITY.split("(")[0].strip()):
        gallery_levels([np.zeros((2, 2)), np.full((2, 2), np.nan)], log=True)
    (low, high), _rule = gallery_levels([np.full((3, 3), 7.0)], log=True)  # a flat map still has a scale
    assert 0 < low < 7.0 < high


def test_the_gallery_shares_q_limits_and_says_its_scale_and_frames(tmp_path: Path, monkeypatch) -> None:
    from src.gimap.features.analyze.application.qmap_gallery import write_qmap_gallery
    from src.gimap.features.analyze.infrastructure.adapters import gallery_figure
    from src.gimap.features.analyze.infrastructure.adapters.figures import MatplotlibFigureWriter

    drawn = []
    keep = gallery_figure.save_figure
    monkeypatch.setattr(gallery_figure, "save_figure", lambda figure, path: drawn.append(figure) or keep(figure, path))

    class Records:
        def write_record(self, path, record):
            Path(path).write_text(json.dumps(record), encoding="utf-8")
            return Path(path)

    panels = [_panel(index, shift=0.1 * index, exposure=1.0 + index) for index in range(5)]
    written, record = write_qmap_gallery(MatplotlibFigureWriter(), Records(), None, panels, tmp_path / "g.png",
                                         log=True, colormap="viridis", exposure_off=True)
    assert written.is_file() and written.stat().st_size > 0
    stored = json.loads((tmp_path / "g.json").read_text(encoding="utf-8"))
    assert [frame["title"] for frame in stored["frames"]] == [f"frame {index}" for index in range(5)]
    assert stored["colour_scale"]["rule"] == "common" and stored["colour_scale"]["log"] is True
    assert stored["q_limits"]["horizontal"] == pytest.approx([-2.0, 2.4]) and stored["q_limits"]["qz"] == [0.0, 2.0]
    assert record["exposure_times_s"] == [1.0, 2.0, 3.0, 4.0, 5.0] and "exposure_note" in stored

    (figure,) = drawn
    maps = [axes for axes in figure.axes if axes.images and axes.get_visible()]
    assert len(maps) == 5 and not figure.axes[5].get_visible()  # 2 × 3: the last place left empty
    assert all(axes.get_xlim() == pytest.approx((-2.0, 2.4)) and axes.get_ylim() == pytest.approx((0.0, 2.0))
               for axes in maps)
    assert all(axes.get_aspect() == 1.0 for axes in maps)  # equal q units: a ring stays round
    assert len({tuple(axes.images[0].get_clim()) for axes in maps}) == 1  # one colour scale
    labelled = [axes.xaxis.get_tick_params()["labelbottom"] for axes in maps]
    assert labelled == [False, False, True, True, True]  # the third panel has none under it

    same = [_panel(index, exposure=2.0) for index in range(2)]
    _written, record = write_qmap_gallery(MatplotlibFigureWriter(), Records(), None, same, tmp_path / "h.pdf",
                                          screen_levels=(5.0, 2000.0), log=True, colormap="magma", exposure_off=True)
    assert record["colour_scale"]["rule"] == "screen" and record["colour_scale"]["limits"] == [5.0, 2000.0]
    assert "exposure_times_s" not in record


def test_stopping_between_two_frames_draws_nothing() -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.qmap_gallery import NO_Q_MAP, gallery_panels

    image, extent = _ring()
    rsm = SimpleNamespace(image=image, q_parallel_range=extent[:2], qz_range=extent[2:], x_label="q∥ (Å⁻¹)")
    seen = []
    analysed = SimpleNamespace(reduction=SimpleNamespace(reciprocal_space_map=rsm), path="a.tif", header_values={})
    stop = iter([False, True])
    assert gallery_panels(lambda request: seen.append(request) or analysed, [1, 2], ["a", "b"], [{}, {}],
                          cancelled=lambda: next(stop)) is None
    assert seen == [1]
    (panel,) = gallery_panels(lambda request: analysed, [1], ["a"], [{"file": "a.tif"}])
    assert panel.extent == extent and panel.exposure_s is None
    flat = SimpleNamespace(reduction=SimpleNamespace(reciprocal_space_map=None), path="b.tif", header_values={})
    with pytest.raises(ValueError, match="b.tif: no q map"):
        gallery_panels(lambda request: flat, [1], ["b"], [{"file": "b.tif"}])
    assert NO_Q_MAP.startswith("{file}: no q map")


def test_pinned_frames_give_their_q_maps_side_by_side(batch_page, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    from src.gimap.features.analyze.presentation.bindings.series_gallery import (
        GALLERY_ACTION, GALLERY_STOP, GALLERY_STOPPED,
    )
    from src.gimap.features.analyze.presentation.series_texts import STALE_SETTINGS

    page = batch_page
    said = []
    monkeypatch.setattr(page, "_status", lambda text, *kind: said.append((str(text), *kind)))
    _build(page, 3)
    page._series_frame_export_texts()
    assert not page.series_export_qmaps_action.isVisible()  # one frame shown: its q map is on screen already
    page._series_pick_row(2.5, by_hand=True)
    page.series_pin_button.click()
    page._series_pick_row(0.5, by_hand=True)
    page._series_frame_export_texts()
    action = page.series_export_qmaps_action
    assert action.isVisible() and action.text() == GALLERY_ACTION

    assert page.export_series_qmaps(tmp_path / "pinned.png")
    page._series_frame_export_texts()
    assert action.text() == GALLERY_STOP  # while it draws, the entry stops it
    assert page.tasks.wait(60)
    assert page._series_gallery_job is None and (tmp_path / "pinned.png").is_file()
    record = json.loads((tmp_path / "pinned.json").read_text(encoding="utf-8"))
    assert [frame["number"] for frame in record["frames"]] == [1, 3]
    assert [frame["title"] for frame in record["frames"]] == ["frame 1", "frame 3"]
    assert record["colour_scale"]["rule"] == "common" and record["settings"]

    assert page.export_series_qmaps(tmp_path / "again.png")
    assert not page.export_series_qmaps()  # again while it draws: stopped, said so
    assert said[-1] == (GALLERY_STOPPED,) and page._series_gallery_job is None
    page.tasks.wait(60)

    monkeypatch.setattr(page.view_model, "series_settings_changed", lambda built: True)
    assert not page.export_series_qmaps(tmp_path / "stale.png")  # other settings: build the map again first
    assert said[-1] == (STALE_SETTINGS, "warning") and not (tmp_path / "stale.png").exists()

    monkeypatch.setattr(page.view_model, "series_settings_changed", lambda built: False)
    assert page.export_series_qmaps(tmp_path / "cleared.png")
    page.clear_files()  # the list cleared while it draws: stopped
    assert page._series_gallery_job is None
    page.tasks.wait(60)
