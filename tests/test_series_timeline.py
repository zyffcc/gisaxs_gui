"""The timeline of a Series map (``domain/series_timeline``): χ² of each frame to the one before and to a reference
frame, jumps where the series changes at once, and its table; the map's rows in a results database and back."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.gimap.features.analyze.application import (
    build_series_map,
    export_series_timeline,
    rows_from_store,
    stages_of,
    store_rows,
    timeline_of,
)
from src.gimap.features.analyze.application.series_map import RowLabel
from src.gimap.features.analyze.domain.series_timeline import column_noise, jump_rows, noiseless, series_timeline
from src.gimap.features.analyze.infrastructure.adapters.csv_export import CsvCurveWriter
from src.gimap.shared.series_store import SeriesStore, store_path

X = np.linspace(0.01, 0.3, 200)


def _frames(count: int = 60, jump_at: int = 30, seed: int = 0) -> np.ndarray:
    """A peak that drifts slowly, then moves at once at ``jump_at``; Poisson noise of about 100 counts."""
    rng = np.random.default_rng(seed)
    image = []
    for row in range(count):
        centre = 0.1 + 0.0002 * row + (0.05 if row >= jump_at else 0.0)
        level = 100.0 + 400.0 * np.exp(-0.5 * ((X - centre) / 0.01) ** 2)
        image.append(rng.poisson(level).astype(float))
    return np.array(image)


def test_frames_that_differ_by_noise_give_about_one_and_a_jump_stands_out():
    image = _frames()
    timeline = series_timeline(X, image)
    quiet = np.delete(timeline.neighbour[1:], 29)
    assert 0.7 < float(np.median(quiet)) < 1.6
    assert timeline.neighbour[30] > 20 * float(np.median(quiet))
    assert timeline.jumps == (30,)
    assert timeline.reference[0] == 0.0 and timeline.reference[-1] > timeline.reference[10]
    assert np.isnan(timeline.neighbour[0])


def test_the_noise_of_a_column_comes_from_the_series_and_no_column_is_quieter_than_the_usual_one():
    image = _frames(jump_at=1000)
    noise, how = column_noise(image)
    assert how == "second differences along the frames"
    # the background of 100 counts: σ ≈ 10; the top of the peak (500 counts) is noisier, never quieter
    assert 7.0 < float(np.median(noise)) < 13.0 and float(noise.min()) >= float(np.median(noise)) - 1e-9
    few, how = column_noise(image[:3])
    assert how.startswith("square root") and np.all(few >= 9.0)


def test_a_quiet_series_has_no_jumps_and_a_window_compares_only_its_columns():
    image = _frames(jump_at=1000)
    assert series_timeline(X, image).jumps == ()
    assert jump_rows([1.0, 1.1, 0.9, 1.2, 1.0]) == ()
    moved = _frames()
    outside = series_timeline(X, moved, x_range=(0.2, 0.3))  # the peak never reaches this window
    assert outside.jumps == () and outside.columns == int(np.count_nonzero((X >= 0.2) & (X <= 0.3)))
    other = series_timeline(X, moved, reference_row=59)
    assert other.reference_row == 59 and other.reference[59] == 0.0


def test_frames_without_frame_to_frame_noise_say_that_chi2_is_not_in_units_of_noise():
    """A series that changes linearly and carries no noise (synthetic, interpolated, smoothed): the noise from the
    second differences is rounding, χ² runs to 10¹² — said, not shown as a distance in noise."""
    level = 100.0 + 400.0 * np.exp(-0.5 * ((X - 0.1) / 0.01) ** 2)
    image = np.array([level * (1.0 - 0.09 * row) for row in range(8)], dtype=np.float32).astype(float)
    timeline = series_timeline(X, image)
    assert float(np.nanmedian(timeline.neighbour)) > 1.0e6 and noiseless(timeline)
    exact = np.array([level * (1.0 - 0.09 * row) for row in range(8)])  # (no rounding: no noise at all)
    assert noiseless(series_timeline(X, exact)) and not noiseless(series_timeline(X, exact[:3]))
    assert not noiseless(series_timeline(X, _frames()))  # (real noise: about 1)
    from src.gimap.features.analyze.domain.series_timeline import NOISE_SERIES, _frame_noise

    gaps = exact.copy()
    gaps[1::2] = np.nan  # (every second difference touches a missing frame: the noise is unknown, not zero)
    assert _frame_noise(gaps, NOISE_SERIES)


def test_radius_step_and_isolated_bad_exposures_in_a_200_frame_timeline():
    # Analytic sphere form factor. X is in Å⁻¹, the radius in Å. Frame 101 begins the second stage.
    radius = np.repeat([36.0, 49.0], 100)
    qr = radius[:, None] * X
    amplitude = 3.0 * (np.sin(qr) - qr * np.cos(qr)) / qr**3
    level = 120.0 + 9000.0 * amplitude**2
    odd_rows = (28, 74, 154)
    for row in odd_rows:
        level[row, 72:88] += 8000.0  # a single exposure with a bright patch
    image = np.random.default_rng(913).poisson(level).astype(float)
    series = build_series_map(_rows(image), "radial")
    stages, timeline = stages_of(series), timeline_of(series)
    assert stages.count == 2 and stages.boundaries[2] == (100,)
    assert {frame.row for frame in stages.odd} == set(odd_rows)
    assert 100 in timeline.jumps
    # An odd exposure differs both from the frame before and from the frame after it.
    assert all(any(jump in (row, row + 1) for jump in timeline.jumps) for row in odd_rows)
    assert set(timeline.jumps) <= {100, *odd_rows, *(row + 1 for row in odd_rows)}


def _rows(image):
    return [(X, image[row], "q (Å⁻¹)", RowLabel(f"film_{row:03d}", source=f"C:/run/film_{row:03d}.tif",
                                                  timestamp=f"2026-01-01T00:{row // 60:02d}:{row % 60:02d}"),
             (Path(f"C:/run/film_{row:03d}.tif"), 0)) for row in range(image.shape[0])]


def test_the_timeline_table_names_the_jump_the_stage_and_the_record(tmp_path):
    rows = _rows(_frames())
    series = build_series_map(rows, "radial")
    timeline = timeline_of(series)
    stages = stages_of(series)
    path = export_series_timeline(CsvCurveWriter(), series, timeline, tmp_path / "film_timeline.csv", stages=stages)
    text = path.read_text(encoding="utf-8")
    assert "chi2_to_previous,chi2_to_reference,jump,stage,odd,time_s" in text
    table = [line.split(",") for line in text.splitlines() if not line.startswith("#")][1:]
    assert table[30][4] == "True" and table[30][0] == "31"
    assert table[29][5] != table[31][5]  # a stage boundary at the jump
    record = (tmp_path / "film_timeline.json").read_text(encoding="utf-8")
    assert '"jumps": [\n    31\n  ]' in record or '"jumps": [31]' in record


def test_map_rows_go_into_the_database_and_come_back_as_rows_of_the_same_map(tmp_path):
    image = _frames(count=8, jump_at=4)
    rows = _rows(image)
    path = store_path(tmp_path)
    with SeriesStore(path) as store:
        assert store_rows(store, "film", rows[:5], "radial") == 5
        only = {(str(rows[5][4][0]), 0), (str(rows[6][4][0]), 0), (str(rows[7][4][0]), 0)}
        assert store_rows(store, "film", rows, "radial", only=only) == 3  # the new rows of a watch
    name, curve, back, _info = rows_from_store(path)
    assert (name, curve, len(back)) == ("film", "radial", 8)
    again = build_series_map(back, curve)
    np.testing.assert_allclose(again.image, build_series_map(rows, "radial").image)
    assert again.times is not None and again.times[-1] == 7.0


def test_the_fits_of_a_batch_export_go_into_the_database_with_their_numbers(tmp_path):
    from src.gimap.features.analyze.application import FrameFitPreview, store_fit_previews

    entries = [FrameFitPreview("f1", 1, (Path("C:/run/f1.tif"), 0), True,
                               {"frame": 1, "model": "sphere", "R": 5.1, "chi2": 1.2, "probability": 0.9}),
               FrameFitPreview("f2", 2, (Path("C:/run/f2.tif"), 0), False, {"frame": 2, "note": "no points"},
                               note="no points")]
    with SeriesStore(store_path(tmp_path)) as store:
        assert store_fit_previews(store, "film", "model", entries) == 2
        fits = store.fits("film", "model")
    assert fits[0].values == {"R": 5.1, "chi2": 1.2, "probability": 0.9} and fits[0].chi2 == 1.2
    assert fits[0].record["model"] == "sphere" and fits[1].state == "failed" and fits[1].flags == ("failed: no points",)


def test_a_run_whose_intensity_grows_keeps_its_chi2_level_from_the_first_frames_to_the_last():
    """The noise grows with the intensity (counting noise, 2 to 50 counts): one noise for the whole run put the χ² of
    the first frames near 0.25 and of the last near 1.6, though nothing but the level changes. Taken in blocks of
    consecutive frames, it stays level."""
    from src.gimap.features.analyze.domain.series_timeline import NOISE_BLOCK, block_noise

    q = np.linspace(0.002, 0.06, 300)
    rng = np.random.default_rng(1)
    rows = 1000
    image = np.array([rng.poisson(5 * (0.5 + (2 + 48 * r / (rows - 1)) * np.exp(-0.5 * ((q - 0.04) / 0.006) ** 2)
                                       + 0.4 / (1 + (q / 0.01) ** 2))) / 5.0 for r in range(rows)])
    timeline = series_timeline(q, image)
    first, last = (float(np.nanmedian(timeline.neighbour[part])) for part in (slice(1, 100), slice(900, None)))
    assert 0.6 < first < 1.2 and 0.6 < last < 1.2 and abs(first - last) < 0.2
    assert timeline.noise_from.endswith("in 20 blocks of consecutive frames") and timeline.jumps == ()
    noise, how = block_noise(image[: 2 * NOISE_BLOCK - 1])  # (fewer frames: one noise for all)
    assert how == "second differences along the frames" and np.allclose(noise, noise[0])


def test_a_block_of_frames_without_beam_leaves_the_few_frames_with_values_their_chi2():
    """200 frames in 4 blocks; frames 51-98 without data: the block's last two frames have no second differences of
    their own, and take the noise of the whole series instead of none."""
    image = _frames(count=200, jump_at=1000)
    image[50:98] = np.nan
    timeline = series_timeline(X, image)
    assert np.isfinite(timeline.neighbour[99]) and 0.3 < timeline.neighbour[99] < 3.0
    assert np.isfinite(timeline.reference[98]) and np.isnan(timeline.neighbour[60])
