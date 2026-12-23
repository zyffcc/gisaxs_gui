"""Islands that grow at one rate (invented: mean distance D from 12 to 20 nm over 12 frames, radius 0.25 D): their
broad interference peak moves by a third of its q but by less than one of its widths, as the whole curve scales
with it. The peak still drifts steadily: the Series stages say so, and Compare gives no 90 % frame while it moves;
a growth that saturates does reach 90 %, a peak that stays put does not drift, and a sharp peak that creeps by a
fraction of a percent does not either."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.gimap.features.compare.domain import SeriesData, compare
from src.gimap.shared.series_stages.peak_ridge import peak_path

Q = np.linspace(0.006, 0.12, 300)
"""q (1/A)."""
T = np.arange(12) / 11


def _islands(distances, seed: int = 1, dim=None, unordered_from=None) -> np.ndarray:
    """Islands of radius 0.25 D at mean distance D (Å): a broad interference peak on a falling form factor; frame
    ``dim`` with a fifth of the beam; from frame ``unordered_from`` on, no order between them (no peak)."""
    rng = np.random.default_rng(seed)
    rows = []
    for index, distance in enumerate(distances):
        q_star, radius = 2 * np.pi / distance, 0.25 * distance
        form = np.exp(-(Q * radius) ** 2 / 5.0)
        order = 0.0 if unordered_from is not None and index >= unordered_from else 1.2
        structure = 1.0 + order * np.exp(-0.5 * ((Q - q_star) / (0.3 * q_star)) ** 2)
        mean = 200.0 * (radius / 30.0) ** 3 * form * structure + 0.5
        rows.append(rng.poisson(mean * (10.0 if index == dim else 50.0)) / 50.0)
    return np.array(rows)


def _runs() -> dict:
    return {"A": _islands(120 + 80 * T, 1, dim=6), "B": _islands(120 + 30 * T, 2),
            "saturating": _islands(120 + 80 * (1 - np.exp(-T / 0.12)), 3), "still": _islands(np.full(12, 150.0), 4)}


def test_a_broad_peak_that_moves_one_way_by_less_than_its_width_drifts_steadily() -> None:
    runs = _runs()
    for name in ("A", "B"):
        path = peak_path(Q, np.delete(runs[name], 6, axis=0) if name == "A" else runs[name])
        assert not path.moves() and path.span() < 0.5, name  # (less than a width: the rule of a width missed it)
        assert path.drifts() and path.steady_move() and not path.levelled(), name
    saturating = peak_path(Q, runs["saturating"])
    assert saturating.drifts() and not saturating.steady_move() and saturating.levelled()
    still = peak_path(Q, runs["still"])
    assert not still.drifts() and not still.steady_move()


def test_a_sharp_peak_that_creeps_by_a_fraction_of_a_percent_does_not_drift() -> None:
    q = np.linspace(0.9, 1.1, 400)
    rng = np.random.default_rng(5)
    image = np.array([rng.poisson(50 * (1 + 20 * np.exp(-0.5 * ((q - centre) / 0.004) ** 2))) / 50.0
                      for centre in 1.0 + 0.003 * T])  # (a third of its width, 0.3 % of its q)
    path = peak_path(q, image)
    assert path is not None and 0.2 < path.span() < 1.0
    assert not path.drifts() and not path.steady_move()


def test_compare_gives_no_90_percent_frame_while_the_strongest_peak_still_moves() -> None:
    runs = _runs()
    labels = tuple(f"f{index:02d}" for index in range(12))
    result = compare([SeriesData(name, Q, runs[name], labels) for name in ("A", "B", "saturating")])
    a, b, saturating = result.results
    for item in (a, b):
        assert item.peak_moving and item.ninety_row is None and item.half_row is not None, item.name
        assert item.drift is not None and item.drift[0] > item.drift[1], item.name  # (q falls: the islands grow)
        assert item.start_frame_numbers == (1, 2) and item.end_frame_numbers == (11, 12), item.name
    assert [frame.row for frame in a.odd] == [6]
    assert not saturating.peak_moving and saturating.drift is None and saturating.ninety_row is not None


def test_a_peak_that_fades_or_steps_once_is_not_said_to_move_at_the_end() -> None:
    from src.gimap.shared.series_stages.peak_ridge import _rank_correlation

    # a centre that stays put and steps once at the end: tied values share their rank, no ordered drift
    assert _rank_correlation(np.arange(6), [0.05] * 5 + [0.06]) < 0.9
    assert _rank_correlation(np.arange(6), [0.05] * 6) == 0.0
    # the order of the islands is lost halfway while they still grow: the path ends there
    fading = _islands(120 + 80 * T, 6, unordered_from=6)
    path = peak_path(Q, fading)
    assert path is not None and not path.followed_to_the_end()
    assert peak_path(Q, _runs()["A"]).followed_to_the_end()
    labels = tuple(f"f{index:02d}" for index in range(12))
    result = compare([SeriesData("fading", Q, fading, labels), SeriesData("B", Q, _runs()["B"], labels)])
    assert not result.results[0].peak_moving


def test_the_series_stages_and_compare_details_name_a_drift_of_less_than_a_width(tmp_path) -> None:
    from src.gimap.features.analyze.application.series_stages import DRIFT_NOTE, peak_drift, stages_of
    from src.gimap.features.analyze.domain.series_map import series_map
    from tests.test_compare import _close, _idle, _shown_page, _wait

    image = _islands(120 + 80 * T, 1)
    series = series_map([(Q, row) for row in image], [f"f{index}" for index in range(12)], x_label="q (Å⁻¹)",
                        curve="horizontal")
    stages = stages_of(series)
    drift = peak_drift(series, stages)
    assert stages.count >= 2 and drift is not None and float(drift["widths"]) < 0.5
    assert "may come from that steady move" in DRIFT_NOTE.format(**drift)
    page = _shown_page()
    try:
        labels = tuple(f"f{index}" for index in range(12))
        page.add_map(SimpleNamespace(x=Q, image=image, labels=labels, x_label="q (Å⁻¹)"), "A")
        page.add_map(SimpleNamespace(x=Q, image=_islands(120 + 30 * T, 2), labels=labels, x_label="q (Å⁻¹)"), "B")
        _wait(page, lambda: _idle(page) and page.comparison is not None)
        text = page.details_label.text()
        assert "strongest peak: moves steadily from about 0.0" in text and "Å⁻¹" in text
        assert page.results_table.item(0, 6).text() == "not yet"
        assert "strongest peak still moves" in page.results_table.item(0, 6).toolTip()
    finally:
        _close(page)
