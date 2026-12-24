"""The default windows of the ratio of two peak areas in a Series map (User Manual, Series ▸ Ratio of two peak areas;
Physics and Methods 11.16): each lies on one peak and spans three of its widths, so that the straight background under
it runs beside the peak, not across its flanks; a window that holds no peak in any frame says so instead of a
verdict on the depth."""

from __future__ import annotations

import numpy as np
import pytest

from src.gimap.features.analyze.application.series_depth import (
    PEAK_WINDOW_WIDTHS, default_window_b, peak_window, ratio_table,
)
from src.gimap.features.analyze.domain.series_map import SeriesMap

X = np.linspace(0.3, 2.1, 451)


def _map(rows: int = 8, seed: int = 3) -> SeriesMap:
    """A depth scan of two peaks: a broad one at 1.65 (FWHM 0.11) that fades with depth and a narrow one at 0.76
    (FWHM 0.024), on a sloping background."""
    rng = np.random.default_rng(seed)
    fade = np.linspace(1.0, 0.3, rows)[:, None]
    sigma_a, sigma_b = 0.11 / 2.3548, 0.024 / 2.3548
    image = (40.0 * fade * np.exp(-0.5 * ((X - 1.65) / sigma_a) ** 2)
             + 60.0 * np.exp(-0.5 * ((X - 0.76) / sigma_b) ** 2) + 20.0 - 4.0 * X)
    image = image + rng.normal(0.0, 0.3, image.shape)
    return SeriesMap(x=X, image=image, labels=tuple(str(i) for i in range(rows)), x_label="q (Å⁻¹)", curve="radial")


def test_window_a_spans_three_widths_of_the_most_prominent_peak() -> None:
    low, high = peak_window(_map())
    assert low < 0.76 < high
    assert high - low == pytest.approx(PEAK_WINDOW_WIDTHS * 0.024, rel=0.25)


def test_window_b_lies_on_the_other_peak_and_covers_it() -> None:
    series = _map()
    window_a = peak_window(series)
    low, high = default_window_b(series, window_a)
    assert low < 1.65 < high and high - low == pytest.approx(PEAK_WINDOW_WIDTHS * 0.11, rel=0.25)
    assert low >= window_a[1] or high <= window_a[0]  # (the windows do not overlap)
    table = ratio_table(series, window_a, (low, high))
    assert table.empty_windows == () and table.peaks_a.all() and table.peaks_b.all()
    # (the whole peak: its area, not the top of it above a line across its flanks)
    expected = 40.0 * 0.11 / 2.3548 * np.sqrt(2 * np.pi) * np.linspace(1.0, 0.3, 8)
    assert table.area_b == pytest.approx(expected, rel=0.08)


def test_a_window_between_the_peaks_says_it_holds_none() -> None:
    series = _map()
    table = ratio_table(series, (1.10, 1.20), peak_window(series))
    assert table.empty_windows == ("A",)
    assert table.record()["windows_without_a_peak"] == ["A"]


def test_a_flat_series_has_no_peak_window() -> None:
    flat = SeriesMap(x=X, image=np.full((6, X.size), 10.0) + np.random.default_rng(1).normal(0, 0.2, (6, X.size)),
                     labels=tuple("abcdef"), x_label="q (Å⁻¹)", curve="radial")
    assert peak_window(flat) is None
