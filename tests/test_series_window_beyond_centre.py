"""The default window and the strongest peak of a map of signed horizontal cuts are looked for beyond the central
peak: from the first minimum of the first or the last quarter of the rows; a quarter whose curve only falls (no side
peak yet, as early in a growth) gives none. A measurement of αi that was not applied leaves the map's settings as
they were (invented maps and records)."""
from __future__ import annotations

import numpy as np

from src.gimap.features.analyze.domain.series_map import SeriesMap

QY = np.linspace(-0.2, 0.2, 401)


def _map(peaks):
    """One row per entry: the central peak, and a side peak at |qy| = entry (None: none yet)."""
    q = np.abs(QY)
    rows = [3000 * np.exp(-q / 0.012) + (0 if at is None else 300 * np.exp(-0.5 * ((q - at) / 0.008) ** 2)) + 10
            for at in peaks]
    return SeriesMap(QY, np.array(rows), tuple(f"f{index}" for index in range(len(rows))), "qy (Å⁻¹)", "horizontal")


def test_a_growth_whose_first_frames_have_no_side_peak_starts_the_window_past_the_central_peak() -> None:
    late = _map([None] * 6 + [0.06] * 6)
    half = late.beyond_centre()
    assert half is not None and 0.02 < half.x[0] < 0.06  # from the last quarter's minimum, not from qy = 0
    early = _map([0.06] * 12)
    assert 0.02 < early.beyond_centre().x[0] < 0.06
    none = _map([None] * 12)  # no side peak anywhere: the whole x > 0 half
    assert none.beyond_centre().x[0] == QY[QY > 0][0]


def test_a_measurement_of_alpha_i_that_was_not_applied_does_not_change_the_maps_settings() -> None:
    from src.gimap.features.analyze.presentation.series_model import settings_key

    before = {"geometry": {"incidence_deg": 0.35}}
    assert settings_key({**before, "incidence_measurement": {"deg": 0.38, "applied_deg": None}}) == settings_key(before)
    assert settings_key({**before, "incidence_measurement": None}) == settings_key(before)
    assert settings_key({**before, "incidence_measurement": {"applied_deg": 0.38}}) != settings_key(before)
