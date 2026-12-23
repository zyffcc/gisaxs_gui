"""A film's critical angle set well above the frame's Yoneda band is questioned in Results (invented ring frame of a
film with αc = 0.10°): absorption puts the band a little below αc and αi is seldom known better than 0.01°, so only an
αc more than max(0.03°, 3σ) above the band asks to check the material, the density or the energy."""

from __future__ import annotations

import pytest

from tests.test_rings_indexed_in_q import CRITICAL, _analysis, _frame


@pytest.fixture(scope="module")
def frame():
    return _frame()


def _yoneda(frame, critical):
    from src.gimap.features.analyze.application.gisaxs_model_free import gisaxs_model_free_report

    report = gisaxs_model_free_report(_analysis(frame, critical))
    return next(row for row in report.rows if row.key == "yoneda"), report.yoneda


@pytest.mark.parametrize("critical", [0.05, CRITICAL, CRITICAL + 0.003, CRITICAL + 0.02])
def test_a_critical_angle_near_or_below_the_band_asks_nothing(frame, critical):
    row, record = _yoneda(frame, critical)
    assert row.mark == "ok" and not record.get("film_critical_above_band")


def test_a_critical_angle_well_above_the_band_is_questioned(frame):
    from src.gimap.features.analyze.application.gisaxs_model_free import CRITICAL_ABOVE_NOTE, NEXT_FILM_CRITICAL
    from src.gimap.features.analyze.application.model_free import row_text

    row, record = _yoneda(frame, 0.16)
    assert row.mark == "check" and record["film_critical_above_band"]
    assert row.next == NEXT_FILM_CRITICAL and row.action == "critical_angle"
    assert (CRITICAL_ABOVE_NOTE, {"critical": "0.16"}) in row.notes
    assert "the film's critical angle in Refraction in the film, αc = 0.16°, lies well above this band" in row_text(row)
    assert not any("would not enter the film" in note[0] for note in row.notes)  # (below αi = 0.2°)


def test_a_critical_angle_at_or_above_the_incidence_says_the_beam_would_not_enter(frame):
    from src.gimap.features.analyze.application.gisaxs_model_free import CRITICAL_ABOVE_INCIDENCE_NOTE

    row, _record = _yoneda(frame, 0.25)
    assert row.mark == "check" and (CRITICAL_ABOVE_INCIDENCE_NOTE, {"incidence": "0.2"}) in row.notes


def test_the_note_on_an_incidence_below_the_critical_angle_needs_no_band_check(frame):
    """αi = 0.11° and αc = 0.12°: the band lies far above that αc, yet no incident beam would enter such a film."""
    from dataclasses import replace

    from src.gimap.features.analyze.application.gisaxs_model_free import (CRITICAL_ABOVE_INCIDENCE_NOTE,
                                                                          CRITICAL_ABOVE_NOTE, gisaxs_model_free_report)

    analysis = _analysis(frame, 0.12)
    analysis.geometry = replace(analysis.geometry, incidence_deg=0.11)
    report = gisaxs_model_free_report(analysis)
    row = next(row for row in report.rows if row.key == "yoneda")
    assert (CRITICAL_ABOVE_INCIDENCE_NOTE, {"incidence": "0.11"}) in row.notes
    assert not any(note[0] == CRITICAL_ABOVE_NOTE for note in row.notes)
    assert report.yoneda["film_critical_above_incidence"] and not report.yoneda.get("film_critical_above_band")
