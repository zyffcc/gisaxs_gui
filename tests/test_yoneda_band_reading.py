"""The electron density of the Yoneda band is read against the substrates of the material table at the frame's
energy within twice its error: a band below every one comes from a layer on the substrate (its δ = αc²/2 is given,
with where to enter it in Fitting), one between them from the substrate, one above them all from a denser substrate
or a geometry that is off (with the check). Synthetic frames (λ = 1 Å, where Si gives αc ≈ 0.143°)."""

from __future__ import annotations

import math

import pytest

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.analyze.application import gisaxs_model_free as mf
from src.gimap.shared.numbers import format_number
from tests.test_gisaxs_model_free import INCIDENCE, _frame

SPECULAR = {"used_estimators": ["specular"], "decision": "measured", "deg": INCIDENCE, "error_deg": 0.002,
            "applied_deg": INCIDENCE}


def _yoneda(band):
    report = mf.gisaxs_model_free_report(_frame(measurement=SPECULAR, band=band))
    return report, next(row for row in report.rows if row.key == "yoneda")


@pytest.mark.parametrize("band, reading, step", [(0.10, "layer", mf.NEXT_LAYER), (0.143, "substrate", ""),
                                                 (0.18, "denser", mf.NEXT_DENSER)])
def test_the_band_is_read_against_the_table_s_substrates(band, reading, step):
    report, row = _yoneda(band)
    (_template, compared), (said, values) = row.notes
    assert said == mf.BAND_READINGS[reading] and row.next == step and report.yoneda["band_reading"] == reading
    if reading == "layer":  # δ of that layer, for Top layer ▸ Typed δ, β
        delta = report.yoneda["layer_delta"]
        assert delta == pytest.approx(math.sin(math.radians(0.10)) ** 2 / 2)
        relative = 2 * report.yoneda["critical_angle_error_deg"] / report.yoneda["critical_angle_deg"]
        assert report.yoneda["layer_delta_error"] == pytest.approx(relative * delta)  # (twice the angle's, relative)
        assert values["delta"] == format_number(delta, relative * delta) and " ± " in values["delta"]


def test_the_readings_have_their_translations():
    texts = [mf.SUBSTRATE_DENSITIES, *mf.BAND_READINGS.values(), mf.NEXT_LAYER, mf.NEXT_DENSER]
    assert [text for text in texts if translate(text, "zh") == text] == []


def test_an_uncertain_band_is_not_called_the_substrate_s_and_no_error_gives_no_reading():
    compared = {"si": "0.71", "sio2": "0.66", "glass": "0.69"}
    assert mf._band_reading(0.30, 0.25, compared) == "open"  # (spans vacuum to glass: not "the substrate")
    assert mf._band_reading(0.70, 0.01, compared) == "substrate"
    assert mf._band_reading(0.30, 0.04, compared) == "layer"  # wide, but clearly below all three
    assert mf.BAND_READINGS["open"] and translate(mf.BAND_READINGS["open"], "zh") != mf.BAND_READINGS["open"]
    assert "Kapton" in mf.BAND_READINGS["layer"] and "Si, SiO₂ or glass" in mf.BAND_READINGS["substrate"]


def test_a_band_without_an_error_gets_no_reading():
    report = mf.gisaxs_model_free_report(_frame(measurement={**SPECULAR, "error_deg": float("nan")}, band=0.143))
    row = next(row for row in report.rows if row.key == "yoneda")
    assert "band_reading" not in report.yoneda and len(row.notes) == 1 and not row.next
