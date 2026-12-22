"""Absolute incidence from independent forward simulations of calibrated laboratory rays."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.domain.frame_incidence import measure_incidence
from src.gimap.shared.geometry.detector_geometry import DetectorGeometry
from src.gimap.shared.geometry.q_mapping import lab_rays


def test_unresolved_automatic_roll_compares_incidence_on_the_restored_profile_axes():
    from src.gimap.features.analyze.application.sample_roll import measure_frame_angles

    data = np.zeros((64, 64))
    geometry = DetectorGeometry(.0001, .0001, .3, 32., 52., 1., .2, sample_roll_deg=3.)
    frame = SimpleNamespace(data=data, valid=np.ones_like(data, dtype=bool), geometry=geometry,
                            kind="gisaxs", corrections=None)
    roll, incidence = measure_frame_angles(frame, None, fallback_roll_deg=0.)
    assert not roll.significant and incidence.roll_deg == 0.


def _frame(*, horizon=None, spot=None, band=None, roll=2.2, orientation=3, seed=369):
    g = DetectorGeometry(.00018, .00020, .55, 203.6, 272.2, 1.05, 1.89, .035, -.016, .008,
                         orientation=orientation)
    row, col = np.ogrid[:390, :430]
    x = (col+.5-g.beam_center_x_px)*g.pixel_size_x_m
    y = (g.beam_center_y_px-row-.5)*g.pixel_size_y_m
    along, right, up = lab_rays(g, x, y)
    psi = np.radians(roll)
    z = right*np.sin(psi)+up*np.cos(psi)
    across = right*np.cos(psi)-up*np.sin(psi)
    radius = np.sqrt(along**2+right**2+up**2)
    light = np.full((390, 430), 6.)
    if horizon is not None:
        inc = np.radians(horizon)
        signed = (z*np.cos(inc)-along*np.sin(inc))/radius
        light += 55./(1.+np.exp(-np.clip(signed/.00038, -80, 80)))
    if spot is not None:
        angle = np.arctan2(z, along)
        light += 1000*np.exp(-.5*((angle-2*np.radians(spot))/.00076)**2-.5*(across/radius/.00061)**2)
    if band is not None:
        incidence, critical = np.radians(band)
        sin_exit = (z*np.cos(incidence)-along*np.sin(incidence))/radius
        light += 350*np.exp(-.5*((sin_exit-np.sin(critical))/.00069)**2)
    data = np.random.default_rng(seed).poisson(light)
    valid = np.ones_like(data, dtype=bool)
    valid[:, 71:75] = False
    valid[340:344] = False
    data[~valid] = 1_000_000
    return data, valid, g


@pytest.mark.parametrize("inc,orientation", [(.31, 4), (.52, 3), (.45, 2)])
def test_horizon_and_spot_recover_absolute_incidence(inc, orientation):
    data, valid, g = _frame(horizon=inc, spot=inc, orientation=orientation)
    measure = lambda geometry: measure_incidence(data, geometry, valid=valid, roll_deg=2.2)
    result = measure(g)
    assert result == measure(g.with_incidence(.04))
    assert result.method == "combined" and result.used_estimators == ("horizon", "specular")
    for estimate in (result.horizon, result.specular, result):
        assert abs(estimate.deg-inc) <= estimate.error_deg


@pytest.mark.parametrize("feature", ["horizon", "specular"])
def test_individual_feature_survives_without_the_other(feature):
    data, valid, g = _frame(**{"spot" if feature == "specular" else "horizon": .43})
    result = measure_incidence(data, g, valid=valid, roll_deg=2.2)
    assert result.method == feature
    assert abs(result.deg-.43) <= result.error_deg


def test_incompatible_horizon_and_spot_are_reported_without_a_selected_value():
    data, valid, g = _frame(horizon=.27, spot=.81)
    result = measure_incidence(data, g, valid=valid, roll_deg=2.2)
    assert result.method == "disagreement"
    assert result.horizon and result.specular and result.deg is None


def test_negative_horizon_and_positive_specular_signal_a_geometry_disagreement():
    data, valid, g = _frame(horizon=-.28, spot=.43)
    result = measure_incidence(data, g, valid=valid, roll_deg=2.2)
    assert result.horizon.deg < -3*result.horizon.error_deg
    assert result.specular.deg > 0.
    assert result.method == "disagreement" and result.deg is None


@pytest.mark.parametrize("masked", [False, True])
def test_noise_or_missing_pixels_do_not_supply_an_incidence(masked):
    data, valid, g = _frame()
    if masked:
        valid[:] = False
    result = measure_incidence(data, g, valid=valid, roll_deg=0.)
    assert result.deg is None and result.method == "unavailable"


def test_beamstop_single_hot_pixel_and_off_axis_spot_cannot_supply_an_angle():
    data, valid, g = _frame(roll=0.)
    row, col = np.ogrid[:data.shape[0], :data.shape[1]]
    beamstop = (col-g.beam_center_x_px)**2+(row-g.beam_center_y_px+13)**2 < 13**2
    data[beamstop] = 0
    data[208, 204] = 100000
    data += (5000*np.exp(-.5*((row-181)/2)**2-.5*((col-221)/1.8)**2)).astype(int)
    result = measure_incidence(data, g, valid=valid, roll_deg=0.)
    assert result.specular is None and result.deg is None


def test_textured_bragg_arc_crossing_the_specular_axis_is_not_a_spot():
    from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, WAVELENGTH, giwaxs_frame

    data = giwaxs_frame()
    geometry = DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, *CENTER, WAVELENGTH, .2)
    result = measure_incidence(data, geometry, valid=np.ones(data.shape, dtype=bool))
    assert result.specular is None and result.deg is None


def test_diffuse_band_requires_known_critical_angle_and_is_not_counted_twice():
    data, valid, g = _frame(band=(.38, .21), roll=0.)
    kwargs = dict(valid=valid, technique="gisaxs")
    unknown = measure_incidence(data, g, **kwargs)
    assert unknown.yoneda is None and unknown.horizon is None and unknown.deg is None
    known = measure_incidence(data, g, critical_angle_deg=.21, **kwargs)
    assert known.method == "yoneda"
    assert abs(known.deg-.38) <= known.error_deg
    assert known.yoneda.details["critical_angle_deg"] == .21


@pytest.mark.parametrize("name", ["gisaxs_galaxi", "giwaxs_xeuss_pbte"])
def test_public_incidence_vs_published_angle(name):
    from tools.benchmarks.sample_roll import DATA, measure_public

    if not (DATA / name).is_dir():
        pytest.skip("Public frame unavailable.")
    record = measure_public(name)
    result = record["incidence"]
    if name == "gisaxs_galaxi":
        assert result["used_estimators"] == ("specular", "yoneda")
        assert abs(result["deg"]-record["published_incidence_deg"]) <= result["error_deg"]
        assert result["horizon"] is None
    else:
        assert result["deg"] is None and result["specular"] is None
        edge = result["horizon"]
        assert abs(edge["deg"]-record["published_incidence_deg"]) <= 3*edge["error_deg"]


# -- what counts as a specular spot, and when the frame estimate may replace a nominal angle -----------------


def _spot_pixel(inc=.43):
    """The detector pixel (row, column) of the specular spot at ``inc`` on the frame of ``_frame(roll=0)``."""
    data, valid, g = _frame(spot=inc, roll=0.)
    x, y = measure_incidence(data, g, valid=valid, roll_deg=0.).specular.position_px
    return int(y), int(x)


def test_one_row_spike_on_the_specular_axis_is_not_a_spot():
    """Seven bright pixels in one row, at the top of a brighter band on the beam side (a streak, a read-out row):
    at half maximum one row high, so not the image of a beam, although the band makes it look taller."""
    row, col = _spot_pixel()
    data, valid, g = _frame(roll=0.)
    data[row+1:row+31, col-4:col+5] += 35
    data[row, col-3:col+4] += 190
    result = measure_incidence(data, g, valid=valid, roll_deg=0.)
    assert result.specular is None and result.deg is None


def test_spot_above_a_beamstop_shadow_is_found_but_alone_keeps_a_nominal_angle():
    """A beamstop that covers the direct beam and the axis up to just below the spot: the spot is still a spot,
    one feature, so it supplies a missing angle but does not replace a given one."""
    from src.gimap.features.analyze.application.incidence_record import incidence_choice

    row, col = _spot_pixel()
    data, valid, g = _frame(spot=.43, roll=0.)
    data[row+3:int(g.beam_center_y_px)+20, col-25:col+26] = 0
    record = measure_incidence(data, g, valid=valid, roll_deg=0.).as_dict()
    assert abs(record["specular"]["deg"] - .43) < .01 and record["used_estimators"] == ("specular",)
    assert incidence_choice(.075, record) == (None, "uncorroborated")
    assert incidence_choice(None, record) == (record["deg"], "measured")


def test_one_sharp_spot_does_not_replace_a_nominal_angle():
    from src.gimap.features.analyze.application.incidence_record import incidence_choice

    data, valid, g = _frame(spot=.43)
    record = measure_incidence(data, g, valid=valid, roll_deg=2.2).as_dict()
    assert record["used_estimators"] == ("specular",) and record["dominant_estimator"] == "specular"
    assert incidence_choice(.12, record) == (None, "uncorroborated")
    assert incidence_choice(.43, record) == (None, "agreement")
    assert incidence_choice(None, record) == (record["deg"], "measured")  # it still supplies a missing angle
    assert incidence_choice(.12, record, locked=True) == (None, "user_override")


def test_spot_and_shadow_edge_that_agree_replace_a_nominal_angle():
    from src.gimap.features.analyze.application.incidence_record import incidence_choice
    from src.gimap.shared.geometry.incidence_support import supporting_features

    data, valid, g = _frame(horizon=.31, spot=.31, orientation=4)
    record = measure_incidence(data, g, valid=valid, roll_deg=2.2).as_dict()
    assert supporting_features(record, .12) == ("horizon", "specular")
    assert incidence_choice(.12, record) == (record["deg"], "disagreement")


def test_a_second_feature_corroborates_only_when_it_excludes_the_nominal_angle_on_its_own():
    from src.gimap.features.analyze.application.incidence_record import incidence_choice

    spot = {"deg": .501, "error_deg": .012}
    record = {"deg": .501, "error_deg": .012, "used_estimators": ("horizon", "specular"), "specular": spot,
              "horizon": {"deg": .65, "error_deg": .57}}  # agrees with the spot, but resolves nothing
    assert incidence_choice(.075, record) == (None, "uncorroborated")
    record["horizon"] = {"deg": .40, "error_deg": .12}  # resolved, but 0.075° lies within its 3σ
    assert incidence_choice(.075, record) == (None, "uncorroborated")
    record["horizon"] = {"deg": .48, "error_deg": .05}  # resolved and excludes 0.075°, at 5 % of the weight
    assert incidence_choice(.075, record) == (.501, "disagreement")


def _bright_above_quiet(bump=None, spot=None, seed=11):
    """A bright diffuse band above the horizon (7000 counts), the sample's shadow (1 count) and a beam stop (0) below
    it, on the specular axis up to a detector gap: the quiet rows are half of that stretch and lower its noise."""
    g = DetectorGeometry(172e-6, 172e-6, 2.0, 243.5, 590.5, 1.0, .4)
    row, col = np.ogrid[:619, :487]
    angle = np.degrees(np.arctan((g.beam_center_y_px - row - .5) * 172e-6 / 2.0))  # above the direct beam
    across = (col + .5 - g.beam_center_x_px) * 172e-6 / 2.0
    light = np.where(angle > .4, 7000. * np.exp(-np.clip(angle - .4, 0, None) / 1.5), 1.)
    for centre, height in ((bump, 150.), (spot, 2e5)):
        if centre is not None:
            light = light + height * np.exp(-.5 * ((angle - 2 * centre) / .006) ** 2 - .5 * (np.degrees(across) / .004) ** 2)
    data = np.random.default_rng(seed).poisson(light).astype(float)
    data[(np.abs(col + .5 - g.beam_center_x_px) < 7) & (row > 570)] = 0  # the beam stop, not masked
    valid = np.ones_like(data, dtype=bool)
    valid[407:424] = False  # a detector gap ends the axis's unbroken stretch some 85 rows above the horizon
    return data, valid, g


def test_a_fluctuation_on_a_bright_band_above_a_quiet_shadow_is_not_a_spot():
    """The noise of the axis is also taken beside the candidate: a bump of 2 % of the band is not a specular spot,
    though the shadow and the beam stop below the band make the axis as a whole quiet; a reflected beam still is."""
    data, valid, g = _bright_above_quiet(bump=.3525)
    assert measure_incidence(data, g, valid=valid, roll_deg=0.).specular is None
    data, valid, g = _bright_above_quiet(bump=.3525, spot=.47)
    found = measure_incidence(data, g, valid=valid, roll_deg=0.).specular
    assert found is not None and abs(found.deg - .47) < .01


def test_an_edge_too_close_to_the_beam_for_its_error_is_said_too_coarse():
    """115 mm from the sample a 0.2 mm pixel spans 0.1° of exit angle: the shadow edge of a sample at αi = 0.32° then
    lies within three of its errors of 0°. Measure from frame says the estimate is too coarse, with its value."""
    from src.gimap.features.analyze.presentation.bindings.incidence_text import COARSE, incidence_text
    from tests.test_sample_roll_measurement import _frame as rolled_frame

    data, valid, g = rolled_frame(2.3)
    result = measure_incidence(data, g, valid=valid, technique="giwaxs", roll_deg=2.3)
    assert result.deg is None and result.method == "unavailable"
    assert 0 < result.horizon.deg <= 3 * result.horizon.error_deg and abs(result.horizon.deg - .32) <= result.horizon.error_deg
    lines = incidence_text(result.as_dict(), "giwaxs").splitlines()
    assert lines[0] == COARSE and lines[1].startswith("Shadow edge  0.30 ± 0.10°")
    assert incidence_text(dict(result.as_dict(), horizon=None), "giwaxs").startswith("No incidence angle could be measured.")


def test_the_spot_found_lies_where_the_angle_it_gives_puts_the_specular_beam_and_on_its_brightest_pixel():
    """The Detector view draws the spot found (``position_px``) and the specular beam of the αi in use
    (``specular_point``) in the image's pixel coordinates (corners on integers, pixel (i, j) centred at
    (j + 0.5, i + 0.5)): at the measured angle both coincide, and the specular beam of the true angle lies on the
    intensity centroid of the simulated spot (half a pixel off would be ~0.01° of αi here)."""
    from src.gimap.features.analyze.domain.specular_cut import specular_point

    data, valid, g = _frame(spot=.43, roll=0.)
    found = measure_incidence(data, g, valid=valid, roll_deg=0.).specular
    assert np.hypot(*np.subtract(found.position_px, specular_point(g.with_incidence(found.deg)))) < 0.2
    row, column = np.unravel_index(np.argmax(np.where(valid, data, 0)), data.shape)
    rows, columns = np.mgrid[row - 4:row + 5, column - 4:column + 5]
    weight = data[row - 4:row + 5, column - 4:column + 5] - 6.0  # (the simulated background is 6)
    centroid = ((weight * (columns + 0.5)).sum() / weight.sum(), (weight * (rows + 0.5)).sum() / weight.sum())
    assert np.hypot(*np.subtract(centroid, specular_point(g.with_incidence(.43)))) < 0.15


def test_a_spot_on_the_yoneda_band_s_row_is_not_taken_as_the_specular_beam():
    """The crest of a Yoneda band on the axis passed as the specular spot while a beamstop hid the real one: it gave
    αi = half the band's elevation. With αc given, a spot at the band's row gives no αi (the band gives that row);
    with none it stays the estimate and is marked (it is the reflected beam when αi = αc). The band gives αi for
    each critical angle offered, since which layer makes it decides; a reflected beam clear of the band is still
    the specular spot."""
    options = {"film": .21, "substrate": .15}
    data, valid, g = _frame(band=(.38, .21), spot=.295, roll=0.)
    known = measure_incidence(data, g, valid=valid, technique="gisaxs", critical_angle_deg=.21, alternatives=options)
    assert known.specular is None and abs(known.specular_on_band["deg"] - .295) < .02
    assert known.specular_on_band["used"] is False and known.method == "yoneda"
    assert abs(known.deg - .38) <= known.error_deg
    film, substrate = known.yoneda_alternatives["film"], known.yoneda_alternatives["substrate"]
    assert abs(film["deg"] - .38) <= 2 * film["error_deg"]
    assert substrate["deg"] - film["deg"] == pytest.approx(.06, abs=.005)
    unknown = measure_incidence(data, g, valid=valid, technique="gisaxs")
    assert abs(unknown.specular.deg - .295) < .02 and unknown.specular_on_band["used"] is True
    data, valid, g = _frame(band=(.38, .21), spot=.38, roll=0.)
    clear = measure_incidence(data, g, valid=valid, technique="gisaxs", critical_angle_deg=.21)
    assert clear.specular_on_band is None and clear.method == "combined" and abs(clear.deg - .38) < .01


def test_the_review_says_why_a_spot_is_left_out_and_gives_the_band_s_angle_by_material():
    from src.gimap.features.analyze.presentation.bindings.incidence_text import incidence_text

    record = {"specular": None, "horizon": None, "yoneda": None, "deg": None, "method": "unavailable",
              "specular_on_band": {"deg": .467, "error_deg": .027, "position_px": (808.0, 1169.85)},
              "yoneda_alternatives": {"Si": {"deg": .788, "error_deg": .088}, "Au": {"deg": .55, "error_deg": .088}}}
    text = incidence_text(record, "gisaxs")
    assert "Specular spot  A bright spot on the Yoneda band's row: not taken as the specular beam" in text
    assert "The Yoneda band gives αi by the layer that makes it: Si 0.788 ± 0.088°, Au 0.550 ± 0.088°." in text
    assert "Yoneda band gives αi by the layer" not in incidence_text(record, "giwaxs")
    record.update(specular={"deg": .467, "error_deg": .027},
                  specular_on_band=dict(record["specular_on_band"], used=True))
    assert ("Specular spot  0.467 ± 0.027° — on the Yoneda band's row: it is the specular beam only if αi equals the "
            "band's αc, else the band's crest") in incidence_text(record, "gisaxs")
