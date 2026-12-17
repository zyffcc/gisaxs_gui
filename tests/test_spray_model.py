"""The model GIMaP fits to spray patterns (``features/prediction/domain/spray``): against reference values of the
training tools' PyTorch model (made-up states, ``tools/ml2d/checks/model_reference.py``; the direct comparison is in
``test_ml2d_physics.py``), its cells and pixels, the fit of simulated states and the ranking of incidence angles."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.prediction.domain.spray import family, fit as fitting
from src.gimap.features.prediction.domain.spray.expected import Expected, Frame
from src.gimap.features.prediction.domain.spray.grid import HORIZON, binning, both_sides, default_grid, fold, ideal_pixels
from src.gimap.features.prediction.domain.spray.information import Candidate, rank_angles
from src.gimap.features.prediction.domain.spray.optics import Index, Optics, optics
from src.gimap.features.prediction.domain.spray.pattern import Pattern
from src.gimap.features.prediction.domain.spray.pixels import counted, shadow, specular_spot
from tools.benchmarks.spray_recovery import simulate

REFERENCE = json.loads((Path(__file__).parent / "data" / "spray_model_reference.json").read_text(encoding="utf-8"))
GRID = default_grid()
ANGLES = (0.1, 0.25, 0.4, 0.6)


def simulated(values: dict, substrate: str, seed: int, *, counts: float = 1e6, **options) -> list[Frame]:
    return simulate(values, substrate, np.random.default_rng(seed), counts=counts, **options)


def test_the_boxes_and_cells_are_those_the_networks_are_trained_on() -> None:
    for substrate in family.SUBSTRATES:
        found = [[p.name, p.low, p.high, p.log] for p in family.parameters(substrate)]
        assert found == REFERENCE["boxes"][substrate]
    # The edges come from exp/log of the platform's maths library, which may differ in the last bit (Linux and macOS).
    np.testing.assert_allclose(GRID.kz_edges, REFERENCE["kz_edges"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(GRID.qy_edges, REFERENCE["qy_edges"], rtol=1e-12, atol=0)
    assert len(GRID.kz_edges) == len(REFERENCE["kz_edges"]) and len(GRID.qy_edges) == len(REFERENCE["qy_edges"])


def test_the_optical_constants_are_close_to_the_training_tools() -> None:
    table = optics(REFERENCE["energy_kev"])
    assert table.k0 == pytest.approx(REFERENCE["k0"], rel=1e-9)
    for name, (delta, beta) in REFERENCE["constants"].items():
        assert table[name].delta == pytest.approx(delta, rel=0.01), name
        assert table[name].beta == pytest.approx(beta, rel=0.08), name  # two published tables of f₂


def test_the_pattern_is_the_training_models() -> None:
    """Deposit and field ratio of made-up states (dry, at the water's surface, wet; silicon and cellulose; all four
    angles) with the training tools' own constants: to rounding and the share below which a position is left out."""
    constants = Optics(REFERENCE["energy_kev"], REFERENCE["k0"],
                       tuple((name, Index(*value)) for name, value in REFERENCE["constants"].items()))
    rows, columns = REFERENCE["rows"], REFERENCE["columns"]
    for case in REFERENCE["cases"]:
        pattern = Pattern(constants, case["substrate"], case["alpha_deg"], GRID.rows, GRID.side, np.float64)
        deposit = pattern.deposit(case["values"])[np.ix_(rows, columns)]
        single = Pattern(constants, case["substrate"], case["alpha_deg"], GRID.rows, GRID.side)
        np.testing.assert_allclose(single.deposit(case["values"])[np.ix_(rows, columns)], deposit, rtol=2e-4)
        np.testing.assert_allclose(deposit, case["deposit"], rtol=1e-7, err_msg=str(case["state"]))
        np.testing.assert_allclose(pattern.field_ratio(case["values"])[rows], case["field_ratio"], rtol=1e-9)


def test_what_a_pattern_keeps_never_changes_its_result() -> None:
    """Changing one parameter after another (as a fit does) gives what a new pattern gives, to rounding: numpy's
    complex products round differently with the arrays' place in memory (two new patterns can differ in the last
    digits), while a result kept for other parameters would differ by far more."""
    generator = np.random.default_rng(3)
    for substrate in family.SUBSTRATES:
        names = [p.name for p in family.parameters(substrate)]
        z = generator.normal(size=len(names))
        kept = Pattern(optics(10.0), substrate, 0.25, GRID.rows, GRID.side[::16])
        for index in [*range(len(names)), 1, 0]:
            z[index] += 0.1
            values = family.values(substrate, z)
            fresh = Pattern(optics(10.0), substrate, 0.25, GRID.rows, GRID.side[::16])
            np.testing.assert_allclose(kept.deposit(values), fresh.deposit(values), rtol=1e-6, err_msg=names[index])
            np.testing.assert_allclose(kept.field_ratio(values), fresh.field_ratio(values), rtol=1e-9,
                                       err_msg=names[index])


def test_both_sides_of_a_pattern_are_added_up() -> None:
    half = np.arange(12.0).reshape(3, 4)
    assert np.array_equal(fold(both_sides(half)), 2.0 * half)
    cells = np.zeros((1, 8))
    cells[0, 3], cells[0, 4], cells[0, 0] = 1.0, 10.0, 100.0  # next to the middle on both sides; the far left
    assert fold(cells).tolist() == [[11.0, 0.0, 0.0, 100.0]]


@pytest.mark.parametrize("incidence", [0.1, 0.4])
def test_every_pixel_falls_in_the_cell_the_training_tools_use(incidence) -> None:
    """GIMaP's q map (beam centre with pixel corners on integers) against the training tools' mapping (pixel
    centres), for a 7.3.3-like Pilatus 2M: the same cell for every pixel."""
    from src.gimap.shared.geometry import DetectorGeometry
    from src.gimap.shared.geometry.q_mapping import grazing_q_map
    from tools.ml2d.physics.detector_map import exit_coordinates, map_frame

    constants = optics(10.0)
    shape, bx, by = (1679, 1475), 737.3, 1650.6
    geometry = DetectorGeometry(pixel_size_x_m=172e-6, pixel_size_y_m=172e-6, distance_m=3.5, beam_center_x_px=bx,
                                beam_center_y_px=by, wavelength_angstrom=20.0 * math.pi / constants.k0,
                                incidence_deg=incidence)
    q = grazing_q_map(shape, geometry)
    kz, qy = exit_coordinates(shape, by - 0.5, bx - 0.5, 3500.0, 0.172, incidence, constants.k0)
    frame, valid = np.ones(shape), np.ones(shape, bool)
    cells = binning(GRID, constants.k0, q.sin_exit, 10.0 * q.qy)
    ideal = ideal_pixels(GRID, constants.k0, 172e-6 / 3.5)
    _counts, pixels = cells.bin(frame, valid)
    _y, expected = map_frame(frame, valid, GRID, kz, qy)
    assert np.array_equal(pixels, expected) and pixels.sum() > 0.3 * frame.size
    seen = (pixels > 20) & (ideal > 20)  # cells well inside the detector hold about what their area says
    assert 0.9 < float(np.median(pixels[seen] / ideal[seen])) < 1.1


def test_overflow_codes_hot_pixels_the_specular_spot_and_shadows_are_left_out() -> None:
    generator = np.random.default_rng(5)
    rows, columns = np.mgrid[:400, :360]
    expected = 4.0 * np.exp(-((rows - 250) / 90.0) ** 2) + 0.8
    stop = ((rows > 150) & (rows < 210) & (columns > 150) & (columns < 215)) | (
        (np.abs(rows - 150 + 0.8 * (columns - 215)) < 9) & (columns >= 215))  # a beamstop and its slanted holder
    frames = [generator.poisson(np.where(stop, 0.02, expected)).astype(np.int32) for _ in range(6)]
    frames[0][30, 40], frames[0][31, 300], frames[0][5, 5] = 4_194_302, 900, -2
    valid = counted(frames[0], None, counting=True)
    assert not valid[30, 40] and not valid[31, 300] and not valid[5, 5] and valid.mean() > 0.99
    found = shadow(np.sum(frames, axis=0), valid)
    assert found[stop].mean() > 0.85                             # the stop and its holder
    far = ~np.pad(stop, 12, mode="constant")[12:-12, 12:-12]
    for shift in range(1, 13):
        for axis in (0, 1):
            far &= ~np.roll(stop, shift, axis) & ~np.roll(stop, -shift, axis)
    assert found[far].mean() < 0.01                              # and nearly nothing of the pattern
    sin_exit = np.linspace(0.02, -0.01, 400)[:, None] * np.ones((1, 360))
    q_y = np.ones((400, 1)) * np.linspace(-1.0, 1.0, 360)
    spot = specular_spot((400, 360), sin_exit, q_y, 0.4)
    row, column = (int(v.mean()) for v in np.nonzero(spot))
    assert abs(sin_exit[row, 0] - math.sin(math.radians(0.4))) < 2e-4 and abs(q_y[0, column]) < 0.01
    assert not specular_spot((400, 360), sin_exit, q_y, 5.0).any()  # beside the detector


def test_the_derivatives_of_the_expected_counts() -> None:
    """The whole vector (parameters, scales, modelled substrate) against central differences of the counts."""
    for substrate, bare in (("cnf", True), ("si", True), ("si", False)):
        values = family.values(substrate, np.zeros(len(family.parameters(substrate))))
        frames = simulated(values, substrate, 1, angles=(0.25, 0.4), bare=bare)
        model = Expected(frames, GRID, substrate, 10.0, np.arange(4, 128, 24))
        x, _distance = model.start(np.full(len(family.parameters(substrate)), 0.2)[: len(model.parameters)])
        parts = model.linearised(x)
        for index in range(model.size):
            step = np.zeros(model.size)
            step[index] = 1e-3
            above, below = model.counts(x + step), model.counts(x - step)
            for (_m, jacobian, _noise), a, b in zip(parts, above, below):
                scale = max(float(np.abs(jacobian[:, index]).max()), 1e-6)
                assert np.abs((a - b) / 2e-3 - jacobian[:, index]).max() < 0.03 * scale + 1e-3, (substrate, bare, index)
        model.close()


@pytest.mark.parametrize("film", [(0.7, 200.0), (0.55, 240.0)])
def test_a_bare_frame_is_changed_as_if_it_were_not_smeared_yet(film) -> None:
    """The field in a cellulose film has narrow resonances. A bare frame is measured smeared; changed by the ratio of
    the fields and smeared again, it was off by up to 10 %. And a wrong dry film has another field."""
    constants, values = optics(10.0), family.values("cnf", np.zeros(len(family.parameters("cnf"))))
    values |= {"smear_deg": 0.01, "water_film": 0.5, "bare_factor": 0.8}
    far_off = []
    for alpha in (0.25, 0.4):
        pattern = Pattern(constants, "cnf", alpha, GRID.rows, GRID.side, dry_film=film)
        smear, (before, now) = pattern.smear(values["smear_deg"]), pattern.substrate_fields(values)
        curve = 1.0 / (0.1 + pattern.points.q_par) ** 2
        share = values["beam_share"]
        exact = smear @ ((values["bare_factor"] * (1.0 - share) * now + share * before)[:, None] * curve)
        bare, ones = smear @ (before[:, None] * curve), np.ones(GRID.shape)
        frame = Frame(alpha, 1e6 * ones, ones, 1e9 * both_sides(bare), 1e9 * ones)
        used = GRID.rows >= HORIZON
        for told in (film, (0.95, 165.0)):
            model = Expected([frame], GRID, "cnf", 10.0, dry_film=told)
            rate, factor = model.frames[0].substrate(values)
            off = float(np.sqrt(np.mean((rate / exact - 1.0)[used] ** 2)))
            assert np.allclose(rate, model.frames[0].bare * factor)
            model.close()
            if told == film:
                assert off < 3e-3
            else:
                far_off.append(off)
        ratio = (values["bare_factor"] * (1.0 - share) * now / before + share)[:, None]
        old = bare * (smear @ (ratio * bare)) / (smear @ bare)
        assert float(np.sqrt(np.mean((old / exact - 1.0)[used] ** 2))) > 0.01
    assert min(far_off) > 0.02


@pytest.mark.parametrize("substrate", ["si", "cnf"])
def test_a_fit_from_a_nearby_start_recovers_the_state_within_its_intervals(substrate) -> None:
    generator = np.random.default_rng(11)
    names = [p.name for p in family.parameters(substrate)]
    truth = 0.8 * generator.normal(size=len(names))
    truth[names.index("water_film")] = -4.0  # dry: a fit follows a wet film's fringes less surely (and slower)
    frames = simulated(family.values(substrate, truth), substrate, 12, angles=(0.25, 0.4))
    result = fitting.fit(frames, GRID, substrate, 10.0, [("a network", truth + 0.1 * generator.normal(size=len(names)))])
    assert result.model_error < 0.03 and 0.7 < result.misfit < 1.2 and result.start == "a network"
    # a water film below about 1 nm lies along a curved valley with the film's depth profile and thickness, where its
    # Wald interval can be far too narrow (on cellulose 0.53 nm for 0.12 nm at 14 σ): that the film is dry is checked
    water = next(e for e in result.estimates if e.name == "water_film")
    assert water.value < 1.0
    off = np.array([(e.z - truth[names.index(e.name)]) / e.sigma for e in result.estimates if e.name != "water_film"])
    assert np.median(np.abs(off)) < 1.5 and np.abs(off).max() < 6.0
    radius = next(e for e in result.estimates if e.name == "R_small")
    assert radius.low < radius.value < radius.high and radius.determined


def test_a_model_error_widens_the_intervals() -> None:
    """A pattern the model does not describe cell by cell (20 %, so 20 %/√2 once both sides are added up): the fit
    says how far off, and its intervals say it too."""
    truth = np.zeros(len(family.parameters("si")))
    values = family.values("si", truth)
    start = [("a network", truth)]
    clean = fitting.fit(simulated(values, "si", 3), GRID, "si", 10.0, start)
    rough = fitting.fit(simulated(values, "si", 3, error=0.2), GRID, "si", 10.0, start)
    assert clean.model_error < 0.03 and rough.model_error == pytest.approx(0.2 / math.sqrt(2.0), abs=0.02)
    wider = [b.sigma / a.sigma for a, b in zip(clean.estimates, rough.estimates)]
    assert np.median(wider) > 1.3


def test_a_cellulose_film_needs_bare_frames_and_silicon_can_do_without() -> None:
    values = family.values("si", np.zeros(len(family.parameters("si"))))
    with pytest.raises(ValueError, match="bare frames"):
        Expected(simulated(values | {"surface": 0.5}, "si", 1, angles=(0.4,), bare=False), GRID, "cnf", 10.0)
    model = Expected(simulated(values, "si", 1, angles=(0.4,), bare=False), GRID, "si", 10.0)
    assert model.is_modelled and "bare_factor" not in [p.name for p in model.parameters]
    model.close()


def test_a_stopped_fit_says_so() -> None:
    values = family.values("si", np.zeros(len(family.parameters("si"))))
    frames = simulated(values, "si", 1, angles=(0.4,))
    with pytest.raises(fitting.Cancelled):
        fitting.fit(frames, GRID, "si", 10.0, is_cancelled=lambda: True)


def test_a_new_angle_below_or_near_the_films_critical_angle_adds_more_than_the_same_angle_again() -> None:
    """With frames at 0.4° alone, 0.1° (evanescent) and 0.25° (just above the film's 0.12°) tell more about where the
    gold is than another 0.4° frame, which only halves the counting noise. More exposure never adds less."""
    truth = np.zeros(len(family.parameters("cnf")))
    frames = simulated(family.values("cnf", truth), "cnf", 4)
    result = fitting.fit([frames[2]], GRID, "cnf", 10.0, [("a network", truth)])
    candidates = [Candidate(f.alpha_deg, f.exposure, f.bare_counts, f.bare_exposure) for f in frames]
    gains = rank_angles(result, [frames[2]], candidates, GRID)
    bits = {g.alpha_deg: g.bits for g in gains}
    assert [g.alpha_deg for g in gains] == sorted(bits, key=bits.get, reverse=True)
    assert bits[0.1] > 1.3 * bits[0.4] and bits[0.25] > 1.3 * bits[0.4] and min(bits.values()) > 0.0
    assert all(g.low <= g.bits <= g.high for g in gains) and gains[0].sharpened
    longer = [Candidate(c.alpha_deg, 10.0 * c.exposure, c.bare_counts, c.bare_exposure) for c in candidates[:1]]
    more = rank_angles(result, [frames[2]], longer, GRID)[0]
    assert more.bits >= next(g for g in gains if g.alpha_deg == 0.1).bits


def test_no_intensity_is_negative_whatever_the_state() -> None:
    """A thick water film at 0.1° (the wave dies out in it) gave cells of −1.6 % of the maximum when everything was
    in single precision; now only the form factors in vacuum are, and every pattern equals the exact one."""
    generator = np.random.default_rng(5)
    for substrate in family.SUBSTRATES:
        for trial in range(25):
            values = family.values(substrate, family.logit(generator.uniform(0.03, 0.97, len(family.parameters(substrate)))))
            if trial % 2:
                values.update(water_film=float(generator.uniform(300.0, 1500.0)), R_large=30.0, s_large=0.45)
            for alpha in (0.1, 0.4):
                ours = Pattern(optics(10.0), substrate, alpha, GRID.rows, GRID.side[::12]).deposit(values)
                exact = Pattern(optics(10.0), substrate, alpha, GRID.rows, GRID.side[::12], np.float64).deposit(values)
                assert np.isfinite(ours).all() and ours.min() >= 0.0, (substrate, trial, alpha)
                assert np.abs(ours - exact).max() < 1e-4 * exact.max(), (substrate, trial, alpha)
