"""An In-situ series of a run that switches the incidence angle fits the frames of the model's angle only, and each
frame at the exit angle of its own cut.

Analyze writes the αi of a GISAXS cut into the ``# observation:`` line of its fit input; a frame of another angle
is listed as ``other angle`` with the reason, is not fitted and does not break or feed the chain. It also writes the
cut's αf: a cut found again in every frame follows the Yoneda band, and every frame is fitted at its own αf.
Synthetic curves.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.fitting.application.series_fit import FrameFit, series_counts
from src.gimap.features.fitting.application.series_incidence import (
    OTHER_ANGLE,
    OWN_EXIT,
    at_frame_exit,
    exit_used,
    frame_exit,
    frame_incidence,
    model_exit,
    model_incidence,
    other_angle,
    other_angle_values,
)
from tests.test_fit_series import Q_NM, RADII, _model, _open_series, _pages, _wait
from src.gimap.features.fitting.application.single_fit import evaluate

ANGLES = (0.4, 0.1, 0.4, 0.25, 0.4)


def _at(model, alpha: float):
    return model.with_values({("globals", "alpha_i"): alpha})


def _write(path: Path, radius: float, seed: int, alpha) -> None:
    exact = evaluate(_at(_model(radius), 0.4), Q_NM)  # the curves of the model the series fits
    sigma = np.sqrt(exact) + 0.5
    measured = exact + np.random.default_rng(seed).normal(0.0, sigma)
    observation = {"source": "native_detector_columns", **({} if alpha is None else {"alpha_i_deg": alpha})}
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# GIMaP Analyze fit input (q in 1/A)\n# observation: " + json.dumps(observation) + "\n")
        np.savetxt(handle, np.column_stack([Q_NM / 10.0, measured, sigma]))


def test_the_rule_compares_the_frames_angle_with_the_models():
    model = _at(_model(5.0), 0.4)
    assert frame_incidence({"alpha_i_deg": 0.1}) == pytest.approx(0.1) and frame_incidence({}) is None
    assert model_incidence(model) == pytest.approx(0.4) and model_incidence(_model(5.0)) is None  # αi 0: none
    assert other_angle(model, {"alpha_i_deg": 0.402}) == ""  # one motor position
    assert other_angle(model, {}) == "" and other_angle(_model(5.0), {"alpha_i_deg": 0.1}) == ""
    reason = other_angle(model, {"alpha_i_deg": 0.1})
    assert reason == OTHER_ANGLE.format(frame="0.1", model="0.4")
    assert other_angle_values(reason) == {"frame": "0.1", "model": "0.4"} and other_angle_values("other") is None
    frame = FrameFit(1, "run_00002.dat", other_angle=reason)
    assert frame.state == "other angle" and frame.reason == reason and not frame.ok
    frames = [frame, FrameFit(2, "run_00003.dat", error="could not be read")]
    assert series_counts(frames)["other_angle"] == 1 and series_counts(frames)["failed"] == 1


def test_the_observation_of_a_gisaxs_cut_names_its_angle():
    from src.gimap.features.analyze.application import fit_input_observation
    from src.gimap.features.analyze.domain import Corrections

    frame = SimpleNamespace(kind="gisaxs", corrections=Corrections(gap_guard_px=3), path=Path("frame.edf"), metadata={},
                            intensity_scale=None, frame_total=1, geometry=SimpleNamespace(incidence_deg=0.25))
    assert fit_input_observation(frame)["alpha_i_deg"] == pytest.approx(0.25)
    frame.geometry = SimpleNamespace(incidence_deg=0.0)  # transmission: no angle to name
    assert "alpha_i_deg" not in fit_input_observation(frame)


def test_a_series_fits_the_frames_of_the_models_angle_and_lists_the_others(tmp_path):
    single, series = _pages()
    folder = tmp_path / "gimap_analysis"
    folder.mkdir()
    for index, (radius, alpha) in enumerate(zip(RADII, ANGLES)):
        _write(folder / f"run_{index + 1:05d}_fit_input.dat", radius, index, alpha)
    try:
        single.open_curve(folder / "run_00001_fit_input.dat")
        single.set_model(_at(_model(5.2), 0.4))
        assert _open_series(series, folder)
        series.start()
        _wait(series)
        states = [series.fits[index].state for index in range(5)]
        assert states == ["ok", "other angle", "ok", "other angle", "ok"]
        assert series.fits[1].other_angle == OTHER_ANGLE.format(frame="0.1", model="0.4")
        assert series.frame_list.item(1).text().startswith("–")
        assert [series.fits[index].result.model.get((0, "R")).value for index in (0, 2, 4)] == pytest.approx(
            [RADII[index] for index in (0, 2, 4)], rel=0.05)
        assert series.save_table(str(tmp_path / "series.csv"))
        record = json.loads((tmp_path / "series.json").read_text(encoding="utf-8"))
        assert record["other_angle"] == [2, 4] and record["failed"] == []
        assert record["counts"]["other_angle"] == 2 and record["counts"]["ok"] == 3
    finally:
        series.dispose()
        single.dispose()


SI = dict(delta=4.88e-6, beta=7.4e-8)  # Si at 10 keV: αc = 0.179°
EXITS = (0.18, 0.20, 0.22, 0.24, 0.26)  # a film whose band moves up as it forms


def _grazing(radius: float, exit_deg: float):
    from dataclasses import replace

    from src.gimap.features.fitting.domain.substrates import Substrate

    model = replace(_model(radius), substrate=Substrate(delta=SI["delta"], beta=SI["beta"]))
    return model.with_values({("globals", "alpha_i"): 0.4, ("globals", "alpha_f"): exit_deg,
                              ("globals", "wavelength"): 0.1})


def _write_cut(path: Path, radius: float, seed: int, exit_deg: float) -> None:
    exact = evaluate(_grazing(radius, exit_deg), Q_NM)
    sigma = np.sqrt(exact) + 0.5
    measured = exact + np.random.default_rng(seed).normal(0.0, sigma)
    observation = {"source": "native_detector_columns", "alpha_i_deg": 0.4, "wavelength_nm": 0.1,
                   "cut": "horizontal", "alpha_f_deg": exit_deg}
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("# GIMaP Analyze fit input (q in 1/A)\n# observation: " + json.dumps(observation) + "\n")
        np.savetxt(handle, np.column_stack([Q_NM / 10.0, measured, sigma]))


def test_the_exit_angle_of_a_frames_cut_replaces_the_models_fixed_one():
    model = _grazing(5.0, 0.18)
    assert frame_exit({"cut": "horizontal", "alpha_f_deg": 0.2}) == pytest.approx(0.2)
    assert frame_exit({"alpha_f_deg": 0.2}) == pytest.approx(0.2) and frame_exit({}) is None
    assert frame_exit({"cut": "vertical", "alpha_f_deg": 0.2}) is None
    assert model_exit(model) == pytest.approx(0.18) and model_exit(_model(5.0)) is None
    moved = at_frame_exit(model, 0.22)
    assert moved.globals["alpha_f"].value == pytest.approx(0.22) and exit_used(model, 0.22) == pytest.approx(0.22)
    assert np.max(np.abs(evaluate(moved, Q_NM) / evaluate(model, Q_NM) - 1)) > 0.1  # αf matters near αc
    assert at_frame_exit(model, 0.18 + 5e-5) is model  # a held cut: the fit is as before
    assert at_frame_exit(model, None) is model and exit_used(model, None) is None
    assert at_frame_exit(_model(5.0), 0.22).globals["alpha_f"].value == 0  # no grazing geometry: none is made
    narrowed = at_frame_exit(model.with_parameter(("globals", "alpha_f"), lower=0.17, upper=0.19), 0.22)
    assert narrowed.globals["alpha_f"].upper == pytest.approx(0.22)  # the fixed value stays inside its limits
    free = model.with_parameter(("globals", "alpha_f"), free=True)
    assert at_frame_exit(free, 0.22) is free and exit_used(free, 0.22) is None  # a free αf is fitted


@pytest.mark.parametrize("exits", [EXITS, (0.18,) * 5, (0.22,) * 5], ids=["followed", "held", "held elsewhere"])
def test_a_series_fits_every_frame_at_the_exit_angle_of_its_own_cut(tmp_path, exits):
    single, series = _pages()
    folder = tmp_path / "gimap_analysis"
    folder.mkdir()
    for index, (radius, exit_deg) in enumerate(zip(RADII, exits)):
        _write_cut(folder / f"run_{index + 1:05d}_fit_input.dat", radius, index, exit_deg)
    try:
        single.open_curve(folder / "run_00001_fit_input.dat")
        single.set_model(_grazing(5.2, 0.18))  # set up on the first frame
        assert _open_series(series, folder)
        series.start()
        _wait(series, 300)
        frames = [series.fits[index] for index in range(5)]
        assert all(frame.ok for frame in frames), [frame.error for frame in frames]
        assert [frame.exit_angle for frame in frames] == pytest.approx(list(exits))
        assert [frame.result.model.globals["alpha_f"].value for frame in frames] == pytest.approx(list(exits))
        assert [frame.result.model.get((0, "R")).value for frame in frames] == pytest.approx(list(RADII), rel=0.06)
        assert all(frame.result.chi2_reduced < 1.5 for frame in frames)
        first = next((index for index, exit_deg in enumerate(exits) if exit_deg != 0.18), None)
        log = series.log_view.toPlainText()
        if first is None:
            assert "Each frame is fitted at the exit angle" not in log
        else:
            said = OWN_EXIT.format(frame=first + 1, exit=f"{exits[first]:.4g}", model="0.18")
            assert said in log and log.count("Each frame is fitted at the exit angle") == 1
        path = series.save_table(str(tmp_path / "series.csv"))
        record = json.loads((tmp_path / "series.json").read_text(encoding="utf-8"))
        assert [row["alpha_f_deg"] for row in record["per_frame"]] == pytest.approx(list(exits))
        header = Path(path).read_text(encoding="utf-8").splitlines()
        assert ("alpha_f_deg" in next(line for line in header if line.startswith("frame"))) == (first is not None)
    finally:
        series.dispose()
        single.dispose()


def test_at_the_models_exit_angle_a_moved_band_gives_a_wrong_size_that_fits_as_well():
    """Why each frame takes its own αf: fitted at the model's, the radius is a third too small with χ²ᵣ ≈ 1."""
    from dataclasses import replace

    from src.gimap.features.fitting.application.series_fit import SeriesSettings, fit_frame
    from src.gimap.features.fitting.application.single_fit import Curve

    exact = evaluate(_grazing(5.8, 0.22), Q_NM)
    sigma = np.sqrt(exact) + 0.5
    curve = Curve.from_arrays(Q_NM, exact + np.random.default_rng(2).normal(0.0, sigma), sigma, name="run", unit="nm")
    start = _grazing(5.2, 0.18)
    held = fit_frame(2, "run", curve, start, SeriesSettings())
    own = fit_frame(2, "run", replace(curve, exit_angle_deg=0.22), start, SeriesSettings())
    assert held.exit_angle is None and own.exit_angle == pytest.approx(0.22)
    assert own.result.model.get((0, "R")).value == pytest.approx(5.8, rel=0.05)
    assert held.result.model.get((0, "R")).value < 0.75 * 5.8 and held.result.chi2_reduced < 1.2
