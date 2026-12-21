"""The model table of a GISAXS batch fit: beside each frame's most probable solution it says whether Fitting would
call that fit poor, how much of the curve each population accounts for and the 68 % interval of R, h and D — and when
the most probable composition is not the same in every frame, it says so, since a size is then comparable only
between frames of one composition. Invented solution rows."""

from __future__ import annotations

from src.gimap.features.analyze.application import model_row, model_table_lines


def _rows(model="sphere", misfit="systematic"):
    return [{"composition": model, "best_chi2_weighted": 1.3, "best_log_rmse": 0.1, "probability": 0.7,
             "misfit": misfit,
             "components": [{"type": model, "weight": 1.0, "intensity_share": 0.93,
                             "params": {"R": 7.2, "D": 40.0, "sigma_R": 0.2}}],
             "posterior": {"R_1": [7.2, 7.2, 7.0, 7.4, 6.8, 7.6, 0.1], "D_1": [40, 40, 38, 42, 36, 44, 1]}}]


def test_a_frame_row_has_the_verdict_the_share_and_the_intervals() -> None:
    row = model_row("frame_0001", _rows())
    assert row["fit"] == "systematic misfit" and row["c1 sphere share"] == 0.93
    assert (row["c1 sphere R low68"], row["c1 sphere R high68"]) == (7.0, 7.4)
    assert (row["c1 sphere D low68"], row["c1 sphere D high68"]) == (38, 42)
    assert "c1 sphere sigma_R low68" not in row
    assert "fit" not in model_row("frame_0002", _rows(misfit=None))  # σ estimated: no verdict
    unfinished = _rows(misfit="")
    unfinished[0]["converged"] = False
    assert model_row("frame_0003", unfinished)["fit"] == "not converged"  # never "ok"


def test_the_table_says_when_the_composition_changes_between_frames() -> None:
    rows = [model_row(f"frame_{n}", _rows(model)) for n, model in enumerate(("sphere", "sphere", "cylinder"))]
    lines = model_table_lines(rows)
    assert lines[-1].startswith("the most probable composition differs between frames: sphere (2 frames), "
                                "cylinder (1 frame)")
    assert len(model_table_lines(rows[:2])) == 1  # one composition: only what the columns hold
