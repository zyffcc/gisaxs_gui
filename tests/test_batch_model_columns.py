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
    rows = [model_row(f"frame_{n}", _rows(model, misfit=""))
            for n, model in enumerate(("sphere", "sphere", "cylinder"))]
    lines = model_table_lines(rows)
    assert lines[-1].startswith("the most probable composition differs between frames: sphere (2 frames), "
                                "cylinder (1 frame)")
    assert len(model_table_lines(rows[:2])) == 1  # one composition: only what the columns hold


def test_the_table_and_the_record_count_the_poor_fits() -> None:
    from src.gimap.features.analyze.application import poor_frames
    from src.gimap.features.analyze.application.batch_fit import model_fit_frame

    verdicts = ("", "poor", "systematic", "precise")
    rows = [model_row(f"frame_{n}", _rows(misfit=misfit)) for n, misfit in enumerate(verdicts)]
    lines = model_table_lines(rows)
    assert lines[1].startswith("2 of 4 frames fit poorly (fit column: poor fit, systematic misfit or not converged)")
    frames = [model_fit_frame(f"frame_{n}", _rows(misfit=misfit)) for n, misfit in enumerate(verdicts)]
    assert [frame["fit"] for frame in frames] == ["ok", "poor fit", "systematic misfit", "precise data"]
    assert poor_frames(frames) == poor_frames(rows) == 2


def test_the_model_trend_marks_the_poor_fits_and_draws_the_68_percent_intervals(tmp_path, monkeypatch) -> None:
    """A poor fit's values are not measurements: its points are hollow and not joined to the others; the bars are the
    68 % interval of each value (not symmetric)."""
    from pathlib import Path

    import numpy as np

    from src.gimap.features.analyze.application import FitTable
    from src.gimap.features.analyze.infrastructure.adapters import MatplotlibFigureWriter, figures
    from src.gimap.features.analyze.presentation.batch_model import _trend_panels

    table = FitTable("model")
    for number, misfit in enumerate(("", "", "poor"), start=1):
        table.add(model_row(f"frame_{number}", _rows(misfit=misfit)), number)
    panels = {label: (curves, rest) for label, curves, *rest in _trend_panels(table, "model")}
    curves, (options,) = panels["R (nm)"]
    (name, x, y, error), = curves
    assert name == "c1 sphere" and options["poor"].tolist() == [False, False, True]
    assert np.allclose(error, [[0.2] * 3, [0.2] * 3])  # 7.2 − 7.0 below, 7.4 − 7.2 above
    drawn = []
    monkeypatch.setattr(figures, "save_figure", lambda figure, path: drawn.append(figure) or Path(path))
    MatplotlibFigureWriter().write_panels(_trend_panels(table, "model"), tmp_path / "fits.png", x_label="frame")
    (figure,) = drawn
    radius = figure.axes[1]
    labels = radius.get_legend_handles_labels()[1]
    assert "c1 sphere: poor fit, not a measurement" in labels
    hollow = next(line for line in radius.lines if line.get_label().endswith("not a measurement"))
    assert hollow.get_xdata().tolist() == [3.0] and hollow.get_markerfacecolor() == "white"


def test_the_trend_does_not_join_the_values_of_different_compositions() -> None:
    """When the most probable composition changes between frames, c1 is not the same population in every frame: the
    trend draws its points without lines; the columns name the type as Fitting does (upright cylinder)."""
    from src.gimap.features.analyze.application import FitTable
    from src.gimap.features.analyze.presentation.batch_model import _trend_panels

    def table(models):
        found = FitTable("model")
        for number, model in enumerate(models, start=1):
            rows = _rows(model, misfit="")
            rows[0]["components"][0]["type"] = "vertical_cylinder" if "cylinder" in model else "sphere"
            found.add(model_row(f"frame_{number}", rows), number)
        return found

    def options(found):
        return next(rest[0] for label, _curves, *rest in _trend_panels(found, "model") if label == "R (nm)")

    assert options(table(("sphere", "sphere")))["unjoined"] is False
    mixed = table(("sphere", "upright cylinder"))
    assert options(mixed)["unjoined"] is True
    assert "c1 upright cylinder R" in mixed.columns() and not any("vertical" in name for name in mixed.columns())


def test_a_value_outside_its_skewed_interval_gets_no_negative_bar(tmp_path, monkeypatch) -> None:
    """The value is least squares, the interval the posterior's: a skewed posterior (here 7.3–7.6 around 7.2) leaves
    the value below it. That side's bar is 0 and the trend is drawn (matplotlib refuses a negative bar)."""
    from pathlib import Path

    import numpy as np

    from src.gimap.features.analyze.application import FitTable
    from src.gimap.features.analyze.infrastructure.adapters import MatplotlibFigureWriter, figures
    from src.gimap.features.analyze.presentation.batch_model import _trend_panels

    table = FitTable("model")
    rows = _rows(misfit="")
    rows[0]["posterior"]["R_1"] = [7.45, 7.45, 7.3, 7.6, 7.2, 7.7, 0.1]
    for number in (1, 2):
        table.add(model_row(f"frame_{number}", rows), number)
    below, above = table.interval("c1 sphere R")
    assert np.allclose(below, 0.0) and np.allclose(above, 0.4)
    drawn = []
    monkeypatch.setattr(figures, "save_figure", lambda figure, path: drawn.append(figure) or Path(path))
    MatplotlibFigureWriter().write_panels(_trend_panels(table, "model"), tmp_path / "fits.png", x_label="frame")
    assert drawn
