"""A batch window that moves with its one peak (invented GISAXS cuts): while particles grow, the correlation peak moves
inward and narrows with its q; a fixed window set on the first frame loses it, a window scaled by the peak's last
trusted q keeps it; a peak that jumps, a window that holds too few points and a set-up that cannot move are said."""

from __future__ import annotations

import math

import numpy as np
import pytest

QY = np.linspace(-0.2, 0.2, 1601)


def _cut(centre: float):
    """A central tail and one correlation peak whose width scales with its q (σ = 0.12 q)."""
    from src.gimap.features.analyze.application.peak_window import WindowCurve

    q = np.abs(QY)
    intensity = (3000 * np.exp(-q / 0.006) + 400 * np.exp(-0.5 * ((q - centre) / (0.12 * centre)) ** 2)
                 * (0.058 / centre) ** 2 + 20)
    return WindowCurve("horizontal", "Horizontal cut I(qy)", QY, intensity, np.sqrt(intensity), "film.tif",
                       lateral=True, small_angle=True)


def _setup():
    from src.gimap.features.analyze.application.peak_window import WindowSetup

    return WindowSetup((0.035, 0.085), (0.058,), curve="horizontal")


CENTRES = np.geomspace(0.058, 0.031, 12)


def test_the_window_scaled_by_the_peak_keeps_it_while_a_fixed_window_loses_it() -> None:
    from src.gimap.features.analyze.application.peak_window import fit_peaks_in_window
    from src.gimap.features.analyze.application.peak_window_follow import WindowFollower
    from src.gimap.features.analyze.domain.peak_window import AT_EDGE, NOT_SIGNIFICANT

    follower = WindowFollower.start(_setup())
    for centre in CENTRES:
        before = follower.trusted_q  # (each frame's window: from the last frame's peak)
        setup, notes = follower.setup_for(_cut(centre))
        assert setup is not None and not notes
        result = fit_peaks_in_window(_cut(centre), setup)
        assert follower.update(result) == []
        assert result.rows[0].q == pytest.approx(centre, rel=0.03)
        low, high = setup.window
        assert low < centre < high
    assert setup.window[0] == pytest.approx(0.035 * before / follower.q_ref, rel=1e-9)  # (from the reference window)
    last = fit_peaks_in_window(_cut(CENTRES[-1]), _setup())  # the window of the first frame, on the last
    row = last.rows[0]
    bad = not last.ok or AT_EDGE in row.note or NOT_SIGNIFICANT in row.note or abs(row.q / CENTRES[-1] - 1) > 0.03
    assert bad  # (the reason for moving the window)


def test_a_peak_that_jumps_or_changes_its_width_keeps_the_window() -> None:
    from dataclasses import replace

    from src.gimap.features.analyze.application.peak_window import fit_peaks_in_window
    from src.gimap.features.analyze.application.peak_window_follow import JUMPED, WindowFollower

    follower = WindowFollower.start(_setup())
    result = fit_peaks_in_window(_cut(0.058), _setup())
    assert follower.update(result) == []
    jumped = replace(result, rows=(replace(result.rows[0], q=0.058 * 1.4),))
    assert follower.update(jumped) == [JUMPED.format(share="40")] and follower.trusted_q == pytest.approx(
        result.rows[0].q)
    wider = replace(result, rows=(replace(result.rows[0], fwhm=result.rows[0].fwhm * 3),))
    assert "FWHM changed 3-fold" in follower.update(wider)[0]


def test_the_first_frame_fitted_well_is_the_reference_not_the_starting_peak() -> None:
    from dataclasses import replace

    from src.gimap.features.analyze.application.peak_window import fit_peaks_in_window
    from src.gimap.features.analyze.application.peak_window_follow import WindowFollower

    rough = replace(_setup(), seeds=(0.045,))  # placed by eye 22 % below the peak of the first frame
    follower = WindowFollower.start(rough)
    setup, _notes = follower.setup_for(_cut(0.058))
    assert setup.window == rough.window  # (no fit yet: the window as set up)
    first = fit_peaks_in_window(_cut(0.058), setup)
    assert follower.update(first) == [] and follower.q_ref == pytest.approx(0.058, rel=0.03)
    assert follower.setup_for(_cut(0.058))[0].window == pytest.approx(rough.window)  # the peak did not move


def test_a_window_with_too_few_points_is_not_fitted_and_a_clipped_one_is_said() -> None:
    from src.gimap.features.analyze.application.peak_window import WindowCurve
    from src.gimap.features.analyze.application.peak_window_follow import WindowFollower

    follower = WindowFollower.start(_setup())
    follower.q_ref, follower.trusted_q = 0.058, 0.058 * 0.2  # (the peak far inside: below the measured q)
    sparse = WindowCurve("horizontal", "I(qy)", np.linspace(0.009, 0.2, 60), np.ones(60), None, "film.tif",
                         lateral=True, small_angle=True)
    setup, notes = follower.setup_for(sparse)
    assert setup is None and notes[0].startswith("not fitted: the moving window")
    setup, notes = follower.setup_for(_cut(0.02))
    assert setup is not None and not notes
    follower.trusted_q = 0.058 * 3.0
    setup, notes = follower.setup_for(_cut(0.17))
    assert setup.window[1] == pytest.approx(0.2) and "highest measured q" in notes[0]
    follower.trusted_q = 0.058 * 6.0  # the whole window beyond the cut: its range as it would be, not inverted
    setup, notes = follower.setup_for(_cut(0.17))
    assert setup is None and notes == ["not fitted: the moving window, 0.21–0.51 Å⁻¹, holds 0 measured points "
                                       "(at least 8 needed)"]
    empty = WindowCurve("horizontal", "I(qy)", np.full(5, np.nan), np.ones(5), None, "film.tif", small_angle=True)
    assert follower.setup_for(empty)[0] is None


def test_only_one_peak_without_a_halo_on_the_positive_side_moves_the_window() -> None:
    from dataclasses import replace

    from src.gimap.features.analyze.application.peak_window_follow import can_follow, with_window

    assert can_follow(_setup())
    assert not can_follow(replace(_setup(), seeds=(0.05, 0.07)))  # two peaks share no scale
    assert not can_follow(replace(_setup(), halo="gaussian"))
    assert not can_follow(replace(_setup(), window=(-0.08, -0.03), seeds=(-0.05,)))
    assert not can_follow(None)
    row = with_window({"frame": "a", "peak 1 q (1/A)": 0.05, "note": "peak 1: x"}, (0.03, 0.07), ["moved"])
    assert list(row) == ["frame", "peak 1 q (1/A)", "window from (1/A)", "window to (1/A)", "note"]
    assert row["note"] == "moved; peak 1: x" and row["window to (1/A)"] == 0.07


def test_the_end_line_and_the_readme_say_where_the_window_went() -> None:
    from src.gimap.features.analyze.application.peak_window_follow import followed_line
    from src.gimap.features.analyze.presentation.batch_texts import _window_end_text

    frames = [{"frame": f"f{k}", "number": k, "state": "ok", "chi2": 1.0, "peaks": [], "seen": {},
               "window": (0.035 * s, 0.085 * s)} for k, s in enumerate((1.0, 0.8, 0.6), start=1)]
    assert "from 0.035-0.085 to 0.021-0.051 1/A" in followed_line(frames)
    assert "the window moved with the peak from 0.035–0.085 to 0.021–0.051 Å⁻¹" in _window_end_text(frames)
    still = [dict(frame, window=(0.035, 0.085)) for frame in frames]
    assert followed_line(still) == "" and "moved" not in _window_end_text(still)
    assert math.isclose(frames[2]["window"][0], 0.021)


def test_a_batch_of_gisaxs_frames_moves_its_window_and_writes_each_frames_window(tmp_path) -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.application import FIT_WINDOW, BatchChoices, FitStarts, FitTable
    from src.gimap.features.analyze.application.batch_job import FrameOutcome
    from src.gimap.features.analyze.application.batch_report import BatchRun
    from src.gimap.features.analyze.application.peak_window_follow import WINDOW_COLUMNS, WindowFollower
    from src.gimap.features.analyze.presentation.batch_model import BatchModelMixin

    model = SimpleNamespace(chained_starts=None, _remember_batch_preview=lambda run, preview: None)
    for follow in (True, False):
        choices = BatchChoices(tables=False, fit=FIT_WINDOW, fit_follow=follow)
        run = BatchRun(choices=choices, destination=tmp_path, stem="series")
        run.window_setup = _setup()
        run.window_follower = WindowFollower.start(run.window_setup) if follow else None
        run.fit_table, run.starts = FitTable(FIT_WINDOW), FitStarts("previous")
        for number, centre in enumerate(CENTRES, start=1):
            outcome = FrameOutcome(index=number - 1, label=f"frame{number:02d}", stem=f"frame{number:02d}",
                                   window_curve=_cut(centre), number=number)
            BatchModelMixin._window_outcome(model, outcome, run)
        last = run.fit_table.rows[-1]
        if follow:
            assert last[WINDOW_COLUMNS[0]] < 0.035 * 0.6 and run.fit_frames[-1]["window"][0] == last[WINDOW_COLUMNS[0]]
            assert last["peak 1 q (1/A)"] == pytest.approx(CENTRES[-1], rel=0.03)
            assert all(frame["state"] == "ok" for frame in run.fit_frames)
        else:
            assert WINDOW_COLUMNS[0] not in last and run.fit_frames[-1]["window"] is None


def test_the_dialog_offers_the_moving_window_for_one_peak_on_gisaxs_frames_only() -> None:
    from pathlib import Path

    from src.gimap.features.analyze.application import FIT_WINDOW, BatchChoices, SeriesCorrection
    from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog
    from tests.test_analyze_workspace import _app

    _app()

    def dialog(gisaxs: bool, follows: bool, follow: bool = True):
        return BatchExportDialog(frames=3, files=3, stem="run", settings_text="GISAXS",
                                 choices=BatchChoices(fit=FIT_WINDOW, fit_follow=follow), destination=Path("."),
                                 subfolder=True, series=SeriesCorrection(), gisaxs=gisaxs,
                                 curve_options=[("horizontal", "I(qy)")], window_text="I(qy), 1 peak",
                                 window_follows=follows)

    for gisaxs, follows, shown in ((True, True, True), (True, False, False), (False, True, False)):
        page = dialog(gisaxs, follows)
        try:
            page._sync()
            assert page.fit_follow_check.isHidden() is not shown
            assert page.choices().fit_follow is True  # (on by default; it changes nothing where hidden)
        finally:
            page.deleteLater()
    page = dialog(True, True, follow=False)
    try:
        assert page.fit_follow_check.isChecked() is False and page.choices().fit_follow is False
    finally:
        page.deleteLater()
    assert BatchChoices.from_dict({"fit_follow": False}).fit_follow is False and BatchChoices().fit_follow is True


def test_the_methods_paragraph_and_the_record_say_that_the_window_moved() -> None:
    from src.gimap.features.analyze.application.peak_window import fit_peaks_in_window
    from src.gimap.features.analyze.application.window_methods import batch_window_text

    first = fit_peaks_in_window(_cut(0.058), _setup()).record()
    frames = [{"frame": f"f{k}", "state": "ok", "window": (0.035 * s, 0.085 * s)}
              for k, s in enumerate((1.0, 0.8, 0.6), start=1)]
    text = batch_window_text(first, frames, start="previous")
    assert "scaled by q_k/q_1" in text and "the window moved from 0.035–0.085 to 0.021–0.051 Å⁻¹." in text
    fixed = batch_window_text(first, [dict(frame, window=None) for frame in frames], start="previous")
    assert "q_k/q_1" not in fixed
    failed = frames + [{"frame": "f4", "state": "failed", "window": (0.02, 0.05)}]
    said = batch_window_text(first, failed, start="previous")
    assert said.index("q_k/q_1") < said.index("It failed in one of them")


def test_a_frame_whose_peak_jumped_keeps_the_start_of_the_next_frame(tmp_path) -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.application import FIT_WINDOW, BatchChoices, FitStarts, FitTable
    from src.gimap.features.analyze.application.batch_job import FrameOutcome
    from src.gimap.features.analyze.application.batch_report import BatchRun
    from src.gimap.features.analyze.application.peak_window_batch import WINDOW_KEY
    from src.gimap.features.analyze.application.peak_window_follow import WindowFollower
    from src.gimap.features.analyze.presentation.batch_model import BatchModelMixin

    model = SimpleNamespace(chained_starts=None, _remember_batch_preview=lambda run, preview: None)
    run = BatchRun(choices=BatchChoices(tables=False, fit=FIT_WINDOW), destination=tmp_path, stem="series")
    run.window_setup = _setup()
    run.window_follower = WindowFollower.start(run.window_setup)
    run.fit_table, run.starts = FitTable(FIT_WINDOW), FitStarts("previous")
    for number, centre in enumerate((0.058, 0.042), start=1):  # the second: a peak about 28 % further in
        outcome = FrameOutcome(index=number - 1, label=f"f{number}", stem=f"f{number}", window_curve=_cut(centre),
                               number=number)
        BatchModelMixin._window_outcome(model, outcome, run)
        if number == 1:
            kept = run.starts.for_key(WINDOW_KEY)
    assert "the window stayed: the peak moved by 2" in run.fit_table.rows[-1]["note"]
    assert run.starts.for_key(WINDOW_KEY) == kept  # (not the other peak's)


def test_a_trial_of_a_batch_frame_fits_the_window_the_batch_moved_to(tmp_path) -> None:
    from pathlib import Path
    from types import SimpleNamespace

    from src.gimap.features.analyze.application import FIT_WINDOW, BatchChoices, FitStarts, FitTable
    from src.gimap.features.analyze.application.batch_fit import ChainedStarts
    from src.gimap.features.analyze.application.batch_job import FrameOutcome
    from src.gimap.features.analyze.application.batch_report import BatchRun
    from src.gimap.features.analyze.application.peak_window_follow import WindowFollower
    from src.gimap.features.analyze.presentation.batch_model import BatchModelMixin

    setup = _setup()
    choices = BatchChoices(tables=False, fit=FIT_WINDOW)
    model = SimpleNamespace(chained_starts=ChainedStarts(setup, choices.fit_start), peak_window_setup=setup,
                            _remember_batch_preview=lambda run, preview: None)
    run = BatchRun(choices=choices, destination=tmp_path, stem="series")
    run.window_setup, run.window_follower = setup, WindowFollower.start(setup)
    run.fit_table, run.starts = FitTable(FIT_WINDOW), FitStarts(choices.fit_start)
    for number, centre in enumerate(CENTRES, start=1):
        outcome = FrameOutcome(index=number - 1, label=f"f{number}", stem=f"f{number}", window_curve=_cut(centre),
                               number=number, metadata={"source_file": "series.h5", "frame_index": number - 1})
        BatchModelMixin._window_outcome(model, outcome, run)
    last = SimpleNamespace(path=Path("series.h5"), frame_index=len(CENTRES) - 1, summed_frames=())
    moved = BatchModelMixin.window_trial_setup(model, last, choices)
    assert moved is not None and moved.window == pytest.approx(run.fit_frames[-1]["window"])
    other = SimpleNamespace(path=Path("other.h5"), frame_index=0, summed_frames=())
    assert BatchModelMixin.window_trial_setup(model, other, choices) is None  # (a frame no batch fitted)
