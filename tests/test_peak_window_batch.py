"""Batch Export ▸ Fitting ▸ Peaks in a window: the window of Fit Peaks in a Window fitted in every frame, each frame
starting from the one before; Xc and the peaks against frame, NaN with the reason where a frame gave nothing."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.application import FIT_WINDOW, BatchChoices, FitStarts, FitTable, SeriesCorrection
from src.gimap.features.analyze.application.peak_window import (
    NO_WINDOW_CURVE,
    WINDOW_KEY,
    WindowCurve,
    WindowSetup,
    clean_start,
    fit_peaks_in_window,
    window_row,
)
from src.gimap.features.analyze.domain.peak_fit import PSEUDO_VOIGT, shape
from src.gimap.features.analyze.domain.peak_window import HALO_GAUSSIAN
from tests.test_batch_export import batch_page  # noqa: F401  (the fixture)
from tests.test_giwaxs_workspace import _settle

LOW, HIGH = 0.8, 2.2
SETUP = WindowSetup(window=(LOW, HIGH), seeds=(1.40, 1.48), profile=PSEUDO_VOIGT, halo=HALO_GAUSSIAN,
                    halo_min_fwhm=0.25, curve="radial", curve_title="I(q)")
GAPS = (5, 20, 41)
"""Frames of the ramp that have no curve (a frame that failed): their rows are NaN, with the reason."""


def _ramp_frame(index: int, rng) -> tuple[WindowCurve, float]:
    """A film that crystallises from amorphous: two peaks that grow on a halo, and the Xc inside the window."""
    q = np.linspace(0.5, 2.5, 500)
    xc = 0.65 * index / 49
    halo_area = 400.0
    crystal_area = xc / (1.0 - xc) * halo_area
    shift = 0.004 * index / 49  # the lattice relaxes a little
    peaks = crystal_area * (0.6 * shape(q, 1.40 + shift, 0.03, 0.3, PSEUDO_VOIGT)
                            + 0.4 * shape(q, 1.48 + shift, 0.03, 0.3, PSEUDO_VOIGT))
    halo = halo_area * shape(q, 1.5, 0.5, 0.0, "gaussian")
    clean = peaks + halo + 200.0 + 20.0 * (q - 0.5)
    sigma = np.sqrt(clean)
    fine = np.linspace(LOW, HIGH, 20001)  # the truth: the areas inside the window
    inside_peaks = np.trapz(crystal_area * (0.6 * shape(fine, 1.40 + shift, 0.03, 0.3, PSEUDO_VOIGT)
                                            + 0.4 * shape(fine, 1.48 + shift, 0.03, 0.3, PSEUDO_VOIGT)), fine)
    inside_halo = np.trapz(halo_area * shape(fine, 1.5, 0.5, 0.0, "gaussian"), fine)
    curve = WindowCurve("radial", "I(q)", q, clean + rng.normal(0.0, sigma), sigma, f"ramp, frame {index + 1}")
    return curve, inside_peaks / (inside_peaks + inside_halo)


def test_a_fifty_frame_ramp_gives_xc_within_0_03_with_gaps_where_frames_failed() -> None:
    """From amorphous (Xc = 0) to 0.65, three frames dropped: Xc within 0.03 RMS, honest errors, gaps not spikes;
    the amorphous frames do not lead the next ones astray."""
    rng = np.random.default_rng(11)
    table, starts, truth = FitTable(FIT_WINDOW), FitStarts("previous"), []
    for index in range(50):
        curve, xc = _ramp_frame(index, rng)
        truth.append(xc)
        if index in GAPS:
            table.add(window_row(f"frame {index + 1}", SETUP, None, NO_WINDOW_CURVE.format(curve="I(q)")), index + 1)
            continue
        result = fit_peaks_in_window(curve, SETUP, start=starts.for_key(WINDOW_KEY))
        assert result.ok, result.fit.message
        if clean_start(result) is not None:
            starts.remember(WINDOW_KEY, clean_start(result))
        table.add(window_row(f"frame {index + 1}", SETUP, result), index + 1)
    columns = table.columns()
    assert columns[:3] == ["frame", "Xc", "Xc err"] and columns[-1] == "note"
    assert all(list(row) == list(table.rows[0]) for row in table.rows)  # every frame the same columns
    found = np.array([row["Xc"] for row in table.rows])
    gaps = np.zeros(50, dtype=bool)
    gaps[list(GAPS)] = True
    assert np.isnan(found[gaps]).all() and all("no curve I(q)" in table.rows[i]["note"] for i in GAPS)
    assert np.isfinite(found[~gaps]).all()  # also of the amorphous frames: Xc near 0
    assert "no crystalline peak detected" in table.rows[0]["note"]
    error = found[~gaps] - np.asarray(truth)[~gaps]
    assert math.sqrt(float(np.mean(error ** 2))) < 0.03
    pulls = error / np.array([row["Xc err"] for row in table.rows])[~gaps]
    assert 0.6 < float(np.std(pulls)) < 1.5  # the errors say how far off Xc is
    crystalline = ~gaps & (np.asarray(truth) >= 0.1)  # where the peaks are there to be placed
    q1 = np.array([row["peak 1 q (1/A)"] for row in table.rows])[crystalline]
    assert np.all(np.abs(q1 - (1.40 + 0.004 * np.arange(50)[crystalline] / 49)) < 0.002)
    trend = table.trend("Xc", "Xc err")
    assert trend and trend[0][0] == "Xc" and trend[0][3] is not None  # the trend plot with its error bars


def test_a_batch_fits_the_window_of_every_frame_and_says_so(batch_page, tmp_path: Path) -> None:  # noqa: F811
    page = batch_page
    page.view_model.peak_window_setup = WindowSetup(window=(0.95, 1.25), seeds=(1.10,), curve="radial",
                                                    curve_title="I(q)")
    choices = BatchChoices(tables=False, fit=FIT_WINDOW, fit_start="previous", fit_curves=True)
    target = tmp_path / "out"
    page.run_batch(target, choices, stem="run_07")
    _settle(page, lambda: not page._batch and (target / "README.txt").exists())
    lines = (target / "run_07_window_fits.csv").read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("#") and "window: q = 0.95 to 1.25 1/A" in line for line in lines)
    header = next(line for line in lines if not line.startswith("#")).split(",")
    rows = [line.split(",") for line in lines if not line.startswith("#")][1:]
    assert len(rows) == 3 and "Xc" not in header  # no halo: no Xc
    q = [float(row[header.index("peak 1 q (1/A)")]) for row in rows]
    assert all(abs(value - 1.10) < 0.01 for value in q)  # the ring of the synthetic film
    assert len(list((target / "fits").glob("*_window_fit.csv"))) == 3
    first = next(line for line in lines if line.startswith("# first frame in which each peak stands out"))
    assert first.endswith("(area at least 3 x its error): peak 1: " + rows[0][0])  # the ring is there from the start
    readme = (target / "README.txt").read_text(encoding="utf-8")
    assert "run_07_window_fits.csv" in readme and "q window" in readme
    import json

    record = json.loads((target / "run_07_batch.json").read_text(encoding="utf-8"))
    assert record["window_fit"]["window_q_A^-1"] == [0.95, 1.25] and record["choices"]["fit"] == FIT_WINDOW
    assert page.view_model.state.analysis is not None


def test_the_dialog_offers_the_window_only_once_it_is_set_up() -> None:
    from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog
    from src.gimap.features.analyze.presentation.bindings.batch_export import window_setup_text
    from tests.test_analyze_workspace import _app

    _app()

    def dialog(text: str):
        return BatchExportDialog(frames=3, files=3, stem="run", settings_text="GIWAXS",
                                 choices=BatchChoices(fit=FIT_WINDOW), destination=Path("."), subfolder=True,
                                 series=SeriesCorrection(), curve_options=[("radial", "I(q)")], window_text=text)

    plain = dialog("")
    try:
        assert not plain.fit_window_radio.isEnabled() and plain.choices().fit == "none"
    finally:
        plain.deleteLater()
    text = window_setup_text(WindowSetup(window=(0.95, 1.25), seeds=(1.10,), halo=HALO_GAUSSIAN, curve="radial",
                                         curve_title="I(q)"))
    assert text == "I(q), q = 0.95 to 1.25 Å⁻¹, 1 peak, broad Gaussian halo"
    ready = dialog(text)
    try:
        assert ready.fit_window_radio.isEnabled() and ready.choices().fit == FIT_WINDOW
        ready._sync()
        assert ready.fit_targets_label.text().startswith("Window: I(q), q = 0.95")
        assert not ready.fit_start_caption.isHidden() and ready.fit_profile_combo.isHidden()
    finally:
        ready.deleteLater()


@pytest.mark.parametrize("frames, said", [
    ([{"state": "ok", "xc_determined": True}] * 2, "peaks in a window: 2 of 2 frames fitted"),
    ([{"state": "ok", "xc_determined": False}, {"state": "failed", "reason": "This frame has no curve I(q)."}],
     "peaks in a window: 1 of 2 frames fitted — 1 frame(s): This frame has no curve I(q).; "
     "Xc not determined in 1 frame(s): the note column says why"),
    # A phase that appears during the run: the frame its peak first stands out in; one that never does is named.
    ([{"state": "ok", "frame": f"f{n}.tif", "peaks": ["PbI2 001", "peak 2", "peak 3"],
       "seen": ["peak 2"] + (["PbI2 001"] if n >= 3 else [])} for n in (1, 2, 3, 4)],
     "peaks in a window: 4 of 4 frames fitted — PbI2 001 first stands out (area at least 3 × its error) in f3.tif; "
     "peak 3 stands out in no frame (area below 3 × its error)"),
    # The first frame failed: the peaks of the second, the first fitted, are no news.
    ([{"state": "failed", "frame": "f1.tif", "reason": "no curve", "peaks": ["PbI2 001"], "seen": []},
      {"state": "ok", "frame": "f2.tif", "peaks": ["PbI2 001"], "seen": ["PbI2 001"]}],
     "peaks in a window: 1 of 2 frames fitted — 1 frame(s): no curve"),
])
def test_the_end_of_a_batch_says_how_many_windows_were_fitted(frames, said) -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.presentation.batch_texts import fit_end_text

    run = SimpleNamespace(fit_frames=frames, choices=BatchChoices(fit=FIT_WINDOW))
    assert fit_end_text(run) == said


def test_use_in_batch_export_opens_batch_export_with_the_window_fit_chosen(  # noqa: F811
        batch_page, monkeypatch) -> None:
    """Its notice says Batch Export now fits these peaks in every frame: the dialog opens with Fitting ▸ Peaks in a
    window chosen, until a batch has run (then the remembered choice), and not after Replace and reset."""
    from PyQt5.QtWidgets import QDialog

    from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog

    page = batch_page
    page.view_model.peak_window_setup = WindowSetup(window=(0.95, 1.25), seeds=(1.10,), curve="radial",
                                                    curve_title="I(q)")
    page.view_model.peak_window_for_batch = True  # (as Use in Batch Export leaves it)
    chosen = []
    monkeypatch.setattr(BatchExportDialog, "exec_",
                        lambda dialog: chosen.append(dialog.choices().fit) or QDialog.Rejected)
    page.batch_export_dialog()
    page.batch_export_dialog()  # (cancelled: still promised)
    assert chosen == [FIT_WINDOW, FIT_WINDOW]
    page._forget_peak_window()
    assert not page.view_model.peak_window_for_batch


def test_a_peak_on_two_reflections_of_one_phase_keeps_one_label_whichever_is_nearer() -> None:
    """The nearest of 002 and 110 changes with the noise in q from frame to frame; the label joins them by q_hkl."""
    from src.gimap.shared.hkl_labels import hkl_label

    near_110 = {"phase": "P", "hkl": "110", "q_hkl": 1.0018,
                "alternatives": [{"phase": "P", "hkl": "002", "q_hkl": 0.9926},
                                 {"phase": "Q", "hkl": "100", "q_hkl": 1.0}]}
    near_002 = {"phase": "P", "hkl": "002", "q_hkl": 0.9926,
                "alternatives": [{"phase": "P", "hkl": "110", "q_hkl": 1.0018}]}
    assert hkl_label(near_110) == hkl_label(near_002) == "002/110"
    crowded = {"phase": "P", "hkl": "a", "q_hkl": 4.0,
               "alternatives": [{"phase": "P", "hkl": name, "q_hkl": 4.0 + k / 100} for k, name in enumerate("bcd", 1)]}
    assert hkl_label(crowded) == "a/b/c/…" and hkl_label({"phase": "P", "hkl": "001", "q_hkl": 0.9}) == "001"
