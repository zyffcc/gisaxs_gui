"""Batch Export ▸ Fitting ▸ Orientation of the I(χ) ring: the ring of the I(χ) window in every GIWAXS frame — Hermans f
with its systematic range, f_iso and rDoC, against frame; no f where the ring does not stand above the background or
its moment is outside [−0.5, 1], and a note in the table when rDoC of the frames cannot be compared. The background
under a ring follows a curved baseline. Frames are synthetic."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application import FIT_ORIENTATION, BatchChoices, SeriesCorrection
from src.gimap.features.analyze.application.batch_orientation import (
    NO_EXCESS,
    NO_RING,
    OrientationSetup,
    edge_centre,
    frame_orientation,
    orientation_comments,
    orientation_row,
    rdoc_cautions,
    ring_stands,
)
from src.gimap.shared.orientation_notes import NO_RING_BELOW
from src.gimap.features.analyze.domain.ring_background import (
    BACKGROUND_CURVED,
    BACKGROUND_PEAK,
    local_background,
    ring_excess,
)
from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH
from tests.test_batch_export import batch_page  # noqa: F401  (the fixture)
from tests.test_giwaxs_workspace import _settle

LAMELLAR = (0.37, 0.43)
"""The q window of the lamellar ring at 0.40 Å⁻¹ along the surface normal (FWHM 15° in χ)."""


def _analysis(amplitude: float, *, seed: int = 4, window=LAMELLAR, exposure: float = 1.0, steep: bool = True,
              polarised: bool = False):
    """A synthetic GIWAXS frame reduced with its I(χ) window: the lamellar ring of the batch frames, ``amplitude``
    times as strong, on the steep small-angle tail of the batch frames (or on flat counts); ``polarised``: with the
    synchrotron polarisation (f = 0.99) the reduction assumes at this wavelength and divides out."""
    from src.gimap.features.analyze.domain import GiwaxsSettings
    from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps, reduce_giwaxs
    from src.gimap.features.analyze.domain.intensity import polarization_factor
    from src.gimap.shared.geometry import DetectorGeometry
    from src.gimap.shared.geometry.q_mapping import lab_rays

    geometry = DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1], WAVELENGTH, 0.2)
    maps = giwaxs_maps(SHAPE, geometry)
    q, chi = maps.q.astype(float), np.abs(maps.chi_deg.astype(float))
    ring = np.exp(-4 * np.log(2) * (q - 0.40) ** 2 / 0.03 ** 2) * np.exp(-(chi ** 2) / (2 * 15.0 ** 2))
    background = 30.0 + 300.0 * np.exp(-q / 0.25) if steep else np.full(q.shape, 100.0)
    factor = 1.0
    if polarised:
        rows, columns = np.indices(SHAPE)
        rays = lab_rays(geometry, (columns + 0.5 - geometry.beam_center_x_px) * PIXEL,
                        (geometry.beam_center_y_px - rows - 0.5) * PIXEL)
        factor = polarization_factor(*rays, 0.99)
    image = np.random.default_rng(seed).poisson((background + 600.0 * amplitude * ring) * factor)
    image = image.astype(np.float32)
    reduction = reduce_giwaxs(image, np.ones(image.shape, dtype=bool), geometry, GiwaxsSettings(chi_q_window=window))
    return SimpleNamespace(reduction=reduction, geometry=geometry, header_values={"exposure_time_s": exposure},
                           corrections=SimpleNamespace(lorentz=False, maximum=None), raw_data=None, data=image,
                           valid=np.ones(image.shape, dtype=bool), filled_pixels=None, summed_frames=(),
                           normalisation=None, metadata={})


def test_a_ring_that_grows_gives_rdoc_from_zero_and_its_f_once_it_stands_above_the_background() -> None:
    """An amorphous start (no ring), then the same face-on texture growing: rDoC rises with the ring from about 0,
    f is the same in every frame with a ring (within the systematic ranges; within 0.05 once the ring stands well above
    the background, where the ranges hold the true f), and the frame without one has no f, with the reason."""
    setup = OrientationSetup(LAMELLAR)
    rows = [frame_orientation(_analysis(amplitude, seed=index, polarised=True), setup, f"frame {index + 1}")["row"]
            for index, amplitude in enumerate((0.0, 0.25, 0.5, 1.0, 2.0))]
    first, grown = rows[0], rows[1:]
    assert math.isfinite(first["rDoC"]) and abs(first["rDoC"]) < 3 * first["rDoC err"] + 1e-12
    assert math.isnan(first["f measured"]) and first["note"].startswith("f not determined")
    assert math.isfinite(first["f_iso"])  # (the reference is drawn in every frame)
    rdoc = np.array([row["rDoC"] for row in grown])
    errors = np.array([row["rDoC err"] for row in grown])
    assert np.all(np.diff(rdoc) > 0)
    ratio = rdoc[-1] / rdoc[0]  # (proportional to the ring: 2 / 0.25, within the ratio's error)
    assert abs(ratio - 8.0) < 3 * ratio * math.hypot(errors[-1] / rdoc[-1], errors[0] / rdoc[0])
    f = np.array([row["f measured"] for row in grown])
    assert np.all(np.isfinite(f)) and np.ptp(f[1:]) < 0.05  # one texture: one f
    assert max(row["f sys low"] for row in grown) <= min(row["f sys high"] for row in grown)
    polar = np.linspace(0.0, math.pi / 2, 20001)  # (the texture: a Gaussian of 15° about the normal)
    weight = np.exp(-np.degrees(polar) ** 2 / (2 * 15.0 ** 2)) * np.sin(polar)
    true_f = 1.5 * float(np.sum(weight * np.cos(polar) ** 2) / np.sum(weight)) - 0.5
    assert all(row["f sys low"] <= true_f <= row["f sys high"] for row in grown[1:])
    for row in grown:
        assert row["f measured"] > row["f_iso"] + 0.2  # along the normal, far from an isotropic ring
        assert row["f sys low"] <= row["f measured"] <= row["f sys high"]
        assert row["alpha_i (deg)"] == pytest.approx(0.2) and row["exposure (s)"] == 1.0
        assert row["background source"] == BACKGROUND_CURVED and row["frame"].startswith("frame ")
        assert "edge" not in row["note"]


@pytest.mark.parametrize("seed", range(4))
def test_a_frame_without_a_ring_gives_no_f_whatever_its_background(seed: int) -> None:
    """Counts flat on the detector are not flat once divided by the polarisation factor; neither they nor the steep
    tail make a ring."""
    for steep, window in ((False, (1.04, 1.16)), (True, LAMELLAR)):
        found = frame_orientation(_analysis(0.0, seed=seed, window=window, steep=steep), OrientationSetup(window), "f")
        row = found["row"]
        assert math.isnan(row["f measured"]) and row["note"].startswith("f not determined"), row["note"]
        assert math.isnan(row["f pole model"]) and math.isfinite(row["rDoC"])
        assert not (found["points"] or {}).get("model_chi")  # (no model drawn where the row has none)


def test_a_ring_beside_the_middle_of_its_window_is_said_to_lie_partly_outside() -> None:
    row = frame_orientation(_analysis(1.0, window=(0.39, 0.45)), OrientationSetup((0.39, 0.45)), "f")["row"]
    assert math.isfinite(row["f measured"]) and "q = 0.40" in row["note"] and "is near or past the edge" in row["note"]
    assert edge_centre(0.40, (0.37, 0.43)) is None and edge_centre(0.42, (0.37, 0.43)) == 0.42
    assert edge_centre(0.30, (0.37, 0.43)) == 0.30 and edge_centre(None, (0.37, 0.43)) is None


def test_a_ring_stands_only_on_a_known_error_and_above_its_sides() -> None:
    assert ring_stands(10.0, 1.0, {"sigmas": 8.0}) is None
    assert ring_stands(10.0, 1.0, None) is None  # (a reduction without the comparison: rDoC alone)
    assert ring_stands(10.0, float("nan"), {"sigmas": 8.0}) == NO_RING
    assert ring_stands(2.0, 1.0, {"sigmas": 8.0}) == NO_RING
    assert ring_stands(-1.0, 1.0, {"sigmas": 8.0}) == NO_RING  # (barely below: no ring, or the background too high)
    assert ring_stands(-30.0, 1.0, {"sigmas": 8.0}) == NO_RING_BELOW  # (far below: measured where it is higher)
    assert ring_stands(10.0, 1.0, {"sigmas": 2.0}) == NO_EXCESS.format(sector="15")


def test_an_f_outside_its_range_is_not_reported() -> None:
    fit = SimpleNamespace(measured_moment=(1.11, 0.01, 0.9), herman_isotropic=0.1, ok=True, quality_reasons=(),
                          values={"herman": 0.9}, errors={}, chi2_red=1.0, message="")
    result = SimpleNamespace(fit=fit, relative_crystallinity={"measured": 10.0, "measured_err": 1.0},
                             background=5.0, background_source=BACKGROUND_PEAK, systematics={"range": (0.9, 1.2)})
    row = orientation_row("frame", result, excess={"sigmas": 9.0}, saturated=0)
    assert math.isnan(row["f measured"]) and math.isnan(row["f sys high"]) and math.isnan(row["f pole model"])
    assert row["rDoC"] == 10.0 and row["f_iso"] == 0.1 and row["saturated pixels"] == 0
    assert row["note"].startswith("f not determined: the moment of the measured chi bins, 1.11, is outside")


def test_the_baseline_under_a_ring_bends_with_a_steep_tail_and_stays_straight_on_flat_counts() -> None:
    q = np.linspace(0.25, 0.55, 300)
    rng = np.random.default_rng(1)
    for tail, source in ((30 + 300 * np.exp(-q / 0.25), BACKGROUND_CURVED), (np.full(q.shape, 100.0), BACKGROUND_PEAK)):
        exact = float(np.interp(0.40, q, tail))
        values = tail + 15.0 * np.exp(-0.5 * ((q - 0.40) / 0.0127) ** 2)
        sigma = np.sqrt(values / 400.0)
        found = local_background(q, values + rng.normal(0.0, 1.0, q.size) * sigma, sigma, 0.37, 0.43)
        assert found.source == source and abs(found.value - exact) < 3 * found.sigma
        assert found.centre == pytest.approx(0.40, abs=0.002)


def test_a_ring_narrow_in_chi_stands_above_its_sides_in_its_sector() -> None:
    from src.gimap.features.analyze.domain.curve_errors import pixel_errors

    rng = np.random.default_rng(3)
    q, chi = rng.uniform(0.34, 0.46, 200_000), rng.uniform(0.0, 90.0, 200_000)
    flat = rng.poisson(100.0, q.size).astype(float)
    assert ring_excess(q, chi, flat, pixel_errors(True), 0.37, 0.43)["sigmas"] < 3.0
    spot = (q >= 0.37) & (q <= 0.43) & (chi >= 31.0) & (chi <= 43.0)
    found = ring_excess(q, chi, flat + np.where(spot, rng.poisson(4.0, q.size), 0.0), pixel_errors(True), 0.37, 0.43)
    assert found["sigmas"] > 3.0 and found["chi_deg"] == [30.0, 45.0] and found["all_sigmas"] < found["sigmas"]


def test_dividing_by_a_monitor_alone_leaves_the_exposure_caution() -> None:
    analysis = _analysis(1.0)
    analysis.normalisation = SimpleNamespace(term=lambda name: 1.0 if name == "monitor" else None)
    assert frame_orientation(analysis, OrientationSetup(LAMELLAR), "f")["exposure_divided"] is False
    analysis.normalisation = SimpleNamespace(term=lambda name: 1.0 if name == "exposure_time_s" else None)
    found = frame_orientation(analysis, OrientationSetup(LAMELLAR), "f")
    assert found["exposure_divided"] is True and found["corrections"]["polarization"] is not None


def test_an_isotropic_ring_has_the_f_of_an_isotropic_ring() -> None:
    from src.gimap.features.analyze.domain import GiwaxsSettings
    from src.gimap.features.analyze.domain.giwaxs import reduce_giwaxs
    from tests.test_assistant_calibration import giwaxs_frame  # the batch frames: an isotropic ring at 1.10 Å⁻¹

    analysis = _analysis(0.0, window=(1.04, 1.16))
    image = giwaxs_frame(seed=2)
    analysis.reduction = reduce_giwaxs(image, np.ones(image.shape, dtype=bool), analysis.geometry,
                                       GiwaxsSettings(chi_q_window=(1.04, 1.16)))
    analysis.data = image
    row = frame_orientation(analysis, OrientationSetup((1.04, 1.16)), "frame")["row"]
    assert math.isfinite(row["f measured"]) and abs(row["f measured"] - row["f_iso"]) < 0.05


def test_rdoc_of_frames_at_other_exposures_or_angles_is_said_not_comparable() -> None:
    rows = [{"exposure (s)": 0.1, "alpha_i (deg)": 0.2}, {"exposure (s)": 1.0, "alpha_i (deg)": 0.2}]
    said = rdoc_cautions(rows, exposure_divided=False)
    assert len(said) == 1 and "exposure times differ" in said[0] and "f is not affected" in said[0]
    assert rdoc_cautions(rows, exposure_divided=True) == []
    angles = [{"exposure (s)": 1.0, "alpha_i (deg)": 0.12}, {"exposure (s)": 1.0, "alpha_i (deg)": 0.2}]
    assert "incidence angles differ" in rdoc_cautions(angles, exposure_divided=False)[0]
    same = [{"exposure (s)": 1.0, "alpha_i (deg)": 0.2, "saturated pixels": 0, "note": ""}] * 3
    lines = orientation_comments(OrientationSetup(LAMELLAR), same, exposure_divided=False,
                                 corrections={"polarization": 0.99, "polarization_source": "assumed"})
    assert lines[0].startswith("ring: q = 0.37 to 0.43 1/A, the same window in every frame")
    assert "ring pixels divided by the polarisation factor (P = 0.99, assumed)" in lines
    assert any("intensity units x 1/A x rad" in line for line in lines)
    assert not any("not directly comparable" in line or "of 3 frames" in line for line in lines)
    marked = [{**same[0], "saturated pixels": 4, "note": "the ring's centre in I(q), q = 0.42 1/A, is near or past "
                                                         "the edge of the q window: part"}, *same[1:]]
    lines = orientation_comments(OrientationSetup(LAMELLAR), marked, exposure_divided=True)
    assert "ring pixels not divided by a polarisation factor" in lines
    assert sum(line.startswith("1 of 3 frames") for line in lines) == 2


def test_a_batch_writes_the_orientation_of_every_frame(batch_page, tmp_path: Path) -> None:  # noqa: F811
    page = batch_page
    page.view_model.orientation_setup = OrientationSetup(LAMELLAR)
    page.view_model.set_chi_window(*LAMELLAR)
    choices = BatchChoices(tables=False, fit=FIT_ORIENTATION, fit_curves=True)
    target = tmp_path / "out"
    page.run_batch(target, choices, stem="run_07")
    _settle(page, lambda: not page._batch and (target / "README.txt").exists())
    lines = (target / "run_07_orientation_fits.csv").read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("#") and "ring: q = 0.37 to 0.43 1/A" in line for line in lines)
    header = next(line for line in lines if not line.startswith("#")).split(",")
    rows = [line.split(",") for line in lines if not line.startswith("#")][1:]
    assert len(rows) == 3 and header[:2] == ["frame", "frame number"] and header[-1] == "note"
    f = [float(row[header.index("f measured")]) for row in rows]
    iso = [float(row[header.index("f_iso")]) for row in rows]
    assert all(value > reference + 0.2 for value, reference in zip(f, iso))  # the lamellar ring lies along the normal
    rdoc = [float(row[header.index("rDoC")]) for row in rows]
    assert rdoc[2] > rdoc[0]  # (the frames are 1.0, 1.2 and 1.4 times as strong)
    assert len(list((target / "fits").glob("*_orientation_fit.csv"))) == 3
    readme = (target / "README.txt").read_text(encoding="utf-8")
    assert "run_07_orientation_fits.csv" in readme and "Hermans moment" in readme
    record = json.loads((target / "run_07_batch.json").read_text(encoding="utf-8"))
    assert record["orientation_fit"]["q_window_A^-1"] == [0.37, 0.43] and record["choices"]["fit"] == FIT_ORIENTATION
    assert any(line.startswith("# ring pixels") for line in lines)


def test_the_dialog_offers_the_orientation_only_with_a_ring_and_not_for_gisaxs() -> None:
    from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog
    from src.gimap.features.analyze.presentation.batch_orientation_texts import orientation_setup_text
    from tests.test_analyze_workspace import _app

    _app()

    def dialog(text: str, gisaxs: bool = False):
        return BatchExportDialog(frames=3, files=3, stem="run", settings_text="GIWAXS",
                                 choices=BatchChoices(fit=FIT_ORIENTATION), destination=Path("."), subfolder=True,
                                 series=SeriesCorrection(), curve_options=[("radial", "I(q)")], gisaxs=gisaxs,
                                 orientation_text=text)

    plain = dialog("")
    try:
        assert not plain.fit_orientation_radio.isEnabled() and plain.choices().fit == "none"
        assert plain.fit_orientation_radio.toolTip().startswith("Drag the purple band over I(q) onto a ring first")
    finally:
        plain.deleteLater()
    text = orientation_setup_text(OrientationSetup(LAMELLAR))
    assert text == "q = 0.3700 to 0.4300 Å⁻¹, Gaussian + isotropic, Along the normal (χ0 = 0°)"
    ready = dialog(text)
    try:
        assert ready.fit_orientation_radio.isEnabled() and ready.choices().fit == FIT_ORIENTATION
        ready._sync()
        assert ready.fit_targets_label.text().startswith("Ring: q = 0.3700 to 0.4300 Å⁻¹")
        assert ready.fit_start_caption.isHidden()  # (every frame on its own)
    finally:
        ready.deleteLater()
    gisaxs = dialog(text, gisaxs=True)
    try:
        assert gisaxs.fit_orientation_radio.isHidden() and gisaxs.choices().fit != FIT_ORIENTATION
    finally:
        gisaxs.deleteLater()


@pytest.mark.parametrize("frames, said", [
    ([{"state": "ok", "f_determined": True}] * 2, "orientation of the ring: 2 of 2 frames"),
    ([{"state": "ok", "f_determined": False}, {"state": "failed", "reason": "This frame has no I(χ) ring."}],
     "orientation of the ring: 1 of 2 frames — 1 frame(s): This frame has no I(χ) ring.; "
     "f not determined in 1 frame(s): the note column says why"),
])
def test_the_end_of_a_batch_says_in_how_many_frames_the_ring_was_measured(frames, said) -> None:
    from src.gimap.features.analyze.presentation.batch_texts import fit_end_text

    assert fit_end_text(SimpleNamespace(fit_frames=frames, choices=BatchChoices(fit=FIT_ORIENTATION))) == said


def test_the_texts_have_chinese() -> None:
    from src.gimap.app.presentation.i18n import ZH
    from src.gimap.features.analyze.application import batch_orientation
    from src.gimap.features.analyze.presentation import batch_dialog, batch_orientation_texts

    texts = [batch_dialog.ORIENTATION_FIRST, batch_dialog.ORIENTATION_LINE, batch_orientation_texts.ORIENTATION_SETUP,
             batch_orientation_texts.ORIENTATION_NOT_MEASURED, batch_orientation_texts.ORIENTATION_POLE,
             batch_orientation.NO_RING, batch_orientation.NO_RING_CURVE, *batch_orientation.TEMPLATES,
             batch_orientation.INCOMPLETE, "Orientation of the I(χ) ring", BACKGROUND_CURVED]
    for text in texts:
        assert text in ZH and ZH[text] != text, text


def test_a_note_with_values_is_said_in_chinese() -> None:
    from src.gimap.app.presentation.i18n import DEFAULT_LANGUAGE, apply_language
    from src.gimap.features.analyze.application.batch_orientation import AT_EDGE
    from src.gimap.features.analyze.presentation.texts import message_text

    apply_language("zh")
    try:
        shown = message_text(AT_EDGE.format(q="0.42"))
        assert shown.startswith("环在 I(q) 中的中心 q = 0.42 Å⁻¹") and "rDoC 偏低" in shown
    finally:
        apply_language(DEFAULT_LANGUAGE)


def test_results_orientation_of_one_frame_applies_the_same_test_of_a_ring() -> None:
    """The frame on screen gets the batch's answer: no measured f where no ring stands above the background."""
    from src.gimap.features.analyze.application.pole_figure import pole_figure, pole_figure_csv
    from src.gimap.features.analyze.presentation.indexing_texts import pole_result_text
    from tests.test_analyze_workspace import _app

    _app()
    empty = pole_figure(_analysis(0.0, window=(1.04, 1.16), steep=False))
    assert empty.ring_note and empty.ring_note.startswith("f not determined")
    text = pole_result_text(empty)
    assert "f not determined" in text and "Measured f =" not in text and "rDoC" in text
    assert "# pole figure summary: f not determined" in pole_figure_csv(empty)
    ring = pole_figure(_analysis(1.0))
    assert ring.ring_note is None and "Measured f =" in pole_result_text(ring)
    # A background typed in that the ring does not stand above is named as such, and a ring without f gets no range
    # of f beside it (no "f lies between" next to "f not determined").
    from dataclasses import replace

    given = pole_figure(_analysis(1.0), background=10.0 * ring.background + 10.0)  # (above the ring itself)
    assert given.ring_note.endswith("(the ring does not stand above the background you gave)")
    wide = replace(empty, systematics={**empty.systematics, "range": (0.50, 0.85)})
    assert wide.ring_note and "f lies between" not in pole_result_text(wide)
    assert "f lies between 0.50 and 0.85" in pole_result_text(replace(ring, systematics={**ring.systematics,
                                                                                       "range": (0.50, 0.85)}))


def test_try_on_this_frame_has_the_ring_before_ok(batch_page, monkeypatch) -> None:  # noqa: F811
    """The dialog's Try fits the ring of the frame on screen before the batch is started."""
    from PyQt5.QtWidgets import QDialog

    from src.gimap.features.analyze.presentation.batch_dialog import BatchExportDialog

    page, seen = batch_page, []
    page.view_model.orientation_setup = None
    monkeypatch.setattr(BatchExportDialog, "exec_",
                        lambda dialog: seen.append(page.view_model.orientation_setup) or QDialog.Rejected)
    page.batch_export_dialog()
    assert seen and seen[0] is not None and seen[0].window[0] < seen[0].window[1]
