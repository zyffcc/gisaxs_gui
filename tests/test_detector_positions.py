"""Combine Detector Positions: frames of one sample with the detector moved fill the module gaps of the frame on
screen. The shift is found from the overlap of the valid pixels (the gaps, fixed on the detector, do not pull it to
zero), applied in whole pixels, the frames combined by dose, checked against each other where both are bright, and
written as a TIFF with its σ frame and a record that reads back. Invented frames."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.features.analyze.application.detector_positions import (
    CANNOT_SCALE, NEEDS_MONITOR, NO_DARK, RATIO_ONLY, REPEATS_AT, PositionChoice, PositionFrame, check_position,
    combine_positions, find_position, read_position, reference_position,
)
from src.gimap.features.analyze.domain.detector_positions import agreement, combine, find_shift, shifted
from src.gimap.shared.detector_io import load_detector_image, write_frame
from tests.test_calibration_folders import folders  # noqa: F401 - the fixture of a test below

H, W = 300, 280
GAP_ROWS = slice(140, 157)
GAP_COLS = slice(130, 137)


def _scene(ring=90.0):
    yy, xx = np.mgrid[-60:H + 60, -60:W + 60]
    r = np.hypot(yy - 110.0, xx - 120.0)
    return (150 * np.exp(-r / 100) + 400 * np.exp(-0.5 * ((r - ring) / 3) ** 2)
            + 250 * np.exp(-0.5 * ((r - 1.7 * ring) / 4) ** 2) + 5)


def _frame(shift, *, dose=1.0, seed=0, ring=90.0):
    """Counts of the detector moved by ``shift``: other(i − Δrow, j − Δcol) shows reference(i, j); the gap rows and
    columns stay on the detector."""
    rows, cols = shift
    window = _scene(ring)[60 + rows:60 + rows + H, 60 + cols:60 + cols + W]
    data = np.random.default_rng(seed).poisson(window * dose).astype(np.int32)
    data[GAP_ROWS, :] = -1
    data[:, GAP_COLS] = -1
    return data


def test_the_shift_is_found_from_the_overlap_and_fills_the_gap():
    reference, moved = _frame((0, 0)), _frame((17, -5), seed=1)
    found = find_shift(reference, reference >= 0, moved, moved >= 0)
    assert found.whole == (17, -5) and found.residual < 0.1 and found.score > 0.9
    data, valid = shifted(moved.astype(float), moved >= 0, *found.whole)
    combined = combine([(reference.astype(float), reference >= 0, 1.0), (data, valid, 1.0)])
    assert combined.valid[GAP_ROWS, 20:120].all()  # the gap rows of the frame on screen are filled there
    assert combined.filled == int(np.count_nonzero(combined.valid & (reference < 0)))
    both = (reference >= 0) & valid
    assert np.allclose(combined.data[both], 0.5 * (reference[both] + data[both]))
    assert agreement(reference.astype(float), reference >= 0, data, valid, 1.0).excess < 0.02


def test_a_frame_combines_by_its_dose_and_a_wrong_sign_shows_in_the_pattern():
    reference, brighter = _frame((0, 0)), _frame((0, 20), dose=3.0, seed=2)
    data, valid = shifted(brighter.astype(float), brighter >= 0, 0, 20)
    combined = combine([(reference.astype(float), reference >= 0, 1.0), (data, valid, 3.0)])
    both = (reference >= 0) & valid
    assert np.allclose(combined.data[both], (reference[both] + data[both]) / 4.0)  # d_ref · ΣI / Σd
    assert np.allclose(combined.sigma[both], np.sqrt(np.maximum(reference[both], 1) + np.maximum(data[both], 1)) / 4)
    assert abs(agreement(reference.astype(float), reference >= 0, data, valid, 1 / 3).ratio - 1) < 0.01
    flipped, flipped_valid = shifted(brighter.astype(float), brighter >= 0, 0, -20)
    assert agreement(reference.astype(float), reference >= 0, flipped, flipped_valid, 1 / 3).excess > 0.1


def _write(path, data, exposure=1.0, monitor=None):
    metadata = {"exposure_time_s": exposure, "pixel_size_x_m": 172e-6, "pixel_size_y_m": 172e-6}
    if monitor is not None:
        metadata.update(monitor=monitor, monitor_source="I0")
    write_frame(path, data, "tiff", metadata)
    return path


def _analysis(path, **corrections):
    frame = read_position(path)
    return SimpleNamespace(path=path, frame_index=0, frame_count=1, raw_data=frame.data, raw_valid=frame.valid,
                           data=frame.data, valid=frame.valid, metadata=frame.metadata, header_values={},
                           corrections=SimpleNamespace(dark_path="", flat_field_path="", **corrections))


def test_the_combined_frame_is_written_with_its_record_and_reads_back(tmp_path):
    first = _write(tmp_path / "film_pos1.tif", _frame((0, 0)))
    second = _write(tmp_path / "film_pos2.tif", _frame((17, -5), seed=3))
    reference = reference_position(_analysis(first))
    moved = read_position(second)
    found = find_position(reference, moved)
    check = check_position(reference, moved, found.rows, found.cols, found=found)
    assert not check.blocked and (check.rows, check.cols) == (17, -5)
    assert check.lines[-1][2] == "ok" and check.agreement.ratio == pytest.approx(1.0, abs=0.02)
    out = tmp_path / "combined"
    path = combine_positions(reference, [PositionChoice(moved, found.rows, found.cols, "found", check, found)], out)
    image = load_detector_image(path)
    assert image.metadata["exposure_time_s"] == 1.0 and image.data.dtype.kind == "f"
    assert np.isfinite(image.data[GAP_ROWS, 20:120]).all()
    record = json.loads(path.with_suffix(".json").read_text())
    reference_input, moved_input = record["inputs"]
    assert moved_input["applied_px"] == {"rows": 17, "cols": -5} and moved_input["shift_px"]["how"] == "found"
    assert len(moved_input["sha256"]) == 64 and record["pixels_filled"] > 0 and record["tiff_readback"] == "verified"
    assert (out / (path.stem + "_sigma.tif")).exists() and record["sigma_frame"] == path.stem + "_sigma.tif"


def test_a_typed_shift_the_overlap_puts_elsewhere_is_said_and_a_dark_frame_is_refused(tmp_path):
    first = _write(tmp_path / "a.tif", _frame((0, 0)))
    second = _write(tmp_path / "b.tif", _frame((17, -5), seed=4))
    reference, moved = reference_position(_analysis(first)), read_position(second)
    found = find_position(reference, moved)
    check = check_position(reference, moved, 20, -5, found=found, typed=True)
    assert any("fits best at Δrow 17.0" in template.format(**values) for template, values, _level in check.lines)
    fraction = check_position(reference, moved, 17.4, -5, typed=True, dq_per_px=0.004)
    assert any(level == "warn" and "0.40 px off, Δq up to 0.0016" in template.format(**values)
               for template, values, level in fraction.lines)
    analysis = _analysis(first)
    analysis.corrections.dark_path = "dark.tif"
    with pytest.raises(ValueError, match="move with the detector"):
        reference_position(analysis)
    assert "photon-counting" in NO_DARK


def test_a_brighter_frame_needs_scaling_and_a_written_monitor_is_read_back(tmp_path):
    first = _write(tmp_path / "a.tif", _frame((0, 0)), monitor=1000.0)
    second = _write(tmp_path / "b.tif", _frame((0, 20), dose=1.3, seed=5), monitor=1000.0)
    reference, moved = reference_position(_analysis(first)), read_position(second)
    assert reference.monitors == {"I0": 1000.0}  # the monitor GIMaP wrote with the frame
    check = check_position(reference, moved, 0, 20, monitor="I0")
    assert check.blocked and check.lines[-1][2] == "stop"  # 30 % brighter than the beam drifts
    scaled = check_position(reference, moved, 0, 20, monitor="I0", scale_to_overlap=True)
    assert not scaled.blocked and scaled.scale == pytest.approx(1.3, rel=0.02)
    path = combine_positions(reference, [PositionChoice(moved, 0, 20, "typed", scaled)], tmp_path, monitor="I0")
    image = load_detector_image(path)
    assert image.metadata["monitor"] == 1000.0 and image.metadata["monitor_source"] == "I0"
    both = np.isfinite(image.data) & (reference.data >= 0)
    assert np.median(image.data[both] / np.maximum(reference.data[both], 1)) == pytest.approx(1.0, abs=0.05)


def test_the_dialog_finds_the_shift_says_the_overlap_and_opens_the_combined_frame(tmp_path, monkeypatch,
                                                                                    qt_application):
    """Add Frames… reads the moved frame and finds its shift; the line under it says the overlap agrees; Combine and
    Open… writes the frame into the chosen folder and hands it to Analyze."""
    from src.gimap.features.analyze.presentation import detector_positions_dialog as dialog_module
    from src.gimap.features.analyze.presentation.detector_positions_dialog import DetectorPositionsDialog

    first = _write(tmp_path / "film_pos1.tif", _frame((0, 0)))
    second = _write(tmp_path / "film_pos2.tif", _frame((0, 22), seed=6))
    opened = []
    dialog = DetectorPositionsDialog(reference_position(_analysis(first)), folder=tmp_path, opened=opened.append)
    try:
        assert not dialog.combine_button.isEnabled() and "Add Frames" in dialog.status_label.text()
        monkeypatch.setattr(dialog_module.QFileDialog, "getOpenFileNames",
                            staticmethod(lambda *args, **kwargs: ([str(second)], "")))
        dialog._add()
        assert dialog.tasks.wait(30)
        assert dialog.frames_list.count() == 1 and dialog.frames_list.item(0).text().startswith("✓")
        assert dialog.rows_box.value() == pytest.approx(0, abs=0.2)
        assert dialog.cols_box.value() == pytest.approx(22, abs=0.2)
        assert "Found from the overlap" in dialog.check_label.text() and "the same pattern" in dialog.check_label.text()
        dialog.rows_box.setValue(5.0)  # a typed shift the overlap does not support
        dialog._timer.timeout.emit()
        assert dialog.tasks.wait(30)
        assert "fits best at" in dialog.check_label.text()
        dialog.rows_box.setValue(0.0)
        dialog.cols_box.setValue(22.0)
        dialog._timer.timeout.emit()
        assert dialog.tasks.wait(30) and dialog.combine_button.isEnabled()
        monkeypatch.setattr(dialog_module.QFileDialog, "getExistingDirectory",
                            staticmethod(lambda *args, **kwargs: str(tmp_path / "out")))
        dialog._combine()
        assert dialog.tasks.wait(30)
        assert opened and opened[0].exists() and opened[0].parent == tmp_path / "out"
    finally:
        dialog.tasks.shutdown(2000)
        dialog.deleteLater()


def test_the_analyze_command_opens_the_dialog_on_the_frame_shown_and_lists_the_result(tmp_path, monkeypatch):
    """Analyze ▸ Combine Detector Positions… starts from the frame on screen (its q per pixel for the fraction line)
    and the combined frame it writes is listed and shown."""
    from src.gimap.features.analyze.presentation import detector_positions_dialog as dialog_module
    from tests.test_analyze_workspace import _context, _done, _page

    first = tmp_path / "film_pos1.tif"
    write_frame(first, _frame((0, 0)), "tiff", {"exposure_time_s": 1.0, "pixel_size_x_m": 172e-6,
                                                "pixel_size_y_m": 172e-6, "energy_kev": 12.0, "distance_m": 2.0})
    combined = tmp_path / "out" / "film_pos1_positions2.tif"
    seen = {}

    def run(dialog):
        seen.update(reference=dialog.reference.path, dq=dialog.dq_per_px)
        combined.parent.mkdir()
        write_frame(combined, _frame((0, 0), seed=9), "tiff", {"exposure_time_s": 1.0})
        dialog.opened(combined)
        return 1

    monkeypatch.setattr(dialog_module.DetectorPositionsDialog, "exec_", run)
    page = _page(_context())
    try:
        page.detector_positions_dialog()  # nothing open yet: says what to do
        assert "Open the frame" in page.status_label.text()
        page.add_paths([first])
        _done(page)
        page.detector_positions_dialog()
        _done(page)
        assert seen["reference"] == first
        assert seen["dq"] == pytest.approx(2 * np.pi * 172e-6 / (12.398419843320026 / 12.0 * 2.0), rel=1e-3)
        assert page.view_model.state.analysis.path == combined
    finally:
        page.dispose()



def _templates(check):
    return [template for template, _values, _level in check.lines]


def test_a_repeating_pattern_takes_the_smallest_move_and_says_the_shift_may_be_off_by_a_period():
    """A lattice of spots matches at every period: of the equal matches the one with the largest overlap (the
    smallest move) is taken, and the check says that the pattern repeats."""
    yy, xx = np.mgrid[0:300, 0:280]
    scene = 5 + 300 * np.exp(-0.5 * (((yy % 40) - 20) ** 2 + ((xx % 40) - 20) ** 2) / 9)
    rng = np.random.default_rng(1)
    reference = rng.poisson(scene).astype(float)
    moved = rng.poisson(np.roll(scene, -13, axis=0)).astype(float)  # moved(i − 13) shows reference(i)
    valid = np.ones(scene.shape, bool)
    found = find_shift(reference, valid, moved, valid)
    assert (round(found.rows), round(found.cols)) == (13, 0) and found.repeat is not None
    frames = [PositionFrame(Path(name), 0, data, valid, 1.0, {}) for name, data in (("a.tif", reference),
                                                                                  ("b.tif", moved))]
    check = check_position(frames[0], frames[1], found.rows, found.cols, found=found)
    assert REPEATS_AT in _templates(check)


def test_scaling_needs_bright_pixels_and_a_monitor_missing_from_one_header_stops(tmp_path):
    """Scale this frame to the overlap cannot pass a frame whose overlap has no bright pixels; a monitor in one header
    only is named instead of a dose a million times off."""
    first = _write(tmp_path / "a.tif", _frame((0, 0)), monitor=1.0e6)
    faint = _write(tmp_path / "b.tif", _frame((0, 20), dose=0.01, seed=7), monitor=1.0e6)
    reference, moved = reference_position(_analysis(first)), read_position(faint)
    scaled = check_position(reference, moved, 0, 20, monitor="I0", scale_to_overlap=True)
    assert scaled.blocked and CANNOT_SCALE in _templates(scaled) and scaled.scale == 1.0
    plain = read_position(_write(tmp_path / "c.tif", _frame((0, 20), seed=8)))
    check = check_position(reference, plain, 0, 20, monitor="I0")
    assert check.blocked and NEEDS_MONITOR in _templates(check)


def test_too_few_bright_regions_give_the_ratio_but_no_verdict_on_the_pattern():
    rng = np.random.default_rng(3)
    scene = np.full((96, 96), 2.0)
    scene[40:50, 40:50] = 500.0  # one bright spot: one block
    valid = np.ones(scene.shape, bool)
    reference, moved = rng.poisson(scene).astype(float), rng.poisson(scene).astype(float)
    found = agreement(reference, valid, moved, valid, 1.0)
    assert found.excess is None and found.ratio == pytest.approx(1.0, abs=0.05)
    frames = [PositionFrame(Path(name), 0, data, valid, 1.0, {}) for name, data in (("a.tif", reference),
                                                                                  ("b.tif", moved))]
    check = check_position(frames[0], frames[1], 0, 0, typed=True)
    assert RATIO_ONLY in _templates(check) and not check.blocked


def test_the_gap_guard_is_applied_on_each_frames_own_grid(tmp_path):
    """Pixels next to a module gap often read wrong; the gap guard of the frame on screen removes them in every frame
    before the shift, where the gap still is."""
    first = _write(tmp_path / "a.tif", _frame((0, 0)))
    reference = reference_position(_analysis(first, gap_guard_px=2))
    assert reference.guard_px == 2 and not reference.valid[138, 20] and reference.valid[137, 20]
    moved = read_position(_write(tmp_path / "b.tif", _frame((17, -5), seed=3)), guard_px=reference.guard_px)
    assert not moved.valid[157, 20] and not moved.valid[158, 20] and moved.valid[159, 20]
    nan_exposure = PositionFrame(Path("c.tif"), 0, moved.data, moved.valid, float("nan"), {})
    assert nan_exposure.dose() == 1.0


def test_an_edit_waits_for_its_check_and_a_listed_file_is_not_added_twice(tmp_path, monkeypatch, qt_application):
    from src.gimap.features.analyze.presentation import detector_positions_dialog as dialog_module
    from src.gimap.features.analyze.presentation.detector_positions_dialog import DetectorPositionsDialog

    first = _write(tmp_path / "film_pos1.tif", _frame((0, 0)))
    second = _write(tmp_path / "film_pos2.tif", _frame((0, 22), seed=6))
    dialog = DetectorPositionsDialog(reference_position(_analysis(first)), folder=tmp_path)
    try:
        monkeypatch.setattr(dialog_module.QFileDialog, "getOpenFileNames",
                            staticmethod(lambda *args, **kwargs: ([str(second)], "")))
        dialog._add()
        assert dialog.tasks.wait(30) and dialog.combine_button.isEnabled()
        dialog.cols_box.setValue(30.0)  # until the overlap is checked for the new shift, nothing is combined
        assert not dialog.combine_button.isEnabled() and dialog.entries[0]["check"] is None
        dialog._timer.timeout.emit()
        assert dialog.tasks.wait(30) and dialog.entries[0]["check"].cols == 30
        dialog._add()  # the same file again
        assert dialog.frames_list.count() == 1 and "Listed already: film_pos2.tif" in dialog.status_label.text()
    finally:
        dialog.tasks.shutdown(2000)
        dialog.deleteLater()


def _combined(tmp_path, out=None, **reference_metadata):
    first = _write(tmp_path / "film_pos1.tif", _frame((0, 0)))
    second = _write(tmp_path / "film_pos2.tif", _frame((17, -5), seed=3))
    analysis = _analysis(first)
    analysis.metadata.update(reference_metadata)
    reference = reference_position(analysis)
    moved = read_position(second)
    found = find_position(reference, moved)
    check = check_position(reference, moved, found.rows, found.cols, found=found)
    choice = PositionChoice(moved, found.rows, found.cols, "found", check, found)
    return first, combine_positions(reference, [choice], out or tmp_path / "combined")


class _Files:
    def load(self, path, index):
        assert index == 0
        return load_detector_image(Path(path))


def _pixels(image):
    from src.gimap.features.analyze.domain.validity import valid_pixels
    from src.gimap.shared.detector_io.models import detector_values

    data = detector_values(image.data)
    return data, valid_pixels(data, image.mask, negatives_valid=data.dtype.kind == "f")


def test_the_combined_frame_says_so_in_its_record_csv_and_methods_and_keeps_the_reference_angle(tmp_path):
    """Read again, a combined frame is known by its pixels (not by its name): the number of positions, its record and
    σ frame; the αi of the reference's header comes with it. The export record, the CSV header and the Methods text
    say that it is combined and at which dose its counts are."""
    from src.gimap.features.analyze.infrastructure.adapters.csv_export import _frame_lines
    from src.gimap.shared.methods_text import _exposure, render

    _first, path = _combined(tmp_path, incidence_deg=0.4, incidence_source="header alpha_i")
    image = load_detector_image(path)
    combined = image.metadata["combined_positions"]
    assert {key: combined[key] for key in ("frames", "record", "sigma")} == {
        "frames": 2, "record": path.stem + ".json", "sigma": path.stem + "_sigma.tif"}
    assert image.metadata["incidence_deg"] == 0.4 and "film_pos1.tif" in image.metadata["incidence_source"]
    assert load_detector_image(path.parent / combined["sigma"]).metadata["sigma_of"] == path.name
    changed = path.parent / "changed.tif"  # other pixels under the same header: not the frame GIMaP combined
    data, _valid = _pixels(image)
    info = json.loads(path.with_suffix(".json").read_text())["gimap_detector_positions"]
    write_frame(changed, np.where(np.isfinite(data), data + 1, data), "tiff", {"gimap_detector_positions": info})
    assert "combined_positions" not in load_detector_image(changed).metadata
    lines = _frame_lines({"frame_index": 0, "frame_count": 1, "combined_positions": combined})
    assert any("combined from 2 detector positions" in line and combined["record"] in line for line in lines)
    said = render(_exposure({"combined_positions": combined, "header_values": {"exposure_time_s": 1.0}})[0])
    assert "combined from 2 frames" in said and "dose of the first frame (exposure 1 s)" in said
    assert combined["record"] not in said  # (a local file name is no part of a paper's Methods)


def test_a_combined_frame_takes_its_own_sigma_frame_and_another_frame_refuses_it(tmp_path):
    """In Automatic mode a combined frame is analysed with the σ of its counts (not the pixel scatter), unless a dark
    or background frame is subtracted; its σ frame chosen by hand for another frame is refused."""
    from dataclasses import replace

    from src.gimap.features.analyze.application import AnalyzeFrame, Corrections
    from src.gimap.features.analyze.application.frame_preprocessing import own_sigma

    first, path = _combined(tmp_path)
    image, sigma_path = load_detector_image(path), path.parent / (path.stem + "_sigma.tif")
    data, valid = _pixels(image)
    analyze, plain = AnalyzeFrame(_Files(), None), Corrections(bad_pixels=False)
    common = {"metadata": image.metadata, "path": path}
    analyze.correct_pixels(common, data, valid, plain, None, None)
    assert common["error_model_used"] == "sigma" and Path(common["corrections"].sigma_path) == sigma_path
    sigma = load_detector_image(sigma_path).data
    kept = common["valid"]
    np.testing.assert_allclose(common["pixel_variance"][kept], sigma[kept].astype(float) ** 2, rtol=1e-5)
    assert own_sigma(replace(plain, dark_path="dark.tif"), common).error_model == "auto"
    assert own_sigma(plain, dict(common, summed_frames=[(path, 0)])).error_model == "auto"
    assert own_sigma(plain, common, mirrored=True).error_model == "auto"
    replaced = tmp_path / "elsewhere" / path.name  # its name, other pixels: not the frame the σ frame belongs to
    replaced.parent.mkdir()
    write_frame(replaced, _frame((3, 3), seed=7), "tiff", {"exposure_time_s": 1.0})
    data, valid = _pixels(load_detector_image(replaced))
    with pytest.raises(ValueError, match="other pixels"):
        analyze.correct_pixels({"metadata": load_detector_image(replaced).metadata, "path": replaced}, data, valid,
                               replace(plain, error_model="sigma", sigma_path=str(sigma_path)), None, None)
    renamed = path.parent / "merged.tif"  # renamed: still known by its pixels, and its σ frame still its own
    path.rename(renamed)
    common = {"metadata": load_detector_image(renamed).metadata, "path": renamed}
    analyze.correct_pixels(common, data, valid, plain, None, None)
    assert common["error_model_used"] == "sigma"
    other = load_detector_image(first)
    data, valid = _pixels(other)
    chosen = replace(plain, error_model="sigma", sigma_path=str(sigma_path))
    with pytest.raises(ValueError, match="was written for"):
        analyze.correct_pixels({"metadata": other.metadata, "path": first}, data, valid, chosen, None, None)
    write_frame(sigma_path, np.ones(data.shape, np.float32), "tiff", {"gimap_sigma_of": "other.tif"})
    common = {"metadata": load_detector_image(renamed).metadata, "path": renamed}
    analyze.correct_pixels(common, *_pixels(load_detector_image(renamed)), plain, None, None)
    assert common["error_model_used"] == "scatter"  # another frame's σ beside it: Automatic keeps the scatter


def test_the_combined_frame_opens_with_the_calibration_and_angle_of_the_frame_shown(tmp_path, monkeypatch):
    """Written into another folder, the combined frame keeps the calibration beside the reference (copied beside it)
    and the αi typed for the reference; the Data step says it is combined and that its σ frame gives the error bars."""
    from src.gimap.features.analyze.presentation import detector_positions_dialog as dialog_module
    from src.gimap.features.analyze.presentation.bindings import workspace
    from tests.test_analyze_workspace import _context, _done, _page

    toasts = []
    monkeypatch.setattr(workspace, "show_toast", lambda _parent, text, **options: toasts.append((text, options)))
    data = tmp_path / "data"
    data.mkdir()
    first = _write(data / "film_pos1.tif", _frame((0, 0)))
    second = _write(data / "film_pos2.tif", _frame((17, -5), seed=3))
    (data / "film.poni").write_text("\n".join([
        "poni_version: 2", "Detector: Detector",
        f'Detector_config: {{"pixel1": 0.000172, "pixel2": 0.000172, "max_shape": [{H}, {W}]}}',
        "Distance: 2.0", "Poni1: 0.0189", "Poni2: 0.0206", "Rot1: 0", "Rot2: 0", "Rot3: 0", "Wavelength: 1e-10"]))
    out = tmp_path / "out"

    def run(dialog):
        moved = read_position(second, guard_px=dialog.reference.guard_px)
        found = find_position(dialog.reference, moved)
        check = check_position(dialog.reference, moved, found.rows, found.cols, found=found)
        choice = PositionChoice(moved, found.rows, found.cols, "found", check, found)
        dialog.opened(combine_positions(dialog.reference, [choice], out))
        return 1

    monkeypatch.setattr(dialog_module.DetectorPositionsDialog, "exec_", run)
    page = _page(_context())
    try:
        page.add_paths([first])
        _done(page)
        assert page.view_model.state.analysis.resolution.how == "file"
        page._use_incidence(0.35)
        _done(page)
        page.detector_positions_dialog()
        _done(page)
        analysis = page.view_model.state.analysis
        assert analysis.path.parent == out and (out / (analysis.path.stem + ".poni")).is_file()
        assert analysis.resolution.how == "file" and analysis.geometry.incidence_deg == pytest.approx(0.35)
        assert page.incidence_carried() is None and analysis.error_model_used == "sigma"
        assert "2 detector positions" in page.sum_summary.text() and "σ frame" in page.sum_summary.text()
        said, options = next(toast for toast in toasts if "Combined frame saved" in toast[0])
        assert "copied beside it" in said and "αi 0.35°" in said and options["timeout_ms"] == 0
    finally:
        page.dispose()


def test_a_calibration_file_is_confirmed_only_for_a_folder_inside_the_data(folders, tmp_path):
    """A calibration file used for the frame shown is confirmed for the gimap_analysis folder beside it; another folder,
    which may hold other experiments' frames, gets the calibration beside the combined frame alone."""
    from tests.test_calibration_folders import _analysis as shown

    page, profiles, first, _second, calibration = folders
    page.choose_mode("transmission")
    page.add_paths([first])
    shown(page, geometry=False)
    assert page.load_poni(str(calibration))
    analysis = shown(page)
    inside = first.parent / "gimap_analysis" / "ring_001_positions2.tif"
    elsewhere = tmp_path / "desk" / "ring_001_positions2.tif"
    for path in (inside, elsewhere):
        path.parent.mkdir()
    name = analysis.resolution.profile.name
    assert "is used for it too" in " ".join(page._carry_to_combined(analysis, inside))
    assert profiles.find(name).confirmed_for(inside.parent) and not inside.with_suffix(".poni").exists()
    assert "copied beside it" in " ".join(page._carry_to_combined(analysis, elsewhere))
    assert not profiles.find(name).confirmed_for(elsewhere.parent)
    assert elsewhere.with_suffix(".poni").read_bytes() == calibration.read_bytes()
