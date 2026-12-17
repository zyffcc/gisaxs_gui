"""Non-uniform scans need a verifiable choice of sample angle, including repeats."""

from dataclasses import replace
import json

import h5py
import numpy as np
import pytest

from src.gimap.features.xrr.application import (
    ExportXrrCurveRequest, ExtractXrrSeries, InspectXrrSeries, XrrSeriesSpec,
)
from src.gimap.features.xrr.application.export_record import xrr_export_record
from src.gimap.features.xrr.infrastructure import LocalXrrSeriesRepository
from src.gimap.features.xrr.infrastructure.serialization import result_from_payload, result_to_payload
from tests.test_xrr_nexus_series import _dialog
from tests.test_xrr_series_record import _dispose, _file, _request

THETA = "/entry/sample/theta"


def _scan(tmp_path):
    path = _file(tmp_path / "scan.nxs", [16777217, 91, 83, 43])
    with h5py.File(path, "a") as f:
        f.create_dataset(THETA, data=[0., .14, .14, .26]).attrs["units"] = "mrad"
        f.create_dataset("/entry/detector/two_theta", data=[0., .28, .28, .52]).attrs["units"] = b"mrad"
        f.create_dataset("/entry/sample/omega", data=[0., .14, .14, .26])
        f.create_dataset("/entry/sample/other", data=[1, 2, 3, 4]).attrs["units"] = "s"
        f.create_dataset("/entry/sample/phi", data=[0., .12]).attrs["units"] = "deg"
    return path


def test_motor_candidates_are_not_applied_on_inspection_or_reused_for_another_source(qt_application, tmp_path):
    path = _scan(tmp_path)
    dialog = _dialog()
    try:
        dialog.source_picker.set_path(str(path))
        dialog.angle_mode_combo.setCurrentIndex(1)
        with pytest.raises(ValueError, match="dataset"):
            dialog._series_spec()
        dialog.angle_mode_combo.setCurrentIndex(0)
        inspection = dialog.view_model.inspect(dialog._series_spec())
        dialog._on_inspected(inspection)
        assert dialog._series_spec().angle_mode == "linear"
        assert not dialog.angle_dataset_edit.text()
        choices = dialog.motor_choices
        assert choices.count() == 4
        row = choices.findData(THETA)
        assert row > 0 and "mrad" in choices.itemText(row)
        assert "assumed" in choices.itemText(choices.findData("/entry/sample/omega"))
        # θ still typed while the file records angles: the hint says so in warning colour, naming them
        assert dialog.motor_hint.text().startswith("The file records angles (") and "theta" in dialog.motor_hint.text()
        assert dialog.motor_hint.property("gimapRole") == "warning"
        choices.setCurrentIndex(row)
        assert dialog.motor_hint.text() == "First file only. Check the sample angle θ, not detector 2θ."
        assert dialog.motor_hint.property("gimapRole") is None
        assert dialog._series_spec().angle_dataset_path == THETA
        assert dialog._series_spec().angle_mode == "nxs_dataset"
        dialog.angle_mode_combo.setCurrentIndex(0)
        assert dialog._series_spec().angle_dataset_path == ""
        dialog.source_picker.set_path(str(tmp_path / "other.nxs"))
        assert choices.isHidden() and not dialog.angle_dataset_edit.text()
    finally:
        _dispose(dialog)


def test_xrr_keeps_large_counts_and_each_repeat_with_its_source_units(tmp_path):
    path = _scan(tmp_path)
    series = XrrSeriesSpec(path, angle_mode="nxs_dataset", angle_dataset_path=THETA)
    request = _request(series)
    result = ExtractXrrSeries(LocalXrrSeriesRepository()).execute(request)
    result = result_from_payload(json.loads(json.dumps(result_to_payload(result))))
    assert [p.intensity for p in result.points] == [16777217, 91, 83, 43]
    np.testing.assert_allclose([p.theta_deg for p in result.points], np.degrees([0., .00014, .00014, .00026]))
    assert result.points[1].qz_inv_angstrom == result.points[2].qz_inv_angstrom
    export = ExportXrrCurveRequest(tmp_path / "scan.csv", result, settings=request)
    doc = xrr_export_record(export, tmp_path / "scan.csv")
    assert doc["series"]["motor_values"] == [0., .14, .14, .26]
    assert doc["series"]["angle_sources"] == [{"file": str(path), "units": "mrad", "assumed_degrees": False}]


def test_linear_ignores_a_stale_motor_field_and_inspection_does_not_read_large_arrays(tmp_path):
    path = _scan(tmp_path)
    repo = LocalXrrSeriesRepository()
    linear = XrrSeriesSpec(path, angle_dataset_path="/missing")
    assert InspectXrrSeries(repo).execute(linear).frame_count == 4
    invalid = replace(linear, angle_mode="nxs_dataset", angle_dataset_path="/entry/instrument/detector/data")
    with pytest.raises(ValueError, match="series has 4 frames"):
        repo.discover(invalid)


def test_preview_can_find_motors_before_a_path_is_known(qt_application, tmp_path):
    from PyQt5.QtTest import QTest
    path = _scan(tmp_path)
    dialog = _dialog()
    try:
        dialog.angle_mode_combo.setCurrentIndex(1)
        dialog.use_series(str(path))
        for _ in range(300):
            if dialog._inspect_thread is None:
                break
            QTest.qWait(20)
        assert dialog._inspect_thread is None
        assert dialog.motor_choices.findData(THETA) > 0
        assert dialog.angle_dataset_edit.text() == ""
        with pytest.raises(ValueError, match="dataset"):
            dialog._request()
    finally:
        _dispose(dialog)


def test_xrr_single_pixel_and_roi_keep_high_counts_and_ignore_integer_gaps(tmp_path):
    path = _file(tmp_path / "large.nxs", [16777217, 100000001])
    with h5py.File(path, "a") as f:
        f["/entry/instrument/detector/data"][:, 10, 11] = -1
    request = _request(XrrSeriesSpec(path, theta_step_deg=0.))
    run = ExtractXrrSeries(LocalXrrSeriesRepository())
    assert [p.intensity for p in run.execute(request).points] == [16777217, 100000001]
    circle = run.execute(replace(request, extraction=replace(request.extraction, radius_px=1)))
    assert [(p.intensity, p.valid_pixels) for p in circle.points] == [(4*16777217, 4), (4*100000001, 4)]


def test_each_file_converts_its_own_units_and_an_absent_unit_is_recorded(tmp_path):
    entries = [(0., "deg"), (.14, "mrad"), (.00014, "rad"), (.02, None)]
    for index, (angle, unit) in enumerate(entries):
        path = _file(tmp_path / f"series_{index:03d}.nxs", [index+1])
        with h5py.File(path, "a") as f:
            motor = f.create_dataset(THETA, data=[angle])
            if unit is not None:
                motor.attrs["units"] = unit
    series = XrrSeriesSpec(path, angle_mode="nxs_dataset", angle_dataset_path=THETA)
    request = _request(series)
    result = ExtractXrrSeries(LocalXrrSeriesRepository()).execute(request)
    np.testing.assert_allclose([p.theta_deg for p in result.points], [0., *np.degrees([.00014, .00014]), .02])
    export = ExportXrrCurveRequest(tmp_path / "angles.csv", result, settings=request)
    doc = xrr_export_record(export, tmp_path / "angles.csv")
    assert [row["units"] for row in doc["series"]["angle_sources"]] == [v[1] for v in entries]
    assert doc["series"]["angle_sources"][-1]["assumed_degrees"]
    assert "Missing angle units in 1 source(s). Check the assumption of degrees." in doc["source_layout"]["warnings"]
    with h5py.File(path, "a") as f:
        del f[THETA]
    with pytest.raises(ValueError, match="was not found"):
        ExtractXrrSeries(LocalXrrSeriesRepository()).execute(request)
