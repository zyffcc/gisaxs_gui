"""A table of every frame says where it came from, as a table of one frame does: the release and the batch's record,
the calibration and other files besides the frames with their SHA-256, the geometry, and where the frames differ
(an invented record)."""
from __future__ import annotations

from src.gimap.features.analyze.application import table_provenance_lines
from src.gimap.shared.version import SOFTWARE as RELEASE

FIRST = {
    "source_file": "/data/run_0001.tif", "frame": "frame 1 of 1",
    "summed_frames": [{"file": "/data/run_0002.tif", "frame_index": 0}],
    "input_sha256": [{"file": "run_0001.tif", "sha256": "a" * 64}, {"file": "run_0002.tif", "sha256": "b" * 64},
                     {"file": "setup.poni", "sha256": "c" * 64}],
    "geometry": {"distance_m": 2.5, "beam_center_x_px": 450.0, "beam_center_y_px": 900.0, "wavelength_angstrom": 1.127,
                 "incidence_deg": 0.4},
}


def test_the_table_names_the_release_the_calibration_and_the_geometry_but_not_each_frame() -> None:
    lines = table_provenance_lines(FIRST, "run_batch.json")
    assert lines[0] == f"{RELEASE} (Analyze batch); settings, geometry and each frame's decisions in run_batch.json"
    assert lines[1] == "input: setup.poni sha256 " + "c" * 64  # (the frames: in the record, one by one)
    assert not any("run_0001.tif" in line or "run_0002.tif" in line for line in lines)
    assert lines[2].startswith("geometry: distance 2500.0000 mm, direct beam (450.000, 900.000) px")
    assert table_provenance_lines(None, "run_batch.json") == []


def test_frames_of_another_geometry_are_said_with_the_first_frames() -> None:
    frames = [("run_0001", {"Incidence angle": 0.4}), ("run_0002", {"Incidence angle": 0.5})]
    lines = table_provenance_lines(FIRST, "run_batch.json", frames)
    assert any(line.startswith("geometry of the first frame: distance 2500.0000 mm") for line in lines)
    assert "Incidence angle: 0.4° in run_0001; 0.5° in run_0002" in lines


def _numbers_table(values, errors):
    from src.gimap.features.analyze.application.batch_fit import FIT_NUMBERS, FitTable

    table = FitTable(FIT_NUMBERS)
    for index, (value, error) in enumerate(zip(values, errors)):
        table.rows.append({"frame": f"run_{index + 1:04d}", "Yoneda alpha_f (deg)": value, "Yoneda alpha_f err": error})
    return table


def test_the_readme_says_whether_the_yoneda_band_moved_along_the_frames() -> None:
    from src.gimap.features.analyze.application.batch_gisaxs_numbers import YONEDA_STEADY, yoneda_lines

    moved = yoneda_lines(_numbers_table([0.158, 0.158, 0.142, 0.118, 0.095], [0.002] * 5))
    assert moved[0].startswith("Yoneda band: alpha_f 0.158 deg in frame 1, 0.095 deg in frame 5 (from 0.095 to 0.158")
    assert "Physics and Methods 11.17" in moved[0]
    assert yoneda_lines(_numbers_table([0.158, 0.157, 0.159], [0.002] * 3)) == [
        YONEDA_STEADY.format(low="0.157", high="0.159")]
    assert yoneda_lines(_numbers_table([0.158, float("nan")], [0.002, float("nan")])) == []  # one frame has it


def test_the_readme_names_the_calibration_file_of_the_first_frame() -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.batch_report import geometry_lines

    run = SimpleNamespace(first_metadata={**FIRST, "measurement": "gisaxs"})
    assert geometry_lines(run)[0].startswith("Geometry of the first frame: from setup.poni, distance 2500.0 mm")


def test_the_readme_and_record_say_which_frames_gave_another_incidence_angle(tmp_path) -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.batch_export import BatchChoices
    from src.gimap.features.analyze.application.batch_report import BatchRun, batch_record, readme_text
    from src.gimap.features.analyze.application.series_frame_incidence import incidence_offsets
    from src.gimap.features.analyze.application.series_map import RowFacts

    slipped = [(0.3499, 0.0063, "specular")] * 8 + [(0.3795, 0.0062, "specular")] * 4
    offsets = incidence_offsets(SimpleNamespace(facts=tuple(
        RowFacts(number=index + 1, incidence_deg=0.35, incidence_estimate=estimate)
        for index, estimate in enumerate(slipped))))
    choices = BatchChoices()
    run = BatchRun(choices, tmp_path, "run")
    readme = readme_text(choices, batch="run", frame="frame", frames=12, curves=[], run=run)
    assert "Incidence angle measured" not in readme and "incidence_measured_in_frames" not in batch_record(run, [])
    run.incidence_measured = (offsets.line(), offsets.record())
    readme = readme_text(choices, batch="run", frame="frame", frames=12, curves=[], run=run)
    assert ("Incidence angle measured in each frame (specular spot, shadow edge): frame 9 0.3795 +- 0.0062 deg"
            in readme)
    assert "entered 0.35 deg; 12 frames measured; not applied. The cuts and numbers use the angle entered" in readme
    record = batch_record(run, [])["incidence_measured_in_frames"]
    assert record["applied"] is False and [frame["frame"] for frame in record["frames"]] == [9, 10, 11, 12]
