"""Run Automatic Analysis after an input changed: "Previous results expired" says what changed (a novice saw it
after only ticking the q box and could not tell what to undo), and a calibration found beside the frame is named as
such, not as an automatic match to check."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from src.gimap.app.presentation import i18n
from src.gimap.features.assistant.presentation.guided_expiry import PARTS, changed_parts
from src.gimap.features.assistant.presentation.guided_inputs import _beside_frame
from tests.test_guided_folders import folders  # noqa: F401 - the fixture of a page with its guided panel


@dataclass(frozen=True)
class Request:
    path: str = "film.tif"
    incidence_deg: float = 0.2
    giwaxs: dict = field(default_factory=dict)
    corrections: tuple = ()


def test_the_changed_parts_are_named_once_each_in_the_order_of_the_request() -> None:
    before = (Request(), {"distance_m": 0.2}, {"sha256": "a"})
    assert changed_parts(before, before) == []
    after = (Request(incidence_deg=0.3, corrections=("solid angle",)), {"distance_m": 0.21}, {"sha256": "b"})
    assert changed_parts(before, after) == ["αi", "Mask & corrections", "the geometry", "the calibration"]
    frame = (Request(path="film_2.tif"), {"distance_m": 0.2}, {"sha256": "a"})
    assert changed_parts(before, frame) == ["the frame"]
    assert changed_parts(None, after) == [] and changed_parts(before, (Request(),)) == []


def test_every_part_has_its_chinese_words() -> None:
    for words in set(PARTS.values()) - {"αi"}:  # (a symbol: the same in Chinese)
        assert i18n.ZH.get(words) and i18n.ZH[words] != words, words
    assert "{what}" in i18n.ZH["Previous results expired: {what} changed · Run again"]


def test_a_calibration_in_the_frames_folder_is_beside_it(tmp_path: Path) -> None:
    frame, beside = tmp_path / "film.tif", tmp_path / "setup.poni"
    other = tmp_path / "elsewhere" / "setup.poni"
    assert _beside_frame(str(frame), str(beside)) and not _beside_frame(str(frame), str(other))
    assert not _beside_frame("", str(beside)) and not _beside_frame(str(frame), None)
    assert i18n.ZH["Beside frame · {name}"] != "Beside frame · {name}"


def test_a_run_that_asked_for_a_calibration_expires_when_a_geometry_is_saved_in_analyze(folders) -> None:
    """The run stopped at calibration candidates; the person then entered and saved a geometry in Analyze. Its lines
    (“confirm the calibration in Results”, “curves still use the previous geometry”, the Geometry step's “Previous
    geometry · Run again”) stayed until the next run, though the curves already used the new geometry."""
    from src.gimap.shared.geometry.detector_geometry import DetectorGeometry
    from tests.test_guided_folders import _geometry, _wait

    page, guided, _frames, _calibration = folders
    guided.invalidated.connect(page.forget_results)  # (as the main window connects them)
    first = _geometry(guided)
    assert not first["ok"] and any(item.get("candidates") for item in first["needs_attention"])
    assert guided.pending_calibration()
    page.view_model.save_profile("entered", DetectorGeometry(
        pixel_size_x_m=172e-6, pixel_size_y_m=172e-6, distance_m=0.2, beam_center_x_px=50.0, beam_center_y_px=50.0,
        wavelength_angstrom=1.0, incidence_deg=0.2), source="entered by hand")
    page.run_analysis()
    assert page.tasks.wait(60)
    _wait(lambda: page.view_model.state.analysis is not None and page.view_model.state.analysis.geometry is not None)
    _wait(lambda: guided.report is None)
    assert not guided.pending_calibration()
    assert "previous geometry" not in guided.input_summary.text().lower()
    assert page.step_rail.detail("geometry") != i18n.tr("Previous geometry · Run again")
