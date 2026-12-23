"""A frame whose file name names a calibration standard: the Geometry step says whether the geometry fits its rings.

With the geometry made on the image the line says the rings sit on the standard's lines; with a geometry of another
distance the step is to check, the line names the offset and the distance the rings ask for, and Calibrate… is
offered. Frames of no standard show nothing; the check is the Calibration feature's, given to the page."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.gimap.features.calibration.application.standard_frame import check_standard_frame, named_standard
from src.gimap.shared.calibrant_offset import judge_rings
from src.gimap.shared.geometry import DetectorGeometry

SHAPE, CENTRE, PIXEL_M, WAVELENGTH_A, DISTANCE_M = (800, 800), (400.3, 380.7), 172e-6, 1.0, 1.0


def _agbh() -> np.ndarray:
    rows, columns = np.indices(SHAPE)
    radius = np.hypot(columns + 0.5 - CENTRE[0], rows + 0.5 - CENTRE[1]) * PIXEL_M
    q = 4 * math.pi * np.sin(np.arctan(radius / DISTANCE_M) / 2) / WAVELENGTH_A
    expected = 20.0 + 5.0 / (1.0 + (q / 0.03) ** 2)
    for order, height in zip((1, 2, 3, 4), (900, 500, 300, 200)):
        expected += height * np.exp(-4 * math.log(2) * ((q - 2 * math.pi * order / 58.38) / 0.002) ** 2)
    return np.random.default_rng(3).poisson(expected).astype(float)


def _geometry(distance_m: float) -> DetectorGeometry:
    return DetectorGeometry(PIXEL_M, PIXEL_M, distance_m, *CENTRE, WAVELENGTH_A)


def test_the_rings_of_a_named_standard_are_judged_at_one_factor() -> None:
    data, valid = _agbh(), np.ones(SHAPE, bool)
    assert named_standard("/data/agbh_runs/sample_0001.tif") is None  # the file name, not the folders
    assert named_standard("AgBe_0001.tif") == "agbh" and check_standard_frame("film_0001.tif", data, valid,
                                                                             _geometry(1.0)) is None
    good = check_standard_frame("agbh_0001.tif", data, valid, _geometry(DISTANCE_M))
    assert good["ok"] is True and good["count"] >= 3 and good["largest"] < 0.002
    short = check_standard_frame("agbh_0001.tif", data, valid, _geometry(0.97 * DISTANCE_M))
    assert short["ok"] is False and short["offset"] == pytest.approx(0.03, abs=0.004)
    assert short["matching_distance_mm"] == pytest.approx(1000.0, rel=0.004)
    assert judge_rings([0.1, 0.2], [0.1, 0.2, 0.3]) == {"count": 2, "ok": None}  # two rings: not judged
    for sample in ("Si_film_0001.tif", "Au_particles_0001.tif", "P3HT_on_Si_ai0.2.cbf", "silicon_wafer_0001.tif"):
        assert named_standard(sample) is None  # a sample on Si or of gold is not a standard


def test_the_distance_the_rings_ask_for_stays_on_a_flat_detector_below_90_degrees() -> None:
    from src.gimap.shared.calibrant_offset import matching_distance

    assert matching_distance(200.0, 1.0, [(1.03, 1.0)]) == pytest.approx(200.0 * math.tan(2 * math.asin(
        1.03 / (4 * math.pi))) / math.tan(2 * math.asin(1.0 / (4 * math.pi))))
    wide = matching_distance(100.0, 1.54, [(7.4, 7.3)])  # 2θ near 90° and beyond: the ratio of q, not of tan 2θ
    assert wide == pytest.approx(100.0 * 7.4 / 7.3)
    assert judge_rings([float("nan"), 0.0, 0.1, 0.2, 0.3], [0.1, 0.2, 0.3])["count"] == 3  # no ring of NaN or 0


@pytest.mark.parametrize("distance_m, ok", [(DISTANCE_M, True), (0.97 * DISTANCE_M, False)])
def test_the_geometry_step_says_whether_the_geometry_fits_the_standard(qt_application, monkeypatch, distance_m,
                                                                      ok) -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.presentation.bindings.standard_check import StandardCheckMixin
    from PyQt5.QtWidgets import QLabel, QWidget

    from src.gimap.app.presentation.task_runner import TaskRunner

    calls = []

    class Runner(TaskRunner):  # the page's own runner, counting the checks it runs and waiting for each
        def submit(self, name, work, **kwargs):
            calls.append(name)
            ticket = super().submit(name, work, **kwargs)
            assert self.wait(30)
            return ticket

    monkeypatch.setattr("src.gimap.features.analyze.presentation.bindings.standard_check.TaskRunner", Runner)

    class Page(QWidget, StandardCheckMixin):
        pass

    page = Page()
    page.geometry_standard_label = QLabel(page)
    analysis = SimpleNamespace(path="agbh_0001.tif", frame_index=0, shape=SHAPE, geometry=_geometry(distance_m),
                               data=_agbh(), valid=np.ones(SHAPE, bool))
    shown, opened = [], []
    page.view_model = SimpleNamespace(state=SimpleNamespace(analysis=analysis))
    page._show_geometry_state = shown.append
    page._open_calibration = lambda: opened.append(True)
    page._check_standard = check_standard_frame
    page._check_standard_frame(analysis)
    page._check_standard_frame(analysis)  # the same file and geometry: not checked again
    text = page.geometry_standard_label.text()
    assert calls == ["standard_check"] and shown == [analysis] and not page.geometry_standard_label.isHidden()
    if ok:
        assert text.startswith("Silver behenate (AgBH) (named in the file name): ") and "within" in text
        assert page._standard_step_note() == "" and page.geometry_standard_label.property("gimapRole") == "hint"
    else:
        assert "if this is an image of it, its " in text  # the file name alone names the standard
        assert "so the geometry was not made on this image. Its distance 970.0 mm would be about 1000." in text
        assert page._standard_step_note() == "Geometry off the standard's rings"
        assert page.geometry_standard_label.property("gimapRole") == "warning"
        page._calibrate_from_standard_line("calibrate")
        assert opened == [True]
    masked = np.ones(SHAPE, bool)
    masked[:10] = False
    page._check_standard_frame(SimpleNamespace(**{**vars(analysis), "valid": masked}))  # a mask edit: checked again
    assert calls == ["standard_check"] * 2
    other = SimpleNamespace(**{**vars(analysis), "path": "film_0001.tif"})
    page._check_standard_frame(other)
    assert page.geometry_standard_label.isHidden() and page._standard_step_note() == ""
    page._standard_check_ended()
    page.deleteLater()


def test_the_next_frame_is_checked_before_its_geometry_step_is_said() -> None:
    """The step rail reads what the check found: the check of the frame shown starts (forgetting the frame before)
    before the Geometry step is said, so a film after an off standard frame is not marked with the standard's note."""
    from src.gimap.features.analyze.presentation.bindings.workspace import WorkspaceMixin

    order = []

    class Page:
        def __getattr__(self, name):
            return lambda *_args, **_kwargs: order.append(name)

        file_list = type("List", (), {"count": staticmethod(lambda: 1)})()

    WorkspaceMixin._show_step_states(Page(), object())
    assert order.index("_check_standard_frame") < order.index("_show_geometry_state")
