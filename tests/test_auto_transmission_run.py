"""A frame Analyze's Auto takes for transmission (SAXS) is run as SAXS: Run Analysis shows its curves and numbers
(or checks a calibration still to be checked), and never starts the grazing-incidence procedure, which would switch
the mode to GISAXS and reduce the frame at αi = 0°."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.gimap.features.analyze.domain import GISAXS, TRANSMISSION


class _Page:
    """What ``run_automatic`` reads of the Analyze page; records what it did."""

    def __init__(self, mode, kind):
        self.did = []
        self.view_model = SimpleNamespace(state=SimpleNamespace(mode=mode, analysis=SimpleNamespace(kind=kind)))
        self.run_pipeline_button = SimpleNamespace(isEnabled=lambda: True)
        self._run_pipeline = lambda: self.did.append("pipeline")
        self._find_geometry = lambda: None
        self.pending_calibration = lambda check_file=False: False

    def _needs_frame(self):
        return False

    def _show_transmission_curves(self, *, after_run=False):
        self.did.append("transmission curves")

    def commit_pending_incidence(self):
        return True


@pytest.mark.parametrize("mode, kind, did", [
    ("auto", TRANSMISSION, ["transmission curves"]),  # Auto took it for SAXS: as SAXS
    (TRANSMISSION, TRANSMISSION, ["transmission curves"]),
    ("auto", GISAXS, ["pipeline"]),
])
def test_run_analysis_on_a_frame_auto_took_for_saxs_shows_its_curves(mode, kind, did) -> None:
    from src.gimap.features.analyze.presentation.bindings.workspace import WorkspaceMixin

    page = _Page(mode, kind)
    WorkspaceMixin.run_automatic(page)
    assert page.did == did


@pytest.mark.parametrize("status, did", [
    ({"mode": "auto", "measurement": "transmission"}, "geometry"),
    ({"mode": "transmission", "measurement": "transmission"}, "geometry"),
    ({"mode": "auto", "measurement": "gisaxs", "path": "frame.tif"}, "run"),
])
def test_the_panels_run_on_a_frame_auto_took_for_saxs_checks_its_geometry(status, did) -> None:
    from src.gimap.features.assistant.presentation.guided_analysis import GuidedAnalysis

    done = []
    guided = SimpleNamespace(
        _status=lambda: status, find_geometry=lambda: done.append("geometry"), _busy=lambda: False,
        _no_frame=lambda: False, _invalid_energy=lambda: False, preparingRun=SimpleNamespace(emit=lambda: None),
        _angle_pending=False, options=lambda: None, _finished=None,
        _launch=lambda *_: done.append("run"))
    GuidedAnalysis.run(guided)
    assert done == [did]
