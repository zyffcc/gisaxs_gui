"""Frames without a clock, given a constant time step in the Series tab (Time Step…): each frame's Fitting input
records its time, so that Fitting's trend can be drawn against time; a clock of the detector wins."""

import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from src.gimap.features.analyze.application import AnalysisRequest, AnalyzeFrame, ExportAnalysis
from src.gimap.features.analyze.application.batch_job import step_time
from src.gimap.features.analyze.domain import GisaxsCutSettings
from src.gimap.features.analyze.infrastructure.adapters import CsvCurveWriter, DetectorIoFrameSource
from src.gimap.features.fitting.application.series_chain import observation_time
from src.gimap.features.fitting.infrastructure.adapters.local_files import read_fit_input_extras
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile


def _frame(tmp_path):
    image = (np.random.default_rng(4).poisson(50.0, (64, 96))).astype(np.int32)
    path = tmp_path / "growth_0003.tif"
    Image.fromarray(image).save(path)
    geometry = DetectorGeometry(1e-4, 1e-4, 1.5, 48.0, 50.0, 1.0, 0.4)
    profile = InstrumentProfile("synthetic", geometry, None, image.shape)
    analyze = AnalyzeFrame(DetectorIoFrameSource(), InMemoryInstrumentProfileRepository([profile]))
    return analyze(AnalysisRequest(path, mode="gisaxs", profile_name=profile.name,
                                   gisaxs=GisaxsCutSettings(horizontal_row=20, horizontal_half_height_px=3)))


def test_the_step_gives_frame_n_the_time_n_minus_one_steps() -> None:
    assert step_time(150.0, 3) == {"frame_time_s": 300.0,
                                   "frame_time_from": "constant time step of 150 s (Series ▸ Time Step…)"}
    assert step_time(None, 3) is None and step_time(150.0, None) is None and step_time(0.0, 3) is None


def test_the_fitting_input_of_a_frame_without_a_clock_records_the_steps_time(tmp_path) -> None:
    analysis = _frame(tmp_path)
    path = ExportAnalysis(CsvCurveWriter()).fit_input(analysis, tmp_path / "out", frame_time=step_time(150.0, 3))
    observation = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["observation"]
    assert observation["frame_time_s"] == pytest.approx(300.0)
    assert "constant time step of 150 s" in observation["frame_time_from"]
    _pixels, read = read_fit_input_extras(path)  # what Fitting reads of it: its trend's time axis
    assert observation_time(read) == pytest.approx(300.0)


def test_a_clock_of_the_detector_wins_over_the_step(tmp_path) -> None:
    analysis = _frame(tmp_path)
    clocked = replace(analysis, metadata={**(analysis.metadata or {}), "timestamp": "2026-03-01T10:00:05"})
    path = ExportAnalysis(CsvCurveWriter()).fit_input(clocked, tmp_path / "out", frame_time=step_time(150.0, 3))
    observation = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["observation"]
    assert observation["timestamp"] == "2026-03-01T10:00:05"
    assert "frame_time_s" not in observation and "frame_time_from" not in observation
