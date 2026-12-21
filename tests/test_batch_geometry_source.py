"""The batch dialog's Settings line names the calibration file a profile holds, as the line of the frames does: a
.poni found beside the frames and kept as an instrument profile is one geometry, not two. Invented profile."""

from __future__ import annotations

from types import SimpleNamespace

from src.gimap.features.analyze.presentation.bindings.batch_export import BatchExportMixin
from src.gimap.shared.geometry.instrument_profile import InstrumentProfile
from src.gimap.shared.geometry.detector_geometry import DetectorGeometry


def _geometry() -> DetectorGeometry:
    return DetectorGeometry(pixel_size_x_m=172e-6, pixel_size_y_m=172e-6, distance_m=1.5, beam_center_x_px=500.0,
                            beam_center_y_px=600.0, wavelength_angstrom=1.0)


def _text(profile, how="chosen") -> str:
    analysis = SimpleNamespace(resolution=SimpleNamespace(profile=profile, how=how))
    return BatchExportMixin._geometry_source_text(None, analysis)


def test_a_profile_from_a_calibration_file_names_it() -> None:
    kept = InstrumentProfile("Detector 100×80", _geometry(), poni_reference={"path": r"D:\run\lab_geometry.poni"})
    assert _text(kept) == "profile “Detector 100×80” · from lab_geometry.poni"
    assert _text(InstrumentProfile("Entered", _geometry(), source="entered")) == "profile “Entered”"
    beside = InstrumentProfile("lab.poni", _geometry(), source=".poni beside the frame: /data/lab.poni")
    assert _text(beside, how="file") == "lab.poni beside the frame"  # (named once)
