"""A profile saved from the .poni beside the frame and matched for it later (after Run Automatic Analysis) is the same
geometry: the Geometry card and the Instrument list name the file, as the command bar does, not a matched profile
(invented geometry)."""

from __future__ import annotations

from types import SimpleNamespace

from src.gimap.features.analyze.presentation.geometry_summary import beside_frame_name, geometry_summary
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile

GEOMETRY = DetectorGeometry(172e-6, 172e-6, 3.0, 520.0, 960.0, 1.0332, 0.35)


def _analysis(profile, how, path="/data/run/frame_0001.tif"):
    return SimpleNamespace(path=path, shape=(1043, 981), detector_name="Pilatus 1M", geometry=GEOMETRY, kind="gisaxs",
                           resolution=SimpleNamespace(profile=profile, how=how), incidence_measurement=None,
                           sample_roll_measurement=None, flat_detector=None)


def test_a_profile_saved_from_the_poni_beside_the_frame_is_named_as_that_file() -> None:
    saved = InstrumentProfile("Pilatus 1M 981×1043 · setup", GEOMETRY,
                              source=".poni beside the frame: /data/run/setup.poni")
    text = geometry_summary(_analysis(saved, "matched"))
    assert "setup.poni beside the frame" in text and "(matched)" not in text and "found automatically" not in text
    assert beside_frame_name(SimpleNamespace(profile=saved, how="matched"), "/data/run/frame_0001.tif") == "setup.poni"
    read = InstrumentProfile("setup.poni", GEOMETRY, source=".poni beside the frame: /data/run/setup.poni")
    assert "setup.poni beside the frame" in geometry_summary(_analysis(read, "file"))
    other = InstrumentProfile("Pilatus 1M", GEOMETRY, source="entered by hand")
    assert beside_frame_name(SimpleNamespace(profile=other, how="matched")) is None
    assert "profile “Pilatus 1M” (matched)" in geometry_summary(_analysis(other, "matched"))


def test_a_profile_saved_beside_a_frame_of_another_folder_stays_a_matched_profile() -> None:
    saved = InstrumentProfile("Pilatus 1M 981×1043 · setup", GEOMETRY,
                              source=".poni beside the frame: /data/run_a/setup.poni")
    resolution = SimpleNamespace(profile=saved, how="matched")
    assert beside_frame_name(resolution, "/data/run_b/frame_0001.tif") is None
    assert beside_frame_name(resolution) is None
    text = geometry_summary(_analysis(saved, "matched", "/data/run_b/frame_0001.tif"))
    assert "beside the frame" not in text and "(matched)" in text
