"""A profile picked by hand comes before a .poni beside the frame; the Geometry step says the file is not used."""

from __future__ import annotations

from pathlib import Path

from src.gimap.features.analyze.application import SiblingPoni, read_poni_file
from src.gimap.features.analyze.application.geometry_resolution import ResolveGeometry
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from src.gimap.shared.geometry.poni import format_poni


class Store:
    def __init__(self, profiles=()):
        self.profiles = list(profiles)

    def find(self, name):
        return next((profile for profile in self.profiles if profile.name == name), None)

    def match(self, *, detector_name, shape):
        return None


def test_a_picked_profile_names_the_poni_beside_the_frame_it_leaves_unused(tmp_path: Path) -> None:
    frame = tmp_path / "agbh_0001.tif"
    beside = tmp_path / "beamline_geometry.poni"
    beside.write_text(format_poni(DetectorGeometry(172e-6, 172e-6, 1.583, 10, 10, 1.0)), encoding="utf-8")
    calibrated = InstrumentProfile("Pilatus 1M 100×90", DetectorGeometry(172e-6, 172e-6, 1.633, 11, 12, 1.0), None,
                                   (100, 90), source="calibration: agbh_0001.gimap-calibration.json")
    resolve = ResolveGeometry(Store([calibrated]), SiblingPoni())
    picked = resolve(detector_name=None, shape=(100, 90), profile_name="Pilatus 1M 100×90", path=frame)
    assert picked.how == "chosen" and picked.unused_beside == "beamline_geometry.poni"
    from_file = InstrumentProfile("from file", calibrated.geometry, None, (100, 90), source=f".poni loaded: {beside}",
                                  poni_reference=read_poni_file(beside).reference)
    same = ResolveGeometry(Store([from_file]), SiblingPoni())(detector_name=None, shape=(100, 90),
                                                               profile_name="from file", path=frame)
    assert same.how == "chosen" and same.unused_beside is None  # the profile read from that very file
    beside.unlink()
    alone = resolve(detector_name=None, shape=(100, 90), profile_name="Pilatus 1M 100×90", path=frame)
    assert alone.unused_beside is None
