"""A frame whose header names no detector, calibrated with a .poni that does (``Detector: Eiger2 1M``): the
instrument profile saved for it is named after the .poni's detector, not ``Detector <width×height>``, and after the
file; pyFAI's generic ``Detector`` and a header's own name keep their old roles. Without a header name a Pilatus frame
of a known module layout takes the data-sheet name, as Geometry Calibration names it."""

from types import SimpleNamespace

from src.gimap.features.analyze.presentation.geometry_model import GeometryModelMixin


def _model(detector_name, shape=(1065, 1030)):
    model = SimpleNamespace(state=SimpleNamespace(analysis=SimpleNamespace(detector_name=detector_name, shape=shape)))
    return lambda given=None, file=None: GeometryModelMixin.suggested_profile_name(model, given, file=file)


def test_the_profile_takes_the_poni_detector_name_when_the_header_has_none():
    assert _model(None)("Eiger2 1M") == "Eiger2 1M 1030×1065"
    assert _model(None)("Detector") == "Detector 1030×1065" and _model(None)() == "Detector 1030×1065"
    assert _model("EIGER2 X 1M")("Eiger2 1M") == "EIGER2 X 1M 1030×1065"
    assert _model(None)("Eiger2 1M", file="/beam/time/run_geometry.poni") == "Eiger2 1M 1030×1065 · run_geometry.poni"


def test_a_pilatus_frame_without_a_header_name_takes_the_data_sheet_name():
    pilatus = (619, 487)  # a Pilatus 300K: 3 modules of 195 × 487 pixels, 17 rows apart
    assert _model(None, pilatus)("Pilatus300k") == "Pilatus 300K 487×619"  # as Geometry Calibration names it
    assert _model(None, pilatus)() == "Pilatus 300K 487×619" == _model(None, pilatus)("Detector")
    assert _model(None, pilatus)("Eiger 500K") == "Eiger 500K 487×619"  # another detector named: kept
    assert _model("PILATUS 300K", pilatus)("Pilatus300k") == "PILATUS 300K 487×619"  # the header's own name


def test_the_poni_values_carry_the_detector_name():
    from src.gimap.features.assistant.application.poni_input import inspect_poni

    text = ("poni_version: 2.1\nDetector: Pilatus300k\nDetector_config: {\"orientation\": 3}\nDistance: 0.15\n"
            "Poni1: 0.1\nPoni2: 0.01\nRot1: 0\nRot2: 0\nRot3: 0\nWavelength: 1.54e-10\n")
    explorer = SimpleNamespace(read_text=lambda path: text)
    _geometry, values, payload = inspect_poni(explorer, "invented.poni", (619, 487))
    assert values["detector_name"] == "Pilatus300k" == payload["detector"]
