"""A frame whose header names no detector, calibrated with a .poni that does (``Detector: Pilatus300k``): the
instrument profile saved for it is named after the .poni's detector, not ``Detector <width×height>``; pyFAI's generic
``Detector`` and a header's own name keep their old roles."""

from types import SimpleNamespace

from src.gimap.features.analyze.presentation.geometry_model import GeometryModelMixin


def _model(detector_name):
    model = SimpleNamespace(state=SimpleNamespace(analysis=SimpleNamespace(detector_name=detector_name,
                                                                         shape=(619, 487))))
    return lambda given=None: GeometryModelMixin.suggested_profile_name(model, given)


def test_the_profile_takes_the_poni_detector_name_when_the_header_has_none():
    assert _model(None)("Pilatus300k") == "Pilatus300k 487×619"
    assert _model(None)("Detector") == "Detector 487×619" and _model(None)() == "Detector 487×619"
    assert _model("PILATUS 300K")("Pilatus300k") == "PILATUS 300K 487×619"


def test_the_poni_values_carry_the_detector_name():
    from src.gimap.features.assistant.application.poni_input import inspect_poni

    text = ("poni_version: 2.1\nDetector: Pilatus300k\nDetector_config: {\"orientation\": 3}\nDistance: 0.15\n"
            "Poni1: 0.1\nPoni2: 0.01\nRot1: 0\nRot2: 0\nRot3: 0\nWavelength: 1.54e-10\n")
    explorer = SimpleNamespace(read_text=lambda path: text)
    _geometry, values, payload = inspect_poni(explorer, "invented.poni", (619, 487))
    assert values["detector_name"] == "Pilatus300k" == payload["detector"]
