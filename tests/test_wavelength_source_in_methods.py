"""The Methods paragraph says where the wavelength of a geometry entered in Enter Geometry came from (typed by hand,
or the file header), as it says it for the distance and the beam centre; not for a wavelength the frame no longer
uses, nor for one of a .poni. Invented records."""

from __future__ import annotations

import copy

from src.gimap.app.presentation.i18n import translate
from src.gimap.shared.geometry.calibration_origin import wavelength_source
from src.gimap.shared.methods_text import WAVELENGTH_SOURCES, methods_text
from tests.test_methods_text import GIWAXS


def test_the_wavelength_typed_or_from_the_header_is_said() -> None:
    assert wavelength_source("entered by hand · wavelength: entered by hand") == "typed"
    header = "distance: file header · beam centre: entered by hand · wavelength: file header"
    assert wavelength_source(header) == "header"
    assert wavelength_source("distance: calib.poni · beam centre: calib.poni · wavelength: calib.poni") == ""
    record = copy.deepcopy(GIWAXS)
    record["instrument_profile"]["geometry"] = dict(record["geometry"])
    profile = record["instrument_profile"]
    profile["source"] = "entered by hand · wavelength: entered by hand"
    text = methods_text(record)
    assert "The wavelength was entered by hand." in text and "The sample–detector distance was entered by hand" in text
    profile["source"] = "entered by hand · wavelength: file header"
    assert "The wavelength was taken from the file header." in methods_text(record)
    record["geometry"]["wavelength_angstrom"] = 2 * record["geometry"]["wavelength_angstrom"]  # changed since
    assert "The wavelength was" not in methods_text(record)
    assert all(translate(text, "zh") for text in WAVELENGTH_SOURCES.values())
