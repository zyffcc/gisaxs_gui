"""A saved profile's source as a person reads it (the tooltip of the geometry above the image): no internal standard
key, a time in UTC without seconds, one part per line; any other source is shown as stored (invented values)."""
from __future__ import annotations

from src.gimap.shared.geometry.calibration_origin import readable_source


def test_a_calibrated_profile_source_reads_without_its_key_and_raw_time() -> None:
    stored = ("calibration lab6 · 2025-03-04T21:07:59.123456+00:00 · /beamtime/lab6_0002.cbf · 1σ centre (0.05, 0.07) "
              "px, distance 0.12 mm (ring jackknife) · energy from the file header")
    assert readable_source(stored) == ("2025-03-04 21:07 UTC\n/beamtime/lab6_0002.cbf\n1σ centre (0.05, 0.07) px, "
                                       "distance 0.12 mm (ring jackknife)\nenergy from the file header")
    assert readable_source("calibration agbh · 2025-03-04T21:07:59Z · x.tif") == "2025-03-04 21:07 UTC\nx.tif"
    assert readable_source(".poni beside the frame: /data/set-up.poni") == ".poni beside the frame: /data/set-up.poni"
    assert readable_source("calibration of the detector by hand") == "calibration of the detector by hand"
    assert readable_source(None) == "" and readable_source("") == ""


def test_the_tooltip_translates_the_parts_the_tables_know(qt_application) -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.presentation.guided_inputs import shown_source

    stored = ".poni beside the frame: /data/set-up.poni"
    assert shown_source(stored) == stored
    apply_language("zh")
    try:
        assert shown_source(stored) == "帧旁的 .poni：/data/set-up.poni"
        assert shown_source("calibration agbh · 2025-03-04T21:07:59Z · /data/agbh.tif") == ("2025-03-04 21:07 UTC\n"
                                                                                          "/data/agbh.tif")
    finally:
        apply_language("en")
