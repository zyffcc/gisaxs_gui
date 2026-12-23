"""Names a run or a saved profile stores in English, shown in the Chinese interface: the item a run asks about
(written in lower case by the run) and the source of a saved instrument profile (a .poni loaded, beside the frame,
opened with the frames; the standard it was calibrated on). The stored records stay English."""

import pytest

from src.gimap.app.presentation.i18n import apply_language


@pytest.fixture
def chinese():
    apply_language("zh")
    yield
    apply_language("en")


def test_an_item_a_run_names_in_lower_case_is_shown_translated(chinese):
    from src.gimap.features.assistant.presentation.guided_text import attention_title

    assert attention_title({"item": "shadow at the detector's edge"}) == "探测器边缘的阴影"
    assert attention_title({"item": "a point no table knows"}) == "A point no table knows"


def test_an_item_keeps_its_capital_in_english():
    from src.gimap.features.assistant.presentation.guided_text import attention_title

    assert attention_title({"item": "shadow at the detector's edge"}) == "Shadow at the detector's edge"


def test_the_source_of_a_saved_profile_is_shown_translated_with_its_path_as_it_is(chinese):
    from src.gimap.features.analyze.presentation.geometry_dialog import shown_source

    assert shown_source(".poni loaded: /data/run 1/beamline.poni") == "载入的 .poni：/data/run 1/beamline.poni"
    assert shown_source(".poni beside the frame: C:\\beam\\a.poni · Silver behenate (AgBH)") == (
        "帧旁的 .poni：C:\\beam\\a.poni · 山嵛酸银（AgBH）")
    assert shown_source("written by a script") == "written by a script"  # a part no table knows: as saved


def test_the_source_of_a_saved_profile_stays_as_saved_in_english():
    from src.gimap.features.analyze.presentation.geometry_dialog import shown_source

    assert shown_source(".poni loaded: /data/beamline.poni") == ".poni loaded: /data/beamline.poni"


def test_where_the_values_of_a_profile_saved_by_hand_came_from_in_chinese(chinese):
    from src.gimap.features.analyze.presentation.geometry_dialog import shown_source

    saved = "distance: file header · beam centre: entered by hand · wavelength: profile SAXS 1.5 m"
    assert shown_source(saved) == "距离：文件头 · 光束中心：手动输入 · 波长：仪器配置 SAXS 1.5 m"
    assert shown_source("distance: beam.poni · wavelength: beam.poni") == "距离：beam.poni · 波长：beam.poni"


def test_the_profile_line_of_the_geometry_dialog_in_chinese(chinese):
    from src.gimap.features.analyze.presentation.geometry_dialog import (PROFILE_CALIBRATED, PROFILE_FROM,
                                                                          shown_profile_line)

    calibrated = shown_profile_line((PROFILE_CALIBRATED, {"name": "SAXS", "standard": "Silver behenate (AgBH)",
                                                          "rings": "5", "date": "2026-12-01"}))
    assert "山嵛酸银（AgBH）" in calibrated and "Silver" not in calibrated
    loaded = shown_profile_line((PROFILE_FROM, {"name": "SAXS", "source": ".poni loaded: /data/beam.poni"}))
    assert "载入的 .poni：/data/beam.poni" in loaded and "loaded" not in loaded


def test_every_standard_is_named_in_chinese_in_the_methods_text():
    from src.gimap.features.analyze.presentation.bindings.methods_copy import in_chinese
    from src.gimap.features.calibration.domain.standards import STANDARDS
    from src.gimap.shared.methods_text import standard_in_sentence

    for standard in STANDARDS.values():
        named = standard_in_sentence(standard.display_name)
        assert in_chinese(named) != named, named
