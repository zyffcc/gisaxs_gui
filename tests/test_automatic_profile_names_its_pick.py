"""With Automatic selected in the Instrument list, its entry says what it picked for the frame shown: the .poni
beside the frame or the matched profile; a profile picked by hand, or no geometry, leaves the entry as the mode."""
from __future__ import annotations

from types import SimpleNamespace

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox

from src.gimap.app.presentation.i18n import apply_language
from src.gimap.features.analyze.presentation.bindings.profile_actions import ProfileActionsMixin
from src.gimap.features.analyze.presentation.views.analyze_page_view import AUTO_PROFILE_TEXT


def _shown(how, profile_name="Pilatus 1M 981×1043", current=0):
    combo = QComboBox()
    combo.addItem(AUTO_PROFILE_TEXT, None)
    combo.addItem(profile_name, profile_name)
    combo.setCurrentIndex(current)
    page = SimpleNamespace(profile_combo=combo)
    resolution = SimpleNamespace(how=how, profile=SimpleNamespace(name=profile_name))
    ProfileActionsMixin._show_automatic_choice(page, SimpleNamespace(resolution=resolution))
    return combo


def test_the_automatic_entry_names_what_it_picked(qt_application) -> None:
    combo = _shown("file")
    assert combo.itemText(0) == "Automatic: the .poni beside the frame"
    assert combo.itemData(0, Qt.ToolTipRole) == combo.itemText(0) and combo.itemData(0) is None  # still the mode
    assert _shown("matched").itemText(0) == "Automatic: Pilatus 1M 981×1043"
    assert _shown("missing").itemText(0) == AUTO_PROFILE_TEXT
    chosen = _shown("chosen", current=1)  # a profile picked by hand: the list shows that profile
    assert chosen.itemText(0) == AUTO_PROFILE_TEXT and chosen.currentText() == "Pilatus 1M 981×1043"
    apply_language("zh")
    try:
        assert _shown("file").itemText(0) == "自动：帧旁的 .poni"
        assert _shown("matched").itemText(0) == "自动：Pilatus 1M 981×1043"
    finally:
        apply_language("en")


class _Page(ProfileActionsMixin):
    """Only what ``_refresh_profiles`` and ``_show_automatic_choice`` read."""

    def __init__(self, analysis):
        self.profile_combo = QComboBox()
        self.view_model = SimpleNamespace(state=SimpleNamespace(profile_name=None, analysis=analysis),
                                          profile_names=lambda: ["Pilatus 1M 981×1043"])


def test_the_pick_is_said_again_when_the_list_is_refilled_and_dropped_with_the_frame(qt_application) -> None:
    analysis = SimpleNamespace(resolution=SimpleNamespace(how="file", profile=None))
    page = _Page(analysis)
    page._refresh_profiles()  # (after a profile was saved or deleted)
    assert page.profile_combo.itemText(0) == "Automatic: the .poni beside the frame"
    assert page.profile_combo.itemText(1) == "Pilatus 1M 981×1043"
    page._show_automatic_choice(None)  # the frames cleared
    assert page.profile_combo.itemText(0) == AUTO_PROFILE_TEXT
