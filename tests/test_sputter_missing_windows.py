"""Empty windows, missing heights, and which of several solutions is being shown."""

from src.gimap.app.presentation.i18n import apply_language
from tests.sputter_client_fixtures import write_result
from tests.test_sputter_main_screen import _close, _page, _picture_texts


def test_default_and_local_minimum_and_missing_height(tmp_path):
    page = _page(tmp_path)
    try:
        page.show()
        assert page.open_client_result(write_result(tmp_path / "out"))
        hint = page.entry_hint.full_text()
        assert "smooth scan" in hint and "Refined (2.1)" in hint
        page.select_entry("refined")
        assert "Your choice" in page.entry_hint.full_text()
        page.default_button.click()
        assert page.entry_hint.full_text() == hint
        page.select_window(2)
        assert page.entry_hint.isHidden()
        page.select_window(3)
        page.image_switch.button(1).click()
        assert len(page.real_space.figure.axes) == 1
        assert any("Height unavailable" in s for s in _picture_texts(page))
        assert not any("height (nm)" in s for s in _picture_texts(page))
        apply_language("zh")
        page.refresh_language()
        assert any("没有高度数据" in s for s in _picture_texts(page))
        page.select_window(0)
        assert len(page.real_space.figure.axes) == 2
        assert "全扫描平滑演化" in page.entry_hint.full_text() and "精修解" in page.entry_hint.full_text()
    finally:
        apply_language("en")
        _close(page)
