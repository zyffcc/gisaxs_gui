"""A frame's size is said one way everywhere, as detector data sheets give it: width × height in pixels (a Pilatus 1M
is 981 × 1043). The Data step said rows × columns (1043×981) while the Methods sentence said 981 × 1043 pixels. The
geometry dialog gives the size too, so that a beam centre measured from the bottom left can be converted."""

from __future__ import annotations


def test_one_helper_says_width_by_height():
    from src.gimap.features.analyze.application.geometry_resolution import shape_text
    from src.gimap.shared.geometry.conventions import size_text

    assert size_text((1043, 981)) == "981×1043" == shape_text((1043, 981))
    assert size_text((10, 1043, 981)) == "981×1043"  # (a stack of frames: the frame's size)


def test_the_geometry_dialog_gives_the_size_and_the_bottom_edge_rule(qt_application):
    from src.gimap.app.presentation.i18n import apply_language, translate
    from src.gimap.features.analyze.presentation.geometry_dialog import (PIXEL_NOTE_SIZED, GeometryDialog,
                                                                         geometry_defaults)

    defaults = geometry_defaults({}, (1043, 981))
    dialog = GeometryDialog("Detector 981×1043", defaults)
    try:
        assert "(981×1043)" in dialog.pixel_note.text() and "1043 − y" in dialog.pixel_note.text()
        assert "{" not in translate(PIXEL_NOTE_SIZED, "zh").replace("{width}", "").replace("{height}", "")
        apply_language("zh")
        dialog.refresh_language()
        assert "1043 − y" in dialog.pixel_note.text() and "光束中心" in dialog.pixel_note.text()
    finally:
        apply_language("en")
        dialog.deleteLater()
