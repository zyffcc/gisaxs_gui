"""A CIF whose expanded atom sites do not add up to its sum formula × Z: the line under the Phases buttons says so in
words as the file is read (peak positions stand, computed intensities may be off), in both languages; a CIF without
a mismatch reads as before."""

from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.i18n import apply_language
from src.gimap.features.analyze.presentation.indexing_panel import COMPOSITION_OFF
from tests.test_analyze_workspace import _context, _page
from tests.test_crystal_film_optics import CIFS
from tests.test_review_analyze_run_and_clear import _profiles


def test_reading_a_cif_whose_sites_miss_its_formula_says_so_under_the_buttons(tmp_path, monkeypatch):
    good = tmp_path / "reference.cif"
    good.write_text((CIFS / "PbI2_reference.cif").read_text(encoding="utf-8"), encoding="utf-8")
    bad = tmp_path / "model.cif"
    bad.write_text(good.read_text(encoding="utf-8").replace("0.33333 0.66667 0.265", "0.17 0.29 0.3"),
                   encoding="utf-8")
    page = _page(_context(_profiles()))
    try:
        page.show()
        dialog = page.open_indexing()
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([str(good)], ""))
        QTest.mouseClick(dialog.add_cif_button, Qt.LeftButton)
        assert COMPOSITION_OFF not in dialog.status_label.text()
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *_: ([str(bad)], ""))
        QTest.mouseClick(dialog.add_cif_button, Qt.LeftButton)
        assert "model.cif" in dialog.status_label.text() and COMPOSITION_OFF in dialog.status_label.text()
        apply_language("zh", [page, dialog])
        assert "化学式乘以 Z 不符" in dialog.status_label.text()
    finally:
        apply_language("en")
        page.dispose()
        page.close()
