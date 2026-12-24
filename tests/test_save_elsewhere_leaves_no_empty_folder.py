"""A save dialog that starts in Export's folder makes that folder first; a save elsewhere leaves none behind."""


def test_a_report_saved_elsewhere_leaves_no_empty_export_folder(tmp_path, monkeypatch) -> None:
    from src.gimap.features.assistant.presentation import guided_text

    frame = tmp_path / "beamtime" / "film_00003.tif"
    frame.parent.mkdir()
    monkeypatch.setattr(guided_text, "_SAVE_FOLDERS", {})
    elsewhere = tmp_path / "reports" / "film_00003_report.html"
    monkeypatch.setattr(guided_text.QFileDialog, "getSaveFileName",
                        staticmethod(lambda _parent, _title, _start, _filters: (str(elsewhere), "")))
    exports = frame.parent / "gimap_analysis"
    assert guided_text.ask_save_path(None, "Save Report", frame, "report.html", "HTML (*.html)", exports)[0] \
        == str(elsewhere)
    assert not exports.exists()
    assert sorted(path.name for path in frame.parent.iterdir()) == []
