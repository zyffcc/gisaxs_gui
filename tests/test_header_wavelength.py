"""Header wavelength is evidence to check, never a silent replacement for the applied value."""
from pathlib import Path
import shutil

import pytest

from src.gimap.shared.geometry.header_check import header_wavelength_disagreement
from src.gimap.features.assistant.application import PipelineOptions
from src.gimap.features.assistant.application.pipeline_report import pipeline_markdown
from src.gimap.features.assistant.presentation.guided_inputs import applied_inputs
from src.gimap.features.assistant.presentation.guided_results import automatic_outcome
from src.gimap.features.assistant.presentation.guided_words import words


def test_energy_equivalent_threshold_and_missing_values():
    for value in (None, float("nan"), float("inf"), -2., 0, "missing", .998, 1.002):
        assert header_wavelength_disagreement(value, 1.) is None
    assert header_wavelength_disagreement(1., None) is None
    assert header_wavelength_disagreement(1.24, 1.54) == {"header": "1.24", "used": "1.54"}
    assert header_wavelength_disagreement(1.00201, 1.) is not None


@pytest.mark.parametrize("energy", [None, 10.0])
def test_header_warning_follows_applied_geometry_and_keeps_wavelength_sources(tmp_path, monkeypatch, energy):
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.app.presentation.i18n import apply_language, current_language

    monkeypatch.setenv("GIMAP_HOME", str(tmp_path / "home"))
    public = Path(__file__).parent / "data/external/giwaxs_xeuss_pbte"
    path = tmp_path / "film.edf"
    raw = next(public.glob("PbTe*.edf")).read_bytes()
    path.write_bytes(raw.replace(b"1.5419e-10", b"1.2400e-10", 1))
    calibration = shutil.copy(next(public.glob("*.poni")), tmp_path)
    session = open_headless_session(path, saved_profiles=False, out_dir=tmp_path / "out")
    try:
        report = session.run_pipeline(PipelineOptions(calibration=str(calibration), energy_kev=energy, incidence_deg=.235))
        card = session.page.data_info_label.text()
    finally:
        session.close()
    assert report["ok"] and report["header_wavelength_A"] == pytest.approx(1.24)
    assert report["calibration"]["wavelength_angstrom"] == pytest.approx(1.54)
    assert not any(item["item"] == "X-ray wavelength" for item in report["needs_attention"])  # no question: exit 0
    notes = [item for item in report["decisions"] if item["decision"].startswith("The file header gives λ")]
    text = pipeline_markdown(report)
    assert "file header λ 1.24 Å" in text
    if energy:
        assert not notes and report["geometry"]["wavelength_A"] == pytest.approx(1.239842, abs=1.e-6)
        assert "calibration λ 1.54 Å, applied λ 1.239842 Å" in text
        assert "Check λ" not in applied_inputs(report)
        return
    assert len(notes) == 1 and report["geometry"]["wavelength_A"] == pytest.approx(1.54)
    assert "1.24 Å" in card and "1.54 Å" in card
    assert "1.24 Å" in applied_inputs(report) and "1.54 Å" in applied_inputs(report)
    assert "before comparing q" in text and automatic_outcome(report)[0] == "warn"
    previous = current_language()
    try:
        apply_language("zh")
        assert "比较 q 前请核对波长" in applied_inputs(report)
        assert "文件头给出的波长" in words(notes[0]["decision"])
        assert "核对实验记录" in words(notes[0]["why"])
    finally:
        apply_language(previous)


def test_current_file_not_the_previous_frame_sets_the_warning(tmp_path):
    from tests.test_analyze_workspace import _context, _done
    from tests.test_assistant_gui import AnalyzePage, InMemoryInstrumentProfileRepository, create_analyze_view_model
    from src.gimap.features.assistant.bootstrap import create_guided_analysis

    public = Path(__file__).parent / "data/external/giwaxs_xeuss_pbte"
    raw = next(public.glob("PbTe*.edf")).read_bytes().replace(b"SampleDistance = 0.37", b"SampleDistance = .148")
    paths = [tmp_path / "first.edf", tmp_path / "second.edf"]
    paths[0].write_bytes(raw)
    paths[1].write_bytes(raw.replace(b"1.5419e-10", b"1.2400e-10", 1))
    shutil.copy(next(public.glob("*.poni")), tmp_path / "setup.poni")
    context = _context(profiles=InMemoryInstrumentProfileRepository([]))
    page = AnalyzePage(create_analyze_view_model(context))
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths(paths)
        _done(page)
        # A missing incidence is a separate preview warning, even with compatible wavelengths.
        guided._refresh_inputs()
        assert "preview at 0°" in guided.input_summary.text()
        assert guided.input_summary.property("gimapRole") == "warning"
        page.file_list.setCurrentRow(1)
        _done(page)
        guided._refresh_inputs()
        assert "preview at 0°" in guided.input_summary.text() and "1.24 Å" in guided.input_summary.text()
        page.incidence_spin.setValue(.235)
        page.commit_pending_incidence()
        _done(page)
        for index in (0, 1, 0):
            page.file_list.setCurrentRow(index)
            _done(page)
            guided._refresh_inputs()
            assert "preview at 0°" not in guided.input_summary.text()
            assert ("1.24 Å" in guided.input_summary.text()) == bool(index)
            assert ("1.24 Å" in page.data_info_label.text()) == bool(index)
            assert (guided.input_summary.property("gimapRole") == "warning") == bool(index)
            assert page.view_model.state.analysis.geometry.wavelength_angstrom == pytest.approx(1.54)
    finally:
        page.dispose()
        page.close()
