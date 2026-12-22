"""The Methods and Results paragraphs of an in-situ series fitted in Fitting (Save ▸ Copy Methods Text and the series
report): how the frames were fitted, from where each fit started, the errors, and which frames to doubt — without
file names, in English and in Chinese."""

from dataclasses import replace

from PyQt5.QtWidgets import QApplication, QFileDialog

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.fitting.application import series_methods
from src.gimap.features.fitting.application.series_fit import FrameFit, SeriesSettings, fit_frame
from src.gimap.features.fitting.application.series_methods import TEMPLATES, frame_list, series_methods_text
from tests.test_fit_series import _model, _pages
from tests.test_series_chain import _curve


def _frames(model, count=3):
    fitted = [fit_frame(index, f"sample_{index:03d}.dat", _curve(4), model, SeriesSettings()) for index in range(count)]
    return fitted + [FrameFit(count, "broken.dat", error="no data")]


def test_the_paragraphs_say_how_the_series_was_fitted_and_which_frames_to_doubt(monkeypatch) -> None:
    model = _model(4)
    frames = _frames(model)
    assert all(frame.fitted and frame.result.converged for frame in frames[:3])
    text = series_methods_text(model, SeriesSettings(), frames)
    methods, results = text.split("\n\n")[:2]
    assert methods.startswith("A total of 3 curves of the series (")  # (the frames fitted)
    assert "were fitted one after the other with GIMaP" in methods
    assert "Each fit started from the result of the frame before it, the first from the start values" in methods
    assert "bounded least squares" in methods and "1σ errors from the covariance matrix" in methods
    assert "do not include the choice of model" in methods
    assert results.startswith("3 of the 3 fits converged, with χ²ᵣ = ")  # (the same curve three times)
    assert "Frame 4 could not be fitted." in results and results.endswith("listed in the table of the series.")
    assert "every fitted frame" in results
    assert "sample_" not in text and "broken" not in text and ".dat" not in text  # (never a file name)
    assert "Before quoting" not in text
    # A frame whose fit misses its curve is said in the Results, and what to check follows the paragraphs.
    monkeypatch.setattr(series_methods, "poor_fit", lambda frame: frame.index in (0, 1))
    text = series_methods_text(model, SeriesSettings(), frames)
    assert "In frames 1–2 χ²ᵣ is above 10 or the residuals stay on one side" in text
    assert text.split("\n\n")[-1].startswith("Before quoting these values (not part of the paragraphs): Poor fit.")
    # How each fit started follows the run's settings.
    predicted = series_methods_text(model, SeriesSettings(method="predict"), frames)
    assert "Each fit started from the solution the software's network (Predict parameters) gave for its curve: of " \
           "the solutions about as probable, the one closest to the fit of the frame before." in predicted
    same = series_methods_text(model, SeriesSettings(start="same"), frames)
    assert "Every fit started from the same start values." in same and "second pass" not in same
    assert "A second pass then went backward" in series_methods_text(model, SeriesSettings(backward=True), frames)
    # Frames not fitted say why: stopped by the person, measured at another angle (as the table's state).
    stopped = replace(frames[2], result=replace(frames[2].result, stopped=True))
    other = FrameFit(4, "other.dat", other_angle="measured at another αi")
    said = series_methods_text(model, SeriesSettings(), [*frames[:2], stopped, frames[3], other])
    assert "A total of 2 curves" in said and "Frame 3 was not fitted: the run was stopped." in said
    assert "Frame 5 was not fitted: it was measured at another incidence angle." in said
    ranged = series_methods_text(model, SeriesSettings(q_range=(0.5, 0.1)), frames)
    assert "points each, within |q| = 0.1–0.5 nm⁻¹) were fitted" in ranged
    assert series_methods_text(model, SeriesSettings(), [FrameFit(0, "x.dat", error="no data")]) == ""
    assert frame_list([7, 1, 2, 3, 9, 10]) == "1–3, 7, 9–10"


def test_every_sentence_of_the_series_paragraphs_has_its_chinese() -> None:
    assert [template for template in TEMPLATES if not translate(template, "zh")] == []
    model = _model(4)
    text = series_methods_text(model, SeriesSettings(), _frames(model),
                               translate=lambda words: translate(words, "zh") or words)
    assert "依次拟合了序列中的 3 条曲线" in text and "第 4 帧无法拟合。" in text and "were fitted" not in text


def test_the_save_menu_copies_the_paragraphs_and_the_report_begins_with_them(tmp_path, monkeypatch) -> None:
    single, series = _pages()
    try:
        series.folder = str(tmp_path)
        model = series._start_model = _model(4)
        series._settings = SeriesSettings()
        series.save_methods_action.trigger()  # nothing fitted yet: says what to do, copies nothing
        QApplication.clipboard().setText("")
        series.fits = {frame.index: frame for frame in _frames(model)}
        series.save_methods_action.trigger()
        copied = QApplication.clipboard().text()
        assert copied == series.series_methods_text() and copied.startswith("A total of 3 curves of the series")
        report = tmp_path / "report.md"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(report), ""))
        series.save_report_action.trigger()
        text = report.read_text(encoding="utf-8")
        head, methods_part = text.split("## Methods and results (for a paper)\n\n")
        assert "## Selection settings" not in head and methods_part.startswith(copied)
    finally:
        series.dispose()
        single.dispose()
