"""Novice blind tests, round 9: a .poni opened with the frames is their calibration (and is said to be), the
automatic analysis's report exported with the curves, the unit Fitting read q in, the S(q) hint, the GISAXS outcome
line by population, ψ named in its own field, a mask that changes nothing, a header distance kept against the
calibration, and the user mask near the top of its step. Public frames (``tests/data/external``) and invented
values only."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.gimap.shared.geometry.calibration_origin import (
    AUTOMATIC_SEARCH, CHOSEN, NAMED_MARK, OPENED_SOURCE, OPENED_WITH_FRAMES, origin_of,
)

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "tests" / "data" / "external"
GALAXI = EXTERNAL / "gisaxs_galaxi"
XEUSS = EXTERNAL / "giwaxs_xeuss_pbte"


def _page():
    from src.gimap.features.assistant.bootstrap import create_guided_analysis
    from tests.test_assistant_gui import (
        AnalyzePage, AppContext, InMemoryInstrumentProfileRepository, InMemorySessionRepository,
        InMemorySettingsRepository, InMemoryUserPreferencesRepository, _app, create_analyze_view_model,
    )
    from tests.test_guided_start import _attach

    _app()
    context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                         preferences=InMemoryUserPreferencesRepository(),
                         instrument_profiles=InMemoryInstrumentProfileRepository([]))
    page = AnalyzePage(create_analyze_view_model(context))
    guided = create_guided_analysis(context, automation=page.automation, parent=page)
    _attach(page, guided)
    page.analysisShown.connect(lambda analysis: guided.frame_shown(str(analysis.path)))
    page.geometryReviewed.connect(guided.geometry_reviewed)
    guided.saved.connect(page.automatic_saved)
    page.set_automatic_report(guided.report_scope, guided.write_report_into)  # as the main window wires them
    guided.reportScopeChanged.connect(page.refresh_report_option)
    return page, guided


def _shown(page, condition, timeout=90.0):
    from tests.test_assistant_gui import _wait

    assert page.tasks.wait(timeout)
    _wait(lambda: not page.tasks.is_busy() and condition(), timeout)


# -- 1. who picked the calibration ---------------------------------------------------------------------------------

def test_the_three_origins_of_a_calibration_are_read_from_how_and_the_profile_source() -> None:
    opened = OPENED_SOURCE.format(path="/data/run/cal.poni")
    assert origin_of("chosen", opened) == OPENED_WITH_FRAMES
    assert origin_of("matched", opened) == OPENED_WITH_FRAMES  # a later session matches it by size: still the person's
    assert origin_of("chosen", ".poni loaded: /data/cal.poni") == CHOSEN
    assert origin_of("matched", "entered in GIMaP") == CHOSEN
    assert origin_of("file", ".poni beside the frame: /data/run/cal.poni") == AUTOMATIC_SEARCH
    assert origin_of("chosen", "automatic analysis: cal.poni [/data/cal.poni]") == AUTOMATIC_SEARCH
    assert origin_of("chosen", f"automatic analysis: {NAMED_MARK}cal.poni [/data/cal.poni]") == CHOSEN
    assert origin_of("missing", opened) is None and origin_of("record", "") is None


def test_a_profile_matched_by_detector_is_said_to_be_picked_for_it_and_to_be_checked(monkeypatch) -> None:
    from src.gimap.app.presentation.i18n import apply_language, current_language

    page, guided = _page()
    language = current_language()
    try:
        guided._shown_path = "frame.tif"
        status = {"geometry": {"resolved_by": "matched", "instrument_profile": "Detector 2048×2048", "incidence_deg": .2},
                  "profile_source": "entered in GIMaP", "detector": "Eiger 4M"}
        monkeypatch.setattr(guided, "_status", lambda: status)
        guided._refresh_inputs()
        assert "Picked from the saved profiles by detector: check it is this experiment's" in guided.input_summary.text()
        status["detector"] = None  # the file names none: matched by its frame size only
        guided._refresh_inputs()
        assert ("Picked from the saved profiles by frame size (the file names no detector): check it is this "
                "experiment's") in guided.input_summary.text()
        status["detector"] = "Eiger 4M"
        assert guided.input_summary.text().count("Saved profile · Detector 2048×2048") == 1  # not "Chosen ·"
        apply_language("zh")
        guided._refresh_inputs()
        assert "按探测器从已存配置中选出：请确认它属于本次实验" in guided.input_summary.text()
    finally:
        apply_language(language)
        page.dispose()


def test_a_profile_matched_from_a_file_beside_the_frame_is_named_by_that_file(tmp_path, monkeypatch) -> None:
    """A walkthrough saw one .poni beside the frame labelled "Beside frame", then "Found automatically", then "Picked
    from the saved profiles by detector: check it". Matched by detector from the file in the frame's folder, it reads
    "Beside frame" without the check; opened with the frames, it stays the person's ("Opened with frames")."""
    page, guided = _page()
    try:
        frame, poni = tmp_path / "frame.tif", tmp_path / "setup.poni"
        guided._shown_path = str(frame)
        geometry = {"resolved_by": "matched", "instrument_profile": "Detector 2048×2048", "incidence_deg": .2,
                    "poni_reference": {"path": str(poni), "file": "setup.poni"}}
        status = {"path": str(frame), "geometry": geometry, "profile_source": "entered in GIMaP"}
        monkeypatch.setattr(guided, "_status", lambda: status)
        guided._refresh_inputs()
        text = guided.input_summary.text()
        assert "Beside frame · " in text and "setup.poni" in text and "Picked from the saved profiles" not in text
        # found by the run's search in the frame's folder: after the run too, the file beside the frame
        geometry.update(resolved_by="chosen", calibration_origin="automatic_search")
        guided._refresh_inputs()
        assert "Beside frame · " in guided.input_summary.text()
        guided.report = {"ok": True, "geometry": dict(geometry), "needs_attention": [], "decisions": []}
        guided._refresh_inputs()
        shown = guided.input_summary.text()
        assert "Beside frame · " in shown and "Found automatically" not in shown
        guided.report = None
        geometry["calibration_origin"] = "opened_with_frames"
        guided._refresh_inputs()
        assert "Opened with frames · " in guided.input_summary.text()
    finally:
        page.dispose()


def test_a_poni_opened_with_the_frame_is_their_calibration_and_the_run_does_not_search(tmp_path) -> None:
    from src.gimap.features.analyze.application.export_record import analysis_metadata
    from src.gimap.features.assistant.application.pipeline_geometry import OPENED_DECISION, SEARCHED
    from tests.test_assistant_gui import _wait

    folder = tmp_path / "galaxi"
    shutil.copytree(GALAXI, folder)
    frame, poni = folder / "galaxi_data.tif", folder / "galaxi_bornagain.poni"
    page, guided = _page()
    try:
        assert page.import_paths([str(frame), str(poni)], interactive=False)  # dropped or selected together
        source = lambda: getattr(page.view_model.state.analysis.resolution.profile, "source", "") or ""  # noqa: E731
        _shown(page, lambda: page.view_model.state.analysis is not None and source().startswith(".poni opened"))
        analysis = page.view_model.state.analysis
        assert analysis.resolution.how == "chosen" and source() == OPENED_SOURCE.format(path=str(poni))
        record = analysis_metadata(analysis)
        assert record["geometry_resolution"]["calibration_origin"] == OPENED_WITH_FRAMES
        assert "opened with the frames" in page.view_model.geometry_summary()
        assert page.automation().status()["geometry"]["calibration_origin"] == OPENED_WITH_FRAMES
        page.incidence_spin.setValue(0.463)
        page.commit_pending_incidence()
        _shown(page, lambda: True)
        guided.find_geometry()
        _wait(lambda: not guided._busy(), 120)
        report = guided.report
        assert report["geometry"]["calibration_origin"] == OPENED_WITH_FRAMES
        decisions = [item["decision"] for item in report["decisions"]]
        assert OPENED_DECISION.format(name=analysis.resolution.profile.name) in decisions
        assert not any(item["what"] == SEARCHED for item in report["decisions"])
        assert not any(step["tool"] == "find_calibration_files" for step in report["steps"])
    finally:
        page.dispose()


def test_several_poni_files_opened_with_the_frames_name_no_calibration(tmp_path) -> None:
    from src.gimap.features.analyze.presentation.bindings.opened_calibration import ONLY_CALIBRATION, SEVERAL

    page, _guided = _page()
    try:
        frames, chosen, why = page._split_calibration(["a.tif", "one.poni", "two.poni"])
        assert frames == ["a.tif"] and chosen is None and why == SEVERAL
        assert page._split_calibration(["one.poni"]) == ([], None, ONLY_CALIBRATION)
        assert page._split_calibration(["a.tif", "one.PONI"])[1] == "one.PONI"
    finally:
        page.dispose()


def test_the_open_dialog_offers_the_frames_with_a_poni() -> None:
    from src.gimap.features.analyze.presentation.source_texts import FILE_FILTER, OPEN_FILTER

    assert OPEN_FILTER.startswith("Detector frames and calibration (") and "*.poni)" in OPEN_FILTER
    assert OPEN_FILTER.endswith(FILE_FILTER) and "*.poni" not in FILE_FILTER  # background and dark: frames only


# -- 2. the automatic analysis's report with Export Curves ---------------------------------------------------------

def test_export_curves_writes_the_automatic_analysis_report_of_this_frame_only(tmp_path) -> None:
    from src.gimap.features.analyze.presentation.bindings.export_report import REPORT_ELSEWHERE
    from tests.test_assistant_gui import _wait

    folder = tmp_path / "galaxi"
    shutil.copytree(GALAXI, folder)
    page, guided = _page()
    told = []
    page.notify_written = lambda notice, folder, level="ok", **_options: told.append((notice, folder))
    try:
        assert page.import_paths([str(folder / "galaxi_data.tif"), str(folder / "galaxi_bornagain.poni")],
                                 interactive=False)
        _shown(page, lambda: page.view_model.state.analysis is not None
               and page.view_model.state.analysis.resolution.how == "chosen")
        assert page.export_report_check.isHidden()  # no results yet: nothing to include
        page.incidence_spin.setValue(0.463)
        page.commit_pending_incidence()
        _shown(page, lambda: True)
        guided.find_geometry()
        _wait(lambda: not guided._busy(), 120)
        assert guided.report_scope() == ("this_frame", "galaxi_data.tif")
        assert not page.export_report_check.isHidden() and page.export_report_check.isEnabled()
        assert page.export_report_check.isChecked() and page.export_report_note.isHidden()
        out = tmp_path / "out"
        out.mkdir()
        page.keep_export_folder(out)
        page.export_current()
        report = out / "galaxi_data_report.html"
        assert report.is_file() and "<html" in report.read_text(encoding="utf-8").lower()
        notice, written_to = told[-1]
        count = len(list(out.iterdir()))
        assert f"Saved {count} files" in notice and "With the automatic analysis report: galaxi_data_report.html" in notice
        page.export_report_check.setChecked(False)  # unticked: the curves alone
        report.unlink()
        page.export_current()
        assert not report.exists() and "automatic analysis report" not in told[-1][0]
        guided.frame_shown(str(folder / "another_frame.tif"))  # the results now belong to another frame
        assert guided.report_scope() == ("other_frame", "")
        assert not page.export_report_check.isHidden() and not page.export_report_check.isEnabled()
        assert page.export_report_note.text() == REPORT_ELSEWHERE
        guided.files_cleared()
        assert guided.report_scope() == ("none", "") and page.export_report_check.isHidden()
    finally:
        page.dispose()


# -- 3, 4. Fitting: the unit q was read in; when S(q) belongs ------------------------------------------------------

def test_a_curve_read_in_inverse_angstrom_says_so_above_the_plot() -> None:
    from src.gimap.features.fitting.presentation.unit_texts import converted_note

    assert converted_note("angstrom") == "q read in Å⁻¹, shown in nm⁻¹"
    assert converted_note("nm") == "" and converted_note("") == ""


def test_the_unit_question_says_the_choice_is_kept_for_the_folder() -> None:
    source = (ROOT / "src/gimap/features/fitting/presentation/views/fit_page_view.py").read_text(encoding="utf-8")
    assert "applies only to this curve" not in source and "kept for the files of this folder" in source


def test_the_structure_factor_says_when_to_use_it() -> None:
    from src.gimap.features.fitting.presentation.single.model_editor import STRUCTURE_HINT

    assert STRUCTURE_HINT.startswith("Turn on S(q) when the particles are dense")
    assert STRUCTURE_HINT.endswith("for a dilute sample leave it off.")


# -- 5. the GISAXS outcome line ------------------------------------------------------------------------------------

def _solution(**extra) -> dict:
    """Invented values: a small upright cylinder with a tiny intensity weight but a narrow interval, and a sphere
    whose radius the report marks as not determined."""
    solution = {
        "model": "upright cylinder + sphere (S)", "chi2": 1.1,
        "components": [{"type": "vertical_cylinder", "weight": 0.03, "amplitude": 900.0, "R": 5.5},
                       {"type": "sphere", "weight": 0.97, "amplitude": 3.0e4, "R": 9.1, "D": 200.0}],
        "flags": ["qzR_cov:R_2"], "at_bounds": [], "intervals": {},
    }
    solution.update(extra)
    return solution


def test_each_radius_is_said_with_its_population_weight_and_what_limits_it(qt_application) -> None:
    from src.gimap.features.assistant.presentation.guided_populations import population_text

    assert population_text(_solution()) == (
        "R 5.5 nm (upright cylinder, weight 0.03) / not determined (this fit 9.1 nm; sphere (S), weight 0.97)")
    # A small weight never makes a radius undetermined; a wide interval or a bound does, beside that number.
    wide = _solution(flags=["unconstrained:R_1"], at_bounds=[{"parameter": "D", "bound": "upper", "component": 1}])
    assert population_text(wide) == ("R not determined (this fit 5.5 nm; upright cylinder, weight 0.03) / 9.1 nm "
                                     "(sphere (S), weight 0.97; D 200 nm at its upper bound)")
    # The background, beam tail and resolution at a bound stay in the table and Fit details, not in this line.
    tail = _solution(at_bounds=[{"parameter": "sigma_Res", "bound": "lower", "component": None}])
    assert population_text(tail) == population_text(_solution())
    biased = _solution(flags=["qzR:R_2"])
    assert population_text(biased).endswith("9.1 nm (sphere (S), weight 0.97, may be biased at q_z = 0)")
    unused = _solution(flags=["absent:1"])
    assert population_text(unused) == "R 9.1 nm (sphere (S), weight 0.97)"  # (the other: unused, left aside)


def test_the_outcome_line_keeps_the_population_order_and_says_when_two_models_fit_alike(qt_application) -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.presentation.guided_gisaxs import outcome_summary

    best = _solution(bic_weight=0.5, rank=1)
    rival = dict(_solution(model="sphere + sphere (S)", bic_weight=0.4, rank=2), alone=False)
    report = {"gisaxs": {"spacing": {"distance_nm": 55.6, "kind": "shoulder"},
                         "fit": {"solutions": [best, rival], "chosen": 0}}}
    line = outcome_summary(report)
    assert "2π/q* = 55.6 nm (shoulder)" in line  # the spacing as before
    assert line.index("5.5 nm (upright cylinder") < line.index("9.1 nm; sphere (S)")  # order of the radii, not weight
    assert line.endswith("Two models fit comparably well: treat R as tentative")
    apply_language("zh")
    try:
        chinese = outcome_summary(report)
        assert "R 5.5 nm（upright cylinder，权重 0.03）" in chinese and "未确定" in chinese
        assert chinese.endswith("两个模型拟合得差不多好：R 只能作为暂定值")
    finally:
        apply_language("en")


# -- 6, 7, 9. Analyze's Geometry and Mask steps --------------------------------------------------------------------

def test_the_sample_roll_field_names_psi_and_the_user_mask_comes_first(qt_application) -> None:
    from src.gimap.features.analyze.presentation.views.analyze_steps_view import ROLL_HEADING

    page, _guided = _page()
    try:
        assert page.sample_roll_spin.prefix() == "ψ " and "αi" not in page.sample_roll_spin.prefix()
        assert ROLL_HEADING == "Sample roll ψ (αi: in the bar above)"
        layout = page.bad_pixels_check.parentWidget().layout()
        widgets = [layout.itemAt(i).widget() for i in range(layout.count()) if layout.itemAt(i).widget() is not None]
        order = [widgets.index(widget) for widget in (page.bad_pixels_check, page.mask_mode, page.normalisation_section,
                                                      page.detector_errors_section)]
        assert order == sorted(order)  # the pixels left out, the person's mask, then the intensity corrections
    finally:
        page.dispose()


def test_a_mask_that_adds_nothing_says_so_in_words() -> None:
    from src.gimap.features.analyze.presentation.mask_texts import user_mask_line, user_mask_state

    nothing = {"marked": 16564, "already_excluded": 16564, "newly_excluded": 0}
    assert "changes nothing" in user_mask_line(nothing) and "16564" in user_mask_line(nothing)
    assert user_mask_state(nothing) == "Mask changes nothing"
    more = {"marked": 200, "already_excluded": 50, "newly_excluded": 150}
    assert "150 more excluded" in user_mask_line(more) and user_mask_state(more) == "Mask: 150 more excluded"


# -- 8. a header distance kept against the calibration -------------------------------------------------------------

def test_keep_calibration_settles_the_header_distance_and_is_recorded(tmp_path) -> None:
    from src.gimap.features.analyze.presentation.bindings.distance_review import KEPT, NOT_REVIEWED
    from src.gimap.features.assistant.application.pipeline_geometry import DISTANCE_KEPT
    from tests.test_assistant_gui import _wait

    folder = tmp_path / "pbte"
    shutil.copytree(XEUSS, folder)
    page, guided = _page()
    try:
        page.set_mode_choice("giwaxs")
        assert page.import_paths([str(folder / "PbTe_3010_r1_PT_1_10_0_00028.edf"),
                                  str(folder / "AgBe_250403_XENOCS.poni")], interactive=False)
        _shown(page, lambda: page.view_model.state.analysis is not None
               and page.view_model.state.analysis.resolution.how == "chosen")
        analysis = page.view_model.state.analysis
        used = analysis.geometry.distance_m * 1e3
        assert not page.distance_review.isHidden() and "370 mm" in page.distance_review_label.text()
        assert "Check distance" in page.step_rail.detail("geometry")
        assert page.view_model.review_notes["header_distance_review"]["decision"] == NOT_REVIEWED
        guided._refresh_inputs()
        bar = guided.input_summary.text()
        assert "Opened with frames · " in bar and "AgBe_250403_XENOCS.poni" in bar  # who picked the calibration
        assert "⚠ Check distance" in bar and "Keep or change the calibration in the Geometry step." in bar
        page.keep_calibration_button.click()
        assert "Check distance" not in page.step_rail.detail("geometry")
        bar = guided.input_summary.text()  # at once, not after the next step
        assert "Calibration kept · " in bar and "Check distance" not in bar  # the bar no longer asks either
        assert page.keep_calibration_button.isHidden() and "kept" in page.distance_review_label.text()
        review = page.view_model.review_notes["header_distance_review"]
        assert review["decision"] == KEPT and review["header_mm"] == 370 and review["used_mm"] == pytest.approx(used, abs=0.1)
        assert page.view_model.state.analysis.geometry.distance_m * 1e3 == pytest.approx(used)  # the distance used stays
        assert page.automation().status()["geometry"]["header_distance_kept"] is True
        out = tmp_path / "out"
        written = page.view_model.export(out)
        record = json.loads(next(path for path in written if path.name.endswith("_analysis.json")).read_text("utf-8"))
        assert record["header_distance_review"]["decision"] == KEPT
        guided.saved.emit(str(out / "frame_peaks.csv"))  # a save from the Results: the status line says it, not the last
        assert page.status_text() == "Saved frame_peaks.csv"
        page.incidence_spin.setValue(0.235)
        page.commit_pending_incidence()
        _shown(page, lambda: True)
        assert "Check distance" not in page.step_rail.detail("geometry")  # remembered for this frame and calibration
        guided.find_geometry()
        _wait(lambda: not guided._busy(), 120)
        report = guided.report
        assert not any(item["item"] == "detector distance" for item in report["needs_attention"])
        assert any(item["decision"] == DISTANCE_KEPT for item in report["decisions"])

        # Kept for the session for this data folder, this calibration file (path and SHA-256) and this header
        # distance: another frame like that needs no click; another calibration, header distance or folder asks again.
        def asks(path, *calibration) -> bool:
            assert page.import_paths([str(path), *map(str, calibration)], interactive=False)
            _shown(page, lambda: Path(str(page.view_model.state.analysis.path)).name == path.name
                   and page.view_model.state.analysis.geometry is not None)
            return "Check distance" in page.step_rail.detail("geometry")

        frame = folder / "PbTe_3010_r1_PT_1_10_0_00028.edf"
        raw = frame.read_bytes()
        end = raw.index(b"}")
        (folder / "PbTe_3010_r1_PT_1_10_0_00029.edf").write_bytes(raw)
        (folder / "PbTe_3010_r1_PT_1_10_0_00030.edf").write_bytes(
            raw[:end].replace(b"SampleDistance = 0.37 ", b"SampleDistance = 0.38 ") + raw[end:])
        sibling = tmp_path / "pbte_b"
        sibling.mkdir()
        (sibling / frame.name).write_bytes(raw)
        assert not asks(folder / "PbTe_3010_r1_PT_1_10_0_00029.edf")  # same folder, calibration and header distance
        other_calibration = folder / "AgBe_copy.poni"
        other_calibration.write_text((folder / "AgBe_250403_XENOCS.poni").read_text("utf-8") + "# a copy\n", "utf-8")
        assert page.load_poni(str(other_calibration))
        _shown(page, lambda: True)
        assert "Check distance" in page.step_rail.detail("geometry")  # another calibration file asks again
        assert asks(folder / "PbTe_3010_r1_PT_1_10_0_00030.edf")  # another header distance (380 mm) asks again
        assert asks(sibling / frame.name, folder / "AgBe_250403_XENOCS.poni")  # the same file, a sibling folder: asks
    finally:
        page.dispose()


# -- 10. the wheel over a plot in a panel that scrolls -------------------------------------------------------------

def _wheel(widget, modifiers=None):
    from PyQt5.QtCore import QPoint, QPointF, Qt
    from PyQt5.QtGui import QWheelEvent
    from PyQt5.QtWidgets import QApplication

    centre = QPointF(widget.width() / 2, widget.height() / 2)
    event = QWheelEvent(centre, QPointF(widget.mapToGlobal(centre.toPoint())), QPoint(0, 0), QPoint(0, -120),
                        Qt.NoButton, modifiers if modifiers is not None else Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(widget, event)


def test_the_wheel_over_a_plot_scrolls_its_panel_and_zooms_with_ctrl_or_once_clicked(qt_application) -> None:
    from PyQt5.QtCore import Qt
    from PyQt5.QtWidgets import QScrollArea, QVBoxLayout, QWidget

    from src.gimap.app.presentation.components import CurvePlot

    area = QScrollArea()
    area.setWidgetResizable(True)
    content = QWidget()
    content.setMinimumHeight(2000)
    layout = QVBoxLayout(content)
    plot = CurvePlot("", content)
    plot.setMinimumHeight(300)
    layout.addWidget(plot)
    layout.addStretch(1)
    area.setWidget(content)
    area.resize(400, 400)
    area.show()
    qt_application.processEvents()
    view_box = plot.plot.getViewBox()
    before = view_box.viewRange()
    assert area.verticalScrollBar().maximum() > 0
    _wheel(plot.plot_widget.viewport())
    assert area.verticalScrollBar().value() > 0 and view_box.viewRange() == before  # the panel scrolled, no zoom
    area.verticalScrollBar().setValue(0)
    _wheel(plot.plot_widget.viewport(), Qt.ControlModifier)
    assert area.verticalScrollBar().value() == 0  # Ctrl: the wheel is the plot's
    plot.plot_widget.setFocus()
    _wheel(plot.plot_widget.viewport())
    assert area.verticalScrollBar().value() == 0  # clicked into: the wheel is the plot's
    area.close()
    # A plot that fills its pane (nothing to scroll) zooms with the plain wheel.
    alone = CurvePlot("")
    alone.resize(400, 300)
    alone.show()
    qt_application.processEvents()
    from src.gimap.app.presentation.components.plot_wheel import scrolling_ancestor

    assert scrolling_ancestor(alone.plot_widget) is None
    alone.close()
    # A map in a panel that scrolls (the Series heatmap) scrolls it too.
    from src.gimap.app.presentation.components import DetectorView

    area = QScrollArea()
    area.setWidgetResizable(True)
    content = QWidget()
    content.setMinimumHeight(2000)
    layout = QVBoxLayout(content)
    image = DetectorView(content)
    image.setMinimumHeight(300)
    layout.addWidget(image)
    layout.addStretch(1)
    area.setWidget(content)
    area.resize(400, 400)
    area.show()
    qt_application.processEvents()
    before = image.view_box.viewRange()
    _wheel(image.graphics.viewport())
    assert area.verticalScrollBar().value() > 0 and image.view_box.viewRange() == before
    area.close()


def test_an_opened_calibration_finds_its_frames_through_a_linked_folder(tmp_path) -> None:
    """macOS opens ``/var/…`` while the frame list resolves it to ``/private/var/…``: the folder still matches."""
    from src.gimap.features.analyze.presentation.bindings.opened_calibration import OpenedCalibrationMixin

    real = tmp_path / "data"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    used = []

    class Page(OpenedCalibrationMixin):
        def load_poni(self, path, *, opened=False):
            used.append((path, opened))

    page = Page()
    page._hold_opened_calibration(str(tmp_path / "link" / "a.poni"), [str(tmp_path / "link" / "frame.tif")])
    page._use_opened_calibration(type("Analysis", (), {"path": str(tmp_path / "elsewhere" / "frame.tif")})())
    assert used == []
    page._use_opened_calibration(type("Analysis", (), {"path": str(real / "frame.tif")})())
    assert used == [(str(tmp_path / "link" / "a.poni"), True)]


def _cut_or_squeezed(scroll) -> list:
    """What a size hint can miss: a control drawn past the right of the view, or a button, check box or radio button
    narrower than its text needs (Qt elides it, a novice reads “Ad” for “Add…”)."""
    from PyQt5.QtWidgets import QCheckBox, QPushButton, QRadioButton, QWidget

    view, content, found = scroll.viewport(), scroll.widget(), []
    for item in content.findChildren(QWidget):
        if not item.isVisibleTo(content) or item.width() <= 0:
            continue
        text = item.text() if isinstance(item, (QPushButton, QCheckBox, QRadioButton)) else item.objectName()
        if item.mapTo(view, item.rect().topRight()).x() > view.width() + 1:
            found.append(("past the edge", type(item).__name__, text))
        elif isinstance(item, (QPushButton, QCheckBox, QRadioButton)) and item.width() < item.sizeHint().width() - 1:
            found.append(("squeezed", type(item).__name__, text))
    return found


@pytest.mark.parametrize("language", ("en", "zh"))
def test_every_step_fits_the_step_panel_at_its_least_width(language) -> None:
    """A blind trial read text cut at the right of the Geometry step: the panel's content was wider than its view
    (the beam-centre button on one line, a section header of the Mask step; in Cuts, the halves list and the row with
    Use band for Fitting). Each step of a GIWAXS and a GISAXS frame, the latter with αi and a band of the person's
    selected, fits the panel at its least width, beside the vertical scroll bar."""
    from PyQt5.QtWidgets import QApplication

    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.analyze.domain.gisaxs_cuts import GisaxsCut
    from tests.test_analyze_workspace import GALAXI, P08, _done, _public_page

    apply_language(language)
    page = _public_page()
    try:
        page.resize(1100, 800)
        page.show()
        page.ask_replace_or_add = lambda _paths: "replace"
        for frame, mode in ((P08, "giwaxs"), (GALAXI, "gisaxs")):  # each with its .poni beside it
            page.set_mode_choice(mode)  # (chosen before the frame is opened)
            page.add_paths([str(frame)])
            _done(page)
            assert page.view_model.state.analysis.kind == mode
            if mode == "gisaxs":
                page.incidence_spin.setValue(0.463)
                page.commit_pending_incidence()
                _done(page)
                page.add_gisaxs_cut("horizontal", GisaxsCut("Specular", "horizontal", qz=(0.074, 0.077)))
                _done(page)
                page.show_step("cuts")
                QApplication.processEvents()
                assert not page.use_band_button.isHidden()  # the selected band can go to Fitting
            page.splitter.setSizes([page.process_panel.minimumWidth(), 500, 500])
            for key, scroll in page.step_pages.items():
                page.show_step(key)
                QApplication.processEvents()
                bar = scroll.verticalScrollBar().sizeHint().width()
                room = page.process_panel.width() - page.process_panel.layout().contentsMargins().left() \
                    - page.process_panel.layout().contentsMargins().right() - bar - 2 * scroll.frameWidth()
                assert scroll.widget().minimumSizeHint().width() <= room, (frame.name, key, language)
                assert _cut_or_squeezed(scroll) == [], (frame.name, key, language)
    finally:
        apply_language("en")
        page.dispose()
        page.close()


def test_a_mask_file_renamed_within_the_same_folder_time_is_still_found(tmp_path) -> None:
    """Windows stamps a folder from a clock of about 15 ms: a rename back and forth can leave its time unchanged, and
    the folder's listing must not keep the name that is gone."""
    import os

    from src.gimap.features.analyze.presentation.bindings.mask_files import masks_beside

    frame = tmp_path / "frame.edf"
    frame.write_bytes(b"")
    (tmp_path / "mask_a.edf").write_bytes(b"")
    assert masks_beside(frame) == [tmp_path / "mask_a.edf"]
    stamp = tmp_path.stat().st_mtime_ns
    (tmp_path / "mask_a.edf").rename(tmp_path / "beamstop_mask.edf")
    os.utime(tmp_path, ns=(stamp, stamp))  # the folder's time as before the rename
    assert masks_beside(frame) == [tmp_path / "beamstop_mask.edf"]


def test_a_mask_file_beside_the_frame_is_offered_and_loaded_only_on_request(tmp_path) -> None:
    """A blind trial did not find Load… for the mask file next to the frame. The Mask step names such a file and loads
    it from its link; it is never loaded by itself, and the line goes once it is loaded."""
    from src.gimap.features.analyze.presentation.bindings.mask_files import masks_beside

    folder = tmp_path / "pbte"
    shutil.copytree(XEUSS, folder)
    frame = folder / "PbTe_3010_r1_PT_1_10_0_00028.edf"
    assert masks_beside(frame) == [folder / "mask_PbTe_3010.edf"]
    assert masks_beside(frame, [folder / "mask_PbTe_3010.edf"]) == []
    assert masks_beside(folder / "mask_PbTe_3010.edf") == []  # a mask opened as the frame is not offered for itself
    (folder / "mask_PbTe_3010.edf").rename(folder / "beamstop_mask.edf")  # the folder changed: listed again
    assert masks_beside(frame) == [folder / "beamstop_mask.edf"]
    (folder / "beamstop_mask.edf").rename(folder / "mask_PbTe_3010.edf")
    page, _guided = _page()
    try:
        page.set_mode_choice("giwaxs")
        assert page.import_paths([str(frame), str(folder / "AgBe_250403_XENOCS.poni")], interactive=False)
        _shown(page, lambda: page.view_model.state.analysis is not None)
        corrections = page.view_model.state.corrections
        assert not corrections.mask_path and not corrections.mask_shapes  # offered, not loaded
        assert not page.mask_beside_label.isHidden()
        assert "mask_PbTe_3010.edf" in page.mask_beside_label.text()
        # the step rail, always in view, says it too while no user mask is loaded
        assert page.step_rail.state("mask") == "warn"
        assert page.step_rail.detail("mask").startswith("Mask not loaded: mask_PbTe_3010.edf beside the frame")
        page.mask_beside_label.linkActivated.emit("load")
        _shown(page, lambda: page.view_model.state.corrections.mask_path is not None)
        assert Path(page.view_model.state.corrections.mask_path).name == "mask_PbTe_3010.edf"
        _shown(page, lambda: page.step_rail.state("mask") == "ok")
        assert page.mask_beside_label.isHidden() and "beside" not in page.step_rail.detail("mask")
    finally:
        page.dispose()
        page.close()


def test_a_population_is_said_with_its_share_of_the_intensity_when_recorded_and_an_unconverged_fit_is_no_tick(
        qt_application) -> None:
    """The line names a population's share of the intensity, not its weight (a normalised Scale a small particle keeps
    tiny however much it scatters), when the record has it; an older record keeps the weight. A radius of a fit whose
    sampling did not converge is a point to check with the reason, not ✓. Invented values."""
    from src.gimap.features.assistant.presentation.guided_glance import UNCONVERGED, _radius
    from src.gimap.features.assistant.presentation.guided_populations import population_facts, population_text

    shared = _solution(flags=[])
    shared["components"][0]["intensity_share"], shared["components"][1]["intensity_share"] = 0.1, 0.9
    shared["components"][0]["weight"] = 0.0  # (rounds to 0: “< 0.001” before)
    assert population_text(shared) == ("R 5.5 nm (upright cylinder, 10 % of the intensity) / 9.1 nm (sphere (S), "
                                       "90 % of the intensity)")
    assert "weight 0.97" in population_text(_solution(flags=[]))  # (an older record: the weight)
    shared["intervals"] = {"R_1": {"low68": 5.3, "high68": 5.7}}
    fact = population_facts(shared)[0]
    assert not fact["unconverged"] and _radius(fact, 2).mark == "ok"
    for flag in ("bic", "low_ess"):
        fact = population_facts(dict(shared, flags=[flag]))[0]
        row = _radius(fact, 2)
        assert fact["unconverged"] == flag and row.mark == "check" and row.value.endswith(UNCONVERGED[flag])
    # a least-squares fit that did not converge is the whole fit's doubt (``_doubted``), not a sampling note
    assert not population_facts(dict(shared, converged=False))[0]["unconverged"]
