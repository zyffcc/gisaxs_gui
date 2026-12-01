"""The 2D Prediction page: it starts by itself, follows a live run, says what is missing and what it is doing, and
shows the results. The folder and the computing are made up (``test_spray_run``); nothing is fitted."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl
from PyQt5.QtGui import QDropEvent
from PyQt5.QtWidgets import QApplication, QFileDialog, QMainWindow

from src.gimap.app.presentation.components import dismiss_toasts, visible_toasts
from src.gimap.app.presentation.i18n import ZH, apply_language
from src.gimap.features.prediction.application.frame_watch import FolderEntry
from src.gimap.features.prediction.application.messages import NO_GEOMETRY
from src.gimap.features.prediction.application.models import RunSettings
from src.gimap.features.prediction.application.use_cases import SprayService
from src.gimap.features.prediction.domain.run import Pulses
from src.gimap.features.prediction.presentation import options, run_flow
from src.gimap.features.prediction.presentation.page import SprayPage
from src.gimap.features.prediction.presentation.texts import interval, name_of
from src.gimap.integrations.state import InMemoryUserPreferencesRepository
from tests.test_spray_run import NETWORK, SIZE, Records, Workers, a_fit, overview


class Folder:
    """A run's folder: ``found`` is its overview, ``new`` its new frames."""

    def __init__(self, found):
        self.found, self.new, self.asked, self.read = found, [], [], 0

    def overview(self, folder, now):
        self.asked.append(folder)
        return replace(self.found, folder=str(folder))

    def look(self, folder, known):
        return tuple(FolderEntry(path, (1, 1), True) for path in self.new if path not in known)

    def pulses(self, found):
        self.read += 1
        return found if found.pulses.times == self.found.pulses.times else replace(
            found, pulses=self.found.pulses, pulse_file=self.found.pulse_file,
            before_first_pulse=self.found.before_first_pulse)


class Networks:
    def __init__(self, info=None, problem=""):
        self.info, self.problem, self.installed = info, problem, []

    def find(self, substrate):
        return (self.info, "") if self.info is not None and self.info.substrate == substrate else (None, self.problem)

    def install(self, path):
        self.installed.append(path)
        self.info = NETWORK
        return NETWORK


class Computing(Workers):
    def __init__(self, fail=()):
        super().__init__(fail)
        self.stopped = self.ended = 0

    def stop(self):
        self.stopped += 1

    def shutdown(self):
        self.ended += 1


def wait(condition, seconds: float = 10.0) -> None:
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "the page did not get there in time"
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()


@pytest.fixture
def made(monkeypatch):
    """``made(found, …)``: a page in a window with its folder, networks, computing, records and preferences."""
    monkeypatch.setattr(run_flow, "LOOK_MS", 10)
    monkeypatch.setattr(run_flow, "LOOK_AGAIN_MS", 20)
    monkeypatch.setattr(run_flow, "PULSES_S", 0.0)
    monkeypatch.setattr(options, "DELAY_MS", 10)
    windows = []

    def make(found, *, network=NETWORK, fail=(), broken=(), preferences=None, example=lambda report: "C:/example"):
        window = QMainWindow()
        window.resize(1280, 860)
        window.folder, window.networks = Folder(found), Networks(network)
        window.computing, window.records = Computing(fail), Records(broken)
        window.preferences = preferences or InMemoryUserPreferencesRepository()
        service = SprayService(window.folder, window.networks, window.computing, window.records, example)
        window.page = SprayPage(service, preferences=window.preferences)
        window.setCentralWidget(window.page)
        window.show()
        windows.append(window)
        return window

    yield make
    for window in windows:
        dismiss_toasts(window, levels=("info", "ok", "warning", "error"))
        window.page.dispose()
        window.close()
        window.deleteLater()


FINISHED = overview(7, pulses=(10.0, 13.5), before=3)
LIVE = overview(6, live=True, pulses=(10.0,), before=3)


def chip(page, key: str) -> tuple[str, str]:
    return page.chips[key].property("state"), page.chips[key].text()


def test_a_finished_run_is_analysed_by_itself_and_everything_is_said(made) -> None:
    window = made(FINISHED)
    page = window.page
    assert page.body.currentWidget() is page.empty_page and not page.running() and page.chip_row.isHidden()
    page.open_folder("C:/data/run_7")
    assert page.finding and chip(page, "frames")[0] == "busy"
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert page.body.currentWidget() is page.dashboard and page.folder_label.full_text() == "data/run_7"
    assert chip(page, "frames") == ("ok", "✓ 7 frames")
    assert chip(page, "geometry") == ("ok", "✓ Geometry: made_up.poni, 10 keV")
    assert chip(page, "pulses") == ("ok", "✓ 2 pulses") and page.chips["pulses"].toolTip() == "spray_log.csv"
    assert chip(page, "substrate") == ("ok", "✓ Bare substrate at 2 angles")
    assert chip(page, "network") == ("ok", "✓ Network: net")
    assert page.status_label.full_text() == "Analysed: 4 states, 2 of them fitted"
    assert page.status_progress.isHidden() and page.stop_button.isHidden() and not page.again_button.isHidden()
    assert page.state_label.text() == "State 4 of 4" and "0.5 s after pulse 2" in page.frame_label.full_text()
    assert page.source_label.text() == "fit, model error 3.0 %" and page.warning_label.isHidden()
    assert "Diamond" in page.values_note.text()
    toast = visible_toasts(window)[-1]
    assert "Analysis recorded in record" in toast.text() and not page.running()
    lines = next(iter(window.records.lines.values()))
    assert lines[0]["folder"] == "C:/data/run_7" and lines[-2]["type"] == "end"


def test_the_values_are_shown_with_their_intervals_and_a_click_shows_their_course(made) -> None:
    window = made(FINISHED)
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    rows = {row.key: row for row in page.values_table._rows if row.key}
    assert len(rows) == SIZE + 1 and "surface" not in rows  # the film's values belong to a cellulose film
    radius = rows["R_small"]
    assert radius.name == "Radius, small spheres (nm)" and radius.value == "5.5"
    assert 0 < radius.drawn.low < radius.drawn.value < radius.drawn.high < 1 and radius.drawn.other > radius.drawn.value
    headings = [row.name for row in page.values_table._rows if not row.key]
    assert headings == ["Scattering", "Spheres", "Arrangement", "Water and film", "Substrate and beam"]
    assert page.values_table.chosen() == "excess" and page.course_plot.curve_count() == 1  # one angle
    row = list(rows).index("R_small") + 2  # two headings above it
    page.values_table.selectRow(row)
    assert page.values_table.chosen() == "R_small"
    assert [name for name, _x, _y in page.course_plot._source] == ["Network", "Fit"]
    fitted = page.course_plot._source[1]
    assert len(fitted[1]) == 2 and np.allclose(fitted[2], 5.5)
    assert interval(24.957, 24.93, 24.98) == ("24.96", "24.93 – 24.98") and interval(0.2, 0.2, 0.2)[0] == "0.2"
    assert interval(246.2, 221.0, 274.0)[0] == "246" and interval(0.0021, 0.0, 0.05)[0] == "0.002"


def test_another_state_can_be_chosen_and_stays_until_the_newest_is_followed_again(made) -> None:
    window = made(FINISHED)
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    page.previous_button.click()
    assert page.state_label.text() == "State 3 of 4" and not page.newest_check.isChecked()
    page._course_clicked(1.2, 0.0)  # seconds after the first pulse: the first state is at 1 s
    assert page.state_label.text() == "State 1 of 4" and not page.previous_button.isEnabled()
    assert page.source_label.text() == "estimate of the network"
    page.keyPressEvent(_key(Qt.Key_Right))
    assert page.state_label.text() == "State 2 of 4"
    page.newest_check.setChecked(True)
    assert page.state_label.text() == "State 4 of 4" and not page.next_button.isEnabled()


def _key(key):
    from PyQt5.QtCore import QEvent
    from PyQt5.QtGui import QKeyEvent

    return QKeyEvent(QEvent.KeyPress, key, Qt.NoModifier)


def test_the_model_and_the_residual_are_offered_for_a_fitted_state(made) -> None:
    window = made(FINISHED)
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    view, control = page.pattern_view, page.picture_control
    assert view.has_image() and view.log_check.isChecked() and view.title_label.text() == "Measured"
    assert all(control.button(index).isEnabled() for index in range(3))
    control.button(2).click()
    assert view.title_label.text() == "(Measured − model) / σ" and not view.log_check.isChecked()
    assert view.levels.state.fixed == (-5.0, 5.0) and not view.colormap_combo.isEnabled()
    page.choose_state(0)  # not fitted: the measurement, with its own colours; the choice stays for the next fit
    assert view.title_label.text() == "Measured" and view.log_check.isChecked() and view.colormap_combo.isEnabled()
    assert not control.button(2).isEnabled() and control.currentData() == "residual"
    page.newest_check.setChecked(True)
    assert view.title_label.text() == "(Measured − model) / σ"


def test_a_bad_fit_and_another_solution_are_warnings(made, monkeypatch) -> None:
    other = np.append(np.zeros(SIZE), 0.0)
    other[1] = 2.0
    window = made(FINISHED)
    monkeypatch.setattr(window.computing, "fit", lambda *_args: a_fit(error=0.24, alternatives=(other,)))
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    text = page.warning_label.text()
    assert not page.warning_label.isHidden() and "differ by 24 %" in text and "limit 10 %" in text
    assert "Another solution fits nearly as well: Radius, small spheres 7.4" in text
    monkeypatch.setattr(window.computing, "fit", lambda *_args: a_fit(z=6.0))
    page.again()
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert "At the end of the model's range" in page.warning_label.text()


def test_what_is_missing_is_said_and_the_run_starts_when_it_is_there(made) -> None:
    problem = NO_GEOMETRY.format(detector="Made Up", columns=10, rows=20)
    window = made(replace(FINISHED, geometry=None, problem=problem))
    page, asked = window.page, []
    page.calibrationRequested.connect(lambda: asked.append(True))
    page.open_folder("C:/run")
    wait(lambda: len(window.folder.asked) >= 2)  # looked for again
    assert not page.banner.isHidden() and page.banner.message_label.text() == problem
    assert chip(page, "geometry")[0] == "error" and page.analysis is None
    page.banner.details_button.click()
    assert asked == [True]
    window.folder.found = FINISHED  # calibrated
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert page.banner.isHidden() and chip(page, "geometry")[0] == "ok"


def test_an_empty_folder_waits_for_its_first_frames(made) -> None:
    window = made(replace(overview(0, live=True), geometry=None, shape=None))
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: len(window.folder.asked) >= 2)
    assert chip(page, "frames") == ("busy", "… Waiting for frames") and page.banner.isHidden()
    window.folder.found = LIVE
    wait(lambda: page.analysis is not None and len(page.analysis.run.results) == 3)


def test_a_live_run_is_followed_until_stop(made) -> None:
    window = made(LIVE)
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and len(page.analysis.run.results) == 3 and page.analysis.run.advice
         and not page.analysis.busy)
    assert page.running() and not page.stop_button.isHidden() and page.again_button.isHidden()
    assert page.status_label.full_text() == "Following the run: 6 frames, 3 analysed"
    assert chip(page, "frames") == ("ok", "✓ 6 frames, more may come")
    window.folder.new = ["C:/run/n1.edf", "C:/run/n2.edf"]
    wait(lambda: len(page.analysis.run.results) >= 4 and not page.analysis.busy)
    assert page.analysis.run.progress.frames == 8 and page.state_label.text().startswith("State ")
    page.stop_button.click()
    assert not page.running() and not page.again_button.isHidden() and page.analysis.stopped
    before = len(page.analysis.run.results)
    window.folder.new.append("C:/run/n3.edf")
    end = time.monotonic() + 0.15
    while time.monotonic() < end:
        QApplication.processEvents()
    assert len(page.analysis.run.results) == before  # Stop also ends the watch


def test_new_frames_of_a_finished_run_are_followed(made) -> None:
    window = made(FINISHED)
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    first = page.analysis
    window.folder.found = replace(FINISHED, live=True)
    window.folder.new = ["C:/run/new.edf"]
    wait(lambda: page.analysis is not first and page.running())
    assert page.analysis.run.live


def test_a_spray_log_that_appears_shows_the_bare_frames(made) -> None:
    window = made(overview(12, live=True))
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.run.results)
    first = page.analysis
    first.run.bare._parts.clear()  # (the made-up frames give none: nothing said which show the substrate)
    window.folder.found = replace(window.folder.found, pulses=Pulses((10.0,)), pulse_file="spray_log.csv",
                                  before_first_pulse=4)
    wait(lambda: page.analysis is not None and page.analysis is not first and page.analysis.run.results)
    assert page.analysis.run.pulses.times == (10.0,) and chip(page, "pulses")[1] == "✓ 1 pulses"


def test_a_cellulose_film_without_bare_frames_waits_or_says_so(made) -> None:
    window = made(overview(12, live=True), preferences=InMemoryUserPreferencesRepository())
    page = window.page
    page.choose_substrate("cnf")
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None)
    assert "Waiting for the first pulse" in page.status_label.full_text() and chip(page, "network")[0] == "pending"
    finished = made(overview(12))
    finished.page.choose_substrate("cnf")
    finished.page.open_folder("C:/run")
    wait(lambda: finished.page.analysis is not None and finished.page.analysis.problem)
    assert "A cellulose film needs frames of the bare substrate" in finished.page.banner.message_label.text()
    assert not finished.page.running()
    finished.page.bare_spin.setValue(4)  # enough to go on: analysed again by itself
    wait(lambda: finished.page.analysis.stopped and len(finished.page.analysis.run.results) == 8)
    assert finished.page.banner.isHidden() and "Dry film assumed" in finished.page.values_note.text()


def test_an_option_is_used_at_once_and_remembered(made) -> None:
    preferences = InMemoryUserPreferencesRepository()
    window = made(FINISHED, preferences=preferences)
    page = window.page
    assert page.bare_spin.text() == "From the spray log" and page.options_card.isHidden()
    page.options_button.click()
    assert not page.options_card.isHidden()
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    first = page.analysis
    page.sum_spin.setValue(2.5)
    page.fit_check.setChecked(False)
    wait(lambda: page.analysis is not first and page.analysis.stopped)
    assert page.analysis.run.settings.sum_seconds == 2.5 and not any(r.fit for r in page.analysis.run.results)
    page.change(mask="C:/mask.npy", bare_frames=2)
    assert page.mask_label.full_text() == "mask.npy" or page._options_timer.isActive()
    again = made(FINISHED, preferences=preferences).page
    assert again.settings == RunSettings(sum_seconds=2.5, fit=False)  # the mask and bare frames belong to one run
    assert again.sum_spin.value() == 2.5 and not again.fit_check.isChecked()


def test_the_dry_film_is_asked_for_on_cellulose_only_and_named_with_the_values(made) -> None:
    preferences = InMemoryUserPreferencesRepository()
    page = made(FINISHED, preferences=preferences).page
    page.options_button.click()
    assert all(widget.isHidden() for widget in page.film_rows)
    page.choose_substrate("cnf")
    assert not any(widget.isHidden() for widget in page.film_rows)
    assert page.film_spin.text() == "Not known: 200 nm" and page.share_spin.text() == "Not known: 70 %"
    page.settings = replace(page.settings, bare_frames=4)
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert "Dry film assumed: 200 nm, 70 % cellulose." in page.values_note.text()
    assert "wrong state without a warning" in page.values_note.text()
    first = page.analysis
    page.film_spin.setValue(185.0)
    page.share_spin.setValue(62.0)
    wait(lambda: page.analysis is not first and page.analysis.stopped)
    assert page.analysis.run.settings.dry_film == (0.62, 185.0)
    assert made(FINISHED, preferences=preferences).page.settings.dry_film == (0.62, 185.0)


def test_the_colour_bar_names_the_residual(made) -> None:
    page = made(FINISHED).page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    page.picture_control.setCurrentIndex(2)
    page._show_picture()
    assert page.picture_control.currentData() == "residual"
    assert page.pattern_view.value_label == "(Measured − model) / σ"
    page.picture_control.setCurrentIndex(0)
    page._show_picture()
    assert page.pattern_view.value_label == "I"


def test_one_state_can_be_fitted_when_fits_are_off(made) -> None:
    window = made(LIVE)
    page = window.page
    page.fit_check.setChecked(False)
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and len(page.analysis.run.results) == 3 and not page.analysis.busy)
    assert window.computing.asked.count("fit") == 0 and page.fit_button.isEnabled()
    page.choose_state(1)
    page.fit_button.click()
    wait(lambda: page.analysis.run.results[1].fit is not None)
    assert page.source_label.text().startswith("fit, model error") and page.fit_button.text() == "Fit This State"
    assert [result.fit is not None for result in page.analysis.run.results] == [False, True, False]


def test_the_angles_are_ranked_and_a_choice_is_recorded_without_moving_anything(made) -> None:
    window = made(LIVE)
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.run.advice and not page.analysis.busy)
    assert page.angles_source.text().startswith("after state ") and "What another frame of 1 s" in page.angles_text.text()
    assert list(page._angle_rows.buttons) == [0.25, 0.4] and page.decision_label.isHidden()
    page._angle_rows.buttons[0.4].click()
    assert page.analysis.run.decisions[-1].recommended == 0.25
    assert "0.4° was chosen" in page.decision_label.text() and "does not move anything" in page.decision_label.text()
    assert not page._angle_rows.buttons[0.4].isEnabled() and page._angle_rows.buttons[0.25].isEnabled()
    assert any(line["type"] == "decision" for line in next(iter(window.records.lines.values())) if line != "closed")
    page.stop_button.click()
    page.show_advice()
    assert page._angle_rows.buttons == {}  # nothing to choose for after the run


def test_the_sphere_sizes_go_to_the_sem_comparison(made) -> None:
    window = made(FINISHED)
    page, sent = window.page, []
    page.semComparisonRequested.connect(sent.append)
    assert not page.sem_button.isEnabled()
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    page.sem_button.click()
    assert sent[0]["probability"].sum() == pytest.approx(1.0) and sent[0]["metadata"]["state"] == 4


def test_without_a_network_the_fits_still_run_and_the_chip_says_why(made) -> None:
    window = made(FINISHED, network=None)
    window.networks.problem = "spray.npz cannot be used: The network's cells differ from this GIMaP's"
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert chip(page, "network") == ("warn", "! No network: fits only")
    assert "cells differ" in page.chips["network"].toolTip()
    assert window.computing.asked.count("estimate") == 0 and window.computing.asked.count("fit") == 2
    page.install_network("C:/download/net.npz")
    wait(lambda: window.computing.asked.count("estimate") == 4 and page.analysis.stopped)
    assert window.networks.installed == ["C:/download/net.npz"] and chip(page, "network")[0] == "ok"


def test_a_record_that_cannot_be_written_asks_for_another_folder_and_loses_nothing(made, monkeypatch) -> None:
    window = made(LIVE, broken=("C:/run/gimap_analysis",))
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: any("cannot be written" in toast.text() for toast in visible_toasts(window)))
    wait(lambda: page.analysis.run.advice and not page.analysis.busy)
    toast = next(toast for toast in visible_toasts(window) if "cannot be written" in toast.text())
    analysis = page.analysis
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: "C:/elsewhere")
    toast.action_button.click()
    assert page.analysis is analysis and not analysis.keeper.problem  # the analysis goes on
    assert window.records.lines[Path("C:/elsewhere/record")][0]["type"] == "run"
    assert page.settings.record_folder == "C:/elsewhere" and page.record_label.full_text() == "elsewhere"
    page.record_clear.click()
    wait(lambda: page.analysis is not analysis)
    assert page.record_label.full_text() == "gimap_analysis, in the run's folder"


def test_a_problem_is_a_notice_and_the_analysis_goes_on(made) -> None:
    window = made(FINISHED, fail={"fit"})
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert any("fit of state 3 failed: no fit" in toast.text() for toast in visible_toasts(window))
    assert page.status_label.full_text() == "Analysed: 4 states, 0 of them fitted"


def test_the_values_and_plots_are_saved_where_the_user_says(made, tmp_path, monkeypatch) -> None:
    window = made(FINISHED)
    page = window.page
    assert not page.save_button.isEnabled()
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert page.save_button.isEnabled() and page.open_record_action.isEnabled()
    proposed = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda _parent, _title, name, _kinds: (
        proposed.append(name) or str(tmp_path / "values.csv"), ""))
    page.save_table_action.trigger()
    assert Path(proposed[0]).name == "run_values.csv" and tmp_path / "values.csv" in window.records.tables
    page.values_table.choose("R_small")
    page.draw_course()
    page.save_course(str(tmp_path / "course.png"))
    page.save_pattern(str(tmp_path / "pattern.png"))
    assert (tmp_path / "course.png").stat().st_size > 1000 and (tmp_path / "pattern.png").stat().st_size > 1000
    page.save_pattern(str(tmp_path / "no such folder" / "pattern.png"))
    assert "Could not save" in page.status_label.full_text()


def test_the_example_run_is_made_once_and_opened_on_silicon(made) -> None:
    made_at = []

    def example(report):
        made_at.append(time.monotonic())
        report(1, 2, "")
        time.sleep(0.1)
        return "C:/examples/spray_on_silicon"

    window = made(FINISHED, example=example)
    page = window.page
    page.choose_substrate("cnf")
    page.example_button.click()
    page.open_example()  # a second click while it is made
    assert page.status_label.full_text() == "Making the example run …" and not page.example_button.isEnabled()
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert len(made_at) == 1 and page.folder == "C:/examples/spray_on_silicon" and page.settings.substrate == "si"

    def broken(_report):
        raise OSError("disk full")

    failed = made(FINISHED, example=broken)
    failed.page.example_button.click()
    wait(lambda: any("disk full" in toast.text() for toast in visible_toasts(failed)))
    assert failed.page.example_button.isEnabled() and failed.page.body.currentWidget() is failed.page.empty_page


def test_a_dropped_folder_or_frame_opens_the_run(made, tmp_path) -> None:
    window = made(FINISHED)
    page = window.page
    frame = tmp_path / "f.edf"
    frame.write_bytes(b"x")
    for path in (tmp_path, frame):
        page.folder = ""
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(path))])
        page.dropEvent(QDropEvent(QPointF(QPoint(5, 5)), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
        assert Path(page.folder) == tmp_path
        wait(lambda: page.analysis is not None and page.analysis.stopped)


def test_the_page_follows_the_language(made) -> None:
    window = made(FINISHED)
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    try:
        apply_language("zh", [window])
        page.refresh_language()
        assert page.state_label.text() == ZH["State {n} of {total}"].format(n=4, total=4)
        assert chip(page, "frames")[1] == "✓ " + ZH["{n} frames"].format(n=7)
        assert page.status_label.full_text() == ZH["Analysed: {states} states, {fits} of them fitted"].format(states=4, fits=2)
        assert page.values_table.horizontalHeaderItem(2).text() == ZH["68 % interval"]
        assert name_of("s_small") == "尺寸分布宽度（小球）" and name_of("R_small", unit=True) == "小球半径 (nm)"
        assert page.open_button.text() == ZH["Choose Run Folder…"]
    finally:
        apply_language("en", [window])
        page.refresh_language()
    assert page.state_label.text() == "State 4 of 4"


def test_closing_the_page_finishes_the_record_and_ends_the_processes(made) -> None:
    window = made(LIVE)
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.run.results)
    page.dispose()
    page.dispose()  # once is enough
    lines = next(iter(window.records.lines.values()))
    assert lines[-1] == "closed" and lines[-2]["type"] == "end" and window.computing.ended == 1
    assert not page._look_timer.isActive() and not page.running()
