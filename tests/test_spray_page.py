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
from src.gimap.features.prediction.presentation.run_flow import ANALYSED


class Folder:
    """A run's folder: ``found`` is its overview, ``new`` its new frames."""

    def __init__(self, found):
        self.found, self.new, self.asked, self.read = found, [], [], 0

    def overview(self, folder, now):
        self.asked.append(folder)
        return replace(self.found, folder=str(folder))

    def look(self, folder, known):
        return tuple(FolderEntry(path, (1, 1), True) for path in self.new if path not in known)

    def pulses(self, found, ready=None):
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


def wait(condition, seconds: float = 30.0) -> None:  # (only a hang reaches it: a slow runner can take 10 s)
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


def test_a_finished_run_is_analysed_by_itself_and_everything_is_said(made, monkeypatch) -> None:
    from src.gimap.features.prediction.domain.run import add
    from tests.test_spray_run import cells, references

    window = made(FINISHED)
    one, two = references(.25, .4)
    one = replace(one, cells=cells("f0000.edf", .25, 7.))
    two = replace(two, cells=add([cells("f0001.edf", time=8.), cells("f0002.edf", time=9.)]))
    monkeypatch.setattr(window.computing, "prepare", lambda *args: ([one, two], []))
    page = window.page
    assert page.body.currentWidget() is page.empty_page and not page.running() and page.chip_row.isHidden()
    page.open_folder("C:/data/run_7")
    assert page.finding and chip(page, "frames")[0] == "busy"
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert page.body.currentWidget() is page.dashboard and page.folder_label.full_text() == "data/run_7"
    assert chip(page, "frames") == ("ok", "✓ 7 frames")
    assert chip(page, "geometry") == ("ok", "✓ Geometry: made_up.poni, 10 keV")
    assert chip(page, "pulses") == ("ok", "✓ 2 pulses") and page.chips["pulses"].toolTip() == "spray_log.csv"
    assert chip(page, "substrate") == ("ok", "✓ 3 bare · 4 sample frames · View frames…")
    assert chip(page, "network") == ("ok", "✓ Network: net")
    assert page.status_label.full_text() == ANALYSED.format(states=4, fits=2)  # which states were fitted, said
    assert page.status_progress.isHidden() and page.stop_button.isHidden() and not page.again_button.isHidden()
    assert page.state_label.text() == "State 4 of 4" and "0.5 s after pulse 2" in page.frame_label.full_text()
    assert page.source_label.text() == "fit, model error 3.0 %" and page.warning_label.isHidden()
    assert "Diamond" in page.values_note.text()
    assert "too narrow" not in page.values_note.text()  # (said in the manual and the record, not on every result)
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


def test_pattern_follows_the_state_then_exports_the_selected_angle_with_sources(made, monkeypatch, tmp_path):
    import json
    from xml.etree import ElementTree
    from PIL import Image
    from tests.test_spray_run import cells
    window = made(overview(7, pulses=(10.,), before=3), network=None)
    page = window.page
    def read(path, *_):
        n = int(Path(path).stem[1:])
        angle = [.4, .25, .6, .25][n - 3]
        return cells(Path(path).name, angle, float(10+n), level=100. + n)
    monkeypatch.setattr(window.computing, "read", read)
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert page.angle_combo.currentIndex() == 0
    assert "0.25°" in page.frame_label.full_text() and "0.25°" in page.angle_combo.currentText()
    assert "f0006.edf" in page.frame_label.text()
    assert np.nanmax(page.pattern_view._data) == 106.
    page.angle_combo.setCurrentIndex(1)
    page.angle_combo.activated.emit(1)
    page.show_state()
    assert "0.6°" in page.angle_combo.currentText() and "0.25°" in page.frame_label.full_text()
    assert np.nanmax(page.pattern_view._data) == 105.
    image = tmp_path / "frame.png"
    def select(_parent, _title, proposed, *_):
        assert "0.6deg" in proposed
        return str(image), ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", select)
    page.save_pattern()
    with Image.open(image) as saved:
        entry = json.loads(saved.info["Description"])
    assert entry["state"] == 4 and entry["image_angle_deg"] == .6 and entry["state_angle_deg"] == .25
    assert [f["file"] for f in entry["frames"]] == ["f0005.edf"]
    assert entry["frames"][0]["sha256"] == "0" * 64
    page.save_pattern(str(tmp_path / "frame.svg"))
    assert json.loads(ElementTree.parse(tmp_path / "frame.svg").find(".//{*}desc").text) == entry
    assert not page.pattern_view.plot.titleLabel.text
    def moved(*_):
        page.previous_button.click()
        return str(tmp_path / "changed.png"), ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", moved)
    page.save_pattern()
    assert not (tmp_path / "changed.png").exists()
    assert page.angle_combo.currentIndex() == 0 and "0.6°" in page.angle_combo.currentText()
    page.next_button.click()
    assert page.angle_combo.currentIndex() == 0 and "0.25°" in page.angle_combo.currentText()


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
    assert not page.fit_button.isEnabled() and page.fit_button.text() == "Fit This State"
    assert not page.banner.isHidden() and "Analyse Again" in page.banner.message_label.text()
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


def test_finished_read_only_run_can_be_saved_later_without_restarting(made, monkeypatch):
    window = made(FINISHED, broken=("C:/run/gimap_analysis", "C:/also_read_only"))
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    original, work = page.analysis, list(window.computing.asked)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: "")
    page.choose_record_folder()
    assert original.keeper.problem and not window.records.lines
    page.choose_record_folder("C:/also_read_only")
    assert original.keeper.problem and not window.records.lines
    page.choose_record_folder("C:/saved")
    target = Path("C:/saved/record")
    lines = window.records.lines[target]
    assert target / "states.csv" in window.records.tables
    assert lines[-1] == "closed" and sum(line == "closed" for line in lines) == 1
    assert [entry["type"] for entry in lines[:-1]].count("end") == 1
    assert len(window.records.tables[target / "states.csv"][2]) == 4
    assert not original.keeper.problem and page.analysis is original and original.stopped
    assert window.computing.asked == work
    assert any("Analysis recorded" in item.text() for item in visible_toasts(window))
    assert not any("cannot be written" in item.text() for item in visible_toasts(window))


def test_record_error_does_not_follow_the_user_into_the_next_run(made):
    window = made(FINISHED, broken=("C:/run/gimap_analysis",))
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert any("cannot be written" in item.text() for item in visible_toasts(window))
    page.open_folder("C:/other")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert not any("cannot be written" in item.text() for item in visible_toasts(window))
    assert page.analysis.keeper.folder == Path("C:/other/gimap_analysis/record")


def test_final_table_write_error_is_actionable_even_after_the_last_fit(made, monkeypatch):
    window = made(FINISHED)
    page = window.page
    write = window.records.write_table

    def full(*_args):
        raise OSError("disk full")

    monkeypatch.setattr(window.records, "write_table", full)
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert page.analysis.keeper.problem == "disk full"
    assert not any("Analysis recorded" in item.text() for item in visible_toasts(window))
    notice = next(item for item in visible_toasts(window) if "disk full" in item.text())
    monkeypatch.setattr(window.records, "write_table", write)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_args: "C:/second")
    notice.action_button.click()
    target = Path("C:/second/record")
    assert target / "states.csv" in window.records.tables
    assert window.records.lines[target] == window.records.lines[Path("C:/run/gimap_analysis/record")]
    assert window.records.lines[target][-1] == "closed"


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
    page.record_clear.click()  # The default is still read-only. Keep the working record and the fit.
    assert page.analysis is analysis and not page._options_timer.isActive()
    assert page.record_label.full_text() == "elsewhere" and not analysis.keeper.problem
    assert any("Keeping the previous one" in toast.text() for toast in visible_toasts(window))
    window.records.broken.clear()
    page.record_clear.click()
    assert page.record_label.full_text() == "gimap_analysis, in the run's folder"
    assert page.analysis is analysis and analysis.keeper.folder == Path("C:/run/gimap_analysis/record")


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
        assert page.status_label.full_text() == ZH[ANALYSED].format(states=4, fits=2)
        assert page.values_table.horizontalHeaderItem(2).text() == ZH["Model 68 %"]
        assert ZH["Pale: the data say little about this value."] in page.values_note.text()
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

@pytest.mark.parametrize("before, live, state, hint", [
    (0, False, "warn", "Check timing"),
    (0, True, "warn", "Check timing"),
    (None, False, "warn", "Check timing"),
    (7, False, "warn", "Check timing"),
    (7, True, "busy", "Waiting"),
])
def test_pulse_chip_needs_frames_on_both_sides(made, before, live, state, hint) -> None:
    page = made(replace(FINISHED, before_first_pulse=before, live=live)).page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None)
    assert chip(page, "pulses")[0] == state
    assert hint in chip(page, "pulses")[1]
    assert "spray_log.csv" in page.chips["pulses"].toolTip()


def test_manual_bare_frames_do_not_validate_an_unmatched_clock(made) -> None:
    page = made(replace(FINISHED, before_first_pulse=0)).page
    page.choose_substrate("cnf")
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.problem)
    assert "clock" in page.banner.message_label.text()
    page.bare_spin.setValue(3)
    wait(lambda: page.analysis.stopped and len(page.analysis.run.results) == 4)
    assert chip(page, "pulses")[0] == "warn"
    assert "clock" in page.chips["pulses"].toolTip()
    assert page.analysis.run.pulses == FINISHED.pulses


def test_changing_a_writable_record_folder_does_not_repeat_the_fit(made, monkeypatch):
    window = made(FINISHED)
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    original, work = page.analysis, list(window.computing.asked)
    first = original.keeper.folder
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: "C:/saved")
    assert page.record_copy_action.isEnabled()
    page.record_copy_action.trigger()
    assert original.keeper.folder == first and not page.settings.record_folder
    assert window.records.lines[first] == window.records.lines[Path("C:/saved/record")]
    assert window.records.tables[first / "states.csv"] == window.records.tables[Path("C:/saved/record/states.csv")]
    page.choose_record_folder("C:/saved")
    assert not page._options_timer.isActive()
    second = Path("C:/saved/record")
    assert original.keeper.folder == second
    assert window.records.lines[first] == window.records.lines[second]
    assert window.records.tables[first / "states.csv"] == window.records.tables[second / "states.csv"]
    page.record_clear.click()
    assert page.analysis is original and original.stopped and not page._options_timer.isActive()
    assert window.computing.asked == work

def test_a_recent_copy_can_be_treated_as_finished_until_another_folder_is_chosen(made):
    window = made(overview(36, live=True, pulses=(10.,), before=8))
    page = window.page
    page.open_folder("C:/copy")
    wait(lambda: page.analysis and len(page.analysis.run.results) == 12 and not page.analysis.busy)
    assert chip(page, "frames")[0] == "warn" and "16 skipped" in chip(page, "frames")[1]
    assert "8 bare" in chip(page, "substrate")[1]
    assert page.mode_button.isVisible() and page.mode_button.text() == "Run as Finished"
    page.mode_button.click()
    wait(lambda: page.analysis and page.analysis.stopped)
    assert not page._look_timer.isActive()
    assert len(page.analysis.run.results) == 28 and "28 sample" in chip(page, "substrate")[1]
    assert page.mode_button.text() == "Resume Auto"
    lines = window.records.lines[page.analysis.keeper.folder]
    assert lines[-2]["passed_over"] == 0 and lines[-2]["analysed"] == 28
    header = next(row for row in reversed(lines) if isinstance(row, dict) and row["type"] == "run")
    assert header["processing_mode"] == "finished" and header["bare_frame_count"] == 8
    page.again()
    wait(lambda: page.analysis and page.analysis.stopped)
    assert not page.analysis.run.live and not page._look_timer.isActive()
    page.mode_button.click()
    wait(lambda: page.analysis and page.analysis.run.live)
    assert page._look_timer.isActive()
    page.mode_button.click()
    wait(lambda: page.analysis and not page.analysis.run.live)
    page.open_folder("C:/online")
    wait(lambda: page.analysis and page.analysis.run.live)


def test_finished_sampling_is_visible_even_without_a_live_watch(made):
    page = made(overview(313, live=False, pulses=(10.,), before=8)).page
    page.open_folder("C:/older")
    wait(lambda: page.analysis and page.analysis.run.bare is not None)
    assert chip(page, "frames")[0] == "warn" and "5 skipped" in chip(page, "frames")[1]
    assert page.mode_button.isHidden()
    page.stop()

def test_frame_list_reports_the_current_angle_only_and_exposure_even_when_angle_picker_is_hidden(made, monkeypatch, tmp_path):
    import json
    from PIL import Image
    from tests.test_spray_run import cells
    from src.gimap.features.prediction.application.record import state_entry

    window = made(overview(7, pulses=(10.,), before=3), network=None)
    page = window.page

    def read(path, *_):
        n = int(Path(path).stem[1:])
        return cells(Path(path).name, .4, float(10+n), seconds=.6, level=70. + n)

    monkeypatch.setattr(window.computing, "read", read)
    page.sum_spin.setValue(4.)
    page._options_timer.stop()
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert page.angle_combo.isHidden()
    assert "4 frames" in page.frames_button.text() and "2.4 s" in page.frames_button.text()
    page.frames_button.click()
    dialog = page.frames_dialog
    assert dialog.isVisible() and dialog.table.rowCount() == 4
    assert [dialog.table.item(i, 0).text() for i in range(4)] == [f"f{n:04d}.edf" for n in range(3, 7)]
    page.previous_button.click()
    assert "3 frames" in page.frames_button.text()
    assert dialog.table.rowCount() == 4  # a labelled snapshot, even during live acquisition
    dialog.close()
    window.activateWindow()
    QApplication.processEvents()
    page.frames_button.click()
    QApplication.processEvents()
    dialog = page.frames_dialog
    assert dialog.isVisible() and dialog.table.rowCount() == 3
    if QApplication.platformName() == "offscreen":
        assert dialog.isActiveWindow()
    dialog.close()
    page.next_button.click()
    saved = tmp_path / "four.png"
    page.save_pattern(str(saved))
    entry = json.loads(Image.open(saved).info["Description"])
    source = state_entry(page.shown())["images"][0]
    assert entry["frames"] == source["frames"] and len(source["frames"]) == 4
    assert source["exposure_s"] == entry["total_exposure_s"] == pytest.approx(2.4)
    assert all(f["sha256"] == "0" * 64 for f in source["frames"])
    assert entry["sum_limit_s"] == 4.


@pytest.mark.parametrize("mode", ["save", "cancel", "manual", "changed"])
def test_arrivals_while_choosing_an_image_path_keep_the_requested_state(made, monkeypatch, tmp_path, mode):
    import json
    from PIL import Image

    window = made(LIVE, network=None)
    page = window.page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and len(page.analysis.run.results) == 3 and not page.analysis.busy)
    if mode == "manual":
        page.previous_button.click()
    before = page.shown()
    pixels = page.pattern_view._data.copy()
    target = tmp_path / "live.png"
    def select(_parent, _title, name, *_):
        assert f"state{before.number + 1}_" in name
        window.folder.new = ["C:/run/n1.edf", "C:/run/n2.edf"]
        wait(lambda: len(page.analysis.run.results) >= 4 and not page.analysis.busy)
        assert page.shown() is before
        np.testing.assert_array_equal(page.pattern_view._data, pixels)
        if mode == "changed":
            page.pattern_view._data[:] = 2345.
        return ("" if mode == "cancel" else str(target)), ""
    monkeypatch.setattr(QFileDialog, "getSaveFileName", select)
    page.save_pattern()
    assert page.newest_check.isChecked() == (mode != "manual")
    assert page.shown() is (before if mode == "manual" else page.analysis.run.results[-1])
    if mode in ("cancel", "changed"):
        assert not target.exists()
    else:
        with Image.open(target) as saved:
            entry = json.loads(saved.info["Description"])
        assert entry["state"] == before.number + 1
        assert [x["file"] for x in entry["frames"]] == [Path(f.path).name for f in before.image_frames[0]]
    page.stop()


def test_unresolved_pulse_second_requires_independent_evidence_for_cellulose(made):
    from src.gimap.features.prediction.application.record import pulses_entry

    found = replace(FINISHED, before_first_pulse=None, ambiguous_pulse=True)
    page = made(found).page
    page.choose_substrate("cnf")
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.problem)
    assert "same second" in page.banner.message_label.text()
    assert chip(page, "pulses")[0] == "warn"
    assert not page.analysis.run.results
    page.bare_spin.setValue(3)
    wait(lambda: page.analysis.stopped and len(page.analysis.run.results) == 4)
    assert page.analysis.run.bare_frame_count == 3
    assert chip(page, "pulses")[0] == "warn"
    note = pulses_entry(page.analysis.run)["pulse_timing"]
    assert note["status"] == "unresolved_second" and note["frames_before_first_pulse"] is None
    assert note["bare_source"] == "manual"


def test_silicon_without_a_certain_reference_frame_says_the_network_estimate_is_skipped(made):
    found = replace(FINISHED, before_first_pulse=0, ambiguous_pulse=True)
    page = made(found).page
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert not page.analysis.problem and page.analysis.run.results
    state, text = chip(page, "substrate")
    assert state == "warn" and "No reference frame: network estimate skipped" in text
    assert chip(page, "pulses")[0] == "warn"


def test_cellulose_takes_the_frames_before_the_pulse_second_as_bare_and_says_so_in_the_list(made):
    found = replace(FINISHED, before_first_pulse=3, ambiguous_pulse=True)
    page = made(found, network=None).page
    page.choose_substrate("cnf")
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    assert not page.analysis.problem and page.analysis.run.bare_frame_count == 3
    assert chip(page, "pulses")[0] == "ok"
    page.chips["substrate"].click()
    assert "second of the first pulse" in page.bare_dialog.note.text()
    page.bare_dialog.close()


def test_long_image_names_list_only_actual_distinct_suffixes():
    from src.gimap.features.prediction.presentation.panels import _image_suffixes

    base = "synthetic_repeated_deposition_at_same_angle_"
    files = [Path(f"{base}{n}.edf") for n in ("00004", "00006", "00009")]
    assert _image_suffixes(files) == "00004, 00006, 00009"
    assert not _image_suffixes(files + [files[0]])
    assert not _image_suffixes(files + [Path(f"{base}other_10.edf")])
    assert not _image_suffixes(files + [Path(f"{base}00010.tif")])
    assert not _image_suffixes([Path(f"{base}1234567890.edf")])


@pytest.mark.parametrize("outcome", ["sample", "ambiguous", "stop"])
def test_watcher_checks_a_late_reference_before_calling_any_frame_a_sample(made, outcome, monkeypatch):
    window = made(overview(6, live=True, pulses=(10.,), before=6), network=None)
    page = window.page
    page.choose_substrate("cnf")
    seen = []
    def pulse(found, ready):
        if len(ready) == len(found.frames):
            return found
        seen.append(len(ready))
        # "ambiguous": f0007 ends in the whole second of the pulse, so it is not taken as bare; f0000–f0006 are.
        ambiguous = outcome == "ambiguous" and len(ready) > 7
        return replace(found, frames=ready, before_first_pulse=7, ambiguous_pulse=ambiguous)
    monkeypatch.setattr(window.folder, "pulses", pulse)
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None)
    first = page.analysis
    window.folder.new = ["C:/run/f0006.edf"]
    wait(lambda: len(first.run.overview.frames) == 7)
    assert not first.run.results and first.run.bare is None
    assert chip(page, "pulses")[0] == "busy"
    if outcome == "stop":
        page.stop()
        assert first.stopped and not first.keeper.can_copy
        assert not page.running() and not page._look_timer.isActive()
        return
    window.folder.new += ["C:/run/f0007.edf", "C:/run/f0008.edf"]
    wait(lambda: first.problem or first.run.results)
    assert seen == [7, 9]
    assert not first.problem and first.run.bare_frame_count == 7
    assert first.run.results[0].facts.path.endswith("f0007.edf")
    page.stop()


def test_bare_list_in_file_order_distinguishes_used_from_selected_and_the_first_sample(made, monkeypatch):
    from src.gimap.features.prediction.domain.run import add
    from tests.test_spray_run import cells, references

    window = made(FINISHED)
    page = window.page
    merged = add([cells("f0000.edf", time=8.), cells("f0001.edf", time=9.65)])
    ref = replace(references(.4)[0], cells=merged)
    monkeypatch.setattr(window.computing, "prepare", lambda *args: ([ref], []))
    window.computing.times = iter([10.097, 11., 12., 13.])
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    button = page.chips["substrate"]
    assert "0.4° (2)" in button.toolTip()
    button.click()
    dialog = page.bare_dialog
    table = dialog.table
    assert dialog.isVisible() and "2 of 3" in dialog.summary.text()
    assert [table.item(i, 1).text() for i in range(4)] == [f"f{i:04d}.edf" for i in range(4)]
    assert [table.item(i, 3).text() for i in range(4)] == ["-2", "-0.35", "–", "+0.097"]
    assert table.item(2, 0).text() == "Not used" and table.item(3, 0).text() == "First sample"
    assert table.item(0, 8).text() == "0" * 64
    try:
        apply_language("zh", [window])
        page.refresh_language()
        assert "首帧样品" in table.item(3, 0).text() and "曝光结束" in dialog.note.text()
    finally:
        apply_language("en", [window])
        page.refresh_language()
    dialog.close()
    button.click()
    assert page.bare_dialog.isVisible()
    page.open_folder("C:/other")
    assert not page.bare_dialog.isVisible()
    wait(lambda: page.analysis is not None and page.analysis.stopped)


@pytest.mark.parametrize("pulses,ambiguous", [((), False), ((10.,), True)])
def test_bare_list_manual_selection_does_not_invent_a_time_origin(made, pulses, ambiguous):
    window = made(replace(overview(7, pulses=pulses), ambiguous_pulse=ambiguous))
    page = window.page
    page.settings = replace(page.settings, bare_frames=3)
    page.open_folder("C:/run")
    wait(lambda: page.analysis is not None and page.analysis.stopped)
    page.chips["substrate"].click()
    dialog = page.bare_dialog
    assert "Manual" in dialog.summary.text()
    assert all(dialog.table.item(i, 3).text() == "–" for i in range(dialog.table.rowCount()))


def test_bare_list_stays_open_until_record_can_be_saved_and_wraps_names(made, monkeypatch):
    from threading import Event
    from tests.test_spray_run import cells, references

    window = made(FINISHED)
    page = window.page
    gate = Event()
    read = window.computing.read
    name = "long_" + "abcdefgh" * 24 + "_start.edf"
    found = window.folder.found
    window.folder.found = replace(found, frames=("C:/run/" + name, *found.frames[1:]))
    group = cells(name, time=7.)
    side = Path(name).with_suffix(".txt").name
    frame = replace(group.frames[0], alpha_source=f"side file {side}: Sample Alpha Stage")
    ref = replace(references(.4)[0], cells=replace(group, frames=(frame,)))
    monkeypatch.setattr(window.computing, "prepare", lambda *args: ([ref], []))

    def held(*args):
        gate.wait(8)
        return read(*args)

    monkeypatch.setattr(window.computing, "read", held)
    page.open_folder("C:/run")
    try:
        wait(lambda: page.chips["substrate"].isEnabled())
        page.chips["substrate"].click()
        dialog = page.bare_dialog
        assert dialog.isVisible() and not dialog.save.isEnabled()
        dialog.resize(640, 490)
        dialog.table.setCurrentCell(0, 1)
        QApplication.processEvents()
        assert name in dialog.details.toPlainText()
        details = dialog.details.toPlainText()
        assert details.index("Sample Alpha Stage") < details.index(side)
        assert dialog.details.horizontalScrollBar().maximum() == 0 and dialog.width() == 640
        assert dialog.table.item(2, 3).text() == "–"
    finally:
        gate.set()
    wait(lambda: page.analysis.stopped)
    assert dialog.isVisible() and dialog.save.isEnabled()
    assert dialog.table.item(2, 3).text() == "+1" and name in dialog.details.toPlainText()
    dialog.table.setCurrentCell(2, 1)
    assert "f0003.edf" in dialog.details.toPlainText()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: "C:/typed")
    dialog.save.click()
    assert window.records.lines[Path("C:/typed/record")] == window.records.lines[page.analysis.keeper.folder]
