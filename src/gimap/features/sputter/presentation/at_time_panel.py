"""The structure at any time of an analysed scan (2026-11-22, user: the structure of a frame that is not one of the
analysed windows; interpolation, or a better way).

The package does both (``iampred.at_time``): the saved path interpolated at that time, shown within seconds,
then refined to the frames of that time, which replaces it (about a minute or more). Each time comes into the result as
a window of its own, marked "on demand", among the windows in time order: the slider, tiles, images and
evolution treat it as any window. Export writes these solutions separately. A scan analysed again drops them. Needs the widgets of
``views/sputter_main_view.py`` (``at_time_*``), ``service``, ``tasks`` and the result view of ``client_panel.py``.
"""

from __future__ import annotations

from src.gimap.app.presentation.components.spin_input import replace_placeholder_on_click

from .client_flow import Failure, _guarded
from .client_texts import shown_number
from .texts import message_text, text

AT_TIME_KEY = "sputter-at-time"
REFINE_STEPS = 8
"""Refinement evaluations per parameter of a time asked for (as the package's own per-window refinement)."""
INTERPOLATING = "{time} s: interpolating saved solutions …"
REFINING = "{time} s: interpolated; refining to the frames of this time …"
AT_TIME_DONE = "{time} s: refined to the frames of this time (fit deviation {deviation})."
AT_TIME_OUTSIDE = "Choose a time between the first and the last window ({first}–{last} s)."
SHOW = "Show Window"
VIEW_ONLY = "Existing window · no recalculation"
ON_DEMAND = "Saved time · no recalculation"
CALCULATE = "Still showing {time} s · new calculations will be saved here"
RESUME = "Refine This Time"
PENDING = "Interpolation only · refine using the frames for this time"
STOPPING = "Stopping time analysis…"
STOPPED = "Time analysis stopped. Check saved windows when reopening."
INCOMPLETE = "No matching solution was returned for {time} s. Check the result folder."
TIME_INTERPOLATE = "Interpolating at {time} s"
TIME_REFINE = "Refining at {time} s · estimate only"
TIME_COMPLETE = "Refined at {time} s"
TIME_FAILED = "Time analysis failed"
TIME_CANCELLED = "Time analysis stopped"
AT_TIME_TEXTS = (TIME_INTERPOLATE, TIME_REFINE, TIME_COMPLETE, TIME_FAILED, TIME_CANCELLED, INTERPOLATING, REFINING, AT_TIME_DONE, AT_TIME_OUTSIDE, SHOW, VIEW_ONLY, ON_DEMAND, CALCULATE,
                 RESUME, PENDING, STOPPING, STOPPED, INCOMPLETE)


class AtTimePanelMixin:
    def _init_at_time(self) -> None:
        self._at_time_busy = self._at_time_stop = False
        self._at_time_source = None
        self._at_time_words = ("", {})
        replace_placeholder_on_click(self.at_time_value, first_click=True)
        self.at_time_button.clicked.connect(self.analyse_time)
        self.at_time_value.valueChanged.connect(lambda _: self._at_time_say())
        self.at_time_stop_button.hide()
        self.at_time_stop_button.clicked.connect(self._stop_at_time)

    def _at_time_result_shown(self) -> None:
        result = self.client_result
        if not self._at_time_busy and self._status_owner == "client":
            _, parts, _ = self._client_status_parts
            if parts and parts[0][0] in (TIME_COMPLETE, TIME_FAILED, TIME_CANCELLED):
                self._client_status("idle", [])
        if self._at_time_busy and result is not self._at_time_source:
            self._stop_at_time()
        usable = result is not None and bool(result.windows) and self.service.client.can_analyse_time(result)
        self.at_time_row.setVisible(usable)
        if not usable:
            return
        times = [window.time_s for window in result.windows]
        self.at_time_value.blockSignals(True)
        decimals = next((n for n in range(2, 9) if all(round(t, n) == t for t in times)), 9)
        self.at_time_value.setDecimals(decimals)
        self.at_time_value.setRange(min(times), max(times))
        self.at_time_value.blockSignals(False)
        self._follow_window_time()

    def _follow_window_time(self) -> None:
        window = self.client_window()
        if self._at_time_busy or window is None or self.at_time_row.isHidden():
            return
        self.at_time_value.blockSignals(True)
        self.at_time_value.setValue(window.time_s)
        self.at_time_value.blockSignals(False)
        self._at_time_say()

    def _time_action(self):
        from .views.sputter_main_view import AT_TIME_BUTTON

        time_s = self.at_time_value.value()
        if self.client_result is not None:
            for index, window in enumerate(self.client_result.windows):
                if abs(window.time_s - time_s) < 1e-6 or window.key == f"{time_s:g}":
                    if window.on_demand and window.entry("refined") is None:
                        return RESUME, PENDING, index
                    return SHOW, ON_DEMAND if window.on_demand else VIEW_ONLY, index
        return AT_TIME_BUTTON, CALCULATE, None

    def _at_time_sync(self) -> None:
        action, hint, _ = self._time_action()
        busy = self.running() or self._analyze_queued or getattr(self, "_exporting", False)
        self.at_time_button.setText(text(action))
        self.at_time_button.setEnabled(not busy)
        self.at_time_value.setEnabled(not busy)
        self.at_time_stop_button.setVisible(self._at_time_busy)
        self.at_time_stop_button.setEnabled(not self._at_time_stop)
        template, values = self._at_time_words
        if not template and hint == CALCULATE:
            window = self.client_window()
            values = {"time": f"{window.time_s:g}" if window else "–"}
        self.at_time_note.set_full_text(text(template or hint, **values))

    def _at_time_say(self, template: str = "", **values) -> None:
        self._at_time_words = (template, values)
        self._at_time_sync()

    def _stop_at_time(self) -> None:
        if self._at_time_busy:
            self._at_time_stop = True
            self._client_status("running", [(STOPPING, {})], None)
            self._at_time_say(STOPPING)

    def analyse_time(self) -> None:
        result = self.client_result
        if result is None or not result.windows or self.running() or self._analyze_queued or self._exporting:
            return
        action, _, index = self._time_action()
        if index is not None:
            self.select_window(index)
            if action == SHOW:
                self._follow_window_time()
                return
        times = [window.time_s for window in result.windows]
        time_s = float(self.at_time_value.value())
        if not min(times) <= time_s <= max(times):
            self._at_time_say(AT_TIME_OUTSIDE, first=f"{min(times):g}", last=f"{max(times):g}")
            return
        self._at_time_busy, self._at_time_stop = True, False
        self._at_time_source = result
        self._sync_run_buttons()
        self.sync_export_buttons()
        self._at_time_run(result, time_s, REFINE_STEPS if action == RESUME else 0)

    def _at_time_run(self, result, time_s: float, refine: int) -> None:
        stage = TIME_REFINE if refine else TIME_INTERPOLATE
        self._client_status("running", [(stage, {"time": f"{time_s:g}"})], None)
        self._at_time_say(REFINING if refine else INTERPOLATING, time=f"{time_s:g}")
        client, stop = self.service.client, lambda: self._at_time_stop
        self.tasks.submit(AT_TIME_KEY,
                          lambda: _guarded(lambda: client.analyse_time(result, time_s, refine, lambda _event: None, stop)),
                          on_done=lambda outcome: self._at_time_done(outcome, time_s, refine),
                          on_error=lambda message, details: self._at_time_done(Failure(message, details), time_s,
                                                                               refine))

    def _at_time_done(self, outcome, time_s: float, refine: int) -> None:
        if self.client_result is not self._at_time_source:
            self._finish_time(replaced=True)
            self._follow_window_time()
            return
        if self._at_time_stop or (isinstance(outcome, Failure) and outcome.kind == "cancelled"):
            self._finish_time(STOPPED)
            return
        if isinstance(outcome, Failure):
            self._finish_time()
            self._notify(message_text(outcome.message), error=True)
            return
        label = "refined" if refine else "interpolated"
        index = next((i for i, window in enumerate(outcome.windows) if window.on_demand
                      and abs(window.time_s - time_s) < 1e-6 and window.entry(label) is not None), None)
        if index is None or self.client_result.folder != outcome.folder:
            self._finish_time(INCOMPLETE, time=f"{time_s:g}")
            return
        self._at_time_source = outcome
        self.show_client_result(outcome)
        self.select_window(index)
        if not refine:
            self._at_time_run(outcome, time_s, REFINE_STEPS)
            return
        entry = outcome.windows[index].entry(label)
        deviation = shown_number(entry.fit_deviation) or "–"
        self._finish_time(AT_TIME_DONE, time=f"{time_s:g}", deviation=deviation)

    def _finish_time(self, template="", *, replaced=False, **values):
        self._at_time_busy = False
        self._at_time_source = None
        self._at_time_words = (template, values)
        if replaced:
            self._client_status("idle", [])
        elif template == AT_TIME_DONE:
            self._client_status("succeeded", [(TIME_COMPLETE, {"time": values["time"]})], 1.0)
        elif template == STOPPED:
            self._client_status("cancelled", [(TIME_CANCELLED, {})])
        else:
            self._client_status("failed", [(TIME_FAILED, {})])
        self._sync_run_buttons()
        self.sync_export_buttons()

    def _dispose_at_time(self) -> None:
        self._at_time_stop = True
        self.tasks.cancel(AT_TIME_KEY)

__all__ = ["AT_TIME_KEY", "AT_TIME_TEXTS", "AtTimePanelMixin", "REFINE_STEPS"]
