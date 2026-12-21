"""Responsive metadata import and the uniform, virtual frame list in Data.

``show_summed``: frames of another workspace (Sputter ▸ Show in Analyze: the raw frames of one time window) replace
the frames listed and are shown as one sum, Sum = their number."""
from operator import is_
from pathlib import Path
from threading import Event
from typing import Optional
from PyQt5.QtCore import QObject, QSignalBlocker, Qt, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QDialog, QShortcut
from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.i18n import current_language, tr, trf
from src.gimap.app.presentation.question_box import ACCEPT, ACTION, REJECT, ask_choice
from src.gimap.shared.numbers import applied_angle
from ...application.frame_import import ImportSource, other_detector, prepare_frame_import
from ...application.ports import source_name
from ..frame_import_dialog import FrameImportDialog
from ..frame_listing import FrameListingModel
from ..frame_selection import FrameSelection
from ..source_texts import row_tooltip
from ..texts import message_text
from .batch_export import window_setup_text
from .file_list import DELETE_KEYS
from .opened_calibration import OpenedCalibrationMixin

SUMMED_LOCKED = {
    "automatic": "The automatic analysis works on the frame in Analyze: stop it first.",
    "batch": "A batch (Batch Export or a Series map) is running in Analyze: wait until it is done.",
    "watch": "Analyze is watching a folder: stop watching first.",
}
"""Why the frames listed cannot be replaced by another workspace's now (``summed_locked``)."""
DETECTOR_REFERENCES = ("Masks, the flat field and the dark frame belong to the detector: they stay, unless the frames "
                       "opened are of another size.")
OTHER_DETECTOR_DROPPED = ("The frames opened are {shape}, those before {before}: another detector. Not kept, as they "
                          "cannot fit these frames: {names}. Load the ones of this detector in Mask & corrections.")
FRAMES_IMPORTED = "{n} frames imported"
FRAME_IMPORTED = "1 frame imported"
"""Under the frame list: how many frames it holds (nothing while it is empty: the Data step says what to open)."""


def imported_text(count: int) -> str:
    """“1 frame imported”, “40 frames imported”; empty for none."""
    return "" if count <= 0 else tr(FRAME_IMPORTED) if count == 1 else trf(FRAMES_IMPORTED, n=count)


class _ImportSignals(QObject):
    progress = pyqtSignal(object, int, int, str)


class FrameImportMixin(OpenedCalibrationMixin):  # a .poni opened with the frames: ``opened_calibration``
    _import_applying = _importing = _asking_import = False
    def _connect_frame_import(self):
        self._frame_import_disposed = False
        self._importing = self._import_applying = False
        self._import_progress = None
        self._import_cancelled = Event()
        self._import_signals = _ImportSignals(self)
        self._import_signals.progress.connect(self._frame_import_progress)
        self.frame_listing_model = FrameListingModel(self.frame_list)
        self.frame_list.setModel(self.frame_listing_model)
        self._connect_detector_range()
        self.frame_list.selectionModel().currentChanged.connect(self._frame_row_selected)
        self.frame_list.customContextMenuRequested.connect(self._frame_list_menu)
        self.frame_list.viewport().installEventFilter(self._right_press)
        self.remove_frame_button.clicked.connect(self._remove_single_frame)
        self.choose_frames_button.clicked.connect(self.choose_imported_frames)
        self.import_cancel_button.clicked.connect(self.cancel_frame_import)
        for keys in DELETE_KEYS:
            shortcut = QShortcut(QKeySequence(keys), self.frame_list)
            shortcut.setContext(Qt.WidgetShortcut)
            shortcut.activated.connect(self._remove_visible_source)
        self.analysisShown.connect(lambda _analysis: self._sync_frame_list())
        self.analysisShown.connect(self._use_opened_calibration)
        for signal in (self.file_list.model().rowsInserted, self.file_list.model().rowsRemoved,
                       self.file_list.model().dataChanged, self.file_list.model().modelReset):
            signal.connect(self._frame_list_model_changed)
        self.refresh_frame_list()

    def refresh_frame_list(self, appended=None):
        """The Data list of the sources listed. ``appended``: the sources just added at the end of the list; when
        the list was as it is before them at the refresh before, only their rows are added (a folder watch adds a
        few at every look: listing every source again took the window 0.8 s at 50 000 frames). Any other change of
        a listed source rewrites its row in the file list, which lists every source again."""
        if self._frame_import_disposed or self._import_applying:
            return
        model = self.view_model
        files = model.state.files
        appended = list(appended or ())
        before = len(files) - len(appended)
        listed = getattr(self, "_frame_list_listed", None)
        grown = (bool(appended) and listed is not None and before >= 1 and listed[0] == before
                 and listed[1] is files[before - 1] and all(map(is_, files[before:], appended)))
        spans = [self._frame_list_span(path) for path in (appended if grown else files)]
        with QSignalBlocker(self.frame_list.selectionModel()):
            if grown:
                self.frame_listing_model.append_sources(spans)
            else:
                self.frame_listing_model.reset_sources(spans)
            self._sync_frame_list()
        self._frame_list_listed = (len(files), files[-1]) if files else None
        self._show_imported()
        self.choose_frames_button.setEnabled(bool(model.state.files) and not self._importing)
        self._show_file_position()

    def _frame_list_span(self, path):
        """``(path, frames, name, count, tooltip)`` of a source in the Data list, kept while its layout, count, frame
        selection and the interface language stay the same (a folder watch lists the sources again at every look:
        with thousands of files, naming every one again took most of it)."""
        model = self.view_model
        layout, count, selection = model.describe(path), model.known_frame_count(path), model.import_selection(path)
        key = (str(path), current_language())
        kept = self._frame_list_names.get(key) if hasattr(self, "_frame_list_names") else None
        if kept is None or kept[0] is not layout or kept[1] != count or kept[2] is not selection:
            if not hasattr(self, "_frame_list_names"):
                self._frame_list_names = {}
            kept = self._frame_list_names[key] = (layout, count, selection, model.selected_frame_indices(path),
                                                  source_name(path, layout), row_tooltip(path, layout))
        return path, kept[3], kept[4], count, kept[5]

    def _show_imported(self):
        count = self.frame_listing_model.rowCount()
        text = (trf("Listed: {n} · Current frame not analysed", n=count)
                if count and self._failed and self._failed[1] else imported_text(count))
        self.frames_imported_label.setText(text)
        self.frames_imported_label.setVisible(bool(text))

    def _frame_list_model_changed(self, *_args):
        self.refresh_frame_list()

    def _dispose_frame_import(self):
        self.cancel_frame_import(silent=True)
        self._frame_import_disposed = True
        for signal in (self.file_list.model().rowsInserted, self.file_list.model().rowsRemoved,
                       self.file_list.model().dataChanged, self.file_list.model().modelReset):
            try:
                signal.disconnect(self._frame_list_model_changed)
            except (TypeError, RuntimeError):
                pass

    def _sync_frame_list(self):
        if not hasattr(self, "frame_listing_model") or self._frame_import_disposed:
            return
        state = self.view_model.state
        path = self.view_model.current_path
        row = self.frame_listing_model.row_for(path, state.frame_index) if path is not None else -1
        with QSignalBlocker(self.frame_list.selectionModel()):
            index = self.frame_listing_model.index(row, 0)
            self.frame_list.setCurrentIndex(index)
            if index.isValid():
                self.frame_list.scrollTo(index)
        self.remove_frame_button.setVisible(self._can_remove_single_frame())

    def _can_remove_single_frame(self):
        index = self.frame_list.currentIndex()
        if not index.isValid() or len(self.view_model.state.files) < 2:
            return False
        path, _frame = self.frame_listing_model.ref(index.row())
        return self.view_model.known_frame_count(path) == 1

    def _remove_single_frame(self):
        if not self._importing and self._can_remove_single_frame():
            self._remove_visible_source()

    def _frame_row_selected(self, current, _previous):
        if not current.isValid() or self._import_applying or self._frame_kept():
            if self._frame_kept():
                self._sync_frame_list()
            return
        self.remove_frame_button.setVisible(self._can_remove_single_frame())
        path, frame = self.frame_listing_model.ref(current.row())
        keys = [str(source).casefold() for source in self.view_model.state.files]
        row = keys.index(str(path).casefold())
        self.show_frame(row, frame)

    def _frame_list_menu(self, position):
        index = self.frame_list.indexAt(position)
        if not index.isValid():
            return
        path, _frame = self.frame_listing_model.ref(index.row())
        keys = [str(source).casefold() for source in self.view_model.state.files]
        menu = self._file_menu(keys.index(str(path).casefold()))
        menu.actions()[2].setText(tr("Remove Source from List"))
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(self.frame_list.viewport().mapToGlobal(position))

    def imported_frame_step(self, delta):
        model = self.frame_listing_model
        row = model.row_for(self.view_model.current_path, self.view_model.state.frame_index)
        wanted = row + int(delta)
        if 0 <= wanted < model.rowCount() and not self._frame_kept():
            self.frame_list.setCurrentIndex(model.index(wanted, 0))

    def _remove_visible_source(self):
        index = self.frame_list.currentIndex()
        if index.isValid():
            path, _frame = self.frame_listing_model.ref(index.row())
            keys = [str(source).casefold() for source in self.view_model.state.files]
            self.remove_file(keys.index(str(path).casefold()))

    def _imported_frame_position(self):
        model = self.frame_listing_model
        row = model.row_for(self.view_model.current_path, self.view_model.state.frame_index)
        count = model.rowCount()
        free = not getattr(self, "_automatic_busy", False)
        self.previous_file_button.setEnabled(free and row > 0)
        self.next_file_button.setEnabled(free and 0 <= row < count - 1)
        if len(self.view_model.state.files) != 1 or self.view_model.import_selection(self.view_model.current_path) is not None:
            self.file_position_label.setText(trf("{position} / {total}", position=row + 1, total=count)
                                             if row >= 0 and count > 1 else "")

    def _frame_is_available(self, frame):
        path = self.view_model.current_path
        if path is None or self.view_model.frame_is_imported(path, frame):
            return True
        with QSignalBlocker(self.frame_spin):
            self.frame_spin.setValue(self.view_model.state.frame_index + 1)
        self._status(trf("Frame {n} is not imported. Use Choose Frames to add it.", n=frame + 1), "warning")
        return False

    def _new_paths(self, paths) -> bool:
        """Whether ``paths`` name anything that is not listed yet (a folder always may)."""
        listed = {str(Path(path)) for path in self.view_model.state.files}
        return any(str(Path(path)) not in listed for path in paths)

    def ask_replace_or_add(self, paths) -> Optional[str]:
        """Frames are listed and others are opened: ``replace`` them, ``add`` to them, or ``None`` (cancelled).
        A ``QuestionBox`` (``app/presentation/question_box.py``): a ``QMessageBox`` killed the process here on the
        offscreen platform."""
        carried = self._sample_choices()
        buttons = [(tr("Replace"), ACCEPT), (tr("Add to List"), ACTION), (tr("Cancel"), REJECT)]
        if carried:
            buttons.append((tr("Replace and reset"), ACTION))
        count = len(self.view_model.state.files)
        question = (tr("1 frame is listed. Replace it with the frames opened now, or add these to the list?")
                    if count == 1 else
                    trf("{count} frames are listed. Replace them with the frames opened now, or add these to "
                        "the list?", count=count))
        answer = ask_choice(self, tr("Open Frames"), question, buttons, default=0, escape=2, informative=carried)
        return ("replace", "add", None, "reset")[answer]

    def _sample_choices(self):
        kept = []  # (a calibration file is not among them: it goes with the folders it was confirmed for)
        angle = self.view_model.state.incidence_deg
        if angle is not None:
            kept.append(trf("Incidence override: {value}°", value=f"{angle:g}"))
        if self.view_model.state.incidence_locked:
            kept.append(tr("Keep entered αi"))
        if self.view_model.state.yoneda_material:
            kept.append(f"{tr('Yoneda critical angle')}  {self.view_model.state.yoneda_material}")
        elif self.view_model.state.yoneda_critical_deg is not None:
            kept.append(f"{tr('Yoneda critical angle')}  {self.view_model.state.yoneda_critical_deg:g}°")
        if self.view_model.state.sample_roll_deg is not None:
            state = self.view_model.state
            kept.append(f"ψ {applied_angle(state.sample_roll_deg, state.sample_roll_measurement)}°")
        phases = self.indexing.phases
        if phases:
            kept.append(trf("Phases shown: {names}", names=", ".join(p.name for p in phases if p.visible) or "—"))
            if any(not p.visible for p in phases):
                kept.append(trf("Phases hidden: {names}", names=", ".join(p.name for p in phases if not p.visible)))
        hidden = self._hidden_regions | self._hidden_cuts
        if hidden:
            names = {r.key: tr(r.name) for r in [*self._region_rows, *self._cut_rows]}
            kept.append(trf("Hidden cuts and regions: {names}", names=", ".join(names.get(k, k) for k in sorted(hidden))))
        hidden_marks = dict.fromkeys(tr(title) for view in self._mark_views().values()
                                     for title in view.marks.hidden_titles())
        if hidden_marks:
            kept.append(trf("Hidden image or plot marks: {names}", names=", ".join(hidden_marks)))
        window = self._remembered_peak_window()
        if window is not None:
            kept.append(trf("Fit Peaks window: {setup}", setup=window_setup_text(window)))
        references = self._detector_references()
        kept.extend(references)
        if not kept:
            return ""
        reset = tr("Reset uses the frame’s incidence, hides the previous phases, forgets the Fit Peaks window and "
                   "shows all cuts and marks.")
        return "\n".join([tr("Replace keeps these settings:"), *kept, reset,
                          *([tr(DETECTOR_REFERENCES)] if references else [])])

    def _remembered_peak_window(self):
        """The Fit Peaks in a Window setup the next frame starts from (the open dialog's, the one closed last, or
        the one used in Batch Export), or ``None``."""
        dialog = getattr(self, "_peak_window_dialog", None)
        if dialog is not None and dialog._curves:
            return dialog._setup_now()
        return getattr(self, "_peak_window_last", None) or self.view_model.peak_window_setup

    def _forget_peak_window(self) -> None:
        """Another sample: its window and halo are its own (Replace and reset)."""
        dialog = getattr(self, "_peak_window_dialog", None)
        if dialog is not None:
            dialog.close()  # (its setup is kept on closing: forgotten below)
        self._peak_window_last = None
        self.view_model.peak_window_setup = None
        self.view_model.peak_window_for_batch = False

    def _detector_references(self) -> list[str]:
        """The masks, flat field and dark frame in use, named: they belong to one detector size."""
        corrections = self.view_model.state.corrections
        named = []
        images = [Path(corrections.mask_path).name] if corrections.mask_path else []
        images += [Path(edit.path).name for edit in corrections.mask_shapes if getattr(edit, "kind", "") == "image"
                   and getattr(edit, "path", None)]
        drawn = sum(1 for edit in corrections.mask_shapes if getattr(edit, "kind", "") != "image")
        if images or drawn:
            parts = images + ([trf("{n} drawn", n=drawn)] if drawn else [])
            named.append(trf("Masks: {names}", names=", ".join(parts)))
        if corrections.flat_field_path:
            named.append(trf("Flat field: {name}", name=Path(corrections.flat_field_path).name))
        if corrections.dark_path:
            named.append(trf("Dark frame: {name}", name=Path(corrections.dark_path).name))
        return named

    def _drop_other_detector_references(self, sources, before) -> None:
        """Frames of another size replace the listed ones: the masks, flat field and dark frame of the detector
        before cannot fit them (every frame would fail to be analysed); they are taken out, and said."""
        first = next((source for source in sources or () if source.shape is not None), None)
        if first is None or before is None or tuple(first.shape[:2]) == tuple(before[:2]):
            return
        dropped = self._detector_references()
        if not dropped:
            return
        corrections = self.view_model.state.corrections
        flat, dark = corrections.flat_field_path, corrections.dark_path
        self.view_model.set_mask_shapes(())
        self.view_model.set_mask_path(None)
        self._refresh_mask_list()
        if flat:
            self.view_model.set_flat_field(None)
            self._show_flat_field()
        if dark:
            self.view_model.set_dark(None)
            self._show_dark()
        size = "{0}×{1}".format
        show_toast(self.window(), trf(OTHER_DETECTOR_DROPPED, shape=size(*first.shape[:2]), before=size(*before[:2]),
                                      names="; ".join(dropped)), level="warning", timeout_ms=20000)

    def _reset_sample_choices(self):
        self.view_model.state.frame_profile = None
        for index in range(len(self.indexing.phases)):
            self.indexing.replace(index, visible=False)
        self._region_rows = []
        self._hidden_regions.clear()
        self._cut_table_state = None
        self._hidden_cuts.clear()
        for view in self._mark_views().values():
            view.marks.reset()
        self._remember_marks()
        self._adopt_incidence(None)
        self.view_model.state.incidence_locked = False
        self.view_model.state.yoneda_critical_deg = None
        self.view_model.state.yoneda_material = None
        self.view_model.set_sample_roll(None)
        self._forget_incidence()
        self._forget_peak_window()
        if getattr(self, "_series_time_step", None) is not None:  # (the interval of the run before, not of this one)
            self.clear_series_log()
        self._remember()

    def import_paths(self, paths, *, interactive=True, selections=None, on_imported=None):
        """Inspect headers in the background, then import references; no stack is decoded here. Opened by the
        person (``interactive``) while other frames are listed: asks whether to replace them or add to them; frames
        added are refused when they are of another detector (``application/frame_import.other_detector``)."""
        paths = list(paths)
        if not paths:
            return False
        if self._list_kept():
            self._status(tr("Wait for the current task before changing imported frames."), "warning")
            return False
        take_logs = getattr(self, "take_scan_logs", None)  # a .fio or .spec opened: the run's log (Series), no frame
        if take_logs is not None:
            paths = take_logs(paths)
            if not paths:
                return False
        if interactive:
            handled = self._import_with_settings(paths, on_imported)
            if handled is not None:
                return handled
        paths, *self._import_calibration = self._split_calibration(paths)  # a .poni opened with them: their calibration
        if not paths:
            self._say_calibration_refused(self._import_calibration[1])
            return False
        appending = False
        replacement = None
        if interactive and self.view_model.state.files and self._new_paths(paths):
            if self._asking_import:  # a second drop while the question is open
                self._status(tr("Answer the open question about the frames listed first."), "warning")
                return False
            self._asking_import = True
            try:
                answer = self.ask_replace_or_add(paths)
            finally:
                self._asking_import = False
            if self._frame_import_disposed:
                return False
            if answer is None:
                self._status(tr("Frame import cancelled."), "info")
                return False
            if self._list_kept():  # a batch or the automatic analysis started while the question was open
                self._status(tr("Wait for the current task before changing imported frames."), "warning")
                return False
            if answer in ("replace", "reset"):
                replacement = answer
            else:
                appending = True
        self.cancel_frame_import(silent=True)
        self._import_cancelled = cancelled = Event()
        self._importing = True
        self._import_progress = None
        self.choose_frames_button.setEnabled(False)
        self.import_status_label.setText(tr("Inspecting detector sources…"))
        self.import_status_label.show()
        self.import_cancel_button.show()
        self.show_step("data")
        self.frameImportStarted.emit()
        shown = self.view_model.state.analysis
        listed = (shown.shape, shown.detector_name) if appending and shown is not None else None
        replaced = shown.shape if replacement and shown is not None else None  # another size: masks cannot fit
        self.tasks.submit("import-frames", lambda: prepare_frame_import(
            self.view_model._frames, paths,
            progress=lambda n, total, name: self._import_signals.progress.emit(cancelled, n, total, name),
            cancelled=cancelled.is_set, probe=listed is not None or replaced is not None),
            on_done=lambda sources: self._frame_import_ready(sources, paths, interactive, selections, cancelled, on_imported,
                                                             listed=listed, replacement=replacement, replaced=replaced),
            on_error=lambda message, _details: self._frame_import_failed(message, cancelled))
        return True

    def summed_locked(self):
        """Why the frames listed cannot be replaced by frames of another workspace now (``show_summed``), in the
        interface language; "" when they can."""
        if getattr(self, "_automatic_busy", False):
            return tr(SUMMED_LOCKED["automatic"])
        if self.batch_running():
            return tr(SUMMED_LOCKED["batch"])
        if self.view_model.watch.active:
            return tr(SUMMED_LOCKED["watch"])
        return ""

    def show_summed(self, paths, *, incidence_deg=None, beam_center=None, profile_name=None, on_imported=None):
        """Frames of another workspace as one sum (Sputter ▸ Show in Analyze): the frames listed are replaced by
        ``paths`` (single-frame files, in their order), Sum is set to their number and the first is shown, so the
        image and the curves are those of the sum of all of them. ``incidence_deg``: αi as if typed (marked as set
        by you); ``beam_center``: ``(x, y)`` in GIMaP pixel coordinates for this session; ``profile_name``: the
        instrument profile chosen — each ``None``: as it is. ``on_imported`` is called once the frames are listed
        (before they are read). ``False``: nothing given, or refused (``summed_locked`` says why, as the status
        line does)."""
        paths = [str(path) for path in paths]
        locked = self.summed_locked()
        if locked:
            self._status(locked, "warning")
        if not paths or locked:
            return False
        self.clear_files()
        count = len(paths)

        def listed():
            self._set_summed(count, incidence_deg, beam_center, profile_name)
            if on_imported is not None:
                on_imported()

        return self.import_paths(paths, interactive=False, on_imported=listed)

    def _set_summed(self, count, incidence_deg, beam_center, profile_name):
        """Sum, αi, beam centre and profile of ``show_summed``, before the first frame is read (one analysis)."""
        with QSignalBlocker(self.sum_spin):
            self.sum_spin.setValue(int(count))
        self.view_model.set_sum_count(int(count))
        if incidence_deg is not None:
            with QSignalBlocker(self.incidence_spin):
                self.incidence_spin.setValue(float(incidence_deg))
            self.view_model.set_incidence(float(incidence_deg))
            self._incidence_notice_pending = False
            self._show_incidence_state()
        if beam_center is not None:
            self.view_model.set_beam_center(*beam_center, shape=None)
        if profile_name is not None:
            self._refresh_profiles()
            index = self.profile_combo.findData(profile_name)
            if index >= 0:
                with QSignalBlocker(self.profile_combo):
                    self.profile_combo.setCurrentIndex(index)
                self.view_model.set_profile(profile_name)
        self._remember()

    def _frame_import_progress(self, cancelled, n, total, name):
        if self._importing and cancelled is self._import_cancelled and not cancelled.is_set():
            self._import_progress = n, total, name
            self.import_status_label.setText(trf("Inspecting source {n} of {total}: {name}",
                                                 n=n, total=total, name=name))

    def cancel_frame_import(self, *, silent=False):
        if not hasattr(self, "_import_cancelled"):
            return
        busy = self._importing
        self._import_cancelled.set()
        self.tasks.cancel("import-frames")
        self._importing = False
        self.import_cancel_button.hide()
        self.import_status_label.hide()
        self.choose_frames_button.setEnabled(bool(self.view_model.state.files))
        if busy and not silent:
            self._status(tr("Frame import cancelled."), "info")

    def _frame_import_failed(self, message, cancelled):
        if cancelled is not self._import_cancelled or cancelled.is_set():
            return
        self.cancel_frame_import(silent=True)
        self._status(trf("Frame import failed: {error}", error=message_text(message)), "error")

    def _frame_import_ready(self, sources, paths, interactive, selections, cancelled, on_imported=None,
                            listed=None, replacement=None, replaced=None):
        if cancelled is not self._import_cancelled or cancelled.is_set() or sources is None:
            return
        refused = other_detector(sources, *listed) if listed is not None else None
        if refused:  # never a list of two detectors (wrong q for one of them, mixed in Batch Export)
            self._importing = False
            self.import_cancel_button.hide()
            self.import_status_label.hide()
            self.choose_frames_button.setEnabled(bool(self.view_model.state.files))
            self._status(message_text(refused), "error")
            show_toast(self.window(), message_text(refused), level="warning")
            return
        self._importing = False
        self.import_cancel_button.hide()
        self.import_status_label.hide()
        self.choose_frames_button.setEnabled(bool(self.view_model.state.files))
        if not sources:
            self._status(tr("No detector frames were found."), "warning")
            return
        if self._list_kept():
            self._status(tr("Frame import cancelled. Wait for the current task before changing imported frames."), "warning")
            return
        choices = dict(selections or {})
        if interactive and any(source.frames > 1 for source in sources):
            dialog = FrameImportDialog(sources, selections=choices, parent=self)
            try:
                if dialog.exec_() != QDialog.Accepted:
                    self._status(tr("Frame import cancelled."), "info")
                    return
                choices = dialog.selections()
            finally:
                dialog.deleteLater()
        if self._list_kept():
            self._status(tr("Frame import cancelled. Wait for the current task before changing imported frames."), "warning")
            return
        if replacement:
            self.clear_files(keep_sample=replacement == "replace")  # (what the question listed as kept)
            if replacement == "reset":
                self._reset_sample_choices()
            self._drop_other_detector_references(sources, replaced)
        calibration, refused = getattr(self, "_import_calibration", None) or (None, None)
        self._hold_opened_calibration(calibration, paths)  # used once the first of these frames is shown
        if self._apply_frame_import(sources, choices, on_imported=on_imported):
            self.remember_recent(paths)
            self._say_calibration_refused(refused)
        else:
            self._hold_opened_calibration(None, ())

    def _apply_frame_import(self, sources, choices, *, on_imported=None):
        self._import_applying = True
        model = self.view_model
        before = [(str(path), model.known_frame_count(path), model.import_selection(path)) for path in model.state.files]
        try:
            validated = {}
            for source in sources:
                selection = choices.get(str(source.path))
                if isinstance(selection, dict):
                    selection = FrameSelection.from_record(selection)
                elif isinstance(selection, range):
                    selection = FrameSelection((selection,))
                elif selection is not None and not isinstance(selection, FrameSelection):
                    selection = FrameSelection.explicit(selection)
                if selection is not None and any(part[-1] >= source.frames for part in selection.ranges if len(part)):
                    raise ValueError("Every frame number must be within this source.")
                validated[str(source.path)] = selection
            for source in sources:
                model.remember_frame_count(source.path, source.frames)
            added = model.add_import_sources([source.path for source in sources])
            self._rows_regrouped()
            self._append_list_items(added)
            for source in sources:
                model.set_import_selection(source.path, validated[str(source.path)])
            self._refresh_rows()
        except (ValueError, KeyError, TypeError) as exc:
            self._status(trf("Frame import failed: {error}", error=message_text(exc)), "error")
            return False
        finally:
            self._import_applying = False
        self.refresh_frame_list()
        self.refresh_batch_entry()
        after = [(str(path), model.known_frame_count(path), model.import_selection(path)) for path in model.state.files]
        if before != after and (self._series_map is not None or getattr(self, "_series_fit_run", None) is not None):
            self._reset_series()
        if on_imported is not None and model.imported_frame_count():
            if on_imported() is False:  # could not apply the settings dropped with these frames
                return False
        if not self._frame_kept():
            for source in sources:
                indices = model.selected_frame_indices(source.path)
                if len(indices):
                    row = model.state.files.index(source.path)
                    self.show_frame(row, indices[0])
                    break
        return True

    def choose_imported_frames(self):
        if self._list_kept():
            self._status(tr(self._list_kept()), "warning")
            return
        sources = [ImportSource(path, self.view_model.known_frame_count(path)) for path in self.view_model.state.files]
        choices = {str(source.path): self.view_model.import_selection(source.path) for source in sources}
        if not sources:
            return
        dialog = FrameImportDialog(sources, selections=choices, parent=self)
        try:
            if dialog.exec_() == QDialog.Accepted:
                self._apply_frame_import(sources, dialog.selections())
                self._reset_series()
        finally:
            dialog.deleteLater()

    def _frame_import_language(self):
        self.frame_listing_model.language_changed()
        self._show_imported()
        if self._importing:
            if self._import_progress is None:
                self.import_status_label.setText(tr("Inspecting detector sources…"))
            else:
                n, total, name = self._import_progress
                self.import_status_label.setText(trf("Inspecting source {n} of {total}: {name}",
                                                    n=n, total=total, name=name))

