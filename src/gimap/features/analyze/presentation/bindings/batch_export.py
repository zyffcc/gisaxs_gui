"""Batch Export: every listed frame with the current settings, to a folder, in a few clicks.

Open files (or a folder) → Batch Export… → Export. The dialog remembers the outputs, the curves, the
halves a fit takes and the folder of the last batch; a settings file (Load / Save Settings…) brings back a whole set-up —
geometry, masks, corrections, cut regions and export choices — for the next raw data. Running the
batch (several frames at once, live in the Series tab, Pause and Stop) is ``bindings/batch_run.py``;
the tables of every frame are written at the end, with a JSON record of the batch.

What the dialog is told about the frames is gathered here (``_batch_frames``, ``_batch_folder``): sums as
sums — the Sum N that Run Automatic Analysis set for its own result is switched off first, with a sentence —,
a source whose files are still arriving or lack a part, where the cut of every frame is taken, and a folder
that is not carried over from a batch of other data without saying so (“every n-th” is not carried at all).
While the dialog is open, every frame shown tells it the cut again (``_batch_when_ready``); while the frame on
screen is read again without the automatic sum, Export waits. Send Series to Fitting always writes into its
own subfolder ``<name>_fitting``.
"""

from __future__ import annotations

import math
from pathlib import Path, PureWindowsPath
from typing import Callable, Optional

from dataclasses import replace

from PyQt5.QtCore import QSignalBlocker, QTimer
from PyQt5.QtWidgets import QDialog, QFileDialog

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.components.detector_view import display_image, display_levels
from src.gimap.app.presentation.components.levels import to_intensity
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.numbers import applied_angle, format_number
from src.gimap.shared.refraction_notes import CRITICAL_DEFAULT

from ...application import (
    AUTO,
    TECHNIQUE_NAMES,
    GEOMETRY_FACTS,
    batch_geometry_lines,
    FIT_MODEL,
    FIT_NUMBERS,
    FIT_PEAKS,
    FIT_ORIENTATION,
    FIT_WINDOW,
    GISAXS,
    GIWAXS,
    SCALE_SCREEN,
    BatchChoices,
    batch_cost,
    batch_stem,
    chosen_curves,
    fit_halves,
    fit_input_curve,
    frame_stem,
    model_fit_seconds,
    model_name,
    module_files,
    parts_missing,
    peak_targets,
    reference_on_frame,
    source_name,
)
from ...application.batch_geometry import folder_calibrations, needs_folder_angles
from ...application.batch_gisaxs_numbers import row_lines
from ...application.gisaxs_model_free import incidence_source
from ...application.model_free import OK
from ...application.batch_names import with_suffix
from ...application.name_values import named_angles
from ..batch_dialog import ORIENTATION_FIRST, BatchExportDialog
from ..batch_model import TRIAL_CHAINED, TRIAL_OWN
from ..batch_texts import made_of_text, model_parameters_text, spacing_text, try_failed_text
from ..source_texts import warning_texts

ANGLE_FIRST = ("αi is not known: Batch Export would compute every frame at 0°, so q_z and the Yoneda band would be "
               "wrong. Enter αi from your notes in the field above the image and press Enter: Batch Export opens then.")
"""Said, and the αi field given the focus, instead of opening Batch Export while the frame on screen is a 0° preview."""
from ..texts import curve_title, message_text, note_text
from ..peak_window_dialog import XC_NONE
from ...application.export_record import frame_name
from ...application.peak_window import doubts, no_peak_note
from ...application.peak_window_follow import can_follow
from ...application.peak_window_texture import sector_line
from ..batch_orientation_texts import batch_orientation_setup, orientation_setup_text, orientation_summary
from .settings_import import SETTINGS_FILTER, SettingsImportMixin

SUM_SWITCHED_OFF = "Sum {n} of the automatic analysis was switched off for the series (Data ▸ Sum N to sum again)."
SOURCE_PART_MISSING = "{name}: a module file is missing or cannot be read yet — every frame lacks that part of the detector."
SOURCE_ARRIVING = "{name} is still arriving: the batch takes the {frames} frames that are there now."
SOURCES_SHOWN = 3
BATCH_RANGE = "Frames {first}–{last} of the list: {what}"
BATCH_RANGE_FRAMES = "Frames {first}–{last} of the list ({n} frames)"
"""The dialog names at most this many sources that are not whole."""
CAKE_CELLS = 160_000
"""The cells of an unwrapped χ–q map (for the size of its table, before one is made)."""
FROM_NAMES_RANGE = "αi {low}–{high}° from the file names, each frame its own"
"""The settings line while the file names give the frames different angles (not the frame on screen's alone)."""


class BatchExportMixin(SettingsImportMixin):
    """Needs ``view_model``, ``tasks``, the progress widgets, ``run_analysis`` and the options widgets."""

    # -- the dialog --------------------------------------------------------------------

    def _record_scale_choice(self, context):
        if context in ("detector", "qmap"):
            self._scale_sources[context] = tuple(self.view_model.state.files)

    def _fixed_pictures(self):
        view = self.detector_view
        files = tuple(self.view_model.state.files)
        selected = []
        for context, output in (("detector", "detector_image"), ("qmap", "q_map_image")):
            state = view.levels.state_for(context)
            if (self._scale_sources.get(context) == files and not state.auto and state.fixed
                    and (not view.log_check.isChecked() or state.fixed[0] > 0)):
                selected.append(output)
        return tuple(selected)

    def batch_export_dialog(self, *, for_fitting: bool = False, then: Optional[Callable[[Path], None]] = None,
                            resume=None, frames: Optional[tuple[int, int]] = None, fit: Optional[str] = None,
                            as_map: bool = False) -> None:
        """The Batch Export dialog, and the batch it starts; ``frames``: only the frames ``first``–``last`` of the
        list (0: to the last), as a Series map takes them; ``fit``: the fit chosen in it (Series ▸ Orientation…);
        ``as_map``: started from the Series map, so cut as the map was (``cut_of_map``)."""
        built = getattr(getattr(self, "_series_map", None), "built_with", None) if as_map else None
        with self.view_model.cut_of_map(built):
            if frames is None:
                self._batch_export_dialog(for_fitting=for_fitting, then=then, resume=resume, frames=None, fit=fit,
                                          as_map=as_map)
                return
            with self.view_model.only_frames(int(frames[0]), int(frames[1]) or None):  # (counted, said and run so)
                self._batch_export_dialog(for_fitting=for_fitting, then=then, resume=resume, frames=frames, fit=fit,
                                          as_map=as_map)

    def orientation_batch_dialog(self, frames: Optional[tuple[int, int]] = None) -> None:
        """Batch Export with Fitting ▸ Orientation of the I(χ) ring chosen (Series ▸ Orientation…), or, when the
        frame on screen has no ring in the purple band, what to do first."""
        analysis = self.view_model.state.analysis
        if analysis is None or batch_orientation_setup(analysis, getattr(self, "_indexing_panel", None)) is None:
            self._status(tr(ORIENTATION_FIRST), "warning")
            show_toast(self, tr(ORIENTATION_FIRST), level="warning")
            return
        self.batch_export_dialog(frames=frames, fit=FIT_ORIENTATION, as_map=True)

    def window_batch_dialog(self, setup, frames: Optional[tuple[int, int]] = None) -> None:
        """Batch Export with Fitting ▸ Peaks in a window chosen and ``setup`` (a ``WindowSetup``: Series ▸ Fit Peak…)
        as its window."""
        earlier, started = self.view_model.peak_window_setup, getattr(self, "_batch_run", None)
        self.view_model.peak_window_setup = setup
        self.batch_export_dialog(frames=frames, fit=FIT_WINDOW, as_map=True)
        if getattr(self, "_batch_run", None) is started:  # (cancelled: a window set up before stays)
            self.view_model.peak_window_setup = earlier

    @staticmethod
    def _batch_reference_check(analysis):
        """In-situ corrections: whether the GIWAXS frame on screen has the reference peak, and its peaks (found
        once: they do not depend on the q typed)."""
        if getattr(analysis, "kind", None) != GIWAXS:
            return None
        frame_peaks: list = []

        def check(target: float, half: float):
            found, peaks = reference_on_frame(analysis, target, half, peaks=frame_peaks[0] if frame_peaks else None)
            frame_peaks[:] = [peaks]
            return found, peaks
        return check

    def _batch_export_dialog(self, *, for_fitting: bool, then, resume, frames, fit=None, as_map: bool = False) -> None:
        model = self.view_model
        notes = self._batch_own_sum()  # before the frames are counted: the automatic analysis' sum is not the person's
        requests = model.batch_requests()
        if not requests:
            self._status(tr("Open files or a folder first."), "warning")
            return
        if self.batch_running():
            self._status(tr("A batch is already running."), "warning")
            return
        if self._series_queue:
            self._status(tr("A series map is being built; Batch Export can start when it is done."), "warning")
            return
        files = model.state.files
        stem = batch_stem(files, model.describe(files[0]) if len(files) == 1 else None)
        choices, destination, subfolder, beside, carried = self._batch_folder(stem)
        if resume is not None:
            choices, destination, subfolder = resume
        elif fit is not None:
            choices = replace(choices, fit=fit)
        elif model.peak_window_for_batch and model.peak_window_setup is not None and not for_fitting:
            choices = replace(choices, fit=FIT_WINDOW)  # (Use in Batch Export promised it)
        subfolder = subfolder or for_fitting  # a send: always its own folder ``<name>_fitting``, beside any export
        frames_text, sum_size, source_notes = self._batch_frames(requests)
        if frames is not None:  # a part of the list: said with the frame numbers of the list
            last = int(frames[1]) or model.listed_frames()
            frames_text = (trf(BATCH_RANGE, first=int(frames[0]), last=last, what=frames_text) if frames_text
                           else trf(BATCH_RANGE_FRAMES, first=int(frames[0]), last=last, n=len(requests)))
        geometry_notes, geometry_facts, no_geometry = self._batch_geometry(files, for_fitting=for_fitting)
        analysis, first = model.state.analysis, requests[0]
        folders = folder_calibrations(files)
        if any(source.choices for source in folders.values()):
            no_geometry = False
        by_folder = folders if not no_geometry and needs_folder_angles(folders, first) else {}
        if not no_geometry and not by_folder and getattr(analysis, "incidence_preview", False):
            self._batch_after_angle = (for_fitting, then, frames)  # the next frame with an αi opens the dialog
            self._status(tr(ANGLE_FIRST), "warning")
            show_toast(self, tr(ANGLE_FIRST), level="warning")
            self.incidence_spin.setFocus()
            self.incidence_spin.selectAll()
            return
        if by_folder:
            geometry_notes, geometry_facts = [], []
            if choices.tables and not for_fitting:
                choices = replace(choices, tables=False, per_frame=True)
        targets = peak_targets(analysis) if analysis is not None else []
        said, set_pin = getattr(model, "series_cut_text", None), getattr(model, "set_pin_series_cuts", None)
        pinned = getattr(model, "pin_series_cuts", None)  # (one cut for every frame: the series map's choice)
        orientation = None if analysis is None or model.is_gisaxs(analysis) else batch_orientation_setup(
            analysis, getattr(self, "_indexing_panel", None))
        model.orientation_setup = orientation  # this frame's ring (Try on This Frame fits it before OK), or none
        dialog = BatchExportDialog(
            frames=len(requests), files=len(files), stem=stem, settings_text=self.settings_summary(by_folder=bool(by_folder)),
            choices=choices, destination=destination, subfolder=subfolder,
            series=model.series_options, curve_options=self.batch_curve_options(),
            gisaxs=model.is_gisaxs(analysis), for_fitting=for_fitting,
            load_settings=self._load_settings_for_dialog, save_settings=lambda chosen: self.save_settings(choices=chosen),
            frame_stem=with_suffix(frame_stem(
                first.path, model.describe(first.path), frame_index=first.frame_index,
                frame_count=model.known_frame_count(first.path), frame_total=1 + len(first.summed_frames)),
                first.path, model.describe(first.path), model.batch_suffixes().get(first.path, "")),
            fit_targets=[target.name for target in targets], fit_keys=[target.key for target in targets],
            model_available=model.model_fitter is not None, try_fit=self.try_batch_fit,
            speeds=self.batch_speed_options(len(requests)), screen_scale=self.batch_display_text(),
            fixed_pictures=() if resume or for_fitting else self._fixed_pictures(),
            halves=model.fit_side,  # the halves of the Cuts step (both halves on |qy|: those of the last batch)
            frames_text=frames_text, sum_size=sum_size, notes=[*notes, *source_notes, *geometry_notes],
            facts=geometry_facts,
            no_geometry=no_geometry, folder_sources=by_folder,
            cut_text=self._batch_cut_text if said is not None and self._batch_cut_text() else None,
            pin_cuts=None if pinned is None else bool(pinned), set_pin_cuts=set_pin,
            window_text=window_setup_text(model.peak_window_setup),
            window_follows=can_follow(model.peak_window_setup),
            reference_check=self._batch_reference_check(analysis),
            orientation_text=orientation_setup_text(orientation),
            cost=self._batch_cost, beside=beside, carried=carried,
            reading=self._batch_rereading(analysis),  # the sum switched off: the frame on screen is read again
            parent=self,
        )
        self._batch_dialog = dialog
        if by_folder and first.incidence_deg is not None:  # the αi set by hand, for each folder to confirm
            dialog.prefill_folder_angles(first.incidence_deg)
        try:
            accepted = dialog.exec_() == QDialog.Accepted
        finally:
            self._batch_dialog = None
        if dialog.resume_options is not None:
            QTimer.singleShot(0, lambda: self.batch_export_dialog(for_fitting=for_fitting, then=then,
                                                                  resume=dialog.resume_options, frames=frames,
                                                                  as_map=as_map))
            return
        if not accepted:
            if set_pin is not None and pinned is not None and bool(model.pin_series_cuts) != bool(pinned):
                set_pin(bool(pinned))  # the box was tried and the dialog cancelled: as it was
            return
        chosen, series = dialog.choices(), dialog.series()
        model.peak_window_for_batch = False  # (a batch with the fitting chosen: from now on the remembered choice)
        if for_fitting:  # its one choice; what the last Batch Export wrote, and where, stays as it was
            model.remember_halves(chosen.fit_halves)
        else:
            if chosen.image_scale != SCALE_SCREEN:
                # A deliberate per-frame choice wins until those levels are adjusted again.
                if chosen.detector_image:
                    self._scale_sources.pop("detector", None)
                if chosen.q_map_image:
                    self._scale_sources.pop("qmap", None)
            model.remember_batch(chosen, dialog.destination(), dialog.subfolder(),
                                 data_folder=Path(files[0]).parent, data_name=stem)
        model.remember_series_options(series)
        if chosen.fit == FIT_ORIENTATION and orientation is not None:
            model.orientation_setup = orientation
            if model.state.giwaxs.chi_q_window != orientation.window:  # the ring of the frame on screen, for every frame
                model.set_chi_window(*orientation.window)
        self._batch_again = lambda: self.batch_export_dialog(for_fitting=for_fitting, then=then,  # another folder
                                                             frames=frames)
        self.run_batch(dialog.target(), chosen, series=series, stem=stem, then=then,
                       replace_earlier=dialog.replaces_earlier(),
                       **({"folder_inputs": (by_folder, dialog.folder_angles(), dialog.folder_choices())} if by_folder else {}))

    def _batch_own_sum(self) -> list[str]:
        """Run Automatic Analysis sums the last frames for its own result; a series is not to be exported in
        such sums unasked: the sum is switched off, and the dialog says so."""
        model = self.view_model
        count = model.sum_count
        if getattr(model, "sum_set_by", "user") != "automatic" or count <= 1:
            return []
        self.sum_spin.setValue(1)  # the frame on screen follows
        if model.sum_count != 1:
            model.set_sum_count(1)
        again = getattr(self, "_options_changed", None)
        if again is not None:  # also when the box showed 1 already: the frame on screen is read again without the sum
            again()
        note = trf(SUM_SWITCHED_OFF, n=count)
        self._status(note, "warning")
        return [note]

    def _batch_rereading(self, analysis) -> bool:
        """The frame on screen is a sum though no sum is set: it is being read again without it (the cut of every
        frame of a series is that of the frame read again, not of the sum)."""
        return analysis is not None and bool(analysis.summed_frames) and self.view_model.sum_count <= 1

    def _batch_frames(self, requests) -> tuple[str, int, list[str]]:
        """``(how the dialog says the frames, the N of a sum, notes about sources that are not whole)``."""
        model = self.view_model
        groups = getattr(model, "batch_groups", None)  # what each request sums (the series map's count)
        sizes = [int(group.frames) for group in groups()] if groups is not None else [
            1 + len(request.summed_frames) for request in requests]
        files, size, text = model.state.files, model.sum_count, ""
        if size > 1:
            values = dict(groups=len(sizes), n=size, frames=sum(sizes))
            short = [count for count in sizes if count < size]
            if len(short) == 1:
                text = trf("{groups} sums of {n} frames ({frames} frames; the last sum has only {k})", k=short[0], **values)
            elif short:
                text = trf("{groups} sums of {n} frames ({frames} frames; {short} sums at the end of a source hold fewer)",
                           short=len(short), **values)
            else:
                text = trf("{groups} sums of {n} frames ({frames} frames)", **values)
        elif len(files) == 1 and module_files(model.describe(files[0])) > 1:
            text = trf("{frames} frames from 1 scan of {modules} module files", frames=len(requests),
                       modules=module_files(model.describe(files[0])))
        notes = []
        settling = getattr(model, "settling", None)
        for path in files:
            layout = model.describe(path)
            if layout is None:
                continue
            name = source_name(path, layout)
            if parts_missing(layout):
                notes.append(trf(SOURCE_PART_MISSING, name=name))
            elif settling is not None and settling(path) is not None:
                notes.append(trf(SOURCE_ARRIVING, name=name, frames=model.known_frame_count(path)))
            elif not layout.complete:  # modules with different numbers of frames, a file its writer still holds
                notes.extend(f"{name}: {warning}" for warning in warning_texts(layout, notes=False)[:1])
        if len(notes) > SOURCES_SHOWN:
            notes = notes[:SOURCES_SHOWN] + [trf("… and {n} more sources that are not whole", n=len(notes) - SOURCES_SHOWN)]
        return text, size, notes

    def _batch_folder(self, stem: str):
        """``(choices, destination, subfolder, the folder next to the data, carried)`` for the dialog. The folder
        of the last batch is offered again for the same data, and for other data only when it is no folder of
        that batch's own data (a place for results) — then the dialog says that it was carried over. “Every
        n-th” was chosen for one series: it is not carried to another. Otherwise, and instead of the folder next
        to the data, the Export Folder chosen for these data (``export_target``)."""
        model = self.view_model
        choices, destination, subfolder = model.batch_preferences()
        if not choices.writes_anything:
            choices = BatchChoices()
        beside = model.default_export_dir()
        data_folder = Path(model.state.files[0]).parent
        origin, name = getattr(model, "batch_origin", lambda: ("", ""))()
        same = bool(origin) and Path(origin) == data_folder and name == stem
        carried = False
        if destination and origin and not same:
            choices = replace(choices, every=1)
            if Path(origin) == Path(destination) or Path(origin) in Path(destination).parents:
                destination = ""  # the folder next to the other data: these data get their own
            else:
                carried = True
        target = self.export_target() if hasattr(self, "export_target") else None
        if not destination or (target is not None and beside is not None and Path(destination) == beside):
            destination = str(target or beside or self._last_folder or Path.home())
        return choices, Path(destination), subfolder, beside, carried and Path(destination) != beside

    def _batch_cut_text(self) -> str:
        """Where the automatic cut of every frame of a series run is taken (the view model's sentence)."""
        said = getattr(self.view_model, "series_cut_text", None)
        if said is None:
            return ""
        template, values = said()
        return trf(template, **values) if template else ""

    def _batch_cost(self, choices: BatchChoices, frames: int) -> tuple[int, int, float]:
        """``(bytes per frame, bytes in all, seconds)`` of a batch with ``choices``, roughly, from the frame on
        screen (``application.batch_cost``)."""
        analysis = self.view_model.state.analysis
        points = fit_points = cells = 0
        if analysis is not None and analysis.reduction is not None:
            points = sum(int(curve.x.size) for curve in chosen_curves(analysis, choices.curves))
            curve = fit_input_curve(analysis)
            fit_points = int(curve.x.size) if curve is not None else 0
            rsm = analysis.reduction.reciprocal_space_map
            cells = int(rsm.image.size) if rsm is not None else 0
        pixels = self._batch_pixels()
        timed = getattr(self, "_model_fit_seconds", None)  # (model → seconds of its last fit in a batch: batch_run)
        cost = batch_cost(choices, frames=frames, frame_pixels=pixels, curve_points=points, fit_points=fit_points,
                          map_cells=cells or pixels // 4, cake_cells=CAKE_CELLS,
                          at_once=self._batch_frames_at_once(choices.speed, frames), fit_seconds=timed)
        return (*cost, model_fit_seconds(choices.fit_model, timed)) if choices.fit == FIT_MODEL else cost

    def batch_from_folder(self) -> None:
        """Choose a folder of raw frames; Batch Export opens once its first frame is analysed."""
        folder = QFileDialog.getExistingDirectory(self, tr("Batch Export: a folder of raw frames"), self._last_folder)
        if not folder:
            return
        self._remember(last_folder=folder)
        self.import_paths([folder], on_imported=lambda: setattr(self, "_batch_pending", True))

    def _batch_when_ready(self, analysis) -> None:
        """A frame is shown. An open Batch Export dialog says the cut of every frame again (it is that of the frame
        on screen) and lets Export go once the frame is read again without the automatic analysis' sum. After
        ``batch_from_folder``: open for pictures and converted frames even before calibration."""
        dialog = getattr(self, "_batch_dialog", None)
        if dialog is not None:
            dialog.frame_shown(reading=self._batch_rereading(analysis))
        waiting = getattr(self, "_batch_after_angle", None)
        if waiting is not None:  # Batch Export waited for αi: the next frame shown ends the wait, opened if αi is given
            self._batch_after_angle = None
            if not getattr(analysis, "incidence_preview", False):
                for_fitting, then, frames = waiting
                QTimer.singleShot(0, lambda: self.batch_export_dialog(for_fitting=for_fitting, then=then,
                                                                      frames=frames))
        if not self._batch_pending:
            return
        self._batch_pending = False
        QTimer.singleShot(0, self.batch_export_dialog)

    # -- how the pictures are drawn -------------------------------------------------------------

    def batch_display(self, choices: BatchChoices) -> dict:
        """Log or linear and the colour map as on screen; with “the limits on screen” also the limits of the
        detector image and of the q map (intensity units; the one never shown: from the frame on screen)."""
        view = self.detector_view
        log = view.log_check.isChecked()
        display = {"log": log, "colormap": view.colormap_combo.currentText(), "detector": None, "qmap": None}
        if choices.image_scale != SCALE_SCREEN:
            return display
        for context in ("detector", "qmap"):
            state = view.levels.state_for(context)
            levels = state.fixed if not state.auto and state.fixed else state.shown
            if levels is None:
                levels = self._levels_of_frame(context, log)
            display[context] = None if levels is None else [float(levels[0]), float(levels[1])]
        return display

    def _levels_of_frame(self, context: str, log: bool):
        analysis = self.view_model.state.analysis
        if analysis is None:
            return None
        if context == "detector":
            sample = display_image(analysis.data, analysis.valid, log)[1]
        else:
            rsm = analysis.reduction.reciprocal_space_map if analysis.reduction is not None else None
            if rsm is None:
                return None
            sample = display_image(rsm.image, None, log)[1]
        levels = display_levels(sample)  # in log, from the positive values (``display_image``)
        return None if levels is None else to_intensity(levels, log)

    def batch_display_text(self) -> str:
        display = self.batch_display(BatchChoices(image_scale=SCALE_SCREEN))
        parts = [tr("log") if display["log"] else tr("linear"), display["colormap"]]
        for context, name in (("detector", tr("detector")), ("qmap", tr("q map"))):
            if display[context] is not None:
                low, high = display[context]
                parts.append(f"{name} {low:.4g} … {high:.4g}")
        return " · ".join(parts)

    def set_model_fitter(self, fitter) -> None:
        """Predict parameters of Fitting (the application passes it in), for the particle model of GISAXS batches."""
        self.view_model.model_fitter = fitter

    def refresh_batch_entry(self) -> None:
        """Batch Export in the command bar, the Data step and the Series tab once more than one frame is listed.

        The first time it appears, a note says what it is for (set up one frame, export them all).
        """
        frames = self.view_model.listed_frames()
        many = frames > 1
        was_shown = not self.batch_export_button.isHidden()
        self.batch_export_button.setProperty("gimapWanted", many)
        self.batch_export_button.setVisible(many)
        self.data_batch_button.setVisible(many)
        self.pixel_maxima_button.setVisible(many)
        size = self.view_model.sum_count
        self.pixel_maxima_button.setText(tr("Summed maxima and rates…") if size > 1
                                         else tr("Pixel maxima and rates…"))
        if many and size > 1:  # a Sum N is in force: the batch exports sums, and its entry says so
            self.data_batch_button.setText(trf("Batch Export {count} Frames in Sums of {n}…", count=frames, n=size))
        else:
            self.data_batch_button.setText(tr("Batch Export {count} Frames…").format(count=frames) if many else tr("Batch Export…"))
        self.series_batch_button.setEnabled(many)
        if many and not was_shown and not getattr(self, "_batch_announced", False):
            self._batch_announced = True
            show_toast(
                self.window(),
                trf("{count} frames listed: set up one of them (geometry, mask, cuts), then Batch Export does them all.", count=frames),
                level="info", action=(tr("Batch Export…"), lambda: self.batch_export_dialog()),
            )

    def send_series_dialog(self) -> None:
        """Export the Fitting input of every listed frame, then open the series in Fitting."""
        if self._send_series_to_fitting is not None:
            self.batch_export_dialog(for_fitting=True, then=self._send_series_to_fitting)

    def batch_curve_options(self) -> list[tuple[str, str]]:
        """``(key, title)`` of the curves of the frame on screen (the batch has the same ones)."""
        analysis = self.view_model.state.analysis
        if analysis is None or analysis.reduction is None:
            return []
        return [(curve.key, curve_title(curve.title)) for curve in analysis.reduction.curves if not curve.is_empty]

    def _batch_geometry(self, files, *, for_fitting=False) -> tuple[list[str], list[str], bool]:
        """What the dialog says about the geometry of each folder of frames — as notes to look at (frames that may
        find none) and as facts (a .poni beside them, the geometry of the frame on screen) — and whether none can
        have one."""
        analysis = self.view_model.state.analysis
        source = self._geometry_source_text(analysis) if analysis is not None and analysis.geometry is not None else None
        lines, possible = batch_geometry_lines(files, self.view_model.current_path, source,
                                               have_profiles=bool(self.view_model.profile_names(automatic_only=True)))
        notes = [trf(template, **values) for template, values in lines if template not in GEOMETRY_FACTS]
        facts = [trf(template, **values) for template, values in lines if template in GEOMETRY_FACTS]
        if possible:
            return notes, facts, False
        return BatchExportDialog.geometry_warning(for_fitting, self.view_model.series_options), facts, True

    def _geometry_source_text(self, analysis) -> str:
        resolution = analysis.resolution
        profile = resolution.profile
        name = profile.name if profile is not None else ""
        text = {"chosen": trf("profile “{name}”", name=name), "matched": trf("profile “{name}” (matched)", name=name),
                "file": trf("{name} beside the frame", name=name)}.get(resolution.how, tr("geometry in use"))
        calibration = profile.calibration_file if profile is not None and resolution.how != "file" else None
        if calibration:  # the profile holds a calibration file's geometry: the same one the line above names
            text += " · " + trf("from {file}", file=PureWindowsPath(calibration).name)  # (either separator)
        return text

    def settings_summary(self, *, by_folder=False) -> str:
        """The set-up in one line: mode, the geometry of the frame on screen, αi, cuts, masks, corrections."""
        state = self.view_model.state
        mode = {AUTO: tr("Auto: GISAXS or GIWAXS from the angles the detector covers (a calibrant: transmission)")}.get(
            state.mode, TECHNIQUE_NAMES.get(state.mode, state.mode.upper()))
        parts = [mode]
        analysis = state.analysis
        if by_folder:
            parts.append(tr("Calibration and αi by folder"))
        elif analysis is not None and analysis.geometry is not None:
            parts.append(self._geometry_source_text(analysis))
        else:
            parts.append(tr("no geometry"))
        if state.sample_roll_deg is not None:
            roll = f"{applied_angle(state.sample_roll_deg, state.sample_roll_measurement)}"
            measured = state.sample_roll_measurement or {}
            if measured.get("origin") == "automatic" and measured.get("path"):  # (``with_scoped_roll``: its frame)
                parts.append(trf("ψ {roll}° on {name} only", roll=roll, name=Path(str(measured["path"])).name))
            else:
                parts.append(f"ψ {roll}°")
        if not by_folder and state.incidence_deg is not None:
            parts.append(f"αi {state.incidence_deg:g}°")
        elif not by_folder and analysis is not None and analysis.geometry is not None and analysis.kind in (GISAXS, GIWAXS):
            parts.append(self._incidence_summary(analysis))
        regions = len(state.giwaxs.regions)
        if regions and state.mode != GISAXS:
            parts.append(tr("{n} cut regions").format(n=regions))
        corrections = state.corrections
        shapes = len(corrections.mask_shapes) + (1 if corrections.mask_path else 0)
        if shapes:
            parts.append(tr("{n} masks").format(n=shapes))
        if corrections.mirror_fill:
            parts.append(tr("mirror filling"))
        if state.mode != GISAXS and (corrections.solid_angle or corrections.polarization is not None
                                     or corrections.film_thickness_nm is not None or corrections.film_delta is not None
                                     or corrections.film_cif_path or corrections.lorentz):
            parts.append(tr("intensity corrections"))
        if corrections.dark_path:
            parts.append(trf("dark {name}", name=Path(corrections.dark_path).name))
        if not corrections.normalisation.is_identity:
            parts.append(tr("normalised"))
        if corrections.critical_angle_deg:
            parts.append(tr("refraction αc {value}°").format(value=f"{corrections.critical_angle_deg:g}"))
        if corrections.background_path:
            parts.append(tr("background {name}").format(name=Path(corrections.background_path).name))
        if corrections.flat_field_path:
            parts.append(trf("flat field {name}", name=Path(corrections.flat_field_path).name))
        if self.view_model.sum_count > 1:
            parts.append(tr("sum of {n} frames").format(n=self.view_model.sum_count))
        return " · ".join(parts)

    def _incidence_summary(self, analysis) -> str:
        """αi nobody typed, with where it came from (a profile's may be another experiment's): the range of the file
        names when they give each frame its own angle, else the frame on screen's."""
        state = self.view_model.state
        angles = named_angles(state.files).angles if state.incidence_from_names else ()
        if len(angles) > 1:
            return trf(FROM_NAMES_RANGE, low=f"{angles[0]:g}", high=f"{angles[-1]:g}")
        if analysis.incidence_preview:
            return tr("αi not known (0° previewed)")
        source = incidence_source(analysis)
        value = f"{analysis.geometry.incidence_deg:g}"
        return trf("αi {value}° ({source})", value=value, source=tr(source)) if source else f"αi {value}°"

    def _sync_settings_widgets(self) -> None:
        """Every control shows the state again (after a settings file, a project or Undo/Redo was applied)."""
        state = self.view_model.state
        # The imported settings supply their own angle: it is not one carried over from another folder.
        self._entered_in(None)
        self._sync_sample_roll_widgets()
        corrections, giwaxs = state.corrections, state.giwaxs
        self._refresh_profiles()
        values = [
            (self.sum_spin, self.view_model.sum_count), (self.gap_guard_spin, corrections.gap_guard_px),
            (self.in_plane_spin, giwaxs.in_plane_half_width_deg), (self.out_of_plane_spin, giwaxs.out_of_plane_half_width_deg),
            (self.bins_spin, giwaxs.bins or 0), (self.background_frame_spin, corrections.background_frame),
            (self.background_scale_spin, corrections.background_scale),
            (self.incidence_spin, state.incidence_deg if state.incidence_deg is not None else self.incidence_spin.minimum()),
        ]
        for spin, value in values:
            with QSignalBlocker(spin):
                spin.setValue(value)
        checks = [
            (self.bad_pixels_check, corrections.bad_pixels), (self.mirror_fill_check, corrections.mirror_fill),
            (self.minimum_check, corrections.minimum is not None), (self.maximum_check, corrections.maximum is not None),
            (self.solid_angle_check, corrections.solid_angle), (self.polarization_check, corrections.polarization is not None),
            (self.background_scale_auto, corrections.background_scale_auto),
            (self.background_transmission_check, corrections.background_transmission is not None),
            (self.refraction_check, bool(corrections.critical_angle_deg)),
            (self.sector_check, giwaxs.sector is not None), (self.box_check, giwaxs.box is not None),
        ]
        for check, value in checks:
            with QSignalBlocker(check):
                check.setChecked(bool(value))
        for spin, value in ((self.minimum_spin, corrections.minimum), (self.maximum_spin, corrections.maximum),
                            (self.polarization_spin, corrections.polarization),
                            (self.critical_angle_spin, corrections.critical_angle_deg),
                            (self.background_transmission_spin, corrections.background_transmission)):
            if value is not None:
                with QSignalBlocker(spin):
                    spin.setValue(value)
        self.background_transmission_spin.setEnabled(corrections.background_transmission is not None)
        if giwaxs.sector is not None:
            sector = giwaxs.sector
            for spin, value in ((self.sector_chi_min, sector.chi_min_deg), (self.sector_chi_max, sector.chi_max_deg),
                                (self.sector_q_min, sector.q_min or 0.0), (self.sector_q_max, sector.q_max or 0.0)):
                with QSignalBlocker(spin):
                    spin.setValue(value)
        if giwaxs.box is not None:
            box = giwaxs.box
            for spin, value in zip((self.box_par_min, self.box_par_max, self.box_qz_min, self.box_qz_max), (*box.q_parallel, *box.qz)):
                with QSignalBlocker(spin):
                    spin.setValue(value)
        self.polarization_spin.setEnabled(corrections.polarization is not None)
        self._polarization_proposed = False  # (a saved factor was entered: it does not follow the source)
        self.orientation_polar_check.setEnabled(corrections.polarization is None)
        self.film_controls.restore(corrections)
        self.critical_angle_spin.setEnabled(bool(corrections.critical_angle_deg))
        if corrections.critical_angle_deg is not None:  # (a restored default stays the default until typed over)
            self._critical_angle_untouched = corrections.critical_angle_source == CRITICAL_DEFAULT
        self.sector_grid.setEnabled(giwaxs.sector is not None)
        self.box_grid.setEnabled(giwaxs.box is not None)
        self.x_axis_control.setCurrentIndex(max(0, self.x_axis_control.findData(giwaxs.x_axis)))
        with QSignalBlocker(self.mode_combo):
            self.mode_combo.setCurrentIndex(max(0, self.mode_combo.findData(state.mode)))
        background = corrections.background_path
        self.background_label.setText(Path(background).name if background else tr("No background"))
        self.background_label.setToolTip(background or "")
        self._refresh_mask_list()
        self._sync_normalisation_widgets()  # the dark frame, the normalisation, the Lorentz factor
        # αi now comes from this set-up, not from the last session: no "from your last session" notice, and
        # the field's marker, tooltip and Back to Profile follow the value even when no frame is analysed.
        self._incidence_notice_pending = False
        self._show_incidence_state()
        self._kept_mode = None  # a set-up the person loaded: its mode is theirs, not a switch of the automatic run
        self._remember()

    # -- running -------------------------------------------------------------------------

    def apply_to_all(self, destination: Optional[Path] = None, series=None, *, save_images: bool = False,
                     then: Optional[Callable[[Path], None]] = None) -> None:
        """Every listed frame as the former Export All Listed Files wrote it: every curve, JSON, Fitting input."""
        target = destination or self.view_model.default_export_dir()
        if target is None:
            return
        choices = BatchChoices(
            tables=False, per_frame=True, fit_input=True, detector_image=save_images, q_map_image=save_images,
            fit_halves=fit_halves(self.view_model.fit_side),
        )
        files = self.view_model.state.files
        stem = batch_stem(files, self.view_model.describe(files[0]) if len(files) == 1 else None)
        self.run_batch(Path(target), choices, series=series, stem=stem, then=then)

    # -- trying a fit before the batch ---------------------------------------------------------

    def try_batch_fit(self, choices: BatchChoices, show: Callable[[str, str], None]) -> None:
        """Fit the frame on screen with the dialog's fit choices; ``show(text, level)`` gets the outcome."""
        analysis = self.view_model.state.analysis
        show(tr("Fitting the frame on screen …"), "info")
        named = trf(TRIED_ON, frame=frame_name(analysis)) if analysis is not None else ""

        start, said = self.view_model.window_trial_start(analysis, choices)  # (here, not on the worker)
        window = self.view_model.window_trial_setup(analysis, choices)
        setup = self.view_model.peak_window_setup
        small = getattr(getattr(analysis, "reduction", None), "kind", None) == GISAXS
        moving = choices.fit == FIT_WINDOW and choices.fit_follow and can_follow(setup) and small
        first = {TRIAL_CHAINED: TRIED_AS_BATCH, TRIAL_OWN: TRIED_FROM_OWN}.get(said, "")
        said = [tr(first)] if first else []
        if window is not None:  # (the window the batch moved to for this frame)
            said.append(trf(TRIED_MOVED, low=f"{window.window[0]:.4g}", high=f"{window.window[1]:.4g}"))
        elif moving:  # (a frame no batch fitted: the window as set up, which the batch moves with the peak)
            said.append(tr(TRIED_SET_UP))

        def done(result) -> None:
            text, level = fit_summary(result, choices)
            show("\n".join(part for part in (text, named, *said) if part), level)

        self.tasks.submit(
            "batch-try-fit",
            lambda: self.view_model.try_fit(analysis, choices, start=start, window=window),
            on_done=done,
            on_error=lambda message, _details: show(try_failed_text(message), "warning"),
        )


TRIED_AS_BATCH = "Started from the values the last batch fitted this frame from."
TRIED_FROM_OWN = ("Started from the window's own values, which the batch uses only for its first frame: on a frame "
                  "far from where the window was set up, the peaks can differ from the batch's. After a batch, a trial "
                  "of one of its frames starts as the batch did.")
TRIED_MOVED = "Fitted in the window the batch moved to for this frame, q = {low} to {high} Å⁻¹."
TRIED_SET_UP = ("Fitted in the window as set up: the batch moves it with the peak from frame to frame, so on a frame "
                "where the peak has moved it fits another window than this trial.")
HALO_SAID = {"none": "no halo", "gaussian": "broad Gaussian halo", "reference": "measured amorphous curve"}
WINDOW_SETUP = "{curve}, q = {low} to {high} Å⁻¹, {peaks} peaks, {halo}"
WINDOW_SETUP_ONE = "{curve}, q = {low} to {high} Å⁻¹, 1 peak, {halo}"
WINDOW_FOOTPRINT = "the footprint removed at each frame's αi"
WINDOW_NOT_FITTED = "Not fitted — {why}"
WINDOW_PEAK = "Peak {number}: q = {q} Å⁻¹ (d = {d} Å), FWHM {w} Å⁻¹, area {a}"
WINDOW_PEAK_NM = "Peak {number}: q = {q} Å⁻¹ (2π/q = {d} nm), FWHM {w} Å⁻¹, area {a}"
"""A peak of the trial fit; of a GISAXS frame with 2π/q in nm."""
TRIED_ON = "Frame on screen: {frame}"


def window_setup_text(setup) -> str:
    """The window fit set up in Fit Peaks in a Window in a few words, or ``""``."""
    if setup is None:
        return ""
    template = WINDOW_SETUP_ONE if len(setup.seeds) == 1 else WINDOW_SETUP
    text = trf(template, curve=curve_title(setup.curve_title or setup.curve), low=f"{setup.window[0]:.4g}",
               high=f"{setup.window[1]:.4g}", peaks=len(setup.seeds), halo=tr(HALO_SAID.get(setup.halo, setup.halo)))
    return text + (", " + tr(WINDOW_FOOTPRINT) if setup.footprint.given else "")


def _window_summary(result) -> tuple[str, str]:
    """A trial window fit (``peak_window.WindowResult``) in a few lines."""
    fit = result.fit
    if not result.ok:
        return trf(WINDOW_NOT_FITTED, why=message_text(fit.message)), "warning"
    lines, level = [], "ok"
    if fit.halo is not None:
        if math.isfinite(fit.crystallinity):
            lines.append("Xc = " + format_number(fit.crystallinity, fit.crystallinity_err)
                         + (" — " + message_text(no_peak_note(fit)) if no_peak_note(fit) else ""))
            sectors = sector_line(result.texture)
            if sectors:
                lines.append(message_text(sectors))
        else:
            level = "warning"
            lines.append(trf(XC_NONE, reason="; ".join(message_text(part) for part in fit.crystallinity_note.split("; "))))
    small = bool(getattr(result, "small_angle", False)) and not getattr(result, "axis", "")
    for row in result.rows:
        scale = 0.1 if small else 1.0
        line = trf(WINDOW_PEAK_NM if small else WINDOW_PEAK, number=row.number, q=format_number(row.q, row.q_err),
                   d=format_number(scale * row.d, scale * row.d_err), w=format_number(row.fwhm, row.fwhm_err),
                   a=format_number(row.area, row.area_err))
        if row.note:  # (not significant, at the edge of its range …: as the batch's note column says)
            line = f"{line} — {note_text(row.note)}"
            level = "warning" if doubts(row.note) else level  # (how far the window moves it is in its ±)
        lines.append(line)
    lines.append("χ²ᵣ " + format_number(fit.chi2_red))
    return "\n".join(lines), level


def fit_summary(result, choices: BatchChoices) -> tuple[str, str]:
    """The outcome of a trial fit in a few lines (``(text, level)``)."""
    if choices.fit == FIT_WINDOW:
        return _window_summary(result)
    if choices.fit == FIT_ORIENTATION:
        return orientation_summary(result)
    if choices.fit == FIT_NUMBERS:  # the three rows of Results ▸ Without a model, in the interface language
        return "\n".join(row_lines(result.rows, tr)), "ok" if all(row.mark == OK for row in result.rows) else "warning"
    if choices.fit == FIT_PEAKS:
        lines, ok = [], True
        for target, fit in result:
            if not fit.ok:
                ok = False
                lines.append(tr("{name}: not fitted — {why}").format(name=target.name, why=tr(fit.message)))
                continue
            lines.append(trf(
                "{name}: q = {q} Å⁻¹ (d = {d} Å), FWHM {w} Å⁻¹, area {a}, χ²ᵣ {chi}",
                name=target.name, q=format_number(fit.center, fit.center_err),
                d=spacing_text(2 * math.pi / fit.center, fit.center, fit.center_err),
                w=format_number(fit.fwhm, fit.fwhm_err), a=format_number(fit.area, fit.area_err),
                chi=format_number(fit.chi2_red),
            ))
        return "\n".join(lines), "ok" if ok else "warning"
    if not result:
        return tr("No solution."), "warning"
    best = result[0]
    chance = best.get("bic_weight", best.get("probability"))
    template = ("{model} (BIC weight {p}), {params}, χ²ᵣ = {chi}" if "bic_weight" in best else
                "Most probable: {model} (p = {p}), {params}, χ²ᵣ = {chi}")
    text = tr(template).format(  # χ²ᵣ of Predict parameters, over its fitted points
        model=model_name(best), p="—" if chance is None else f"{float(chance):.2f}",
        params=model_parameters_text(best), chi=format_number(best.get("best_chi2_weighted")),
    )
    made_of = made_of_text(best)  # the halves and the points it was fitted on
    return (f"{text}\n{made_of}" if made_of else text), "ok"


__all__ = ["BatchExportMixin", "SETTINGS_FILTER", "fit_summary"]
