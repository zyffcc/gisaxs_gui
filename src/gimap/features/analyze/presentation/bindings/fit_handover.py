"""Send to Fitting when the folder of the data takes no file.

The curve for Fitting is written next to the data (``gimap_analysis/``). Raw data of a beamline are read-only
for the people who measured them, so that folder often cannot be written. ``send_to_fitting`` then asks for
another folder — once: a folder a file was written into is kept for the session
(``session_export_dir``) and the next curve goes there without a question. The status line says where the
file is; so does Fitting's notice.

A folder is kept only after a file was written into it. One that takes no file either — another folder of the
same file system, or the session's folder once it is gone or locked — is forgotten, and the question comes
again with that folder named (``write_elsewhere``); a send asks ``QUESTIONS`` times at most, then it fails and
says why, and the next send asks anew.

``fit_current`` is what the page's two Fitting buttons are connected to (the command bar, the Export step):
the same Send to Fitting. (This mixin stands before ``BatchWatchMixin`` among the page's bases, which had a
``fit_current`` of its own that knew no other folder.)

``write_elsewhere(write, error)`` is for any file of the frame on screen that the data folder refuses: automatic export
can take the session's folder through it too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional, TypeVar

import numpy as np
from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.question_box import ACTION, REJECT, ask_choice

from ...application import GIWAXS, TRANSMISSION, gisaxs_cut_tools as tools
from ..texts import message_text

SENT_ELSEWHERE = "Opened {name} in Fitting. The folder of the data cannot be written: the file is in {folder}"
DATA_REFUSED = "Cannot write next to the data ({error}); export to…"
"""The question when the folder of the data takes no file (Export asks the same) …"""
FOLDER_REFUSED = "Cannot write in {folder} ({error}); export to…"
"""… and when the folder answered, or the one kept for the session, takes none either."""
QUESTIONS = 2
"""How often one send asks for a folder before it gives up."""

Written = TypeVar("Written")


class FitHandoverMixin:
    """Needs ``view_model``, ``_send_to_fitting``, ``_status`` and ``_last_folder`` (the Analyze page)."""

    _session_export_dir: Optional[Path] = None
    """Where this session's files go when the folder of the data cannot be written: chosen once, and kept
    from the first file written into it."""

    def session_export_dir(self) -> Optional[Path]:
        """The folder kept for files that cannot be written next to the data (``None``: none yet — nothing
        failed, the question was cancelled, or the folder answered took no file)."""
        return self._session_export_dir

    def _ask_export_dir(self, error: OSError, refused: Optional[Path] = None) -> Optional[Path]:
        """Ask where to write instead: ``error`` is why the folder of the data — or ``refused``, the folder
        tried last — took no file. ``None`` when the question is cancelled."""
        reason = error.strerror or error
        title = trf(DATA_REFUSED, error=reason) if refused is None else trf(FOLDER_REFUSED, folder=refused, error=reason)
        folder = QFileDialog.getExistingDirectory(self, title, self._last_folder)
        return Path(folder) if folder else None

    def write_elsewhere(self, write: Callable[[Path], Written], error: OSError) -> tuple[Written, Path]:
        """``(write(folder), folder)`` for a file that could not be written next to the data (``error``): into
        the session's folder, else into one the person chooses now. A folder that takes the file is kept for
        the session; one that does not is forgotten and asked about again. Raises the ``OSError`` of the last
        try when the question is cancelled or ``QUESTIONS`` answers took no file."""
        folder, refused, asked = self._session_export_dir, None, 0
        while True:
            if folder is None:
                if asked >= QUESTIONS:
                    raise error
                folder = self._ask_export_dir(error, refused)
                asked += 1
                if folder is None:
                    raise error
            try:
                written = write(folder)
            except OSError as exc:
                self._session_export_dir = None
                error, refused, folder = exc, folder, None
                continue
            self._session_export_dir = folder
            return written, folder

    def _band_handover_pending(self):
        pending = getattr(self, "pending_calibration", None)
        if pending and pending():
            self._status(tr("Check the calibration and acquisition energy, then run analysis before using these curves."), "warning")
            return True
        ticket = getattr(self, "_analysis_ticket", None)
        if self._failed:
            if not self._needs_frame():
                self._status(tr("The cut failed. Check the settings and run it again."), "error")
            return True
        if ticket is not None and self.tasks.is_pending(ticket):
            self._status(tr("Wait for the current cut to finish."), "warning")
            return True
        return False

    def _fit_band_candidate(self, selected):
        """Only offer an unambiguous visible horizontal band. Never substitute a box or a line."""
        visible = self._visible_cut_rows()
        if selected and not selected.auto and selected in visible:
            return selected if selected.kind == tools.HORIZONTAL else None
        if "horizontal" in self._hidden_cuts:
            shown = [r for r in visible if r.axis == "qy"]
            if len(shown) == 1 and shown[0].kind == tools.HORIZONTAL:
                return shown[0]
        return None

    def _use_fit_band(self, row, after=None):
        geometry = self._cut_geometry()
        if not geometry or not row or row.auto or row.kind != tools.HORIZONTAL or self._band_handover_pending():
            return
        vm = self.view_model
        original = vm.state.analysis
        candidate = original.reduction.curve(row.key)
        if candidate is None or candidate.is_empty:
            self._status(tr("No usable pixels in this band. Adjust its qz range first."), "warning")
            return
        edges = row.cut.qz
        bounds = tools.range_to_unit(geometry, tools.UNIT_PIXEL, "qz", edges)
        vm.set_horizontal_band(*bounds, qz=edges)
        self._hidden_cuts.discard("horizontal")
        self._hidden_cuts.add(row.key)  # keep the original band without plotting it twice
        self._cut_table_state = None
        self._pending_cut_key = "horizontal"

        def checked(shown):
            primary = shown.reduction.curve("horizontal") if shown.reduction else None
            if (not primary or shown.path != original.path or shown.frame_index != original.frame_index
                    or shown.summed_frames != original.summed_frames or shown.geometry != geometry
                    or tuple(primary.region.get("qz_edges", ())) != edges
                    or not all(np.array_equal(getattr(candidate, key), getattr(primary, key), equal_nan=True)
                               for key in ("x", "intensity", "sigma", "pixels"))):
                self._status(tr("The curve changed. Check the first cut before continuing."), "warning")
                return
            if after:
                after()
            else:
                self._status(tr("The first cut now uses this band. The original copy is hidden."), "ok")

        self.run_analysis(after_shown=checked)

    def send_to_fitting(self) -> None:
        """Send to Fitting: write the curve of the frame on screen and open it in Fitting ▸ Single analysis.
        In the folder Export writes to (``export_target``: next to the data unless the person chose another) when
        it can be written, else in the session's folder (``write_elsewhere``)."""
        if self._wait_for_angle() or self._band_handover_pending():
            return
        if self._send_to_fitting is None or not self._confirm_fit_cut():
            return
        model = self.view_model
        elsewhere: Optional[Path] = None
        try:
            try:
                path = model.write_fit_input(self.export_target())
            except OSError as exc:
                # The view model writes next to the data only: the same export, with the folder given.
                path, elsewhere = self.write_elsewhere(
                    lambda folder: model.frame_tools().export.fit_input(model.state.analysis, folder, halves=model.fit_side),
                    exc)
            self._send_to_fitting(path, model.fit_side)
        except (ValueError, OSError, RuntimeError) as exc:
            self._status(trf("Could not open the curve in Fitting: {error}", error=message_text(exc)), "error")
            return
        opened = (trf("Opened {name} in Fitting.", name=path.name) if elsewhere is None else
                  trf(SENT_ELSEWHERE, name=path.name, folder=path.parent))
        self._status(" ".join(filter(None, (opened, self.fit_cut_note))), "ok")  # which cut, when others are on screen

    _sends_giwaxs_curve = False
    """Send I(q) was chosen once: Send to Fitting on a GIWAXS frame sends it from then on without the question."""

    def fit_current(self) -> None:
        """Distinguish a diffraction peak search from writing I(q) for a particle model: asked until Send I(q) is
        chosen once (Go to Peaks is a way to the peaks, not remembered)."""
        model = self.view_model
        analysis = model.state.analysis
        if (analysis is not None and analysis.kind == GIWAXS and analysis.reduction is not None
                and model.state.mode != TRANSMISSION and self._run_pipeline is not None
                and self._send_to_fitting is not None and not self._sends_giwaxs_curve):
            if self._band_handover_pending():
                return
            choice = ask_choice(
                self, tr("GIWAXS analysis"), tr("Find diffraction peaks or send I(q) to a particle model?"),
                [(tr("Go to Peaks"), ACTION), (tr("Send I(q)"), ACTION), (tr("Cancel"), REJECT)],
                default=2, escape=2,
                informative=tr("Go to Peaks opens Results to review peaks or run automatic analysis. "
                               "Send I(q) writes a curve and a record in the folder Export writes to "
                               "(gimap_analysis next to the data unless you chose another). "
                               "It can replace files with the same names."),
            )
            if choice not in (0, 1):
                return
            if (model.state.analysis is not analysis or model.current_path != analysis.path
                    or self._band_handover_pending()):
                self._status(tr("The frame changed. Check the current frame and try again."), "warning")
                return
            if choice == 0:
                self.show_steps_action.setChecked(True)
                self.show_curves_action.setChecked(True)
                self._step_chosen("results")
                return
            self._sends_giwaxs_curve = True
        self.send_to_fitting()


__all__ = ["DATA_REFUSED", "FOLDER_REFUSED", "FitHandoverMixin", "QUESTIONS", "SENT_ELSEWHERE"]
