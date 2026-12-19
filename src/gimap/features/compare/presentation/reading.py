"""Queued, cancellable Compare imports. Only callbacks on the GUI thread touch widgets."""

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event
from typing import Optional

import numpy as np

from PyQt5 import sip
from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.question_box import ACCEPT, REJECT, ask_choice

from ..application import SeriesData
from .errors import error_text
from .time_axis import times_from_entry

READING = "Reading curve files: {done} of {total} …"
SCANNING = "Looking for curve files …"
CANCELLED = "Import cancelled. Unfinished series were not added."


class _ReadSignals(QObject):
    progress = pyqtSignal(object, int, int)


class _ReadCancellation:
    """Cancellation surviving QWidget destruction without retaining or reading the widget itself.

    A destroyed callback closing over its QWidget can run while cyclic GC is clearing that same closure.
    Keep only the current pure-Python Event in the callback's receiver; renewed imports still get distinct tokens.
    """

    def __init__(self):
        self.token = Event()

    def renew(self):
        self.token = Event()
        return self.token

    def cancel(self):
        self.token.set()


@dataclass
class _Request:
    folder: Optional[Path] = None
    paths: tuple = ()
    kind: Optional[str] = None
    prefer: Optional[str] = None
    group: Optional[dict] = None
    entry: Optional[dict] = None
    sidecar: Optional[Path] = None
    prior: Optional[SeriesData] = None
    sample: bool = False
    """``paths`` is one curve file: a sample, compared as a series of one frame."""
    name: Optional[str] = None


UNITS = {"angstrom": "Å⁻¹", "nm": "nm⁻¹"}


def ask_q_unit(parent, names) -> Optional[str]:
    """Asked once for the series whose files state no q unit: ``"angstrom"``, ``"nm"`` or ``None`` (later: they
    are compared as Å⁻¹ until a unit is chosen with Set q Units)."""
    units = list(UNITS)
    chosen = ask_choice(
        parent, tr("q unit"), trf("The curve files of {names} do not state a q unit.", names=", ".join(names)),
        [(UNITS[unit], ACCEPT) for unit in units] + [(tr("Later"), REJECT)], default=0, escape=len(units),
        informative=tr("Which unit is their first column in? The choice is kept with the project; "
                       "Set q Units changes it."))
    return units[chosen] if 0 <= chosen < len(units) else None


class CompareReadingMixin:
    def _init_reading(self):
        self.q_unit_button.menu().aboutToShow.connect(self._unit_choices)
        self._unloaded = {}
        self._changed = []
        """``(series, files)`` read again with another content than the project saved: said once."""
        self._header_units = []
        """Series of an older project (no checksums saved) whose files state q in nm⁻¹: said once."""
        self._units_asked = set()
        self._reading = 0
        self._read_queue = deque()
        self._read_cancellation = _ReadCancellation()
        self._read_cancel = self._read_cancellation.token
        self._disposed = False
        self._read_message = lambda: tr(SCANNING)
        self._read_progress_value = None
        self._read_signals = _ReadSignals(self)
        self._read_signals.progress.connect(self._read_progress)
        self.import_job.cancelRequested.connect(self.cancel_import)
        self.destroyed.connect(self._read_cancellation.cancel)

    def _show_unloaded(self):
        """The page's standing notes, until they are resolved: series of a project that could not be read, files
        of a project missing from a series, and q units assumed for files that state none."""
        notes, paths = [], []
        if self._unloaded:
            paths += [path for entry in self._unloaded.values() for path in entry["files"]]
            notes.append(trf("Not loaded: {names}. Only listed series are compared and exported. "
                             "Restore the original files and reopen the project. Saving keeps the missing references.",
                             names=", ".join(entry.get("name", "") for entry in self._unloaded.values())))
        for item in self.series:
            if item.missing_rows:
                paths += [item.paths[row] for row in item.missing_rows]
                notes.append(trf("{name}: {n} files missing ({files}). Those frames are left out; the others keep "
                                 "their numbers.", name=item.name, n=len(item.missing_rows),
                                 files=", ".join(item.labels[row] for row in item.missing_rows[:3])
                                 + (" …" if len(item.missing_rows) > 3 else "")))
        assumed = self.pending_unit_names()
        if assumed:
            notes.append(trf("No q unit stated in the curve files of {names}: compared as Å⁻¹. Choose the unit "
                             "with Set q Units.", names=", ".join(assumed)))
        self.restore_note.setText("\n".join(notes))
        self.restore_note.setToolTip("\n".join(str(path) for path in paths))
        self.restore_note.setVisible(bool(notes) and not self._reading)

    def pending_unit_names(self):
        """Series with files that state no q unit and no unit chosen for them (compared as Å⁻¹)."""
        return [s.name for s in self.series if s.unstated_units and not s.missing_q_unit]

    def _unit_choices(self):
        menu = self.q_unit_button.menu()
        menu.clear()
        for item in self.series:
            count = item.unstated_units
            if not count:
                continue
            menu.addSection(trf("{name} · {count} files without units", name=item.name, count=count))
            for unit, label in (("nm", "nm⁻¹"), ("angstrom", "Å⁻¹")):
                action = menu.addAction(f"{item.name.replace('&', '&&')} · {label}")
                action.setData(unit)
                action.setCheckable(True)
                action.setChecked(item.missing_q_unit == unit)
                action.triggered.connect(lambda _on, s=item, u=unit: self.change_missing_unit(s, u))

    def change_missing_unit(self, item, unit):
        """The unit of ``item``'s files that state none: its files are read again with it."""
        if not self._reading:
            self._units_asked.add(tuple(item.paths))
            self._read_with_unit(item, unit)

    def _read_with_unit(self, item, unit):
        if not any(s is item for s in self.series) or not item.unstated_units or unit not in UNITS:
            return
        entry = {"files": list(item.paths), "file_sha256": list(item.file_sha256),
                 "name": item.name, "missing_q_unit": unit}
        self._enqueue_import(entry=entry, prior=item)

    def _ask_units(self):
        """Ask once, while the page is seen, for the q unit of series whose files state none."""
        if sip.isdeleted(self) or self._disposed or self._reading or not self.isVisible():
            return
        pending = [item for item in self.series if item.unstated_units and not item.missing_q_unit
                   and tuple(item.paths) not in self._units_asked]
        if not pending:
            return
        self._units_asked.update(tuple(item.paths) for item in pending)
        unit = ask_q_unit(self, [item.name for item in pending])
        if unit is None or sip.isdeleted(self) or self._disposed:
            return
        for item in pending:
            self._read_with_unit(item, unit)

    def showEvent(self, event):  # noqa: N802 - Qt API
        super().showEvent(event)
        QTimer.singleShot(0, self._ask_units)

    def _replace_unit_series(self, prior, data):
        # A rename may have completed while the files were being read.
        for index, item in enumerate(self.series):
            if item is prior or (item.image is prior.image and item.paths == prior.paths):
                if data is None:
                    self.series[index] = replace(item, unit_read_failed=True)
                else:
                    self.series[index] = replace(data, name=item.name, source=item.source)
                break

    def _enqueue_import(self, **values):
        if self._disposed:
            return
        self._read_queue.append(_Request(**values))
        if not self._reading:
            self._read_cancel = self._read_cancellation.renew()
            self._read_errors = []
            self._reading = 1
            self._timer.stop()
            self.import_job.show()
            self.refresh()
            self._render()
            self._next_import()

    def _next_import(self):
        if not self._read_queue:
            self._reading = 0
            self.import_job.hide()
            self.refresh()
            self._render()
            if self.series and not self.comparison_current():
                self._timer.start()
            else:
                self._timer.stop()
            if self._header_units:
                self._status(lambda names=tuple(self._header_units): trf(
                    "q of {names} read as nm⁻¹ from the file headers and converted to Å⁻¹.", names=", ".join(names)),
                    "info", toast=True)
                self._header_units = []
            if self._changed:
                self._status(lambda changed=tuple(self._changed): self._changed_text(changed), "warning")
                self._changed = []
            if self._read_errors:
                self._status(lambda errors=tuple(self._read_errors): self._import_error_text(errors), "error",
                             restore_error=bool(self._read_errors[0][0]))
            QTimer.singleShot(0, self._ask_units)
            return
        request = self._read_queue.popleft()
        token = self._read_cancel
        if request.folder is not None and request.kind is None:
            self._set_reading_message(lambda: tr(SCANNING))
            service = self.service
            self.tasks.submit("compare-read", lambda: service.folder_kinds(request.folder),
                              on_done=lambda kinds: self._folder_ready(request, token, kinds),
                              on_error=lambda message, _trace: self._import_failed(token, message, request))
        else:
            self._start_import(request, token)

    def _folder_ready(self, request, token, kinds):
        if not self._read_current(token):
            return
        prefer = request.prefer or (request.group or {}).get("kind")
        request.kind = self._choose_kind(request.folder, kinds, prefer)
        # A modal kind chooser can process Cancel / Close events.
        if not self._read_current(token):
            return
        if request.kind is False:
            self._next_import()
            return
        if request.group is not None and request.kind:
            request.group["kind"] = request.kind
        self._start_import(request, token)

    def _start_import(self, request, token):
        service, signals = self.service, self._read_signals
        self._set_reading_message(lambda: tr("Reading curve files …"))

        def progress(done, total):
            if not token.is_set():
                signals.progress.emit(token, done, total)

        def read():
            if token.is_set():
                return None
            if request.entry is not None:
                return _restore_entry(service, request.entry, request.sidecar, progress, token)
            if request.folder is not None:
                return service.series_from_folder(request.folder, kind=request.kind or None,
                                                  progress=progress, cancelled=token.is_set)
            return service.series_from_files(request.paths, request.name, progress=progress, cancelled=token.is_set,
                                             one_curve=request.sample)

        self.tasks.submit("compare-read", read,
                          on_done=lambda data: self._import_ready(token, data, request),
                          on_error=lambda message, _trace: self._import_failed(token, message, request))

    def _read_current(self, token):
        return not self._disposed and token is self._read_cancel and not token.is_set()

    def _read_progress(self, token, done, total):
        if self._read_current(token):
            self._status(lambda: trf(READING, done=done, total=total))
            self._set_reading_message(lambda: trf(READING, done=done, total=total),
                                      progress=done / total if total else None)

    def _set_reading_message(self, message, progress=None):
        self._read_message, self._read_progress_value = message, progress
        self._refresh_reading_language()

    def _refresh_reading_language(self):
        if self._reading:
            self.import_job.set_state("running", self._read_message(), progress=self._read_progress_value)

    def _import_ready(self, token, data, request):
        if not self._read_current(token):
            return
        if data is not None and data.changed_rows:
            self._changed.append((request.entry.get("name", data.name),
                                  tuple(data.labels[row] for row in data.changed_rows)))
        entry = request.entry or {}
        if (data is not None and request.prior is None and entry.get("files") and "file_sha256" not in entry
                and "nm" in data.file_q_units):
            self._header_units.append(entry.get("name", data.name))
        if request.prior is not None:
            self._replace_unit_series(request.prior, data)
        elif data is not None:
            self.add_series(data)
        self._next_import()

    def _import_failed(self, token, message, request):
        if not self._read_current(token):
            return
        name = (request.entry or {}).get("name", "")
        if request.prior is not None:
            self._replace_unit_series(request.prior, None)
        self._read_errors.append((name, str(message)))
        self._next_import()

    @staticmethod
    def _changed_text(changed):
        lines = [trf("{name}: {files} changed on disk.", name=name,
                     files=", ".join(files[:3]) + (" …" if len(files) > 3 else "")) for name, files in changed]
        return " ".join(lines) + " " + tr("Compared as the files are now.")

    def _import_error_text(self, errors):
        name, message = errors[0]
        reason = error_text(message)
        if name:
            reason = trf("Compare: {name} could not be read ({error})", name=name, error=reason)
        if len(errors) > 1:
            return trf("{n} series could not be imported. First error: {error}",
                       n=len(errors), error=reason)
        return reason

    def cancel_import(self, *, announce=True):
        active = bool(self._reading)
        self._read_cancel.set()
        self.tasks.cancel("compare-read")
        self._read_queue.clear()
        self._reading = 0
        self.import_job.hide()
        if active:
            self._status((lambda: tr(CANCELLED)) if announce else "")
        if active and not self._disposed:
            self.refresh()
            self._render()
            if self.series and not self.comparison_current():
                self._timer.start()

    def closeEvent(self, event):
        self.cancel_import(announce=False)
        super().closeEvent(event)


def _restore_entry(service, entry, sidecar, progress, token):
    """Restore a project's series on a worker, closing NPZ handles before publishing arrays. Curve files are read as
    they are now: a file that cannot be read is an empty frame in its place; a file whose checksum differs from the
    one saved is noted (``changed_rows``)."""
    if "files" in entry:
        paths = tuple(Path(path) for path in entry["files"])
        options = {"missing_q_unit": entry["missing_q_unit"]} if entry.get("missing_q_unit") else {}
        data = service.series_from_files(paths, entry.get("name"), progress=progress, cancelled=token.is_set,
                                         keep_places=True, one_curve=len(paths) == 1, **options)
        saved = entry.get("file_sha256")
        saved = dict(zip(map(str, paths), saved)) if isinstance(saved, list) and len(saved) == len(paths) else {}
        digests = list(data.file_sha256)
        changed = []
        for row, path in enumerate(data.paths):
            before = saved.get(path) or ""
            if row in data.missing_rows:
                digests[row] = before  # kept for the next save of the project
            elif before and digests[row] and before != digests[row]:
                changed.append(row)
        return replace(data, file_sha256=tuple(digests), changed_rows=tuple(changed), **times_from_entry(entry))
    if sidecar is None:
        raise ValueError("The project's Compare array file is missing.")
    with np.load(sidecar) as stored:
        index = int(entry["arrays"])
        return SeriesData(entry.get("name", "series"), stored[f"x_{index}"], stored[f"image_{index}"],
                          tuple(entry.get("labels") or ()), entry.get("x_label", "q (Å⁻¹)"),
                          entry.get("source", "Analyze"), batch_table=bool(entry.get("batch_table")),
                          **times_from_entry(entry))
