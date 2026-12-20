"""Samples and series read from curve files or dropped on the Compare page, and Remove All with an Undo.

Add ▸ Samples (One Curve per File)… takes curve files of different samples or conditions: each file is a sample,
named after the file (with its folder when two files have the same name), compared with the others as a series of
one frame. Add ▸ Series from a Folder… takes a folder that is one series: one kind of curve, a file per frame. A folder
Analyze wrote — a Batch Export, its ``curves`` folder, the exports of single frames — holds several kinds
(I(q), I(χ), every cut region). They are never read together: the page asks which one is the series
(``choose_kind``, the last choice first), reads that kind alone and names the series after it; folders dropped
together are asked about once.

Folder discovery and curve reading run in a cancellable background queue (``reading``). The interface stays
responsive, progress counts the files, and comparison waits until the queued series are in.

Drop a folder of curve files (each folder: one series), curve files (together: one series) or a single curve file
(a sample) anywhere on the page. Curve files of one name, each from its own folder, are samples (``dropped_samples``):
frames of one series have names of their own, and the same export of several samples does not. Anything else dropped (a project, an image, a file
of another kind) is left out with a warning that says what Compare takes. Remove All empties the page at once
(no question first); its toast offers Undo, which puts the removed series back.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PyQt5 import sip
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QFileDialog, QInputDialog

from src.gimap.app.presentation.components import show_toast
from src.gimap.app.presentation.peak_table import show_peak_table
from src.gimap.app.presentation.i18n import tr, trf

from ..application import CURVE_SUFFIXES, SeriesData
from ..application.sources import FIT_INPUT_KIND, OTHER_KIND
from .reading import READING, CompareReadingMixin

UNDO_MS = 10000
"""How long the toast of Remove All (with its Undo) stays."""
SHOWN_NAMES = 3
"""File names listed in the warning about dropped files that were left out."""
KIND_TITLE = "Curves of the Folder"
KIND_QUESTION = "{folder} holds {n} kinds of curves. One kind is one series — which one?"
KIND_ITEM = "{key} — {title} · {n} frames"
KIND_ITEM_PLAIN = "{key} · {n} frames"
"""The question about a folder with several kinds of curves, and one of its answers (``choose_kind``)."""
FIT_INPUT_TITLE = "the curve for Fitting ({title})"
FIT_INPUT_TITLE_PLAIN = "the curve for Fitting"
OTHER_TITLE = "other files"
"""What the two kinds that are no curve of Analyze's are (``kind_title``); ``{title}``: the curve's own title."""
KIND_PREFERENCE = "kind"
FIRST_CHOICES = ("radial", "horizontal")
STORE_TITLE = "Results Database"
STORE_QUESTION = "{name} holds {n} curves of series. One is one series — which one?"
STORE_ITEM = "{series} · {curve} · {n} frames"

"""The curve offered first when none was chosen before: I(q) of a GIWAXS frame, the horizontal cut of a GISAXS one."""


def sample_names(paths: Sequence[Path], taken: Sequence[str] = ()) -> list[str]:
    """What each sample is called: its file name without the extension; with its folder (“run2 / radial”) where
    two of these files, or a file and a series already there (``taken``), have the same name."""
    stems = [Path(path).stem for path in paths]
    seen = {stem: stems.count(stem) for stem in stems}
    return [f"{Path(path).parent.name} / {stem}" if (seen[stem] > 1 or stem in taken) and Path(path).parent.name else stem
            for path, stem in zip(paths, stems)]


DROPPED_AS_SAMPLES = ("{n} files named {name}, each from its own folder: added as {n} samples. To read them as one "
                      "series of frames, use Add ▸ Series from Curve Files….")


def dropped_samples(paths: Sequence[Path]) -> bool:
    """Whether curve files dropped together are samples rather than the frames of one series: two or more, of one file
    name, each from its own folder (the same export of several samples, such as ``film_A/radial.dat`` and
    ``film_B/radial.dat``)."""
    paths = [Path(path) for path in paths]
    return (len(paths) > 1 and len({path.name.lower() for path in paths}) == 1
            and len({path.parent.resolve() for path in paths}) == len(paths))


def same_series(a: SeriesData, b: SeriesData) -> bool:
    """The same frames from the same place (a map sent twice, a folder added twice), whatever their names."""
    return (a.source == b.source and tuple(a.labels) == tuple(b.labels) and a.x.shape == b.x.shape
            and a.image.shape == b.image.shape and np.array_equal(a.x, b.x, equal_nan=True)
            and np.array_equal(a.image, b.image, equal_nan=True))


def dropped_paths(mime) -> list[Path]:
    """The local files and folders of a drag (``QMimeData``)."""
    if mime is None or not mime.hasUrls():
        return []
    return [Path(url.toLocalFile()) for url in mime.urls() if url.isLocalFile() and url.toLocalFile()]


def is_curve_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in CURVE_SUFFIXES and not path.name.startswith(".")


def _for_compare(paths: Sequence[Path]) -> bool:
    """A drag Compare takes: at least one folder or curve file."""
    return any(path.is_dir() or is_curve_file(path) for path in paths)


def kind_title(kind) -> str:
    """What a kind of curve is, in words: its title as its files or the batch's README say it (data, as it
    is) — and for the curves written for Fitting and the files that are none of Analyze's, the page's own
    words in the interface language."""
    if kind.key == FIT_INPUT_KIND:
        return trf(FIT_INPUT_TITLE, title=kind.title) if kind.title else tr(FIT_INPUT_TITLE_PLAIN)
    if kind.key == OTHER_KIND:
        return tr(OTHER_TITLE)
    return kind.title


def kind_text(kind) -> str:
    """One kind of curve as the question lists it: its key, what it is, how many frames. The key and the
    title are Analyze's own names (data), the rest is in the interface language."""
    title = kind_title(kind)
    if title:
        return trf(KIND_ITEM, key=kind.key, title=title, n=kind.frames)
    return trf(KIND_ITEM_PLAIN, key=kind.key, n=kind.frames)


def choose_kind(parent, folder: str, kinds: Sequence, last: Optional[str] = None) -> Optional[str]:
    """Ask which of the ``kinds`` of curves in ``folder`` is the series; the key chosen, ``None`` when the
    question is cancelled. Offered first: the kind chosen last (``last``), else I(q) or the horizontal cut."""
    keys = [kind.key for kind in kinds]
    first = next((key for key in (last, *FIRST_CHOICES) if key in keys), keys[0])
    items = [kind_text(kind) for kind in kinds]
    answer, accepted = QInputDialog.getItem(
        parent, tr(KIND_TITLE), trf(KIND_QUESTION, folder=folder, n=len(kinds)), items, keys.index(first), False)
    return keys[items.index(answer)] if accepted and answer in items else None


class CompareInputMixin(CompareReadingMixin):
    """Needs ``series``, ``service``, ``_q_range``, ``add_series``, ``_unique``, ``_emptied``, ``_status``,
    ``_remember``, ``_remembered``, ``refresh`` and ``_schedule`` (the ``ComparePage``); the page calls
    ``setAcceptDrops(True)`` and lets its comparison wait while ``_reading``."""

    # -- adding ----------------------------------------------------------------------------------

    _kind_asked: Optional[str] = None
    """The kind chosen at the question of this drop (folders dropped together are asked about once)."""
    _kind_last: Optional[str] = None
    """The kind chosen last, offered first at the next question (kept with the preferences when there are any)."""

    def add_folder(self, folder=None, kind: Optional[str] = None, *, prefer: Optional[str] = None) -> Optional[SeriesData]:
        """Queue a folder import. With several kinds
        (a folder Analyze wrote) the kind ``kind``; else ``prefer`` when the folder holds it; else the one the
        person chooses — nothing is added when the question is cancelled."""
        if sip.isdeleted(self) or self._disposed:
            return None
        folder = folder or QFileDialog.getExistingDirectory(self, tr("Folder of Curve Files"), self._remembered("folder") or "")
        if not folder:
            return None
        self._remember(folder=str(folder))
        self._enqueue_import(folder=Path(folder), kind=kind, prefer=prefer)

    def _choose_kind(self, folder: Path, kinds, prefer: Optional[str] = None):
        """Choose on the GUI thread after folder discovery has completed in a worker."""
        if len(kinds) < 2:
            return None
        if prefer and prefer in [kind.key for kind in kinds]:
            return prefer
        chosen = choose_kind(self, folder.name, kinds, self._kind_last or self._remembered(KIND_PREFERENCE))
        if chosen is None:
            self._status(lambda name=folder.name: trf("Nothing added: no curve of {folder} was chosen.", folder=name))
            return False
        self._kind_asked = self._kind_last = chosen
        self._remember(**{KIND_PREFERENCE: chosen})
        return chosen

    @staticmethod
    def _series_origin(item):
        if item.source == "Analyze":
            return tr("Analyze"), tr("Analyze")
        return Path(item.source).name, item.source

    def add_files(self, paths=None) -> Optional[SeriesData]:
        if sip.isdeleted(self) or self._disposed:
            return None
        if paths is None:
            filters = tr("Curve files") + " (" + " ".join(f"*{suffix}" for suffix in CURVE_SUFFIXES) + ")"
            paths, _ = QFileDialog.getOpenFileNames(self, tr("Curve Files of One Series"), self._remembered("folder") or "", filters)
        if not paths:
            return None
        if show_peak_table(self, paths):
            return None
        self._remember(folder=str(Path(paths[0]).parent))
        self._enqueue_import(paths=tuple(Path(path) for path in paths))

    def add_samples(self, paths=None) -> None:
        """Add ▸ Samples (One Curve per File)…: each curve file a sample, read in the background like a series."""
        if sip.isdeleted(self) or self._disposed:
            return
        if paths is None:
            filters = tr("Curve files") + " (" + " ".join(f"*{suffix}" for suffix in CURVE_SUFFIXES) + ")"
            paths, _ = QFileDialog.getOpenFileNames(self, tr("Curve Files, One per Sample"), self._remembered("folder") or "",
                                                    filters)
        if not paths:
            return
        if show_peak_table(self, paths):
            return
        paths = [Path(path) for path in paths]
        self._remember(folder=str(paths[0].parent))
        taken = [item.name for item in self.series]
        for path, name in zip(paths, sample_names(paths, taken)):
            self._enqueue_import(paths=(path,), sample=True, name=name)

    def add_store(self, path=None, series: Optional[str] = None, curve: Optional[str] = None) -> Optional[SeriesData]:
        """Add ▸ Series from a Results Database…: one curve of one series that Analyze recorded (``gimap_series.sqlite``); with
        several, the person chooses (``series`` and ``curve``: without asking)."""
        from .errors import error_text

        if sip.isdeleted(self) or self._disposed:
            return None
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, tr("Results Database of a Series"), self._remembered("folder") or "",
                                                  tr("Results database") + " (*.sqlite)")
        if not path:
            return None
        path = Path(path)
        self._remember(folder=str(path.parent))
        try:
            contents = self.service.store_contents(path)
            if series is None and curve is None and len(contents) > 1:
                items = [trf(STORE_ITEM, series=name, curve=key, n=count) for name, key, count in contents]
                answer, accepted = QInputDialog.getItem(self, tr(STORE_TITLE), trf(STORE_QUESTION, name=path.name,
                                                                                    n=len(contents)),
                                                        items, len(items) - 1, False)
                if not accepted or answer not in items:
                    return None
                series, curve, _count = contents[items.index(answer)]
            data = self.service.series_from_store(path, series, curve)
        except ValueError as exc:
            self._status(lambda error=str(exc): error_text(error), "error")
            return None
        return self.add_series(data)

    # -- dropping --------------------------------------------------------------------------------

    def dragEnterEvent(self, event) -> None:  # noqa: N802 - Qt API
        # Only a drag with a folder or a curve file is Compare's; anything else (a project, detector images)
        # is left to the window, which opens it as anywhere else. What does not fit in a mixed drag is said
        # at the drop, not with a “no” cursor.
        if _for_compare(dropped_paths(event.mimeData())):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if _for_compare(dropped_paths(event.mimeData())):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event) -> None:  # noqa: N802 - Qt API
        paths = dropped_paths(event.mimeData())
        if not paths:
            event.ignore()
            return
        event.acceptProposedAction()
        # Read once the drop has returned: the file manager the files came from is not held while a big
        # folder is read (a thousand curve files: a second or more).
        QTimer.singleShot(0, lambda: None if sip.isdeleted(self) else self.add_dropped(paths))

    def add_dropped(self, paths: Sequence) -> list[SeriesData]:
        """Each folder as one series (``add_folder``), the curve files together as one (``add_files``), a single
        curve file as a sample (``add_samples``); other paths are left out with a warning. Completion is
        asynchronous."""
        if sip.isdeleted(self) or self._disposed:
            return []
        paths = [Path(path) for path in paths]
        folders = [path for path in paths if path.is_dir()]
        if folders and len(folders) == len(paths) and self._route_folders and self._route_folders(folders):
            return []
        curves = [path for path in paths if is_curve_file(path)]
        others = [path for path in paths if path not in folders and path not in curves]
        group = {}  # one kind choice is shared by the sequential requests of this drop
        for folder in folders:
            self._enqueue_import(folder=folder, group=group)
        if curves and show_peak_table(self, paths):  # (a table of fitted peaks is shown, not read as a curve)
            curves = []
        if len(curves) == 1 or dropped_samples(curves):
            for path, name in zip(curves, sample_names(curves, [item.name for item in self.series])):
                self._enqueue_import(paths=(path,), sample=True, name=name)
            if len(curves) > 1 and not sip.isdeleted(self):
                self._status(lambda n=len(curves), name=curves[0].name: trf(DROPPED_AS_SAMPLES, n=n, name=name),
                             toast=True)
        elif curves:
            self._enqueue_import(paths=tuple(curves), group=group)
        if others and not sip.isdeleted(self):  # the page may have gone with its window while the files were read
            names = ", ".join(path.name or str(path) for path in others[:SHOWN_NAMES])
            names += " …" if len(others) > SHOWN_NAMES else ""
            self._status(lambda names=names: trf(
                "Not added: {names}. Compare takes a folder or curve files ({suffixes}).",
                names=names, suffixes=", ".join(CURVE_SUFFIXES)), "warning")
        return []  # completion is asynchronous; the series table reports accepted imports

    def remove_selected(self) -> None:
        """Remove Selected (or the Delete key in the Series table)."""
        rows = sorted({index.row() for index in self.series_table.selectedIndexes()}, reverse=True)
        rows = [row for row in rows if 0 <= row < len(self.series)]
        if not rows:
            self._status(lambda: tr("Select a series to remove"))
            return
        for row in rows:
            del self.series[row]
        self.refresh()
        self._schedule()

    def _folder(self) -> str:
        """Where the save dialogs start: the folder of the first series read from files, else the folder curves
        were last read from, else the home folder (never a bare name, which would land in the working folder)."""
        folders = [item.source for item in self.series if item.source and item.source != "Analyze"]
        for folder in (*folders, self._remembered("folder")):
            if isinstance(folder, str) and folder and Path(folder).is_dir():
                return folder
        return str(Path.home())

    def _suggest_export(self, name):
        """The last export folder (else ``_folder``), with a number added rather than replacing an earlier
        export (a table and its JSON record count together)."""
        folder = getattr(self, "_export_folder", None)
        path = (folder if folder and folder.is_dir() else Path(self._folder())) / name
        candidate = path
        number = 1
        while candidate.exists() or (candidate.suffix == ".csv" and candidate.with_suffix(".json").exists()):
            number += 1
            candidate = path.with_name(f"{path.stem}_{number}{path.suffix}")
        return str(candidate)

    # -- Remove All, and its Undo ------------------------------------------------------------------

    def clear_all(self) -> None:
        """Remove All: every series out at once; the toast's Undo puts them back."""
        self.cancel_import(announce=False)
        removed, q_range = list(self.series), self._q_range
        self._close_restore_notice()
        unloaded, self._unloaded = self._unloaded, {}
        self.series.clear()
        self._emptied()  # the empty state; the status line stays empty (the toast is the notice)
        if (removed or unloaded) and self.window().isVisible():
            show_toast(self.window(), trf("Removed {n} series.", n=len(removed) + len(unloaded)), level="info",
                       action=(tr("Undo"), lambda: self._undo_clear(removed, q_range, unloaded)), timeout_ms=UNDO_MS)

    def _undo_clear(self, removed, q_range, unloaded):
        self._unloaded.update(unloaded)
        self.undo_remove_all(removed, q_range)
        self.refresh()

    def undo_remove_all(self, removed: Sequence[SeriesData], q_range: Optional[tuple] = None) -> list[SeriesData]:
        """The series of a Remove All back, after any added since (one already here again is not doubled);
        the compared range of before when the page was still empty. Returns the series put back."""
        back = [item for item in removed if not any(same_series(item, kept) for kept in self.series)]
        if not back:
            return []
        if not self.series:
            self._q_range = q_range
        for item in back:
            self.series.append(item.renamed(self._unique(item.name)))
        self._announce = True  # one toast when they are compared again
        self._status(lambda count=len(back): trf("{n} series put back.", n=count))
        self.refresh()
        self._schedule()
        return back


__all__ = ["CompareInputMixin", "READING", "UNDO_MS", "dropped_paths", "is_curve_file", "kind_text", "kind_title",
           "same_series", "sample_names"]
