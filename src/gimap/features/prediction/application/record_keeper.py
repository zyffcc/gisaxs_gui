"""Keeps the record of a run on disk while it is analysed; a folder that cannot be written loses nothing."""

from __future__ import annotations

from pathlib import Path

from .live_run import LiveRun
from .ports import Records, RunRecord
from .record import end_entry, table

TABLE = "states.csv"
FOLDER = "gimap_analysis"


def default_folder(run_folder: str, chosen: str = "") -> Path:
    """Where the records of a run go: the chosen folder, else ``gimap_analysis`` in the run's folder."""
    return Path(chosen) if chosen else Path(run_folder) / FOLDER


class RecordKeeper:
    """Writes the lines of the record as they come. While its folder cannot be written the lines wait, and
    ``problem`` says why; ``move_to`` another folder writes them all."""

    def __init__(self, records: Records, folder: Path | None):
        self._records, self._parent = records, folder
        self._record: RunRecord | None = None
        self._header: dict | None = None
        self._lines: list[dict] = []
        self._finished_table: tuple | None = None
        self.folder: Path | None = None
        """The folder of this record, once it has been made."""
        self.problem = ""

    def start(self, header: dict) -> None:
        self._header = header
        if self._parent is not None:
            self._open()

    @property
    def can_copy(self) -> bool:
        """The record is complete (the run finished or was stopped): a copy can be saved elsewhere."""
        return self._finished_table is not None

    def write(self, entry: dict) -> None:
        self._lines.append(entry)
        if self._record is not None:
            try:
                self._record.write(entry)
            except OSError as error:
                self._close()
                self.problem = str(error)

    def _duplicate(self, folder: Path) -> RecordKeeper:
        copy = RecordKeeper(self._records, folder)
        copy._lines, copy._finished_table = self._lines, self._finished_table
        copy.start(self._header)
        if not copy.problem and copy._finished_table is not None:
            copy._finish_table()
        return copy

    def save_copy(self, folder: Path) -> Path:
        """Save the frozen record without changing the destination of other runs."""
        if self._finished_table is None:
            raise ValueError("The record is still open.")
        copy = self._duplicate(folder)
        if copy.problem or copy.folder is None:
            raise OSError(copy.problem)
        return copy.folder

    def move_to(self, folder: Path) -> str:
        """Switch writers only once the destination has the full prefix. Calls are serialized by Analysis."""
        if not self.problem and self._parent is not None:
            try:
                if self._parent.resolve() == folder.resolve():
                    return ""
            except (OSError, RuntimeError):
                # If an old mount has disappeared, still try the new writer.
                pass
        if self._header is None:
            self._parent = folder
            return ""

        copy = self._duplicate(folder)
        if copy.problem:
            if self.problem or self._parent is None:
                self.problem = copy.problem
            return copy.problem

        if self._record is not None:
            try:
                # The previous file is a partial record, not another completed analysis.
                self._record.write({"type": "relocated"})
            except OSError:
                pass  # The complete prefix is already safe. Never add a false end marker.
            self._close()
        self._parent, self._record, self.folder = folder, copy._record, copy.folder
        self.problem = ""
        return ""

    def finish(self, run: LiveRun) -> None:
        """The last line and the table of the results."""
        if self._header is None:
            return
        self.write(end_entry(run))
        self._finished_table = table(run)
        self._finish_table()

    def _finish_table(self) -> None:
        """A retry after Stop must publish both files without appending another end entry."""
        if self._record is not None and self._finished_table is not None:
            try:
                self._records.write_table(self._record.folder / TABLE, *self._finished_table)
            except OSError as error:
                self.problem = str(error)
        self._close()

    def _open(self) -> None:
        assert self._parent is not None
        self.folder = None
        try:
            self._record = self._records.open(self._parent, self._header)
            for entry in self._lines:
                self._record.write(entry)
        except OSError as error:
            self._close()
            self.problem = str(error)
            return
        self.folder, self.problem = self._record.folder, ""

    def _close(self) -> None:
        record, self._record = self._record, None
        if record is not None:
            try:
                record.close()
            except OSError as error:
                self.problem = str(error)


__all__ = ["FOLDER", "RecordKeeper", "TABLE", "default_folder"]
