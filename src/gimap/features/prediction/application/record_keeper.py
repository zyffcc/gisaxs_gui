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

    def __init__(self, records: Records, folder: Path):
        self._records, self._parent = records, folder
        self._record: RunRecord | None = None
        self._header: dict | None = None
        self._lines: list[dict] = []
        self.folder: Path | None = None
        """The folder of this record, once it has been made."""
        self.problem = ""

    def start(self, header: dict) -> None:
        self._header = header
        self._open()

    def write(self, entry: dict) -> None:
        self._lines.append(entry)
        if self._record is not None:
            try:
                self._record.write(entry)
            except OSError as error:
                self._close()
                self.problem = str(error)

    def move_to(self, folder: Path) -> None:
        """Write the whole record into ``folder`` from here on."""
        self._close()
        self._parent = folder
        if self._header is not None:
            self._open()

    def finish(self, run: LiveRun) -> None:
        """The last line and the table of the results."""
        if self._header is None:
            return
        self.write(end_entry(run))
        if self._record is not None:
            try:
                self._records.write_table(self._record.folder / TABLE, *table(run))
            except OSError as error:
                self.problem = str(error)
        self._close()

    def _open(self) -> None:
        try:
            record = self._records.open(self._parent, self._header)
            for entry in self._lines:
                record.write(entry)
        except OSError as error:
            self.problem = str(error)
            return
        self._record, self.folder, self.problem = record, record.folder, ""

    def _close(self) -> None:
        record, self._record = self._record, None
        if record is not None:
            try:
                record.close()
            except OSError as error:
                self.problem = str(error)


__all__ = ["FOLDER", "RecordKeeper", "TABLE", "default_folder"]
