"""Publish the CSVs, record and optional companions of one manual export together."""

from __future__ import annotations

from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable


def _reserve(folder: Path, names: list[str]) -> list[Path]:
    """Claim the entire set or leave the previous files untouched."""
    reserved = []
    try:
        for name in names:
            target = folder / name
            target.touch(exist_ok=False)
            reserved.append(target)
    except OSError:
        for target in reserved:
            target.unlink(missing_ok=True)
        raise
    return reserved


def save_curve_set(folder: Path, write: Callable[[Path], list[Path]]) -> list[Path]:
    """Stage to learn the actual names (including named regions). Repeated exports keep their own record."""
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".gimap-", dir=folder) as temp:
        files = write(Path(temp))
        names = [path.name for path in files]
        taken = {name.casefold() for name in names}
        if len(taken) != len(names):
            raise ValueError("Two output files have the same name.")
        # A previous automatic report may have been saved without its curves.
        # Keep a later manual reduction separate even when no file names overlap.
        reserved = taken | {"report.json", "report.html", "peaks.csv"}
        separate = any(item.name.casefold() in reserved for item in folder.iterdir())
        if not separate:
            try:
                targets = _reserve(folder, names)
            except FileExistsError:
                separate = True
        if separate:
            for number in count(2):
                new = folder / f"curves_{number}"
                try:
                    new.mkdir()
                except FileExistsError:
                    continue
                break
            targets = [new / name for name in names]
        try:
            for source, target in zip(files, targets):
                source.replace(target)
        except OSError:
            for path in targets:
                path.unlink(missing_ok=True)
            if separate:
                new.rmdir()
            raise
        return targets
