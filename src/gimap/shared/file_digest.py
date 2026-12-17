"""SHA-256 of the files a result was made from, so a record names its input exactly, not only by its path.

A digest is kept for (resolved path, device, inode, size, modification time): the frames of one source exported
one by one hash the file once, and a file replaced under the same name (a new inode) is hashed again. The change
time is not part of the key, because macOS updates it for Spotlight, Time Machine and extended attributes without
touching the bytes. A file that cannot be read has no digest (``None``); the record then still names it by path."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable, Optional

_CHUNK = 1 << 20
_known: dict[tuple[str, int, int, int, int], str] = {}


def _key(resolved: str, stat: os.stat_result) -> tuple[str, int, int, int, int]:
    return resolved, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def captured_file(path, data: bytes) -> dict:
    """Reference the bytes actually parsed, without reopening a possibly replaced file."""
    path = Path(path).resolve()
    return {"file": path.name, "path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def sha256_of(path: str | Path) -> Optional[str]:
    try:
        resolved = os.path.realpath(os.fspath(path))
        stat = os.stat(resolved)
        key = _key(resolved, stat)
        if key not in _known:
            digest = hashlib.sha256()
            with open(resolved, "rb") as handle:
                for block in iter(lambda: handle.read(_CHUNK), b""):
                    digest.update(block)
            _known[key] = digest.hexdigest()
        return _known[key]
    except OSError:
        return None


def input_digests(paths: Iterable[str | Path]) -> list[dict[str, Optional[str]]]:
    """``[{"file": name, "sha256": hex}, …]`` for every distinct path, in order; ``file`` is the file name, so
    the record can be checked on another computer where the folder is different."""
    seen: list[str] = []
    for path in paths:
        text = os.fspath(path)
        if text and text not in seen:
            seen.append(text)
    return [{"file": Path(text).name, "sha256": sha256_of(text)} for text in seen]


def file_record(path: str | Path) -> dict:
    """``{"file": name, "path": path as given, "bytes": size, "sha256": hex}`` of one input file: the keys of
    ``input_digests`` (``file``, ``sha256``) and of the SEM record (``path``, ``bytes``). ``bytes`` and ``sha256``
    are ``None`` for a file that cannot be read."""
    text = os.fspath(path)
    try:
        size: Optional[int] = os.stat(text).st_size
    except OSError:
        size = None
    return {"file": Path(text).name, "path": text, "bytes": size, "sha256": sha256_of(text)}
