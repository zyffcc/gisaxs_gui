"""The digest cache of ``shared.file_digest`` follows the file, not only its name, size and time."""

from __future__ import annotations

import hashlib
import os

from src.gimap.shared import file_digest
from src.gimap.shared.file_digest import input_digests, sha256_of


def test_a_file_replaced_under_the_same_name_size_and_time_is_hashed_again(tmp_path):
    frame = tmp_path / "frame_0001.tif"
    frame.write_bytes(b"A" * 64)
    stamp = os.stat(frame).st_mtime_ns
    first = sha256_of(frame)
    assert first == hashlib.sha256(b"A" * 64).hexdigest()

    replacement = tmp_path / "incoming.tif"
    replacement.write_bytes(b"B" * 64)
    os.utime(replacement, ns=(stamp, stamp))
    os.replace(replacement, frame)
    assert os.stat(frame).st_size == 64 and os.stat(frame).st_mtime_ns == stamp

    assert sha256_of(frame) == hashlib.sha256(b"B" * 64).hexdigest()
    assert input_digests([frame])[0]["sha256"] == hashlib.sha256(b"B" * 64).hexdigest()


def test_an_unchanged_file_is_read_once_even_when_its_metadata_change_time_moves(tmp_path, monkeypatch):
    frame = tmp_path / "frame_0002.tif"
    frame.write_bytes(b"C" * 32)
    assert sha256_of(frame) == hashlib.sha256(b"C" * 32).hexdigest()

    os.chmod(frame, 0o644)  # changes st_ctime only, as Spotlight or an extended attribute would
    opened: list[str] = []
    real_open = open

    def counting_open(path, *args, **kwargs):
        opened.append(os.fspath(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(file_digest, "open", counting_open, raising=False)
    assert sha256_of(frame) == hashlib.sha256(b"C" * 32).hexdigest()
    assert opened == []


def test_an_unreadable_file_has_no_digest(tmp_path):
    assert sha256_of(tmp_path / "missing.tif") is None
