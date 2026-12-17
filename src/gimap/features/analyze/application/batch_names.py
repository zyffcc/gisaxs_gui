"""Output names of a batch whose sources share a name: only those get a suffix.

Two sources of a batch whose files would be named alike (``ports.source_stem``, case and Unicode form aside, or a
frame of a multi-frame source named like a file of its own, ``scan`` → ``scan_frame0001``) would write over each
other. Each of them gets a suffix after its source name: the shortest run of parent folder names that tells them
apart (``_<folder>``, ``_<parent>_<folder>``), and a number when the folders do not (``_2``) — as
``tools/gimap_agent.py`` names frames of the same name from different folders. Every other source keeps its name.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from .ports import source_name, source_stem

_GENERATED = re.compile(r"_(?:frame|sum)[0-9]+(?:_sum[0-9]+)?$")
_UNSAFE = re.compile(r"[^\w.-]+")


def _key(stem: str) -> str:
    return unicodedata.normalize("NFC", stem).casefold()


def _folder_label(path: Path, depth: int) -> str:
    parts = [_UNSAFE.sub("-", part).strip("-") for part in path.parent.parts[-depth:]]
    return "_".join(part for part in parts if part)


def _tell_apart(members: list[Path]) -> dict[Path, str]:
    deepest = max(len(path.parent.parts) for path in members)
    for depth in range(1, deepest + 1):
        labels = {path: _folder_label(path, depth) for path in members}
        if all(labels.values()) and len(set(map(_key, labels.values()))) == len(members):
            return {path: "_" + label for path, label in labels.items()}
    # The folders do not tell them apart (one folder, ``a.tif`` and ``a.cbf``): a number, in list order.
    return {path: f"_{number}" for number, path in enumerate(members, 1)}


def source_suffixes(paths, describe) -> dict[Path, str]:
    """``{source: suffix}`` for the sources of ``paths`` whose output names would be the same; ``{}`` when none."""
    groups: dict[str, list[Path]] = {}
    stems = {}
    for path in dict.fromkeys(Path(item) for item in paths):
        stems[path] = _key(source_stem(path, describe(path)))
        groups.setdefault(stems[path], []).append(path)
    for path, stem in stems.items():  # ``scan_frame0001.tif`` beside the frames of ``scan``: one name
        generated = _GENERATED.search(stem)
        if generated and stem[:generated.start()] in groups and path not in groups[stem[:generated.start()]]:
            groups[stem[:generated.start()]].append(path)
            groups[stem] = [member for member in groups[stem] if member != path]
    suffixes: dict[Path, str] = {}
    for members in groups.values():
        if len(members) > 1:
            suffixes.update(_tell_apart(members))
    return suffixes


def with_suffix(name: str, path, source, suffix: str, *, stem: bool = True) -> str:
    """``name`` with ``suffix`` after the part that names its source (``source``: what ``FrameSource.describe``
    or the frame's metadata says of ``path``). A file stem (``stem``) takes it as it is (``scan_2_left``); a label
    in tables and titles in brackets (``scan_2.tif (left)``, ``scan.nxs (left) frame 4 of 12``)."""
    if not suffix:
        return name
    head = source_stem(path, source) if stem else source_name(path, source)
    added = suffix if stem else f" ({suffix[1:]})"
    return head + added + name[len(head):] if name.startswith(head) else name + added


__all__ = ["source_suffixes", "with_suffix"]
