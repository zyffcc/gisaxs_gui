"""Identify the checkout or the source revision stamped into a distribution."""

from __future__ import annotations

import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def source_commit() -> str | None:
    folder = Path(__file__).resolve().parent
    stamp = json.loads((folder / "revision.json").read_text(encoding="utf-8"))["commit"]
    if re.fullmatch(r"[0-9a-f]{40,64}", stamp or ""):
        return stamp
    root = folder.parents[2]
    if (root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
                stderr=subprocess.DEVNULL, text=True, timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return None


@lru_cache(maxsize=1)
def local_changes() -> bool:
    """Whether the code of a git checkout differs from its commit (files under ``src/``, ``tools/`` or ``main.py``
    changed or added): a record then says so beside the commit, which alone would name code it does not hold. A
    distribution stamped with its commit, or a checkout git cannot read: ``False``."""
    folder = Path(__file__).resolve().parent
    stamp = json.loads((folder / "revision.json").read_text(encoding="utf-8"))["commit"]
    root = folder.parents[2]
    if re.fullmatch(r"[0-9a-f]{40,64}", stamp or "") or not (root / ".git").exists():
        return False
    try:
        changed = subprocess.check_output(
            # --no-optional-locks: only reads; a plain status may rewrite the index while someone works in the checkout
            ["git", "-C", str(root), "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal", "--",
             "src", "tools", "main.py"],
            stderr=subprocess.DEVNULL, text=True, timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(changed.strip())


def source_changes() -> dict:
    """``{"local_changes": True}`` beside the commit of a record when the code is not that commit's (``local_changes``),
    else nothing."""
    return {"local_changes": True} if local_changes() else {}
