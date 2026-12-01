"""GIMaP's local folder for large files it can make again: import caches, the simulated example run.

``%LOCALAPPDATA%\\GIMaP`` on Windows, ``~/Library/Caches/GIMaP`` on macOS, ``$XDG_CACHE_HOME/gimap``
(``~/.cache/gimap``) elsewhere; with ``GIMAP_HOME`` set, ``<GIMAP_HOME>/cache``. Not the user data folder: on Windows
that is the roaming profile, which on many institute computers is a slow network home with a quota.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def local_data_dir(environ=None, system: str = "", home=None) -> Path:
    """The local folder. ``environ``, ``system`` (``win32``, ``darwin``, ``linux``) and ``home``: this computer's
    unless given."""
    environ = os.environ if environ is None else environ
    system = system or ("win32" if os.name == "nt" else sys.platform)
    home = Path(home) if home is not None else Path.home()
    override = str(environ.get("GIMAP_HOME", "")).strip()
    if override:
        return Path(override).expanduser() / "cache"
    if system == "win32":
        return Path(environ.get("LOCALAPPDATA") or home / "AppData" / "Local") / "GIMaP"
    if system == "darwin":
        return home / "Library" / "Caches" / "GIMaP"
    return Path(environ.get("XDG_CACHE_HOME") or home / ".cache") / "gimap"


__all__ = ["local_data_dir"]
