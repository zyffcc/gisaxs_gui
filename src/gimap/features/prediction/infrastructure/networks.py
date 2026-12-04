"""The trained networks: shipped ones (``domain/spray/data``) and those the user installed (``networks`` in the user
data folder). A network is a ``.npz`` with a ``.json`` record of the same name that states its SHA-256; a file that
does not match its record, or is for another model or other cells, is not used, and the reason is kept.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from src.gimap.shared.file_digest import sha256_of

from ..application.messages import (NETWORK_MISSING, NETWORK_NO_FOLDER, NETWORK_OTHER, NETWORK_RECORD, UNUSABLE)
from ..application.models import NetworkInfo
from ..domain.spray.grid import default_grid
from ..domain.spray.network import Network, check

SHIPPED = Path(__file__).resolve().parents[1] / "domain" / "spray" / "data"
FOLDER = "networks"


class NetworkFileError(ValueError):
    """A file that is not a network this GIMaP can use."""


def load_network(path: str | Path) -> Network:
    """The network of a file, its record and its fit to this GIMaP's model checked."""
    path = Path(path)
    record_path = path.with_suffix(".json")
    if not path.is_file():
        raise NetworkFileError(NETWORK_MISSING.format(file=path.name))
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise NetworkFileError(NETWORK_RECORD.format(file=path.name, record=record_path.name)) from error
    digest = sha256_of(path)
    if not isinstance(record, dict) or str(record.get("sha256", "")).lower() != digest:
        raise NetworkFileError(NETWORK_OTHER.format(file=path.name, record=record_path.name))
    try:
        with np.load(path, allow_pickle=False) as data:
            config = json.loads(str(data["config"]))
            weights = {name[2:]: np.asarray(data[name], np.float32) for name in data.files if name.startswith("w/")}
            mean_model, mean_bare = (np.asarray(data[name], np.float32) for name in ("mean_model", "mean_bare"))
        check(config, mean_model.shape, default_grid())
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise NetworkFileError(UNUSABLE.format(file=path.name, reason=error)) from error
    return Network(weights, mean_model, mean_bare, config, path.stem, digest or "")


@lru_cache(maxsize=2)
def _kept(path: str, _size: int, _time: int) -> Network:
    return load_network(path)


def kept_network(path: str | Path) -> Network:
    """The same, kept in this process while the file is unchanged."""
    stat = Path(path).stat()
    return _kept(str(path), stat.st_size, stat.st_mtime_ns)


def describe(network: Network, path: Path) -> NetworkInfo:
    return NetworkInfo(network.name, str(path), network.sha256, network.substrate, network.energy_kev, network.angles)


class NetworkLibrary:
    """Finds the network of a substrate; ``folder``: the user's networks (``None``: none)."""

    def __init__(self, folder: Path | None, shipped: Path = SHIPPED):
        self._places = [place for place in (folder, shipped) if place is not None]
        self.folder = folder
        self._known: dict[tuple[str, int, int], NetworkInfo | str] = {}

    def find(self, substrate: str) -> tuple[NetworkInfo | None, str]:
        """(the network of ``substrate``, "") or (None, why the ones found cannot be used: "" when there is none).
        The user's networks come before the shipped ones, the newest file first."""
        problem = ""
        for place in self._places:
            files = sorted(place.glob("*.npz"), key=lambda path: path.stat().st_mtime, reverse=True) if place.is_dir() else []
            for path in files:
                info = self._describe(path)
                if isinstance(info, str):
                    problem = problem or info
                elif info.substrate == substrate:
                    return info, ""
        return None, problem

    def _describe(self, path: Path) -> NetworkInfo | str:
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._known:
            try:
                self._known[key] = describe(load_network(path), path)
            except NetworkFileError as error:
                self._known[key] = str(error)
        return self._known[key]

    def install(self, path: str | Path) -> NetworkInfo:
        """Copy a network and its record into the user's networks, after checking them."""
        if self.folder is None:
            raise NetworkFileError(NETWORK_NO_FOLDER)
        source = Path(path)
        info = describe(load_network(source), source)
        self.folder.mkdir(parents=True, exist_ok=True)
        target = self.folder / source.name
        if target.resolve() != source.resolve():
            shutil.copy2(source.with_suffix(".json"), target.with_suffix(".json"))
            shutil.copy2(source, target)
        return replace(info, path=str(target))


__all__ = ["NetworkFileError", "NetworkLibrary", "SHIPPED", "describe", "kept_network", "load_network"]
