"""Read the displayed solutions and fingerprint the same bytes, including any linked time windows."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

from ..domain import BAD_MAIN, MAIN_FILE, MAIN_FOLDER, NO_MAIN, ClientResult, client_result

AT_TIME_FILE = "at_time.json"


def read_windows(folder: Path, analysis: dict) -> ClientResult:
    main_file = folder / MAIN_FOLDER / MAIN_FILE
    if not main_file.is_file():
        raise FileNotFoundError(NO_MAIN.format(folder=folder))
    try:
        raw = main_file.read_bytes()
        main = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(BAD_MAIN.format(folder=folder, reason=f"{type(exc).__name__}: {exc}")) from exc
    digest = hashlib.sha256(raw).hexdigest()
    extra, extra_digest = _on_demand(folder, digest)
    result = client_result(folder, main, analysis, extra)
    return replace(result, source_sha256=extra_digest if any(w.on_demand for w in result.windows) else digest)


def _on_demand(folder: Path, digest: str) -> tuple:
    """Only windows linked to the exact main record we just read."""
    try:
        raw = (folder / MAIN_FOLDER / AT_TIME_FILE).read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError):
        return [], ""
    if not isinstance(doc, dict) or doc.get("main_sha256") != digest:
        return [], ""
    windows = doc.get("windows")
    if not isinstance(windows, list):
        return [], ""
    return [w for w in windows if isinstance(w, dict)], hashlib.sha256(raw).hexdigest()
