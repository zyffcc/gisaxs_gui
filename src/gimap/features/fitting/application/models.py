"""Requests and results of the Fitting file use cases (curves, fit results, in-situ series)."""

from __future__ import annotations

from dataclasses import dataclass
import base64
import json
from pathlib import Path
from typing import Generic, Literal, Optional, TypeVar

import numpy as np

from .errors import FileOperationError
from .curve_sources import ColumnMapping
from ..domain import CurveData


T = TypeVar("T")


@dataclass(frozen=True)
class OperationResult(Generic[T]):
    value: T | None = None
    error: FileOperationError | None = None

    def __post_init__(self) -> None:
        if (self.value is None) == (self.error is None):
            raise ValueError("OperationResult must contain exactly one of value or error")

    @property
    def succeeded(self) -> bool:
        return self.error is None


InSituSourceKind = Literal["curve"]
_INSITU_FRAME_MARKER = "::gimap-frame="
_CURVE_COLUMN_MARKER = "::gimap-curve="
CURVE_SUFFIXES = (".dat", ".txt", ".csv", ".h5")
"""1D curve files an in-situ series can fit (Analyze writes ``*_fit_input.dat``); ``.csv``: columns chosen by the names
of the header (``infrastructure/adapters/curve_columns.py``); ``.h5``: NXcanSAS curves (``shared.nxcansas``; an HDF5
file of detector frames is not one: ``series_frames.is_curve_file``)."""
UNSUPPORTED_CURVE = ("Fitting reads .dat, .txt and .csv curves (q, I, σ) and NXcanSAS .h5 files. For a cut from "
                     "Analyze, use Send to Fitting or open its _fit_input.dat file.")
"""Why a file of another kind is not opened as a curve. One fixed sentence — the page names the file and says it in
the interface language."""
COLUMNS_TO_CHOOSE = ("The header of this table does not say which columns are q, I and σ: choose them.")
"""A CSV whose header does not name one q, one I and at most one σ (or has no header and more than three columns):
the page shows the table and asks for the columns (``curve_columns``)."""
CURVE_NOT_FOUND = "Curve file was not found: {path}"
"""A curve that is not there (any more) when it is read. A form: the page says it in the interface language,
the path as it is."""
DEFAULT_CURVE_PATTERN = "*_fit_input.dat"


@dataclass(frozen=True)
class DiscoverInSituFramesRequest:
    """A folder of curve files (``pattern``, optionally below child folders)."""

    root: Path
    pattern: str = DEFAULT_CURVE_PATTERN
    recursive: bool = False


@dataclass(frozen=True)
class InSituSourceFrame:
    """One curve of an in-situ series, with a JSON-safe token."""

    path: Path
    frame_index: int = 0
    source_kind: InSituSourceKind = "curve"
    columns: ColumnMapping | None = None

    def __post_init__(self) -> None:
        if type(self.frame_index) is not int or self.frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        if self.columns is not None and not isinstance(self.columns, ColumnMapping):
            raise ValueError("Invalid curve column mapping.")

    @property
    def token(self) -> str:
        path = str(self.path)
        if self.columns is not None:
            record = {"version": 1, "frame_index": self.frame_index, "columns": self.columns.to_dict()}
            payload = json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            return path + _CURVE_COLUMN_MARKER + base64.urlsafe_b64encode(payload).decode("ascii")
        if self.frame_index == 0:
            return path
        return f"{path}{_INSITU_FRAME_MARKER}{self.frame_index}"

    @property
    def display_name(self) -> str:
        if self.columns is not None:
            return f"{self.path.name} · {self.columns.intensity_name} (column {self.columns.intensity + 1})"
        return self.path.name

    @classmethod
    def from_token(cls, token: str) -> "InSituSourceFrame":
        path_text, marker, payload = str(token).rpartition(_CURVE_COLUMN_MARKER)
        if marker:
            try:
                record = json.loads(base64.b64decode(payload.encode("ascii"), altchars=b"-_", validate=True))
                if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] != 1:
                    raise ValueError("Unsupported curve source token version.")
                return cls(Path(path_text), frame_index=record.get("frame_index", 0),
                           columns=ColumnMapping.from_dict(record["columns"]))
            except (ValueError, KeyError, TypeError, UnicodeError) as exc:
                raise ValueError("Invalid curve source token.") from exc
        path_text, marker, frame_text = str(token).rpartition(_INSITU_FRAME_MARKER)
        if not marker:
            return cls(path=Path(token))
        return cls(path=Path(path_text), frame_index=int(frame_text))


@dataclass(frozen=True)
class LoadCurveRequest:
    path: Path
    q_source_unit: str = "angstrom"
    keep_missing_sigma: bool = False
    """Keep measured intensities available for the manual fit's alternative weighting choices."""


@dataclass(frozen=True)
class ExportFitResultRequest:
    path: Path
    q: np.ndarray
    intensity: np.ndarray
    header_lines: tuple[str, ...] = ()
    x_column_name: str = "q (nm^-1)"
    y_column_name: str = "Intensity (a.u.)"


@dataclass(frozen=True)
class ExportedFitResult:
    path: Path
    row_count: int
    delimiter: str


@dataclass(frozen=True)
class FigureSeries:
    """One plotted layer of a curve figure: markers (``scatter``) or a ``line``."""

    label: str
    x: np.ndarray
    y: np.ndarray
    color: str
    style: Literal["scatter", "line"] = "scatter"
    error: Optional[np.ndarray] = None
    """σ of the points: drawn as error bars (a ``scatter``)."""
    marker: str = "o"
    dashed: bool = False


@dataclass(frozen=True)
class ExportCurveFigureRequest:
    """A publication figure of the curve plot; the format follows the path suffix."""

    path: Path
    series: tuple[FigureSeries, ...]
    x_label: str
    y_label: str
    x_scale: Literal["linear", "log", "symlog"] = "linear"
    log_y: bool = False
    residuals: tuple[FigureSeries, ...] = ()
    """A panel of residuals under the curve, on the same x (empty: none)."""
    residual_label: str = ""
    band: Optional[tuple] = None
    """The fitting range (x from, to), shaded."""
    caption: str = ""


CurveOperationResult = OperationResult[CurveData]
ExportOperationResult = OperationResult[ExportedFitResult]
FigureOperationResult = OperationResult[Path]
