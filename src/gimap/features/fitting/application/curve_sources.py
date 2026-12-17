"""Explicit table-column selections and their portable, scientific source records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Literal

from src.gimap.shared.curve_roles import column_kind


TableLayout = Literal["single", "shared_q"]

POSITIONAL_COLUMNS = 3
"""A table without a header, or with names that say nothing, is read by place (q, I, σ) up to this many columns."""


@dataclass(frozen=True)
class ColumnMapping:
    """Zero-based columns of one curve; names/width guard saved selections against table changes."""

    q: int
    intensity: int
    sigma: int | None = None
    column_names: tuple[str, ...] = ()
    column_count: int | None = None
    dq: int | None = None

    def __post_init__(self) -> None:
        indexes = (self.q, self.intensity) + (() if self.sigma is None else (self.sigma,))
        if any(type(index) is not int or index < 0 for index in indexes):
            raise ValueError("Curve column indexes must be non-negative integers.")
        if len(set(indexes)) != len(indexes):
            raise ValueError("q, intensity and sigma must use different columns.")
        if self.dq is not None:
            if type(self.dq) is not int or self.dq < 0:
                raise ValueError("Curve column indexes must be non-negative integers.")
            if self.dq in indexes:
                raise ValueError("A resolution column cannot be used as q, intensity or sigma.")
            indexes += (self.dq,)
        if self.column_count is not None:
            if type(self.column_count) is not int or self.column_count <= max(indexes):
                raise ValueError("A selected curve column is missing from the table.")
        if not isinstance(self.column_names, tuple) or any(not isinstance(name, str) for name in self.column_names):
            raise ValueError("Curve column names must be a tuple of strings.")
        if self.column_names and len(self.column_names) <= max(indexes):
            raise ValueError("A selected curve column has no column name.")
        if self.column_names and self.column_count is not None and len(self.column_names) != self.column_count:
            raise ValueError("Curve column names do not match the table width.")

    def to_dict(self) -> dict:
        return {"q": self.q, "intensity": self.intensity, "sigma": self.sigma,
                "column_names": list(self.column_names), "column_count": self.column_count,
                **({"dq": self.dq} if self.dq is not None else {})}

    @classmethod
    def from_dict(cls, value: dict) -> "ColumnMapping":
        if not isinstance(value, dict) or set(value) - {"q", "intensity", "sigma", "column_names", "column_count", "dq"}:
            raise ValueError("Invalid curve column mapping.")
        names = value.get("column_names", ())
        if not isinstance(names, (list, tuple)):
            raise ValueError("Invalid curve column names.")
        try:
            return cls(value["q"], value["intensity"], value.get("sigma"), tuple(names), value.get("column_count"),
                       value.get("dq"))
        except KeyError as exc:
            raise ValueError("Invalid curve column mapping.") from exc

    @property
    def intensity_name(self) -> str:
        return self.column_names[self.intensity] if self.column_names else f"Column {self.intensity + 1}"


@dataclass(frozen=True)
class CurveTablePreview:
    """Only the header and first ten data rows are shown; no scientific array is modified."""

    path: Path
    column_names: tuple[str, ...]
    sample_rows: tuple[tuple[str, ...], ...]
    column_count: int
    suggested_layout: Literal["single", "shared_q", "ambiguous"]
    analyze_export: bool = False
    unit: str | None = None
    has_header: bool = False
    uncertainty_columns: tuple[int, ...] = ()
    intensity_columns: tuple[int, ...] = ()
    curve_titles: tuple[str, ...] = ()
    """An NXcanSAS file: the title of each of its curves (one SASdata group each); the rows are of the first."""
    resolution_columns: tuple[int, ...] = ()
    q_columns: tuple[int, ...] = ()
    curve_roles: tuple[str, ...] = ()
    """An NXcanSAS file: what each curve is, ``data`` or ``model`` (empty: not said; a file of GIMaP's fits says it)."""

    curve_units: tuple[str | None, ...] = ()
    """Recognized Q units in SASdata group order, before conversion. None requires an explicit choice."""

    cut_kind: str | None = None
    """Explicit horizontal or vertical cut in an Analyze fitting input, independent of the file name."""

    @property
    def imported_units(self) -> tuple[str | None, ...]:
        if self.curve_units:
            return tuple(self.curve_units[i] for i in self.measured_curves)
        return (self.unit,)

    @property
    def measured_curves(self) -> tuple[int, ...]:
        """The places of the measured curves of an NXcanSAS file: all of them, unless the file says which are models
        (then those are left out: a file of fits holds the points fitted and the model of each)."""
        roles = self.curve_roles if len(self.curve_roles) == len(self.curve_titles) else ()
        if "model" not in roles:
            return tuple(range(len(self.curve_titles)))
        return tuple(index for index, role in enumerate(roles) if role != "model")

    @property
    def named_single(self) -> bool:
        return (self.has_header and not self.curve_titles and len(self.q_columns) == 1
                and len(self.intensity_columns) == 1 and len(self.uncertainty_columns) <= 1
                and len(self.resolution_columns) <= 1)

    @property
    def allow_shared_q(self) -> bool:
        return (self.column_count >= 3 and not self.analyze_export and not self.uncertainty_columns
                and not self.curve_titles and not self.resolution_columns)


def sources_from_table(preview: CurveTablePreview, layout: TableLayout):
    """Confirm legacy q/I/sigma, or independently select every I column sharing the first q column.

    An ambiguous table is never interpreted as multiple curves without this explicit layout choice.
    Analyze's pixel-count/error columns are protected even when the user requests a shared-q layout.
    An NXcanSAS file gives each of its measured curves (``CurveTablePreview.measured_curves``), whatever the layout.
    """
    from .models import InSituSourceFrame

    if layout not in ("single", "shared_q"):
        raise ValueError("Unknown curve table layout.")
    if preview.curve_titles:  # NXcanSAS: every measured curve of the file, by its place in it (no columns to choose)
        return tuple(InSituSourceFrame(preview.path, frame_index=index) for index in preview.measured_curves)
    if preview.column_count < 2:
        raise ValueError("A curve table needs at least two columns.")
    if layout == "shared_q" and not preview.allow_shared_q:
        if preview.analyze_export:
            raise ValueError("GIMaP Analyze exports contain one curve; sigma and pixels are not intensity columns.")
        if preview.uncertainty_columns:
            raise ValueError("Named uncertainty columns cannot be imported as separate intensities.")
        raise ValueError("Shared-q tables need at least three columns.")
    names = preview.column_names if preview.has_header else ()
    columns = range(1, preview.column_count) if layout == "shared_q" else (1,)
    sigma = 2 if layout == "single" and preview.column_count >= 3 else None
    q, dq = 0, None
    if layout == "single" and preview.named_single and not unnamed_roles(preview):  # else by place, as shown
        q = preview.q_columns[0]
        columns = preview.intensity_columns
        sigma = preview.uncertainty_columns[0] if preview.uncertainty_columns else None
    if preview.resolution_columns:
        if len(preview.resolution_columns) != 1:
            raise ValueError("Each curve must have one resolution column.")
        dq = preview.resolution_columns[0]
        if preview.q_columns:
            q = preview.q_columns[0]
        sigma = preview.uncertainty_columns[0] if preview.uncertainty_columns else None
        if len(preview.intensity_columns) == 1:
            columns = preview.intensity_columns
    sources = tuple(InSituSourceFrame(preview.path, columns=ColumnMapping(
        q, index, sigma, names, preview.column_count, dq)) for index in columns)
    for source in sources:
        validate_columns(preview, source.columns)
    return sources


def validate_columns(preview: CurveTablePreview, columns: ColumnMapping) -> None:
    """Check a persisted mapping against a fresh table inspection; never silently remap columns."""
    if columns.column_count is not None and columns.column_count != preview.column_count:
        raise ValueError("The table column count changed; import it again to confirm the selected columns.")
    if columns.column_names and (not preview.has_header or columns.column_names != preview.column_names):
        raise ValueError("The table column names changed; import it again to confirm the selected columns.")
    if columns.column_count is not None and bool(columns.column_names) != preview.has_header:
        raise ValueError("The table column header changed; import it again to confirm the selected columns.")
    selected = (columns.q, columns.intensity) + (() if columns.sigma is None else (columns.sigma,))
    if max(selected) >= preview.column_count:
        raise ValueError("A selected curve column is missing from the table.")
    if columns.dq is not None and columns.dq >= preview.column_count:
        raise ValueError("A selected curve column is missing from the table.")
    if set(selected).intersection(preview.resolution_columns):
        raise ValueError("A resolution column cannot be used as q, intensity or sigma.")
    if preview.analyze_export and selected != (0, 1, 2):
        raise ValueError("GIMaP Analyze exports contain one curve; sigma and pixels are not intensity columns.")
    if columns.intensity in preview.uncertainty_columns:
        raise ValueError("Named uncertainty columns cannot be imported as separate intensities.")
    if columns.sigma is not None:
        if preview.uncertainty_columns and columns.sigma not in preview.uncertainty_columns:
            raise ValueError("Single-curve import requires q, I and optional sigma in that order; "
                             "the named uncertainty column is elsewhere.")
        if columns.sigma in preview.intensity_columns:
            raise ValueError("An intensity column cannot be used as sigma. Choose Shared q or correct the column names.")


def _number(text) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return float(str(text).replace(",", "."))


def sigma_plausible(preview: CurveTablePreview) -> bool:
    """The third column of the first rows can be σ of the second: never negative, not larger than I in most rows."""
    larger = counted = 0
    for row in preview.sample_rows:
        try:
            intensity, sigma = _number(row[1]), _number(row[2])
        except (IndexError, ValueError):
            continue
        if sigma < 0:
            return False
        if intensity > 0 and sigma == sigma:
            counted += 1
            larger += sigma > intensity
    return 2 * larger <= counted


def unnamed_roles(preview: CurveTablePreview) -> bool:
    """A header of which a column read by place (the first three: q, I, σ) has a name that says nothing."""
    if not preview.has_header or preview.curve_titles:
        return False
    return "unknown" in [column_kind(name) for name in preview.column_names[:POSITIONAL_COLUMNS]]


def by_position(preview: CurveTablePreview) -> bool:
    """A header whose names do not say every role is read by place, q, I [, σ], like a file without one: at most
    three columns, the names it knows in their places (q first, I second, σ third), a third column that can be σ
    (``sigma_plausible``). Otherwise the columns are to be chosen (``infrastructure/adapters/curve_columns.py``)."""
    if not unnamed_roles(preview) or preview.column_count > POSITIONAL_COLUMNS:
        return False
    kinds = [column_kind(name) for name in preview.column_names]
    if any(kind not in ("unknown", place) for kind, place in zip(kinds, ("q", "intensity", "sigma"))):
        return False
    return preview.column_count < 3 or sigma_plausible(preview)


def source_record(token, *, verified_sha256=None) -> dict:
    """The physical file and explicit column selection, suitable for a JSON provenance record."""
    from .models import InSituSourceFrame

    from src.gimap.shared.file_digest import sha256_of

    source = InSituSourceFrame.from_token(str(token))
    digest = verified_sha256 if verified_sha256 is not None else sha256_of(source.path)
    return {"path": str(source.path.absolute()), "file": source.path.name, "sha256": digest,
            "frame_index": source.frame_index, "source_kind": source.source_kind,
            "columns": None if source.columns is None else source.columns.to_dict()}


def _curve_file(source) -> bool:
    from .series_frames import is_frame

    return not is_frame(source.token)


def source_stem(token) -> str:
    """A portable output basename; display labels and encoded source tokens are never paths."""
    from .models import InSituSourceFrame

    source = InSituSourceFrame.from_token(str(token))
    if source.columns is None:  # a further curve of an NXcanSAS file: _curveN, as its curves are counted
        return source.path.stem + (f"_curve{source.frame_index + 1}" if source.frame_index and _curve_file(source) else "")
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", source.path.stem).rstrip(" .") or "curve"
    return f"{stem}_I{source.columns.intensity + 1}"
