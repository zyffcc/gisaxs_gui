"""Series part of the Analyze view model: what a Series map is built with, and its own exports.

``series_built_with`` is taken when a map (or a Batch Export that fills it) starts: the numbers of the
listed frames, the Sum N, the cut of the series and the settings, so that the map still says what it was
built with after the frame on screen, the list or the settings changed. The exports of the map itself, of
its stages and of the peak followed through it are in ``export_model.py``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ..application import SeriesMap, export_series_timeline, settings_record
from ..application.settings_file import settings_changes
from ..application.qmap_gallery import gallery_panels, write_qmap_gallery
from ..application.series_monitor import job_request
from ..application.series_depth import export_series_ratio
from ..application.series_map import export_series_curve, export_series_curves, export_series_trace

VOLATILE = ("software", "software_version", "format", "version", "export")
"""Fields of a settings record that do not change what a map holds."""
PROFILE_VOLATILE = ("source", "updated_at")
"""… and of its instrument profile: when and how it was saved (its geometry does change every q)."""


def settings_key(record: dict) -> dict:
    """A settings record without what does not change a map (two maps built alike compare equal): a measurement of
    αi or ψ from the frame counts only by what it applies (the ψ applied is ``sample_roll_deg``)."""
    key = {name: value for name, value in dict(record or {}).items() if name not in VOLATILE}
    key.pop("sample_roll_measurement", None)
    applied = (key.pop("incidence_measurement", None) or {}).get("applied_deg")
    if applied is not None:  # (none, or one not applied: the same map)
        key["incidence_measurement"] = applied
    if isinstance(key.get("profile"), dict):
        key["profile"] = {name: value for name, value in key["profile"].items() if name not in PROFILE_VOLATILE}
    return key


class SeriesModelMixin:
    """Needs ``_export``, ``_profiles``, ``current_settings`` (with the pin: ``view_model.py``), ``frame_numbers``,
    ``listed_frames``, ``pin_series_cuts``, ``series_cut`` and ``series_cut_text`` (``frames_model.py``)."""

    def series_built_with(self) -> dict:
        """What a series run starting now is built with: ``numbers`` (``frame_numbers``), ``group`` (the Sum N),
        ``cut`` (``series_cut``), ``pinned`` (one cut for every frame), ``cut_shown`` (``series_cut_text``, for the
        interface), ``cut_text`` (the same sentence in English, for the exports), ``settings`` (the settings
        record) and ``listed`` (frames)."""
        template, values = self.series_cut_text()
        return {
            "numbers": self.frame_numbers(), "group": int(self.sum_count), "cut": self.series_cut(),
            "pinned": bool(self.pin_series_cuts),
            "cut_shown": (template, dict(values)), "cut_text": template.format(**values) if template else "",
            "settings": self._series_settings(), "listed": int(self.listed_frames()),
        }

    def _series_settings(self) -> dict:
        """The settings record of a series run started now. The profile as it is stored now: one saved again
        under its name (Geometry ▸ entered by hand) is what the next analysis uses, also before the frame on
        screen is analysed again."""
        record = settings_record(self.current_settings())
        profile = record.get("profile") or {}
        stored = self._profiles.find(profile["name"]) if profile.get("name") and self._profiles is not None else None
        if stored is not None:
            record["profile"] = stored.to_dict()
        return record


    def series_settings_changed(self, built: dict) -> bool:
        """The settings in force are no longer those ``built`` (``series_built_with``) was taken with."""
        before = settings_key((built or {}).get("settings") or {})
        return bool(before) and before != settings_key(self._series_settings())

    def series_settings_changes(self, built: dict) -> list[tuple[str, str]]:
        """What differs (in words, ``settings_changes``) between the settings ``built`` was taken with and those in
        force."""
        before = settings_key((built or {}).get("settings") or {})
        return settings_changes(before, settings_key(self._series_settings())) if before else []

    def write_series_curve(self, series: SeriesMap, row: int, path: Path) -> Path:
        """The curve of one row of the map as a table."""
        return export_series_curve(self._export.writer, series, int(row), Path(path))

    def series_map_requests(self, series: SeriesMap, rows) -> list:
        """The request of each row of ``series`` (its frame, or its group of a Sum N) with the settings in force and
        its q map; ``None`` for a row no longer among the frames to analyse (Options ▸ Frames)."""
        requests, found = self.batch_requests(), []
        for row in rows:
            path, frame_index = series.refs[int(row)]
            index = self.batch_group_index(path, frame_index)
            found.append(None if index is None else replace(job_request(requests[index]), with_map=True))
        return found

    def write_qmap_gallery(self, series: SeriesMap, requests, titles, frames, path: Path, *, cancelled=None,
                           **options):
        """Thread-safe: the q map of each request side by side, with its record (``qmap_gallery``); ``None`` when
        stopped between two frames."""
        if self.figures is None:
            raise ValueError("Figure export is not available in this session.")
        panels = gallery_panels(self.analyze, requests, titles, frames, cancelled=cancelled)
        if panels is None:
            return None
        return write_qmap_gallery(self.figures, self._export.writer, series, panels, Path(path), **options)

    def write_series_curves(self, series: SeriesMap, rows, path: Path) -> Path:
        """The curves of several rows of the map (the frames pinned and the one picked) as one table."""
        return export_series_curves(self._export.writer, series, [int(row) for row in rows], Path(path))

    def write_cell_series(self, path: Path, record: dict) -> Path:
        from ..application.cell_series import write_cell_series

        return write_cell_series(self._export.writer, path, record)

    def export_series_timeline(self, series: SeriesMap, timeline, path: Path, *, stages=None) -> Path:
        """The timeline of the map (χ² to the frame before and to the reference frame) as a table."""
        return export_series_timeline(self._export.writer, series, timeline, Path(path), stages=stages)

    def write_series_trace(self, series: SeriesMap, name: str, values, path: Path, *, what: str, track=None) -> Path:
        """One value per frame (the trace shown under the map) as a table."""
        return export_series_trace(self._export.writer, series, name, values, Path(path), what=what, track=track)

    def write_series_ratio(self, series: SeriesMap, table, path: Path, **options) -> Path:
        """The ratio of the peak areas in two windows, with αi, Λ and the errors, as a table."""
        return export_series_ratio(self._export.writer, series, table, Path(path), **options)


__all__ = ["SeriesModelMixin", "settings_key"]
