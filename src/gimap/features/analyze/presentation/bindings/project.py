"""The Analyze part of a GIMaP project: the frames listed, the one on screen, the whole set-up
(``settings_record``: mode, geometry, αi, masks, corrections, cuts), the phases of the Phases window with its overlay
settings (``saved_phase``: a CIF by path or ``library:<key>`` and its SHA-256, or a cell typed in) and the Series
map, to reopen a sample as it was left — also after a crash, from the autosave.

**The Series map** (``series_map_state``): every row as the map stacks it (x and intensity, its x label, the row's
name with the facts of its frame, the frame it is of) and what it was built from (the curve, the frame range, every
n-th). A map built online while watching, by Build Map or by a Batch Export comes back as it was, without reducing a
frame again; the settings it was built with are those of the project. The arrays are written as base64 of their
float64 bytes (little-endian), compressed with zlib: the values come back exactly. Each row is encoded once and kept
(the work is digested every second or two for unsaved changes); a map of more than ``MOST_KEPT`` values is not kept
(the note says to build it again).
"""

from __future__ import annotations

import base64
import binascii
import zlib
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np

from src.gimap.app.presentation.i18n import tr, trf

from ...application import RowLabel, settings_from_record, settings_record
from ...application.indexing import IndexingSettings, phase_from_saved, saved_phase
from ...application.series_drift import specular_rows, yoneda_drift
from ...application.series_frame_incidence import incidence_offsets
from ...application.series_reproduction import spool_recipe
from ..series_texts import offsets_text
from ..texts import message_text


MOST_KEPT = 4_000_000
"""Values (the x and intensity of every row) a project keeps of a Series map; a larger one is built again."""
MAP_NOT_KEPT = "The Series map ({rows} frames) was too large to keep in the project: Build Map again."
MAP_UNREADABLE = "The Series map of the project could not be read: Build Map again."
PHASE_MISSING = "The CIF of the phase {name} is no longer there: {path}"
PHASE_CHANGED = "The CIF of the phase {name} ({file}) changed since the project was saved: its cell is read again"
PHASE_UNREADABLE = "The phase {name} of the project could not be read: {reason}"
RECIPES_NOT_KEPT = ("The Series map was restored. Its reduction records exceeded the project size limit. "
                    "Build Map again to reproduce it.")
_FACTS = ("name", "source", "frame_index", "frame_count", "summed", "timestamp", "exposure_s", "frame_time_s",
          "frame_period_s", "file_time", "incidence_deg", "header_checks", "yoneda", "held_rows", "specular",
          "incidence_estimate")


def _encoded(values) -> dict:
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    return {"shape": list(array.shape), "f8": base64.b64encode(zlib.compress(array.tobytes(), 1)).decode("ascii")}


def _decoded(data: dict) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(str(data["f8"]).encode("ascii")))
    return np.frombuffer(raw, dtype="<f8").reshape([int(size) for size in data["shape"]]).astype(float)


def _row_record(row, keep_recipes: bool) -> dict:
    x, intensity, x_label, label, ref = row
    facts = {key: getattr(label, key) for key in _FACTS if isinstance(label, RowLabel)}
    record = {"x": _encoded(x), "y": _encoded(intensity), "x_label": str(x_label), "label": str(label), "facts": facts,
              "ref": [str(ref[0]), int(ref[1])]}
    if keep_recipes and getattr(label, "recipe_path", None):
        record["reduction_record"] = Path(label.recipe_path).read_text(encoding="utf-8")
    return record


def _row_from(record: dict) -> tuple:
    label = RowLabel(str(record.get("label") or ""), **{key: value for key, value in (record.get("facts") or {}).items()
                                                        if key in _FACTS})
    path, index = record["ref"]
    return _decoded(record["x"]), _decoded(record["y"]), str(record.get("x_label") or ""), label, (Path(path), int(index))


def _restored_path(path):
    """Match the detector reader's resolved names, including paths through linked folders."""
    try:
        return str(Path(path).resolve(strict=True))
    except (OSError, RuntimeError):
        return None


class ProjectMixin:
    """Needs ``view_model``, ``file_list``, ``add_paths``, ``clear_files``, ``run_analysis`` and the Series map's
    state (``_series_map``, ``_series_rows``, ``_series_key``, ``_series_built``, ``_show_series_map``)."""

    def project_state(self) -> dict:
        state = self.view_model.state
        out = {
            "files": [str(path) for path in state.files],
            "current": int(self.file_list.currentRow()),
            "frame": int(getattr(state, "frame_index", 0) or 0),
            "import_selections": self.view_model.export_import_selections(),
            "settings": settings_record(self.view_model.current_settings()),
            "incidence_from_names": bool(state.incidence_from_names),
            "phases": [saved_phase(spec) for spec in self.indexing.phases],
            "indexing": asdict(self.indexing.settings),
        }
        # A project carries a calibration for its own frames, not a match rule for future experiments.
        profile = out["settings"].get("profile")
        if profile is not None:
            profile["manual_only"] = True
        series = self.series_map_state()
        if series is not None:
            out["series_map"] = series
        return out

    def series_map_state(self):
        """The Series map shown (module docstring), or ``None`` when there is none."""
        rows = list(getattr(self, "_series_rows", ()) or ()) if getattr(self, "_series_map", None) is not None else []
        if len(rows) < 2:
            return None
        values = sum(np.size(row[0]) + np.size(row[1]) for row in rows)
        if values > MOST_KEPT:
            return {"kept": False, "frames": len(rows)}
        # Prioritise the plotted values within the existing float64 storage budget.
        recipe_bytes = sum(getattr(row[3], "recipe_size", 0) for row in rows)
        keep_recipes = recipe_bytes <= 8 * (MOST_KEPT - values)
        cache, kept = getattr(self, "_series_memory", {}), {}
        records = []
        for row in rows:
            entry = cache.get(id(row))
            if entry is None or entry[0] is not row or entry[2] != keep_recipes:
                entry = (row, _row_record(row, keep_recipes), keep_recipes)
            kept[id(row)] = entry
            records.append(entry[1])
        self._series_memory = kept  # (each row encoded once: the work is digested every second or two)
        built = getattr(self, "_series_built", {}) or {}
        return {"key": str(self._series_key), "title": str(getattr(self, "_series_curve_title", "") or ""),
                "view": str(getattr(self, "_series_view", "both")), "row": int(getattr(self, "_series_row", 0)),
                "first": int(built.get("first") or 1), "last": int(built.get("last") or 0),
                "every": int(built.get("every") or 1), "kind": built.get("kind"), "rows": records,
                "preview": built.get("preview") if isinstance(built.get("preview"), dict) else None,
                "reduction_records_too_large": not keep_recipes or bool(built.get("reduction_records_too_large"))}

    def restore_series_map(self, data) -> list[str]:
        """The Series map of a project (``series_map_state``) shown again; returns notes (too large, unreadable)."""
        if not isinstance(data, dict):
            return []
        if data.get("kept") is False:
            return [trf(MAP_NOT_KEPT, rows=int(data.get("frames") or 0))]
        try:
            rows = [_row_from(record) for record in data["rows"]]
            key = str(data["key"])
        except (KeyError, ValueError, TypeError, zlib.error, binascii.Error):
            return [tr(MAP_UNREADABLE)]
        if len(rows) < 2:
            return []
        for row, record in zip(rows, data["rows"]):
            if isinstance(recipe := record.get("reduction_record"), str):
                self.view_model.begin_series_spool(replace_existing=False)
                spool_recipe(self.view_model.series_spool, recipe.encode("utf-8"), row[3])
        self._series_rows, self._series_key = rows, key
        self._series_curve_title = str(data.get("title") or "")
        self._series_run = None
        self._series_view = str(data.get("view") or "both")
        self._series_built = dict(self.view_model.series_built_with(), kind=data.get("kind"),
                                  every=int(data.get("every") or 1), first=int(data.get("first") or 1),
                                  last=int(data.get("last") or 0), watch_tail=(),
                                  preview=data.get("preview") if isinstance(data.get("preview"), dict) else None,
                                  reduction_records_too_large=bool(data.get("reduction_records_too_large")))
        self._series_row = min(max(0, int(data.get("row") or 0)), len(rows) - 1)
        self._clear_stages()
        self._show_series_map(keep_view=False)
        self._find_stages()
        notes = [tr(RECIPES_NOT_KEPT)] if data.get("reduction_records_too_large") else []
        offsets = incidence_offsets(self._series_map) if self._series_map is not None else None
        if offsets is not None:  # (as after Build Map)
            notes.append(offsets_text(offsets))
        drift = yoneda_drift(self._series_map) if self._series_map is not None else None
        if drift is not None:  # (as after Build Map)
            template, values = drift.notice()
            notes.append(trf(template, **values))
        crossed = specular_rows(self._series_map) if self._series_map is not None else None
        if crossed is not None:
            template, values = crossed.notice()
            notes.append(trf(template, **values))
        return notes

    def apply_project_state(self, data: dict) -> list[str]:
        """The frames and set-up of a project; returns notes (files or masks no longer there)."""
        notes: list[str] = []
        self.clear_files()
        files = [str(path) for path in data.get("files") or ()]
        resolved = {name: _restored_path(name) for name in files}
        present = [resolved[path] for path in files if resolved[path] is not None]
        missing = len(files) - len(present)
        if missing:
            notes.append(tr("{count} frames of the project are no longer there").format(count=missing))
        if data.get("settings"):
            try:
                settings = settings_from_record(data["settings"])
                notes += [message_text(note) for note in self.view_model.apply_settings(settings, project=True)]
                self._sync_settings_widgets()
            except (ValueError, KeyError, TypeError) as exc:
                notes.append(tr("the Analyze set-up could not be read: {reason}").format(reason=exc))
        self.view_model.set_incidence_from_names(bool(data.get("incidence_from_names")))  # (the frames of the project)
        notes += self.restore_phases(data.get("phases") or (), data.get("indexing"))
        if present:
            self._import_applying = True
            try:
                self.add_paths(present, preserve_order=True)
                notes += self.view_model.apply_import_selections(
                    data.get("import_selections") or {}, sources=files, resolved=resolved,
                )
            finally:
                self._import_applying = False
            sources = self.view_model.state.files
            current = min(max(0, int(data.get("current", 0) or 0)), len(files) - 1)
            saved_source = files[current]
            actual = resolved[saved_source]
            found = self.view_model.locate_source_frame(actual, int(data.get("frame", 0) or 0)) if actual else None
            if found is None and sources:
                notes.append(trf("The previously displayed source {name} is unavailable; opened the first imported frame of another source.",
                                 name=Path(saved_source).name))
                found = next(((source, indices[0]) for source in sources
                              if len(indices := self.view_model.selected_frame_indices(source))), None)
            if found is not None:
                source, frame = found
                indices = self.view_model.selected_frame_indices(source)
                if len(indices):
                    self.show_frame(sources.index(source), frame if frame in indices else indices[0])
            self.refresh_frame_list()
            notes += self.restore_series_map(data.get("series_map"))
        return notes


    def restore_phases(self, records, indexing) -> list[str]:
        """The phases and overlay settings of a project in place of those shown (none: an older project, or Close
        Project); returns notes (a CIF gone, changed or unreadable)."""
        notes: list[str] = []
        self.indexing.clear()
        known = {item.name for item in fields(IndexingSettings)}
        values = {key: value for key, value in (indexing or {}).items() if key in known} if isinstance(
            indexing, dict) else {}
        try:
            self.indexing.settings = IndexingSettings(**values)
        except (TypeError, ValueError):
            self.indexing.settings = IndexingSettings()
        for record in records:
            name = str(record.get("name") or "") if isinstance(record, dict) else ""
            try:
                spec, changed = phase_from_saved(record)
            except OSError:
                notes.append(trf(PHASE_MISSING, name=name, path=str(record.get("cif") or "")))
                continue
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                notes.append(trf(PHASE_UNREADABLE, name=name, reason=str(exc)))
                continue
            if changed:
                notes.append(trf(PHASE_CHANGED, name=spec.name, file=Path(spec.source).name))
            self.indexing.replace(self.indexing.add(spec), color=spec.color)  # (the colour it had, not by place)
        self.indexing_changed()
        return notes


__all__ = ["MAP_NOT_KEPT", "MAP_UNREADABLE", "MOST_KEPT", "PHASE_CHANGED", "PHASE_MISSING", "PHASE_UNREADABLE",
           "ProjectMixin"]
