"""Quantities the file names of the series give — a stage temperature, a time — among the choices of **Frame axis**
(``application/series_names.py``).

A quantity that the names of at least half of the rows give, with at least two values, joins the frame-axis items
as *Temperature (°C) · file names* — from the names of the frames listed as soon as they are listed, checked again on
the rows of the map built. Chosen, it is the frame axis like a logged quantity (a ramp is the axis of the map,
one that goes back and forth the axis of the plot under it), and the note under **Frame axis** says how many frames
have a value and shows one name with its value.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

from PyQt5.QtCore import QSignalBlocker, Qt

from src.gimap.app.presentation.i18n import tr, trf

from ...application.series_names import NAME_PREFIX, NameQuantity, name_quantities
from .series_log import LOG_PREFIX

NAME_ITEM = "{column} · file names"
NAME_TIP = "From the file names, as in {name} → {value} {unit}"
NAME_LINE = "{column} from the file names: {n} of {total} frames, as in {name} → {value} {unit}"
NAME_OFFER = "The file names also give {columns}: choose it under Frame axis."


class SeriesNamesMixin:
    """Needs ``series_axis_combo`` and the frame axis of ``SeriesDisplayMixin``."""

    def _series_names(self, series) -> dict[str, NameQuantity]:
        """The quantities of the rows' names (parsed once per map)."""
        kept = getattr(self, "_series_names_kept", (None, 0, {}))
        if kept[0] is not series or kept[1] != series.rows:  # (the map itself kept: no id of a freed map reused)
            kept = (series, series.rows, {found.name: found for found in name_quantities(series)})
            self._series_names_kept = kept
        return kept[2]

    def _series_name_items(self, series) -> None:
        """The quantities of the names among the frame-axis items, before a log's (an item of another map leaves)."""
        found = self._series_names(series) if series is not None else {}
        combo = self.series_axis_combo
        with QSignalBlocker(combo):
            chosen = str(combo.currentData() or "")
            for index in reversed(range(combo.count())):
                data = str(combo.itemData(index) or "")
                if data.startswith(NAME_PREFIX) and data[len(NAME_PREFIX):] not in found:
                    combo.removeItem(index)
            for column, quantity in found.items():
                data = f"{NAME_PREFIX}{column}"
                index = combo.findData(data)
                if index < 0:
                    index = next((at for at in range(combo.count())
                                  if str(combo.itemData(at) or "").startswith(LOG_PREFIX)), combo.count())
                    combo.insertItem(index, "", data)
                name, _word, value = quantity.example
                combo.setItemText(index, trf(NAME_ITEM, column=tr(column)))
                combo.setItemData(index, str(trf(NAME_TIP, name=name, value=f"{value:g}", unit=quantity.unit)),
                                  Qt.ToolTipRole)
            if chosen.startswith(NAME_PREFIX) and combo.findData(chosen) < 0:
                combo.setCurrentIndex(max(0, combo.findData("frame")))

    def _series_listing(self):
        """The frames listed as rows (their files), for the names' quantities before a map is built."""
        files = tuple(str(path) for path in self.view_model.state.files)
        key = (len(files), files[:1], files[-1:])
        kept = getattr(self, "_series_listing_kept", None)
        if kept is None or kept[0] != key:
            kept = (key, SimpleNamespace(rows=len(files), facts=tuple(SimpleNamespace(source=path) for path in files)))
            self._series_listing_kept = kept
        return kept[1] if len(files) > 1 else None

    def _series_listed_names(self) -> None:
        """Before a map: the quantities of the listed files' names among the frame-axis items, and the line of the one
        chosen under it."""
        listing = self._series_listing()
        self._series_name_items(listing)
        named = self._series_name_line(listing)
        if named or getattr(self, "_series_named_before", False):  # (the label is not this line's alone)
            self.series_clock_label.setText(named)
            self.series_clock_label.setVisible(bool(named))
        self._series_named_before = bool(named)

    def _series_name_offer(self, series) -> str:
        """While frames or seconds are the frame axis: the quantities the names give, as one sentence (empty: none)."""
        if series is None or self._series_name_chosen() is not None:
            return ""
        found = self._series_names(series)
        return trf(NAME_OFFER, columns=", ".join(tr(column) for column in found)) if found else ""

    def _series_name_chosen(self) -> Optional[str]:
        data = str(self.series_axis_combo.currentData() or "")
        return data[len(NAME_PREFIX):] if data.startswith(NAME_PREFIX) else None

    def _series_name_quantity(self, series):
        """The quantity of the names chosen on the frame axis (``RowQuantity``), else ``None``; the exports' record
        of it follows the choice (``built_with["name_axis"]``)."""
        if series is None:
            return None
        column = self._series_name_chosen()
        found = self._series_names(series).get(column) if column is not None else None
        if found is None:
            series.built_with.pop("name_axis", None)
            return None
        series.built_with.pop("log", None)
        series.built_with["name_axis"] = found.record()
        kept = getattr(self, "_series_name_kept", (None, None, None))
        if kept[0] is not found or kept[1] is not series:
            kept = (found, series, found.quantity(series.numbers))
            self._series_name_kept = kept
        return kept[2]

    def _series_name_line(self, series) -> str:
        """The note under **Frame axis** while a quantity of the names is the axis (empty: none is)."""
        column = self._series_name_chosen()
        found = self._series_names(series).get(column) if series is not None and column is not None else None
        if found is None:
            return ""
        name, _word, value = found.example
        return trf(NAME_LINE, column=tr(found.name), n=found.named, total=series.rows, name=name, value=f"{value:g}",
                   unit=found.unit)


__all__ = ["NAME_ITEM", "NAME_LINE", "NAME_OFFER", "NAME_TIP", "SeriesNamesMixin"]
