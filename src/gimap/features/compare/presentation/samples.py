"""Samples on the Compare page: curve files of different samples or conditions, one curve each, compared with each
other (and with series, when there are both).

A sample is a series of one frame (``SeriesResult.rows == 1``): it has no odd frames, stages, start or end of its
own, so its row of the results table says “—” there and the summary leaves it out of how much each series changed.
When every row is a sample the page shows only what samples have: the curves (one plot over the whole side, with
**Offset Curves**), how far each two are apart and, from three on, the groups; the change and paths plots, the
frames used, Start and end and the stages are hidden, and Save All skips them.

Notes under the summary say what the percentages rest on: the q range compared (where every curve has data), a
curve of which little lies in that range, a background subtracted from some curves only, and intensities in
different units (from the ``# observation:`` line of curves Analyze wrote; other files say nothing).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from src.gimap.app.presentation.components.curve_offset import offset_curves
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.stage_text import axis_symbol

from .labels import _same_text, difference_text

SAMPLE_COLUMNS = (2, 3, 4, 5, 6)
"""Columns of the results table a sample has no value in (Frames, Odd, Stages, Half done, 90 % done)."""
CURVES_TITLE = "Curves"
"""The end-states plot when every row is a sample: each sample's curve."""
RANGE_LINE = "Compared on {axis} {low}–{high}{unit}, where every curve has data."
NARROW = "Only part of these curves lies in this range ({names}); the % apart describes that part only."
NARROW_ONE = "{name}: {share} % of its points"
"""Curves of which less than ``NARROW_SHARE`` of the points lie in the range compared, each with its share."""
NARROW_SHARE = 0.5
BACKGROUND_MIXED = "Background subtracted for {yes} but not for {no}: the % apart includes the background."
UNITS_SHAPE = "Intensity in different units ({units}): only the shapes are compared."
UNITS_LEVEL = "Intensity in different units ({units}): their levels cannot be compared. Compare the shape only."
ANGLES_MIXED = ("Measured at different incidence angles ({angles}): the depth probed and the reflected beams change "
                "with αi, so part of a difference can come from αi, not from the sample.")
ANGLE_SAME = 0.005
"""Incidence angles (°) that differ by no more than this are one angle (rounding in the files)."""
TWO_APART = "{a} and {b}: {value} % apart."
ALL_APART = "Every two samples are {value} % apart."
FAR_ONE = "{name} differs most from the others ({value} % apart)."
FAR_RANGE = "{name} differs most from the others ({low}–{high} % apart)."
NO_GROUPS = "No clear groups. The table below gives how far every two samples are apart."
SAMPLES_APART_TIP = ("“x % apart”: the two curves differ by about x % in intensity, on average over q (10 % apart: about "
               "10 %). They are compared as log₁₀ I on the q range every curve covers (in shape: each curve's mean "
               "level removed); x = 100 × (10^RMS − 1), with RMS the root mean square of their difference. A noisy "
               "tail or the edge of the beam stop raises it: narrow the range (Compare step) to the part that matters.")


def is_sample(result) -> bool:
    """A row of the comparison that is one curve (a sample), not a series of frames."""
    return int(result.rows) < 2


def samples_only(comparison) -> bool:
    return comparison is not None and all(is_sample(result) for result in comparison.results)


def _unit(x_label: str) -> str:
    """`` Å⁻¹`` of ``q (Å⁻¹)``; empty for a label without a unit."""
    return " " + x_label.rsplit("(", 1)[1].rstrip(")") if "(" in x_label and x_label.endswith(")") else ""


def inside_share(item, low: float, high: float) -> float:
    """The share of ``item``'s points (where any of its frames has data) that lie between ``low`` and ``high``."""
    present = np.isfinite(item.x) & np.isfinite(item.image).any(axis=0)
    x = item.x[present]
    return float(np.mean((x >= low) & (x <= high))) if x.size else 1.0


class CompareSamplesMixin:
    """Needs the widgets of ``ComparePageView``, ``comparison``, ``_compared`` and ``_shown`` (``CompareRenderMixin``)."""

    def _connect_samples(self) -> None:
        self.offset_check.toggled.connect(lambda _on: self._draw_end() if self.comparison_current() else None)
        self.end_plot.log_check.toggled.connect(
            lambda _on: self._draw_end() if self.offset_check.isChecked() and self.comparison_current() else None)

    def _arrange(self, comparison) -> bool:
        """Show what the rows have: everything for series; for samples only, the curves over the whole side and
        no change, paths, frames used, Start and end or stages. Returns whether every row is a sample."""
        only = samples_only(comparison)
        for widget in (self.change_plot, self.paths_plot, self.end_label, self.end_spin, self.details_section):
            widget.setVisible(not only and (widget is not self.details_section or comparison is not None))
        if only:
            self.window_frames.hide()
        self.distance_combo.setVisible(not only)
        for column in SAMPLE_COLUMNS:
            self.results_table.setColumnHidden(column, only)
        for action in (self.save_frames_action, self.save_change_action, self.save_paths_action):
            action.setVisible(not only)
        self.save_end_action.setText(tr("Curves Plot…") if only else tr("End States Plot…"))
        if comparison is None:
            self.end_plot.copy_source = None  # (the curves of a comparison that is gone)
        elif only and len(set(comparison.groups)) < 2:
            self.results_table.hide()  # its names and one group: said by the table of differences below
        return only

    def _sample_cells(self, row: int, cells: list) -> list:
        """A row of the results table: “—” where a sample has no value (its one curve is no series of frames)."""
        if is_sample(self.comparison.results[row]):
            return [*cells[:2], *("—" for _ in cells[2:])]
        return cells

    def _sample_summary(self, names: list) -> list:
        """How far the samples are apart, when every row is a sample (``names``: as shown)."""
        comparison = self.comparison
        count = len(names)
        if count == 2:
            return [trf(TWO_APART, a=names[0], b=names[1], value=difference_text(comparison.distance[0, 1]))]
        lines = []
        members: dict = {}
        for name, group in zip(names, comparison.groups):
            members.setdefault(int(group), []).append(name)
        if len(members) == 1:
            lines.append(tr(NO_GROUPS))
        else:
            lines += [tr("Group {n}: {names}").format(n=group, names=", ".join(found)) for group, found in sorted(members.items())]
        values = np.array(comparison.distance, dtype=float)
        np.fill_diagonal(values, np.nan)
        apart = values[np.isfinite(values)]
        if not apart.size:
            return lines
        if _same_text(float(apart.min()), float(apart.max())):
            lines.append(trf(ALL_APART, value=difference_text(apart.min())))
            return lines
        far = int(np.nanargmax(np.nanmean(values, axis=1)))
        low, high = float(np.nanmin(values[far])), float(np.nanmax(values[far]))
        lines.append(trf(FAR_ONE, name=names[far], value=difference_text(low)) if _same_text(low, high) else
                     trf(FAR_RANGE, name=names[far], low=difference_text(low), high=difference_text(high)))
        return lines

    def _sample_notes(self, names: list) -> list:
        """What the percentages rest on: the range compared (when there are samples), curves of which little lies
        in it, a background subtracted from some only, intensities in different units."""
        comparison = self.comparison
        if len(comparison.results) < 2:
            return []
        low, high = (float(value) for value in comparison.compared[[0, -1]])
        lines = []
        if any(is_sample(result) for result in comparison.results):  # (for series alone: the Compare step's line)
            lines.append(trf(RANGE_LINE, axis=axis_symbol(comparison.x_label), low=f"{low:.4g}", high=f"{high:.4g}",
                             unit=_unit(comparison.x_label)))
        narrow = [(names[index], inside_share(item, low, high)) for index, item in enumerate(self._compared)]
        narrow = [(name, share) for name, share in narrow if share < NARROW_SHARE]
        if narrow:
            lines.append(trf(NARROW, names="; ".join(trf(NARROW_ONE, name=name, share=f"{100 * share:.0f}")
                                                     for name, share in narrow)))
        said = [(names[index], item.observation) for index, item in enumerate(self._compared)
                if isinstance(item.observation, dict)]
        yes = [name for name, record in said if record.get("background_subtracted")]
        no = [name for name, record in said if not record.get("background_subtracted")]
        if yes and no:
            lines.append(trf(BACKGROUND_MIXED, yes=", ".join(yes), no=", ".join(no)))
        units = sorted({str(record["intensity_unit"]) for _name, record in said if record.get("intensity_unit")})
        if len(units) > 1:
            lines.append(trf(UNITS_SHAPE if comparison.shape_only else UNITS_LEVEL, units=", ".join(units)))
        angles = [(name, float(record["alpha_i_deg"])) for name, record in said
                  if isinstance(record.get("alpha_i_deg"), (int, float)) and np.isfinite(record["alpha_i_deg"])]
        if angles and max(value for _n, value in angles) - min(value for _n, value in angles) > ANGLE_SAME:
            lines.append(trf(ANGLES_MIXED, angles=", ".join(f"{name} {value:.3g}°" for name, value in angles)))
        return lines

    def _offset(self, curves: list) -> list:
        """``curves`` (name, x, y) shifted apart when Offset Curves is on, their names saying by how much; Copy
        Data then gives the measured values."""
        if not self.offset_check.isChecked() or len(curves) < 2:
            self.end_plot.copy_source = None
            return curves
        measured = list(curves)
        self.end_plot.copy_source = lambda: measured
        shifted = offset_curves([y for _name, _x, y in curves], log=self.end_plot.log_check.isChecked())
        return [(name + said, x, y) for (name, x, _y), (y, said) in zip(curves, shifted)]


UNIT_WORDS = {"counts_per_pixel": "counts/pixel"}
"""An ``intensity_unit`` of a curve file as an axis says it."""


def intensity_label(compared) -> str:
    """The y axis of the curves as measured (``compared``: the ``SeriesData`` drawn): with the unit their files state
    when they all state the same one, else without (each file's unit: the notes and the record)."""
    units = {str(item.observation.get("intensity_unit")) if isinstance(item.observation, dict)
             and item.observation.get("intensity_unit") else None for item in compared}
    if len(units) == 1 and None not in units:
        (unit,) = units
        return f"Intensity ({UNIT_WORDS.get(unit, unit)})"
    return "Intensity (as in the files)"


def sample_title(comparison) -> Optional[str]:
    """The curves plot's title when every row is a sample, else ``None`` (the end states' own title)."""
    return tr(CURVES_TITLE) if samples_only(comparison) else None


__all__ = ["CURVES_TITLE", "CompareSamplesMixin", "NARROW_SHARE", "SAMPLES_APART_TIP", "inside_share",
           "intensity_label", "is_sample",
           "sample_title", "samples_only"]
