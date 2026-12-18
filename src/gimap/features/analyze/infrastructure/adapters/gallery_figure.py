"""Several q maps side by side on one colour scale, as one publication figure (``application/qmap_gallery.py``).

Every panel is drawn at its own q extent with equal q units on both axes (a ring stays round, as on screen) inside
the q limits all panels share; one colour bar at the right; the q axis named under the bottom panel of each column
and qz beside the first column. Pixels without data (the missing wedge, gaps, the mask) are left blank, as in a
single q map exported.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.gimap.shared.figures import COLUMN_WIDTH_CM, publication_figure, save_figure, style_publication_axes

PAGE_WIDTH_CM = 2 * COLUMN_WIDTH_CM + 0.5
"""A figure across both columns of a page (three panels or more in a row)."""
TITLE_CM, BAR_CM, LABELS_CM = 0.45, 1.6, 1.1
"""Room above each panel for its title, at the right for the colour bar, and for the axis labels."""


def write_gallery(path: Path, panels, *, grid, levels, log_scale: bool = True, colormap: str = "viridis", limits=None,
                  x_label: str = "q∥ (Å⁻¹)", y_label: str = "qz (Å⁻¹)", font_pt: float = 7) -> Path:
    """``panels``: ``(title, image, (q0, q1, qz0, qz1))`` each, image row 0 at qz1, in ``grid`` = ``(rows, columns)``
    row by row; ``levels``: the colour scale in intensity (its logarithm drawn when ``log_scale``); ``limits``:
    ``((x0, x1), (z0, z1))`` every panel shows."""
    count = len(panels)
    rows, columns = (int(value) for value in grid)
    if limits is None:
        xs = [value for _title, _image, extent in panels for value in extent[:2]]
        zs = [value for _title, _image, extent in panels for value in extent[2:]]
        limits = ((min(xs), max(xs)), (min(zs), max(zs)))
    (x0, x1), (z0, z1) = limits
    width = COLUMN_WIDTH_CM if columns <= 2 else PAGE_WIDTH_CM
    panel_width = (width - BAR_CM - LABELS_CM) / columns
    panel_height = panel_width * min(max((z1 - z0) / max(x1 - x0, 1e-12), 0.3), 2.0)
    figure = publication_figure(width, rows * (panel_height + TITLE_CM) + LABELS_CM, fixed_aspect=True)
    axes_grid = figure.subplots(rows, columns, squeeze=False)
    low, high = (float(value) for value in levels)
    if log_scale:
        low, high = np.log10(low), np.log10(high)
    artist = None
    used = []
    for index, axes in enumerate(axes_grid.flat):
        if index >= count:
            axes.set_visible(False)
            continue
        title, image, extent = panels[index]
        shown = np.asarray(image, dtype=float)
        if log_scale:
            with np.errstate(divide="ignore", invalid="ignore"):
                shown = np.where(shown > 0, np.log10(shown), np.nan)
        artist = axes.imshow(np.ma.masked_invalid(shown), cmap=colormap, vmin=low, vmax=high, extent=tuple(extent),
                             origin="upper", aspect="equal", interpolation="nearest")
        axes.set_xlim(x0, x1)
        axes.set_ylim(z0, z1)
        axes.set_title(str(title), fontsize=font_pt)
        style_publication_axes(axes)
        row, column = divmod(index, columns)
        lowest = index + columns >= count  # no panel under it: its q axis is labelled
        axes.tick_params(labelbottom=lowest, labelleft=column == 0, labelsize=font_pt - 1)
        if lowest:
            axes.set_xlabel(x_label, fontsize=font_pt)
        if column == 0:
            axes.set_ylabel(y_label, fontsize=font_pt)
        used.append(axes)
    colorbar = figure.colorbar(artist, ax=used, shrink=0.9 if rows > 1 else 1.0, pad=0.02)
    colorbar.set_label("log₁₀ I" if log_scale else "I", size=font_pt)
    colorbar.ax.tick_params(labelsize=font_pt - 1, width=0.6, length=2.5)
    return save_figure(figure, Path(path))


__all__ = ["write_gallery"]
