"""The image and the plots of Analyze as one publication figure, two journal columns wide.

(a) is the detector frame, q map or cake as shown (log or linear, colour map and levels; on the q map the cut regions,
indexing marks, beam and horizon shown there); (b) and (c) are the curves of the upper and lower plots as shown. A
plot without a curve is left out, and the other panels keep their letters in order. Format and resolution follow
:mod:`src.gimap.shared.figures` (PNG/TIFF at 600 dpi, SVG/PDF as vectors).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.gimap.shared.figures import COLUMN_WIDTH_CM, publication_figure, save_figure, style_publication_axes

from .figures import curve_axes, draw_curves, draw_error_bars, limit_to_view, wrapped_label

GUTTER_CM = 0.4
DOUBLE_WIDTH_CM = 2 * COLUMN_WIDTH_CM + GUTTER_CM
"""Two journal columns and the gutter between them (17.4 cm)."""
HEIGHT_CM = {1: 6.4, 2: 8.2}
"""The figure's height for one or two plots beside the image."""
FONT_PT = 7
LETTERS = "abc"


def _letter(axes, index: int) -> None:
    axes.set_title(f"({LETTERS[index]})", loc="left", fontsize=FONT_PT + 1, fontweight="bold")


def write_image_and_plots(
    path: Path, image, *, plots: Sequence[dict], extent: Optional[tuple[float, float, float, float]] = None,
    origin_upper: bool = True, x_label: str = "x (pixel)", y_label: str = "y (pixel)", colormap: str = "viridis",
    log_scale: bool = True, levels: Optional[tuple[float, float]] = None, title: str = "", layers=None, view=None,
) -> Path:
    """``image`` as shown (already log-scaled when ``log_scale``; without ``extent`` a detector frame with square
    pixels; ``view``: the area on screen, which it then shows) and ``plots``: each plot's ``figure_state()``
    (curves, colours, labels, log axes, title)."""
    plots = [plot for plot in plots if plot.get("curves")]
    if not plots:
        raise ValueError("The plots show no curve.")
    figure = publication_figure(DOUBLE_WIDTH_CM, HEIGHT_CM[len(plots)])
    grid = figure.add_gridspec(len(plots), 2, width_ratios=(1.15, 1.0))
    picture = figure.add_subplot(grid[:, 0])
    shown = np.ma.masked_invalid(np.asarray(image, dtype=float))
    rows, columns = (max(int(size), 1) for size in shown.shape[:2])
    vmin, vmax = levels if levels is not None else (None, None)
    artist = picture.imshow(
        shown, cmap=colormap, vmin=vmin, vmax=vmax,
        extent=extent if extent is not None else ((0, columns, rows, 0) if origin_upper else (0, columns, 0, rows)),
        origin="upper" if origin_upper else "lower", aspect="equal" if extent is None else "auto",
        interpolation="nearest",
    )
    whole = (picture.get_xlim(), picture.get_ylim())
    if layers is None or layers.get("colorbar", True):
        bar = figure.colorbar(artist, ax=picture, fraction=0.05, pad=0.02, aspect=28)
        bar.set_label("log₁₀ I" if log_scale else "I", size=FONT_PT)
        bar.ax.tick_params(labelsize=FONT_PT - 1, width=0.6, length=2.5)
    picture.set_xlabel(x_label)
    picture.set_ylabel(y_label)
    style_publication_axes(picture)
    if layers is not None:
        from .qmap_layers import draw_layers

        draw_layers(picture, layers, FONT_PT)
    limit_to_view(picture, view, whole)
    if title:
        picture.set_title(title, fontsize=FONT_PT)
    _letter(picture, 0)
    for row, plot in enumerate(plots):
        axes, sticks = curve_axes(figure, grid[row, 1], plot.get("marks", ()))
        draw_curves(axes, plot["curves"], log_y=plot.get("log_y", True), log_x=plot.get("log_x", False),
                    colors=plot.get("colors"), legend_pt=FONT_PT - 1, marks=plot.get("marks", ()),
                    mark_names=plot.get("mark_names", ()), show_points=plot.get("show_points"), sticks=sticks)
        draw_error_bars(axes, plot.get("error_bars", ()), log_y=plot.get("log_y", True))
        (sticks or axes).set_xlabel(wrapped_label(plot.get("x_label", ""), 48))
        if sticks is not None:
            style_publication_axes(sticks)
            sticks.tick_params(left=False, right=False, labelleft=False)
        axes.set_ylabel(wrapped_label(plot.get("y_label", ""), 36))
        if plot.get("title"):
            axes.set_title(plot["title"], fontsize=FONT_PT)
        style_publication_axes(axes)
        _letter(axes, row + 1)
    return save_figure(figure, path)


__all__ = ["DOUBLE_WIDTH_CM", "write_image_and_plots"]
