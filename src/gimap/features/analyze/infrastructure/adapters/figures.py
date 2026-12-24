"""Publication figures of Analyze results, rendered with Matplotlib (no pyplot state).

Format and size follow :mod:`src.gimap.shared.figures`: PNG/TIFF at 600 dpi or
SVG/PDF vectors by suffix, one journal column (8.5 cm) wide.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.gimap.shared.figures import (
    COLUMN_WIDTH_CM,
    break_at_gaps,
    legend_within,
    publication_figure,
    save_figure,
    style_publication_axes,
)

CURVE_COLORS = ("#1f4e9c", "#d9480f", "#2b8a3e", "#7048e8", "#c92a2a", "#0b7285")
SIDE_COLORS = {1: "#1f4e9c", -1: "#d9480f", 0: "#2b8a3e"}
TALL_FRAME = 0.78
"""rows / columns from which the picture of a frame is laid out around the box of the frame.

The room for the frame is about as tall as wide (1.02 times with a title, 1.08 without). A wider frame fills the
width of the room: Matplotlib's constrained layout is right for it, and its colour bar is as tall as the room.
A frame about as tall as the room or taller does not fill the width: that layout then cuts off “y (pixel)”
(a square frame) or leaves the frame at the right of an empty picture, so the compressed layout is asked for,
which ties the colour bar to the box of the frame — 8 mm with two numbers if a 195 × 1475 strip were given it."""
BAR_FRACTION, BAR_PAD, BAR_ASPECT = 0.05, 0.02, 20.0
"""The colour bar: its width and its distance from the frame as fractions of the frame's width, and its length
over its width."""
BAR_WIDEST = 8.0
"""How many times :data:`BAR_FRACTION` and :data:`BAR_PAD` a tall frame may ask for (0.4 and 0.16 of its width).
Matplotlib sizes the bar from the room the frame has BEFORE the layout: a fraction near 1 leaves no room for the
axes (“axes sizes collapsed to zero”, and a crash of the renderer for a 500 × 1 frame)."""


def _whole_rows(bottom: float, top: float, rows: int) -> bool:
    """Rows of a map between ``bottom`` and ``top`` are centred on whole numbers, a whole number apart."""
    step = abs(float(top) - float(bottom)) / max(int(rows), 1)
    first = min(float(top), float(bottom)) + 0.5 * step
    return step >= 1.0 - 1e-9 and abs(step - round(step)) < 1e-6 and abs(first - round(first)) < 1e-6


PANEL_LABEL = 18
"""Characters of a panel's y label on one line: a longer one is wrapped (``panel_label``), so that it is not cut
off at the top and bottom of a short panel."""


def panel_label(label: str, limit: int = PANEL_LABEL) -> str:
    """``label`` on two lines when longer than ``limit``: after the comma, else at the space, nearest its middle."""
    if len(label) <= limit:
        return label
    for mark in (", ", " "):
        places = [index for index in range(len(label)) if label.startswith(mark, index)]
        if places:
            index = min(places, key=lambda place: abs(place - len(label) / 2))
            return label[:index + len(mark) - 1].rstrip() + "\n" + label[index + len(mark):]
    return label


class MatplotlibFigureWriter:
    def write_map_and_trace(self, image, path: Path, **parts) -> Path:
        """The Series map and the trace under it on the same x: the run (``series_figure.write_map_and_trace``)."""
        from .series_figure import write_map_and_trace

        return write_map_and_trace(Path(path), image, **parts)

    def write_gallery(self, panels, path: Path, **parts) -> Path:
        """Several q maps side by side on one colour scale (``gallery_figure.write_gallery``)."""
        from .gallery_figure import write_gallery

        return write_gallery(Path(path), panels, **parts)

    def write_panels(self, panels, path: Path, *, x_label: str = "frame", title: str = "",
                     x_names: Optional[Sequence[tuple[float, str]]] = None) -> Path:
        """Stacked panels sharing x: ``panels`` = ``[(y_label, [(name, x, y[, error[, (low, high)[, weak]]]), …][,
        options]), …]`` (a fit trend); ``weak`` marks the points of a peak that does not stand out (area < 3 σ): drawn
        hollow, without a bar, not joined, named in the legend; ``options`` ``{"min_span": f}`` keeps the y axis at
        least ``f`` times the values wide (values without bars whose scatter is not a trend); ``{"poor": mask}`` draws
        the points of the frames
        ``mask`` marks (fits that are not measurements) hollow and not joined to the others, named in the legend
        (``{"poor_label": text}``: what the legend calls them in place of a poor fit);
        ``{"unjoined": True}`` draws points without lines (values of different models from frame to frame).
        ``error`` is one σ per point, or two rows (below, above) for an interval that is not symmetric.

        A curve without any value is left out (no empty entry in the legend), ``error`` is drawn as bars and
        ``(low, high)`` as a shaded band behind them (a systematic range), the
        values are written in full on the axis (no offset in a corner that hides which q a peak is at), and x has
        whole-number ticks for frame numbers, round steps (1, 2, 2.5, 5 × 10ⁿ) for a time or a logged value.
        Panels that all hold the one same series (a single peak) have no legend: its name is the title. Otherwise
        every panel names its series (unless it is called as its axis), and a series keeps one colour in every panel
        (a peak's area is not drawn in the colour of the halo of the panel above).
        ``x_names``: ``(x, name)`` of a few frames (samples): the names stand under the ticks, so that a trend of
        three samples says which is which."""
        drawn, options = [], []
        for y_label, curves, *rest in panels:
            curves = [curve for curve in curves if np.isfinite(np.asarray(curve[2], dtype=float)).any()]
            if curves:
                drawn.append((y_label, curves))
                options.append(dict(rest[0]) if rest and rest[0] else {})
        if not drawn:
            raise ValueError("Nothing to plot.")
        from matplotlib.ticker import MaxNLocator, ScalarFormatter

        figure = publication_figure(COLUMN_WIDTH_CM, COLUMN_WIDTH_CM * (0.3 + 0.32 * len(drawn)))
        axes_list = figure.subplots(len(drawn), 1, sharex=True, squeeze=False)[:, 0]
        series = list(dict.fromkeys(str(curve[0]) for _label, curves in drawn for curve in curves))
        colors = {name: CURVE_COLORS[index % len(CURVE_COLORS)] for index, name in enumerate(series)}
        one_series = len(series) == 1  # (its name is the title, below)
        for axes, (y_label, curves), option in zip(axes_list, drawn, options):
            hollow = False  # (points that are no measurement: the legend says what they are, one curve or not)
            for name, x, y, *rest in curves:
                x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
                error = np.asarray(rest[0], dtype=float) if rest and rest[0] is not None else None
                color = colors[str(name)]
                poor = np.asarray(option.get("poor", np.zeros(x.shape, dtype=bool)), dtype=bool)
                if poor.shape == x.shape and poor.any():
                    shown = poor & np.isfinite(y)
                    axes.plot(x[shown], y[shown], ls="none", marker="o", markersize=3.2, mfc="white", mec=color,
                              mew=0.8, label=(f"{name}: {option.get('poor_label') or 'poor fit, not a measurement'}"
                                              if shown.any() else None))
                    y, hollow = np.where(poor, np.nan, y), hollow or bool(shown.any())
                weak = np.asarray(rest[2], dtype=bool) if len(rest) > 2 and rest[2] is not None else None
                if weak is not None and weak.shape == x.shape and (weak & np.isfinite(y)).any():
                    shown = weak & np.isfinite(y)
                    axes.plot(x[shown], y[shown], ls="none", marker="o", markersize=2.6, mfc="white", mec=color,
                              mew=0.6, label=f"{name}: not significant (area < 3σ)")
                    y, hollow = np.where(weak, np.nan, y), True
                if len(rest) > 1 and rest[1] is not None:
                    low, high = (np.asarray(part, dtype=float) for part in rest[1])
                    shown = np.isfinite(low) & np.isfinite(high)
                    if shown.any():
                        axes.fill_between(x, np.where(shown, low, np.nan), np.where(shown, high, np.nan), where=shown,
                                          color=color, alpha=0.18, lw=0, label=f"{name}: systematic range")
                line = 0.0 if option.get("unjoined") else 0.8
                drawn_any = np.isfinite(y).any()  # (every point poor: only the hollow ones, no empty legend entry)
                if error is not None and np.isfinite(error).any() and drawn_any:
                    bars = np.where(np.isfinite(error) & (error > 0), error, 0.0)  # matplotlib refuses a negative bar
                    axes.errorbar(x, y, yerr=bars, marker="o", markersize=2.5,
                                  lw=line, elinewidth=0.6, capsize=1.2, color=color, label=name)
                else:
                    axes.plot(x, y, marker="o", markersize=2.5, lw=line, color=color, label=name if drawn_any else None)
            axes.set_ylabel(panel_label(y_label))
            style_publication_axes(axes)
            if option.get("min_span"):
                values = np.concatenate([np.asarray(curve[2], dtype=float) for curve in curves])
                values = values[np.isfinite(values)]
                if values.size:
                    low, high = axes.get_ylim()
                    middle, wanted = 0.5 * (low + high), float(option["min_span"]) * float(np.mean(np.abs(values)))
                    if high - low < wanted:
                        axes.set_ylim(middle - wanted / 2, middle + wanted / 2)
            formatter = ScalarFormatter(useOffset=False)
            formatter.set_scientific(False)
            low, high = axes.get_ylim()
            if 1e-3 <= max(abs(low), abs(high)) < 1e5:  # beyond these a power of ten on the axis is the clearer way
                axes.yaxis.set_major_formatter(formatter)
            named = any(str(curve[0]) != y_label for curve in curves)  # (a series called as its axis needs no name)
            if len(curves) > 1 or hollow or (named and not one_series):
                axes.legend(fontsize=6, frameon=False)
        frames = not x_label or x_label.lower().startswith("frame")  # (a time or a logged value: round steps)
        axes_list[-1].xaxis.set_major_locator(MaxNLocator(integer=frames, steps=[1, 2, 2.5, 5, 10]))
        if x_names:
            positions, labels = zip(*((float(x), str(name)) for x, name in x_names))
            axes_list[-1].set_xticks(positions)
            long = max(len(label) for label in labels) > 8 or len(labels) > 4
            axes_list[-1].set_xticklabels(labels, rotation=30 if long else 0, ha="right" if long else "center",
                                          fontsize=6)
        axes_list[-1].set_xlabel(x_label)
        names = {str(curves[0][0]) for _label, curves in drawn if len(curves) == 1}
        if not title and len(names) == 1 and all(len(curves) == 1 for _label, curves in drawn):
            (name,) = names  # one series in every panel (one peak; the others gave no value): the figure says which
            title = name if name not in {label for label, _curves in drawn} else ""
        if title:
            axes_list[0].set_title(title, fontsize=8)
        return save_figure(figure, path)

    def write_image(
        self,
        image: np.ndarray,
        path: Path,
        *,
        extent: Optional[tuple[float, float, float, float]] = None,
        origin_upper: bool = True,
        x_label: str = "x (pixel)",
        y_label: str = "y (pixel)",
        colormap: str = "viridis",
        log_scale: bool = True,
        levels: Optional[tuple[float, float]] = None,
        title: str = "",
        y_ticks: Optional[Sequence[tuple[float, str]]] = None,
        layers=None, width_cm=COLUMN_WIDTH_CM, height_cm=COLUMN_WIDTH_CM * 0.85,
        font_pt=8, font_family=None, dpi=None, view=None,
    ) -> Path:
        """``image`` as shown (already log-scaled when ``log_scale``), with a colour bar; ``view``: the area on
        screen, ``((x0, x1), (y0, y1))``, which the axes then show (inside the image).

        Without ``extent`` it is a detector frame, drawn with square pixels; with it a map on its own axes.
        ``y_ticks``: ``(position, label)`` of every tick of the y axis (the numbers of the rows of a Series map
        whose rows are not evenly numbered). Without them a map whose rows are centred on whole numbers (frame
        numbers, 1 … N) has whole-number ticks: three rows are 1, 2, 3, not 1.0, 1.5, 2.0 …"""
        shown = np.ma.masked_invalid(np.asarray(image, dtype=float))
        rows, columns = (max(int(size), 1) for size in shown.shape[:2])
        around_the_frame = extent is None and rows >= TALL_FRAME * columns  # see TALL_FRAME
        figure = publication_figure(width_cm, height_cm, fixed_aspect=around_the_frame or layers is not None)
        axes = figure.add_subplot()
        vmin, vmax = levels if levels is not None else (None, None)
        artist = axes.imshow(
            shown,
            cmap=colormap,
            vmin=vmin,
            vmax=vmax,
            extent=extent if extent is not None else (
                (0, columns, rows, 0) if origin_upper else (0, columns, 0, rows)),
            origin="upper" if origin_upper else "lower",
            aspect="equal" if extent is None else "auto",
            interpolation="nearest",
        )
        whole = (axes.get_xlim(), axes.get_ylim())
        # The bar is BAR_FRACTION of the frame's width wide and BAR_ASPECT times as long, at most as long as the
        # frame. For a frame taller than wide that is too thin and too short (a fifth of the frame for 1500 × 300):
        # the fractions grow with rows / columns, so the bar is as wide as for a square frame and as tall as this
        # one. Beyond BAR_WIDEST the bar gets thinner instead, and stays as tall as the frame.
        taller = rows / columns if around_the_frame and rows > columns else 1.0
        wider = min(taller, BAR_WIDEST)
        if layers is None or layers["colorbar"]:
            colorbar = figure.colorbar(artist, ax=axes, fraction=BAR_FRACTION * wider, pad=BAR_PAD * wider,
                                       aspect=BAR_ASPECT * taller / wider)
            colorbar.set_label("log₁₀ I" if log_scale else "I", size=font_pt)
            colorbar.ax.tick_params(labelsize=font_pt - 1, width=0.6, length=2.5)
        axes.set_xlabel(x_label)
        # Leave enough horizontal space for the frame and its attached colour bar.
        axes.set_ylabel(y_label, labelpad=3 if around_the_frame else None)
        if title:
            axes.set_title(title, fontsize=8)
        style_publication_axes(axes)
        if y_ticks is not None:
            axes.set_yticks([float(position) for position, _label in y_ticks])
            axes.set_yticklabels([str(label) for _position, label in y_ticks])
        elif extent is not None and _whole_rows(extent[2], extent[3], rows):
            from matplotlib.ticker import MaxNLocator

            axes.yaxis.set_major_locator(MaxNLocator(integer=True))
        if layers is not None:
            from matplotlib.text import Text
            from .qmap_layers import draw_layers

            draw_layers(axes, layers, font_pt)
            axes.xaxis.label.set_size(font_pt)
            axes.yaxis.label.set_size(font_pt)
            axes.title.set_size(font_pt)
            axes.tick_params(labelsize=font_pt - 1)
            if font_family:
                for label in figure.findobj(Text):
                    label.set_fontfamily([font_family, "DejaVu Sans"])
        limit_to_view(axes, view, whole)
        return save_figure(figure, path) if dpi is None else save_figure(figure, path, dpi=dpi)

    def write_frame(
        self,
        data: np.ndarray,
        valid: Optional[np.ndarray],
        path: Path,
        *,
        log_scale: bool = True,
        colormap: str = "viridis",
        title: str = "",
        extent: Optional[tuple[float, float, float, float]] = None,
        origin_upper: bool = True,
        x_label: str = "x (pixel)",
        y_label: str = "y (pixel)",
        levels: Optional[tuple[float, float]] = None,
    ) -> Path:
        """A frame with ``levels`` (intensity) or automatic display levels (1–99.7 % of the valid pixels)."""
        shown = np.array(data, dtype=np.float64, copy=True)
        if valid is not None:
            shown[~np.asarray(valid, dtype=bool)] = np.nan
        if log_scale:
            with np.errstate(divide="ignore", invalid="ignore"):
                shown = np.where(shown > 0, np.log10(shown), np.nan)
        if levels is not None:
            low, high = (float(value) for value in levels)
            if log_scale:
                high = float(np.log10(high)) if high > 0 else 0.0
                low = float(np.log10(low)) if low > 0 else high - 6.0
            levels = (low, high)
        else:
            finite = shown[np.isfinite(shown)]
            levels = tuple(np.percentile(finite, (1.0, 99.7))) if finite.size else None
        return self.write_image(
            shown, path, extent=extent, origin_upper=origin_upper, x_label=x_label,
            y_label=y_label, colormap=colormap, log_scale=log_scale, levels=levels, title=title,
        )

    def write_curves(
        self,
        curves: Sequence[tuple[str, np.ndarray, np.ndarray]],
        path: Path,
        *,
        x_label: str,
        y_label: str,
        log_y: bool = True,
        log_x: bool = False,
        title: str = "",
        sides: Optional[Sequence[Optional[np.ndarray]]] = None,
        colors: Optional[Sequence[str]] = None,
        show_points: Optional[Sequence[bool]] = None,
        marks: Sequence = (),
        mark_names: Sequence = (),
        error_bars: Sequence = (),
    ) -> Path:
        """One line per curve (in ``colors`` when given, as on screen; points where ``show_points`` says so, as
        measured values are drawn there); a curve with ``sides`` draws each half in its own colour; ``marks`` and
        ``mark_names``: the reflections drawn over the curves (``draw_curves``); ``error_bars``: ``(x, y, error,
        colour)`` ±1σ bars, as on screen. A long axis title is wrapped, not cut at the figure's edge."""
        figure = publication_figure(COLUMN_WIDTH_CM, COLUMN_WIDTH_CM * 0.75)
        axes, sticks = curve_axes(figure, None, marks)
        draw_curves(axes, curves, log_y=log_y, log_x=log_x, sides=sides, colors=colors, show_points=show_points,
                    marks=marks, mark_names=mark_names, sticks=sticks)
        draw_error_bars(axes, error_bars, log_y=log_y)
        (sticks or axes).set_xlabel(wrapped_label(x_label, 48))
        axes.set_ylabel(wrapped_label(y_label, 36))
        if title:
            axes.set_title(title, fontsize=8)
        style_publication_axes(axes)
        if sticks is not None:
            style_publication_axes(sticks)
            sticks.tick_params(left=False, right=False, labelleft=False)
        return save_figure(figure, path)

    def write_image_and_plots(self, image, path: Path, **parts) -> Path:
        """The image and the plots as one figure two columns wide (``combined_figure.write_image_and_plots``)."""
        from .combined_figure import write_image_and_plots

        return write_image_and_plots(Path(path), image, **parts)


def limit_to_view(axes, view, whole) -> None:
    """The limits of ``axes`` set to ``view``, the area on screen ``((x0, x1), (y0, y1))``, inside ``whole``, the
    image's limits as drawn (their direction kept: a detector frame has row 0 at the top). Nothing without a view, or
    where the view holds none of the image along an axis."""
    if view is None:
        return
    for (low, high), (first, last), setter in zip(view, whole, (axes.set_xlim, axes.set_ylim)):
        inside = sorted((first, last))
        low, high = max(min(low, high), inside[0]), min(max(low, high), inside[1])
        if high > low:
            setter((low, high) if first <= last else (high, low))


def draw_curves(axes, curves, *, log_y: bool = True, log_x: bool = False, sides=None, colors=None, show_points=None,
                legend_pt: float = 7, marks=(), mark_names=(), sticks=None) -> None:
    """One line per curve on ``axes`` (in ``colors`` when given, as on screen; a curve with ``sides`` each half in its
    own colour), log axes as asked, and a legend when there is more than one line.

    ``marks``: ``(colour, x, label[, intensity])`` the reflections of known phases within the curves' x range, and
    ``mark_names`` the ``(name, colour)`` of the phases, added to the legend. With ``sticks`` (the strip of
    ``curve_axes``) every reflection is a stick there, one row per phase, its height its intensity relative to the
    phase's strongest, and over the curves a dashed line and its label only where the label is given (the
    reflections a peak was measured at); without, every reflection is a dashed line over the curves, labelled
    where the label is given."""
    for index, (name, x, y) in enumerate(curves):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if log_y:
            y = np.where(y > 0, y, np.nan)
        if log_x:
            y = np.where(x > 0, y, np.nan)
        side = sides[index] if sides is not None and index < len(sides) else None
        if side is None:
            color = colors[index] if colors is not None and index < len(colors) else CURVE_COLORS[index % len(CURVE_COLORS)]
            if show_points is not None and index < len(show_points) and show_points[index]:
                axes.plot(x, y, marker="o", markersize=3, linestyle="none", color=color, label=name)
            else:
                axes.plot(*break_at_gaps(x, y), lw=0.9, color=color, label=name)
            continue
        for sign, label in ((1, "qy > 0"), (-1, "qy < 0"), (0, "mean")):
            keep = np.asarray(side) == sign
            if keep.any():
                axes.plot(*break_at_gaps(x[keep], y[keep]), lw=0.9, color=SIDE_COLORS[sign], label=f"{name}, {label}")
    if log_y:
        axes.set_yscale("log")
    if log_x:
        axes.set_xscale("log")
    lines = [line for line in axes.get_lines() if line.get_label() and not line.get_label().startswith("_")]
    handles = lines if len(axes.get_lines()) > 1 else []
    if marks:
        from matplotlib.lines import Line2D

        if sticks is not None:
            limits = axes.get_xlim()
            inside = [mark for mark in marks if min(limits) <= float(mark[1]) <= max(limits)]
            _draw_sticks(sticks, [mark for mark in inside if _weighed(mark)], [color for _name, color in mark_names])
            axes.set_xlim(limits)  # (the curves' range, as on the plot)
            _draw_marks(axes, [mark for mark in inside if mark[2] or not _weighed(mark)], legend_pt)
            axes.tick_params(labelbottom=False)
        else:
            _draw_marks(axes, marks, legend_pt)
        handles = handles + [Line2D([], [], color=color, lw=0.8, linestyle="--", label=name)
                             for name, color in mark_names]
    if handles:  # (on a light ground: over dense reflection lines a frameless legend cannot be read)
        if marks:  # under the panel, below its x label: the reflections' labels stand along the top
            below = sticks if sticks is not None else axes
            legend_within(below, handles, columns=3, fontsize=legend_pt, frameon=False, loc="upper center",
                          bbox_to_anchor=(0.5, 0.0), bbox_transform=below.transAxes,
                          borderaxespad=LEGEND_BELOW, columnspacing=1.0, handlelength=1.6)
            return
        legend = axes.legend(handles=handles, fontsize=legend_pt, frameon=True, framealpha=0.85, fancybox=False,
                             borderpad=0.3, handlelength=1.6, ncols=2 if len(handles) > 3 else 1, columnspacing=1.0)
        legend.get_frame().set_linewidth(0.0)
        legend.set_zorder(5)
        legend.set_in_layout(False)  # (a legend taller than a short panel would make the layout shrink the panel)


def draw_error_bars(axes, bars, *, log_y: bool = False) -> None:
    """±1σ bars ``(x, y, error, colour)`` without caps or lines between them (the points are the curve's); on a log
    axis a bar reaching below the curves' lower limit stops there, so a noisy point does not push the axis down by
    decades."""
    floor = axes.get_ylim()[0] if log_y and bars else None
    drawn = False
    for x, y, error, color in bars:
        x, y, error = (np.asarray(values, dtype=float) for values in (x, y, error))
        keep = np.isfinite(x) & np.isfinite(y) & np.isfinite(error) & (error > 0) & ((y > 0) if log_y else True)
        if keep.any():
            low = np.minimum(error[keep], np.maximum(y[keep] - floor, 0.0)) if floor else error[keep]
            axes.errorbar(x[keep], y[keep], yerr=(low, error[keep]), fmt="none", ecolor=color, elinewidth=0.6,
                          capsize=0, zorder=1.5)
            drawn = True
    if floor and drawn:
        axes.set_ylim(floor, axes.get_ylim()[1])  # (the top may grow with the bars; the bottom stays the curves')


def wrapped_label(text: str, width: int) -> str:
    """An axis title over ``width`` characters on two (or more) lines, broken at spaces: at 8 pt a title longer than
    the axis is cut at the figure's edge."""
    import textwrap

    text = str(text or "")
    return "\n".join(textwrap.wrap(text, width, break_long_words=False)) if len(text) > width else text


MARK_LEVELS = 3
"""Rows of labels along the top of a plot: a label with no room in a row goes in the next one below."""


def _weighed(mark) -> bool:
    """Whether a mark ``(colour, x, label[, intensity])`` gives an intensity: a phase's reflection, drawn as a stick
    under the curves; a lattice's positions give none and are lines only."""
    return len(mark) > 3 and mark[3] is not None


def _draw_marks(axes, marks, font_pt: float) -> None:
    """The dashed lines of ``draw_curves``'s ``marks``; the x range stays the curves' (as on the plot). A label written
    along its line at the top, on the line over the plot's ground, so that it is not read as the label of a line
    beside it; where a label already stands there it goes in the next row below the labels in its way, and with every
    row taken it is left out (its line stays)."""
    limits = axes.get_xlim()
    low, high = min(limits), max(limits)
    size = max(4, font_pt - 1)
    half = 0.8 * size * axes.figure.dpi / 72.0  # (half a rotated label's width in pixels, with its ground)
    rows: list[list[tuple[float, float, int]]] = [[] for _ in range(MARK_LEVELS)]
    for color, x, text, *_rest in sorted(marks, key=lambda mark: float(mark[1])):
        if not low <= float(x) <= high:
            continue
        axes.axvline(float(x), color=color, lw=0.6, linestyle="--", zorder=0.5)
        if not text:
            continue
        at = axes.transData.transform((float(x), 0.0))[0]
        span = (at - half, at + half)
        level = _free_row(rows, *span)
        if level is None:
            continue
        drop = 2.0 + sum(max(n for lo, hi, n in rows[above] if hi > span[0] and lo < span[1]) * 0.6 * size + 4.0
                         for above in range(level))
        rows[level].append((*span, len(str(text))))
        label = axes.annotate(text, xy=(float(x), 1.0), xycoords=("data", "axes fraction"),
                              xytext=(0.0, -drop), textcoords="offset points", rotation=90, ha="center", va="top",
                              color=color, fontsize=size, annotation_clip=True, clip_on=True, zorder=3,
                              bbox={"boxstyle": "square,pad=0.15", "facecolor": axes.get_facecolor(),
                                    "edgecolor": "none"})
        label.set_in_layout(False)  # (a label longer than a short panel is cut at its frame, not shrinking the panel)
    axes.set_xlim(limits)


def _free_row(rows, lo: float, hi: float):
    """The first row where a label over the pixels ``lo``–``hi`` overlaps none (``None``: every row taken)."""
    for level, row in enumerate(rows):
        if all(hi <= left or lo >= right for left, right, _n in row):
            return level
    return None


STICK_ROW = 0.1
"""Height of a phase's row of sticks under a curve plot, as a share of the plot's height."""
STICKS_MOST = 0.3
"""The most the rows of sticks take together (more than three phases share it), as a share of the plot's height."""
LEGEND_BELOW = 3.8
"""How far under its axes a legend below a panel starts, in font sizes: below the tick labels and the x label."""


def curve_axes(figure, cell, marks):
    """The axes of a curve plot in ``cell`` (a grid cell; ``None``: the whole figure) and, when ``marks`` holds
    reflections with intensities (``_weighed``), a strip under it sharing x for their sticks, one row per phase
    (``None`` without)."""
    rows = len({mark[0] for mark in marks if _weighed(mark)}) if marks else 0
    axes = figure.add_subplot(cell) if cell is not None else figure.add_subplot()
    if not rows:
        return axes, None
    height = min(STICK_ROW * rows, STICKS_MOST) + 0.03  # (of the curves' height) an inset right under the axes
    return axes, axes.inset_axes((0.0, -height, 1.0, height), sharex=axes)


def _draw_sticks(sticks, marks, order) -> None:
    """Every reflection of ``marks`` as a stick in its phase's row (``order``: the phases' colours, top row first),
    its height its intensity (``1`` when the mark gives none)."""
    colors = list(dict.fromkeys([*order, *(mark[0] for mark in marks)]))
    colors = [color for color in colors if any(mark[0] == color for mark in marks)]
    for row, color in enumerate(colors):
        base = len(colors) - 1 - row
        mine = [mark for mark in marks if mark[0] == color]
        x = [float(mark[1]) for mark in mine]
        height = [0.85 * min(max(float(mark[3]) if len(mark) > 3 else 1.0, 0.04), 1.0) for mark in mine]
        sticks.vlines(x, base + 0.05, [base + 0.05 + value for value in height], color=color, lw=0.8)
        if row:
            sticks.axhline(base + 1.0, color="#b0b0b0", lw=0.4)
    sticks.set_ylim(0.0, max(len(colors), 1))
    sticks.set_yticks([])


__all__ = ["MatplotlibFigureWriter", "curve_axes", "draw_curves", "draw_error_bars", "wrapped_label"]
