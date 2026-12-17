"""A pyqtgraph plot laid out as a figure for a journal: one column wide (8.5 cm), its text at 7 and 8 pt.

``publication_layout(item, legend)`` lays a ``PlotItem`` out, for the moment of an export, at the figure's size
in *figure pixels* — ``LAYOUT_DPI``, two to a point — with fonts of a whole number of those pixels: tick labels,
legend and other text at 7 pt, axis titles and a title at 8 pt, in a common sans-serif family (``FIGURE_FAMILIES``;
the plot's own family where none is installed). Fonts are given in pixels, not points: a point size is turned into
pixels by the resolution of whatever the text is laid out or drawn on (72 dpi on macOS, 96 on Windows), a pixel
size is the same everywhere. What the plot draws in screen pixels — line widths, markers, tick lengths, the
legend's samples, gaps — is then half a point a pixel: a curve of 1.6 px is 0.8 pt wide, a marker of 7 px is
3.5 pt, as in the Matplotlib figures (``shared/figures``). Curves are drawn as one path each (joined corners; one
object to edit in an SVG or PDF), not as pyqtgraph's separate segments of a wide line.

``drawn_at(item, scale, painter)`` prepares the plot to be drawn with ``painter`` at ``scale`` device pixels to a
figure pixel (a PNG at 600 dpi, a PDF): pyqtgraph draws its lines in device pixels whatever the painter's scale
(“cosmetic” pens), so their widths are multiplied by ``scale``, and so is an item that ignores the painter's scale
(the legend); every item draws for export (markers as shapes, at ``scale``); every other item of the scene (the
colour bar beside an image) is hidden.

Both return what puts the screen back as it was — fonts, pens, sizes, the plot's geometry — and undo what they
did themselves when they fail. Display only: no data, range or colour of the plot is changed.
"""

from __future__ import annotations

from typing import Callable

from src.gimap.shared.figures import CM_PER_INCH, COLUMN_WIDTH_CM

POINTS_PER_INCH = 72
LAYOUT_DPI = 144
"""Figure pixels per inch: two to a point, so a pixel of the plot on screen is half a point in the figure."""
FIGURE_WIDTH_PT = round(COLUMN_WIDTH_CM / CM_PER_INCH * POINTS_PER_INCH)
"""241 pt: one journal column (8.5 cm)."""
FIGURE_HEIGHT_PT = round(FIGURE_WIDTH_PT * 0.75)
"""181 pt: three quarters of the width, as the Matplotlib figures (``shared/figures.publication_figure``)."""
TICK_PT = 7
LABEL_PT = 8
TITLE_PT = 8
TEXT_PT = 7
"""The legend and any other text in the plot."""
FIGURE_FAMILIES = ("Arial", "Helvetica", "Liberation Sans", "Arimo")
"""Sans-serif families journals accept, in order of preference; the first one installed is used."""
LABEL_NUDGE = 5
"""Pixels by which pyqtgraph's ``AxisItem`` places its title beyond the axis' outer edge (``resizeEvent``): the
figure keeps that much room on the side of every titled axis, or the title's lower part is cut off."""
PEN_ATTRIBUTES = ("pen", "currentPen", "hoverPen", "border", "shadowPen", "_pen", "_tickPen")
"""Attributes of pyqtgraph items that hold the pens they draw with (beside ``opts``)."""
_FAILURES = (RuntimeError, TypeError, ValueError, AttributeError, KeyError)


def figure_pixels(points: float) -> int:
    """``points`` in figure pixels."""
    return round(points * LAYOUT_DPI / POINTS_PER_INCH)


FIGURE_SIZE = (figure_pixels(FIGURE_WIDTH_PT), figure_pixels(FIGURE_HEIGHT_PT))
"""The figure in figure pixels (482 × 362)."""


def figure_family() -> str:
    """The first of ``FIGURE_FAMILIES`` that is installed, else the interface's family."""
    from PyQt5.QtGui import QFont, QFontDatabase

    installed = set(QFontDatabase().families())
    return next((name for name in FIGURE_FAMILIES if name in installed), QFont().family())


def figure_font(family: str, points: float):
    from PyQt5.QtGui import QFont

    font = QFont(family)
    font.setPixelSize(figure_pixels(points))
    return font


def subtree(item) -> list:
    """``item`` and every item under it."""
    items = [item]
    for each in items:
        items.extend(each.childItems())
    return items


def _undoing(undo: list) -> Callable[[], None]:
    def restore() -> None:
        for step in reversed(undo):  # every step, even when one fails: the screen gets back all it can
            try:
                step()
            except _FAILURES:  # the plot is being torn down; a value pyqtgraph refuses
                pass

    return restore


def _guarded(prepare: Callable[[list], None]) -> Callable[[], None]:
    undo: list[Callable[[], None]] = []
    restore = _undoing(undo)
    try:
        prepare(undo)
    except BaseException:
        restore()
        raise
    return restore


def _visible_axes(item) -> list:
    return [axis for axis in (item.getAxis(side) for side in ("left", "bottom", "right", "top")) if axis.isVisible()]


def _fit_legend(legend) -> None:
    legend.layout.activate()
    legend.updateSize()  # the legend's box: the width and height of its entries now


def _text_opts(label, family: str, points: float) -> Callable[[], None]:
    """Give a ``LabelItem`` the figure's font; returns what gives it its own back."""
    before = {key: label.opts[key] for key in ("size", "family") if key in label.opts}

    def back() -> None:
        for key in ("size", "family"):
            label.opts.pop(key, None)
        label.opts.update(before)
        label.setText(label.text)

    label.setText(label.text, size=f"{figure_pixels(points)}px", family=f'"{family}"')
    return back


def _settle(item, legend) -> None:
    """Draw the axes until their sizes stop changing: an axis learns how wide its tick labels are only when it
    draws them, and the plot's layout then gives the view the room that is left (other ticks, other labels)."""
    from PyQt5.QtGui import QPainter, QPicture

    axes = _visible_axes(item)
    for _ in range(4):
        sizes = [axis.geometry() for axis in axes]
        for axis in axes:
            axis.picture = None
            picture = QPicture()
            painter = QPainter(picture)
            try:
                axis.paint(painter, None, None)
            finally:
                painter.end()
        item.layout.activate()
        if legend is not None:
            _fit_legend(legend)
        if [axis.geometry() for axis in axes] == sizes:
            break
    scene = item.scene()
    if scene is not None and hasattr(scene, "prepareForPaint"):
        scene.prepareForPaint()  # the views' transforms for the new size (an SVG is drawn item by item)


def publication_layout(item, legend=None) -> Callable[[], None]:
    """Lay ``item`` (a ``PlotItem``) out as a one-column figure with 7–8 pt text; returns what puts it back."""
    import pyqtgraph as pg

    def prepare(undo: list) -> None:
        family = figure_family()
        undo.append(lambda: (item.layout.activate(), legend is not None and _fit_legend(legend)))  # last of all
        for axis in _visible_axes(item):
            tick_font, text_size, label_style = axis.style["tickFont"], (axis.textWidth, axis.textHeight), axis.labelStyle

            def back(axis=axis, tick_font=tick_font, text_size=text_size, label_style=label_style) -> None:
                axis.style["tickFont"] = tick_font
                axis.textWidth, axis.textHeight = text_size  # the room its tick labels had on screen
                axis.labelStyle = label_style
                axis._updateLabel()  # its label, its size and the picture of its ticks anew

            undo.append(back)
            axis.style["tickFont"] = figure_font(family, TICK_PT)
            axis.labelStyle = {**label_style, "font-size": f"{figure_pixels(LABEL_PT)}px", "font-family": f'"{family}"'}
            axis._updateLabel()
        title = item.titleLabel
        if title is not None and title.isVisible() and title.text:
            undo.append(_text_opts(title, family, TITLE_PT))
        if legend is not None and legend.items:
            for _sample, label in legend.items:
                undo.append(_text_opts(label, family, TEXT_PT))
        for each in subtree(item):
            if isinstance(each, pg.TextItem):
                font = each.textItem.font()
                undo.append(lambda each=each, font=font: each.setFont(font))
                each.setFont(figure_font(family, TEXT_PT))
            elif isinstance(each, pg.PlotCurveItem) and each.opts.get("segmentedLineMode", "off") != "off":
                mode = each.opts["segmentedLineMode"]
                undo.append(lambda each=each, mode=mode: each.setSegmentedLineMode(mode))
                each.setSegmentedLineMode("off")
        margins = item.layout.getContentsMargins()
        undo.append(lambda: item.layout.setContentsMargins(*margins))
        titled = {side: bool(axis.isVisible() and axis.label.isVisible())
                  for side, axis in ((side, item.getAxis(side)) for side in ("left", "top", "right", "bottom"))}
        item.layout.setContentsMargins(*(margin + (LABEL_NUDGE + 1 if titled[side] else 0)
                                         for margin, side in zip(margins, ("left", "top", "right", "bottom"))))
        geometry = item.geometry()
        undo.append(lambda: item.setGeometry(geometry))
        item.resize(*FIGURE_SIZE)
        item.layout.activate()
        _settle(item, legend)

    return _guarded(prepare)


def _pens(items) -> list:
    """The cosmetic pens ``items`` draw with (each once: items may share one)."""
    import pyqtgraph as pg
    from PyQt5.QtGui import QPen

    found: dict[int, QPen] = {}

    def add(value) -> None:
        if isinstance(value, QPen) and value.isCosmetic():
            found.setdefault(id(value), value)

    for each in items:
        opts = getattr(each, "opts", None)
        if isinstance(opts, dict):
            for value in opts.values():
                add(value)
        for name in PEN_ATTRIBUTES:
            add(getattr(each, name, None))
        if isinstance(each, pg.ScatterPlotItem):
            for value in each.data["pen"]:
                add(value)
    return list(found.values())


def _alone(item, undo: list) -> None:
    """Hide every item of the scene that is neither ``item``, under it nor above it (a colour bar beside an
    image would be drawn where the figure reaches over it)."""
    scene = item.scene()
    chain, link = [], item
    while link is not None:
        chain.append(link)
        link = link.parentItem()
    kept = set(chain)
    for link in chain:
        parent = link.parentItem()
        others = parent.childItems() if parent is not None else [each for each in scene.items() if each.parentItem() is None]
        for other in others:
            if other not in kept and other.isVisible() and other.opacity() > 0:
                opacity = other.opacity()
                other.setOpacity(0.0)
                undo.append(lambda other=other, opacity=opacity: other.setOpacity(opacity))


def drawn_at(item, scale: float, painter, background) -> Callable[[], None]:
    """Prepare ``item`` to be drawn with ``painter`` at ``scale`` device pixels to a figure pixel; returns what
    undoes it."""
    import pyqtgraph as pg
    from PyQt5.QtGui import QTransform
    from PyQt5.QtWidgets import QGraphicsItem

    def prepare(undo: list) -> None:
        items = subtree(item)
        axes = [each for each in items if isinstance(each, pg.AxisItem)]

        def redraw_axes() -> None:  # an axis keeps a picture of its ticks, drawn with the pen it had
            for axis in axes:
                axis.picture = None

        undo.append(redraw_axes)
        for pen in _pens(items):
            width = pen.widthF()
            undo.append(lambda pen=pen, width=width: pen.setWidthF(width))
            pen.setWidthF((width if width > 0 else 1.0) * scale)  # width 0: one device pixel, as on screen
        redraw_axes()
        for each in items:  # the legend (and arrows): drawn in device pixels whatever the painter's scale
            if each.flags() & QGraphicsItem.ItemIgnoresTransformations:
                transform = each.transform()
                undo.append(lambda each=each, transform=transform: each.setTransform(transform))
                each.setTransform(QTransform.fromScale(scale, scale) * transform)
        options = {"antialias": True, "background": background, "painter": painter, "resolutionScale": scale}
        for each in items:
            if hasattr(each, "setExportMode"):
                undo.append(lambda each=each: each.setExportMode(False))
                each.setExportMode(True, options)
        _alone(item, undo)

    return _guarded(prepare)


__all__ = [
    "FIGURE_FAMILIES",
    "FIGURE_HEIGHT_PT",
    "FIGURE_SIZE",
    "FIGURE_WIDTH_PT",
    "LABEL_PT",
    "LAYOUT_DPI",
    "POINTS_PER_INCH",
    "TEXT_PT",
    "TICK_PT",
    "TITLE_PT",
    "drawn_at",
    "figure_family",
    "figure_font",
    "figure_pixels",
    "publication_layout",
    "subtree",
]
