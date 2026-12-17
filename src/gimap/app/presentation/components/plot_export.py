"""Saving a pyqtgraph plot as a figure for a paper: PNG or TIFF at 600 dpi, SVG or PDF as vectors — one journal
column wide, with 7–8 pt text, always on the light plot palette.

``export_plot(plot, path)`` takes a ``CurvePlot`` (or a pyqtgraph ``PlotItem`` / ``PlotWidget``); the format follows
the file's suffix (``PLOT_FILE_FILTER`` for a save dialog). Every format is the same figure: 8.5 cm × 6.4 cm (241 ×
181 pt), tick labels and legend at 7 pt, axis titles at 8 pt, lines and markers at half a point per pixel they have
on screen (``plot_publication.py``), as the Matplotlib figures of Analyze and Fitting (``shared/figures``). A PNG or
TIFF is 2008 pixels wide and says 600 dpi, so it is placed at 8.5 cm; a PDF has a page of that size and its text as
text; an SVG gives its size in points. The plot is laid out at that size for the moment of the export and put back
as it was afterwards — fonts, line widths, sizes, colours — also when the export fails.

A figure goes on white paper and slides, so a plot shown on the dark theme is exported with the light theme's plot
colours: its background, axes, ticks, axis labels, title and legend are restyled for the moment of the export and
put back afterwards. The curves keep their colours. A figure is not translated: its axis titles are written as they
are, and a legend entry that knows its own words for a figure (``export_text``, as ``CurvePlot`` gives every entry:
the curve's name as it was given, not in the interface language) is exported with those and shown as before
afterwards. ``description`` (the record of what the figure shows) goes into the file: a PNG's or TIFF's
“Description”, an SVG's ``<desc>``, a PDF's XMP ``dc:description``. ``OSError`` when nothing was written — a folder
that is not there, no permission, a format Qt cannot write — so a caller never says “Saved” then.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from src.gimap.shared.figures import FIGURE_FILE_FILTER, RASTER_DPI

from .plot_publication import FIGURE_HEIGHT_PT, FIGURE_SIZE, FIGURE_WIDTH_PT, LAYOUT_DPI, POINTS_PER_INCH, drawn_at, publication_layout

EXPORT_WIDTH = round(FIGURE_WIDTH_PT / POINTS_PER_INCH * RASTER_DPI)
"""Width in pixels of an exported PNG or TIFF: 2008, one column (8.5 cm) at 600 dpi."""
PLOT_FILE_FILTER = FIGURE_FILE_FILTER
"""Save-dialog filter for a plot: PNG, TIFF, SVG or PDF (the formats of the Matplotlib figures too)."""
LEGEND_ALPHA = 150
"""Opacity of the legend's background in an exported figure (as on screen)."""
METERS_PER_INCH = 0.0254


def _parts(plot) -> tuple:
    """``(plot item, graphics view, legend or None)`` of a ``CurvePlot``, a ``PlotWidget`` or a ``PlotItem``."""
    import pyqtgraph as pg

    if isinstance(plot, pg.PlotWidget):
        item = plot.getPlotItem()
        return item, plot, item.legend
    if isinstance(plot, pg.PlotItem):
        scene = plot.scene()
        views = scene.views() if scene is not None else []
        return plot, (views[0] if views else None), plot.legend
    item, view = getattr(plot, "plot", None), getattr(plot, "plot_widget", None)
    if not isinstance(item, pg.PlotItem):
        raise TypeError(f"not a plot: {type(plot).__name__}")
    return item, view, getattr(plot, "legend", None) or item.legend


def _light_palette(item, view, legend) -> Callable[[], None]:
    """Restyle the plot with the light theme's plot colours; returns what puts the shown colours back."""
    import pyqtgraph as pg
    from PyQt5.QtGui import QColor

    from ..theme import LIGHT

    background, foreground, grid = (LIGHT[name] for name in ("plot_bg", "plot_fg", "plot_grid"))
    undo: list[Callable[[], None]] = []
    if view is not None:
        brush = view.backgroundBrush()
        view.setBackground(background)
        undo.append(lambda: view.setBackgroundBrush(brush))
    for side in ("left", "bottom", "right", "top"):
        axis = item.getAxis(side)
        pen, text_pen = axis.pen(), axis.textPen()
        axis.setPen(pg.mkPen(foreground))
        axis.setTextPen(pg.mkPen(foreground))
        # setPen before setTextPen: the label takes the text pen's colour, as when the theme styled it
        undo.append(lambda axis=axis, pen=pen, text_pen=text_pen: (axis.setPen(pen), axis.setTextPen(text_pen)))
    title = item.titleLabel
    if title is not None and title.text:
        color = title.opts.get("color")
        title.setText(title.text, color=foreground)
        undo.append(lambda: title.setText(title.text, color=color))
    if legend is not None:
        brush, frame, label_color = legend.brush(), legend.pen(), legend.labelTextColor()
        colors = [(label, label.opts.get("color"), label.text) for _sample, label in legend.items]
        if legend.items:  # an empty legend stays invisible
            fill = QColor(background)
            fill.setAlpha(LEGEND_ALPHA)
            legend.setBrush(fill)
            legend.setPen(pg.mkPen(grid))
        legend.setLabelTextColor(foreground)
        for label, _color, text in colors:  # (setLabelTextColor alone does not redraw a label)
            label.setText(getattr(label, "export_text", text), color=foreground)
        legend.updateSize()  # other words: another width

        def restore_legend() -> None:
            legend.setBrush(brush)
            legend.setPen(frame)
            if label_color is None:  # a legend that never had a colour of its own (``addLegend()``): none again
                legend.opts["labelTextColor"] = None
            else:
                legend.setLabelTextColor(label_color)
            for label, color, text in colors:
                label.setText(text, color=color)
            legend.updateSize()

        undo.append(restore_legend)

    def restore() -> None:
        for step in reversed(undo):  # every step, even when one fails: the screen gets back all it can
            try:
                step()
            except (RuntimeError, TypeError, ValueError):  # the plot is being torn down; a value pyqtgraph refuses
                pass

    return restore


def _background(item):
    """The colour the figure is drawn on: the view's (the light palette's while exporting), else white."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QColor

    scene = item.scene()
    views = scene.views() if scene is not None else []
    brush = views[0].backgroundBrush() if views else None
    return QColor(brush.color()) if brush is not None and brush.style() != Qt.NoBrush else QColor("white")


def _picture_dpi() -> int:
    """The resolution pyqtgraph's kept drawings (``QPicture``: the axes) are recorded at — the screen's. Drawn on a
    device of another resolution, Qt scales them by the ratio, so the figure is drawn on devices of this one."""
    from PyQt5.QtGui import QPicture

    return QPicture().logicalDpiX()


def _render(item, painter, target, scale: float, background) -> None:
    """Draw ``item`` (laid out in figure pixels) into ``target`` of ``painter``'s device, ``scale`` device pixels
    to a figure pixel."""
    from PyQt5.QtCore import QRectF
    from PyQt5.QtGui import QPainter

    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setRenderHint(QPainter.TextAntialiasing, True)
    painter.setRenderHint(QPainter.SmoothPixmapTransform, False)  # image pixels stay pixels, as on screen
    painter.fillRect(target, background)
    undo = drawn_at(item, scale, painter, background)
    try:
        item.scene().render(painter, QRectF(target), item.sceneBoundingRect())
    finally:
        undo()


def _write_raster(item, path: Path, width: int, description: str) -> None:
    from PyQt5.QtCore import QRectF
    from PyQt5.QtGui import QImage, QPainter

    source = item.sceneBoundingRect()
    scale = width / source.width()
    height = round(source.height() * scale)
    image = QImage(width, height, QImage.Format_ARGB32)
    picture_dpm = round(_picture_dpi() / METERS_PER_INCH)
    image.setDotsPerMeterX(picture_dpm)  # drawn at the screen's resolution …
    image.setDotsPerMeterY(picture_dpm)
    painter = QPainter(image)
    try:
        _render(item, painter, QRectF(0, 0, width, height), scale, _background(item))
    finally:
        painter.end()
    dpi = round(width / (source.width() / LAYOUT_DPI))  # … and saved as what it is: 600 dpi for EXPORT_WIDTH
    if path.suffix.lower() in (".tif", ".tiff"):
        _save_tiff(image, path, dpi, description)
        return
    if path.suffix.lower() in (".jpg", ".jpeg"):
        image = image.convertToFormat(QImage.Format_RGB888)
    image.setDotsPerMeterX(round(dpi / METERS_PER_INCH))
    image.setDotsPerMeterY(round(dpi / METERS_PER_INCH))
    if description:
        image.setText("Description", description)
    if not image.save(str(path)):
        _not_written(path)


def _save_tiff(image, path: Path, dpi: int, description: str) -> None:
    """RGB without an alpha channel, LZW-compressed, with its resolution and ``description`` (ImageDescription):
    through Pillow, as Qt's TIFF writer keeps no description."""
    from PIL import Image
    from PyQt5.QtGui import QImage

    image = image.convertToFormat(QImage.Format_RGB888)
    bits = image.constBits()
    bits.setsize(image.sizeInBytes())
    picture = Image.frombuffer("RGB", (image.width(), image.height()), bytes(bits), "raw", "RGB",
                               image.bytesPerLine(), 1)
    options = {"description": description.encode("utf-8")} if description else {}  # whole: not as ASCII with “?”
    picture.save(str(path), format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi), **options)


def _xmp(description: str) -> bytes:
    from xml.sax.saxutils import escape

    return (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
        '<rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:description><rdf:Alt>'
        f'<rdf:li xml:lang="x-default">{escape(description)}</rdf:li>'
        '</rdf:Alt></dc:description></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
    ).encode("utf-8")


def _write_pdf(item, path: Path, description: str) -> None:
    """A page of the figure's size; lines, markers and text as vectors (the fonts embedded), images as images."""
    from PyQt5.QtCore import QMarginsF, QRectF, QSizeF
    from PyQt5.QtGui import QPageLayout, QPageSize, QPainter, QPdfWriter

    dpi = _picture_dpi()
    source = item.sceneBoundingRect()
    scale = dpi / LAYOUT_DPI
    writer = QPdfWriter(str(path))
    writer.setResolution(dpi)
    page = QPageSize(QSizeF(source.width() / LAYOUT_DPI * POINTS_PER_INCH, source.height() / LAYOUT_DPI * POINTS_PER_INCH),
                     QPageSize.Point, "", QPageSize.ExactMatch)
    writer.setPageLayout(QPageLayout(page, QPageLayout.Portrait, QMarginsF(0, 0, 0, 0)))
    writer.setTitle(path.stem)
    if description:
        writer.setDocumentXmpMetadata(_xmp(description))
    painter = QPainter()
    if not painter.begin(writer):  # a folder that is not there, a file that cannot be written
        _not_written(path)
    try:
        _render(item, painter, QRectF(0, 0, source.width() * scale, source.height() * scale), scale, _background(item))
    finally:
        painter.end()


def _write_svg(item, path: Path, description: str) -> None:
    """pyqtgraph's SVG (each view clipped to its box) in figure pixels, with its size in points: line widths in the
    same units (“scaling stroke”), so every program draws them alike."""
    import re

    from pyqtgraph import exporters

    source = item.sceneBoundingRect()
    exporter = exporters.SVGExporter(item)
    exporter.parameters()["scaling stroke"] = True
    exporter.parameters()["width"] = source.width()  # figure pixels, whatever the view's own scale
    background = _background(item)
    exporter.parameters()["background"] = background
    data = exporter.export(toBytes=True).decode("utf-8")
    width, height = source.width(), source.height()
    size = (f' width="{width / LAYOUT_DPI * POINTS_PER_INCH:g}pt" height="{height / LAYOUT_DPI * POINTS_PER_INCH:g}pt"'
            f' viewBox="0 0 {width:g} {height:g}"')
    data = re.sub(r"<svg\b[^>]*>", lambda tag: re.sub(r'\s*viewBox\s*=\s*"[^"]*"', "", tag.group(0))[:-1] + size + ">",
                  data, count=1)
    if description:
        from xml.sax.saxutils import escape

        index = data.index(">", data.index("<svg")) + 1
        data = data[:index] + f"<desc>{escape(description)}</desc>" + data[index:]
    path.write_bytes(data.encode("utf-8"))


def _not_written(path: Path) -> None:
    from ..i18n import tr

    raise OSError(tr("could not write {path}").format(path=path))


def _write(item, path: Path, width: int, description: str = "") -> None:
    """Write the laid-out ``item``: SVG, PDF, else an image ``width`` pixels wide (PNG, TIFF …)."""
    suffix = path.suffix.lower()
    if item.scene() is None:
        _not_written(path)
    try:
        if suffix == ".svg":
            _write_svg(item, path, description)
        elif suffix == ".pdf":
            _write_pdf(item, path, description)
        else:
            _write_raster(item, path, width, description)
    except OSError:
        raise
    except Exception as exc:  # Qt or pyqtgraph: a format it cannot write, a value it refuses
        raise OSError(str(exc) or type(exc).__name__) from exc
    if not path.is_file():
        _not_written(path)


def export_plot(plot, path, *, description: str = "") -> Path:
    """Write ``plot`` to ``path`` as a one-column figure on the light plot palette in either theme: SVG for
    ``.svg``, PDF for ``.pdf``, else an image (PNG, TIFF …) at 600 dpi. Returns the path; ``OSError`` when nothing
    was written. The plot on screen is as it was afterwards."""
    path = Path(path)
    item, view, legend = _parts(plot)
    restore_colors = _light_palette(item, view, legend)
    try:
        restore_layout = publication_layout(item, legend)
        try:
            _write(item, path, EXPORT_WIDTH, description)
        finally:
            restore_layout()
    finally:
        restore_colors()
    return path


__all__ = ["EXPORT_WIDTH", "FIGURE_HEIGHT_PT", "FIGURE_SIZE", "FIGURE_WIDTH_PT", "PLOT_FILE_FILTER", "export_plot"]