"""A plot saved as a figure for a paper (``plot_export.export_plot``): one journal column (8.5 cm) wide with 7–8 pt
text in every format — PNG and TIFF at 600 dpi, SVG and PDF as vectors — and the plot on screen as it was before."""

from __future__ import annotations

import math
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtGui import QColor, QImage
from PyQt5.QtWidgets import QApplication

from src.gimap.app.presentation.components.curve_plot import CurvePlot
from src.gimap.app.presentation.components.plot_export import EXPORT_WIDTH, PLOT_FILE_FILTER, export_plot
from src.gimap.app.presentation.components.plot_publication import (
    FIGURE_HEIGHT_PT,
    FIGURE_SIZE,
    FIGURE_WIDTH_PT,
    LABEL_PT,
    TEXT_PT,
    TICK_PT,
)
from src.gimap.app.presentation.theme import LIGHT, apply_theme, theme_manager

LINE = "#2563eb"
POINTS = "#f97316"
CAPTION = "Series · q (Å⁻¹) · frames 1–40"
PNG_DPI = 600
LINE_PT = 0.8
"""A curve of 1.6 px on screen (``LineStyle``'s width) is half a point a pixel in the figure."""


@pytest.fixture
def plot():
    widget = CurvePlot("", log_y=False, sides=False)
    widget.resize(700, 450)
    widget.show()
    x = np.linspace(0.0, 1.0, 60)
    widget.set_labels("q (Å⁻¹)", "I (counts)")
    widget.set_curves([("measured", x, np.full(x.size, 0.5)), ("model", x, x)], [LINE, POINTS], markers=[False, True])
    QApplication.processEvents()
    yield widget
    widget.dispose()
    widget.close()
    widget.deleteLater()


def _near(color: QColor, target: str, tolerance: int = 60) -> bool:
    other = QColor(target)
    return abs(color.red() - other.red()) + abs(color.green() - other.green()) + abs(color.blue() - other.blue()) < tolerance


def _screen(plot) -> dict:
    """What the plot on screen looks like: sizes, fonts, pens, colours, the range shown."""
    item = plot.plot
    state = {"geometry": item.geometry(), "view": item.vb.geometry(), "range": item.vb.viewRange(),
             "background": plot.plot_widget.backgroundBrush().color().name(),
             "legend": (plot.legend.geometry(), [(label.item.toHtml(), label.geometry()) for _s, label in plot.legend.items])}
    for side in ("left", "bottom"):
        axis = item.getAxis(side)
        font = axis.style["tickFont"]
        state[side] = (axis.geometry(), font.toString() if font is not None else None, dict(axis.labelStyle),
                       axis.label.toHtml(), axis.textWidth, axis.textHeight, axis.pen().widthF(), axis.pen().color().name())
    state["curves"] = [(data.opts["pen"].widthF() if data.opts["pen"] is not None else None,
                        data.curve.opts["pen"].widthF(), data.curve.opts["segmentedLineMode"],
                        data.opts["symbolSize"], data.scatter.opts["pen"].widthF()) for data in item.listDataItems()]
    return state


def test_every_figure_format_is_offered() -> None:
    for pattern in ("*.png", "*.tif", "*.svg", "*.pdf"):
        assert pattern in PLOT_FILE_FILTER


def test_png_is_one_column_at_600_dpi_with_lines_and_axes_to_scale(plot, tmp_path: Path) -> None:
    image = QImage(str(export_plot(plot, tmp_path / "figure.png", description=CAPTION)))
    assert image.width() == EXPORT_WIDTH == round(8.5 / 2.54 * PNG_DPI)  # 2008 px: 8.5 cm at 600 dpi
    assert image.height() == round(FIGURE_HEIGHT_PT / 72 * PNG_DPI)
    assert image.dotsPerMeterX() * 0.0254 == pytest.approx(PNG_DPI, abs=0.5)  # placed at 8.5 cm by any program
    assert image.text("Description") == CAPTION
    # The flat curve is 0.8 pt thick (6.7 px at 600 dpi), not the one device pixel pyqtgraph would draw.
    column = image.width() // 2
    thick = sum(_near(image.pixelColor(column, row), LINE) for row in range(image.height()))
    assert 5 <= thick <= 9
    # The axes are where the layout put them: the left axis line in the left fifth, not drawn at another scale.
    axis = [x for x in range(image.width()) if sum(_near(image.pixelColor(x, y), LIGHT["plot_fg"], 90)
                                                   for y in range(0, image.height(), 4)) > image.height() // 8]
    assert axis and axis[0] < image.width() // 5


def test_svg_is_one_column_with_7_and_8_pt_text(plot, tmp_path: Path) -> None:
    svg = export_plot(plot, tmp_path / "figure.svg", description=CAPTION).read_text(encoding="utf-8")
    root = re.search(r"<svg\b[^>]*>", svg).group(0)
    width, height = FIGURE_SIZE
    assert f'width="{FIGURE_WIDTH_PT}pt"' in root and f'height="{FIGURE_HEIGHT_PT}pt"' in root
    assert f'viewBox="0 0 {width} {height}"' in root and root.count("viewBox") == 1
    points_per_unit = FIGURE_WIDTH_PT / width
    sizes: dict[str, set] = {}
    for size, text in re.findall(r'<text\b[^>]*\bfont-size="([^"]+)"[^>]*>([^<]*)</text>', svg):
        sizes.setdefault(text.strip(), set()).add(round(float(size) * points_per_unit, 2))
    assert sizes["measured"] == sizes["model"] == {TEXT_PT}  # the legend
    assert sizes["I (counts)"] == {LABEL_PT}  # an axis title
    ticks = [text for text in sizes if re.fullmatch(r"[0-9.]+", text)]
    assert len(ticks) >= 4 and all(sizes[text] == {TICK_PT} for text in ticks)
    assert f"<desc>{CAPTION}</desc>" in svg
    assert 'stroke-width="1.6"' in svg  # a curve's width in the same units: 0.8 pt


def _page_contents(data: bytes) -> list[bytes]:
    """The page's content, as the page draws it: its ``/Contents`` streams joined in their order (a PDF writer may
    split one page into several streams, as Qt does on Windows: the strokes in one, the text in another; the
    graphics state runs on from one to the next). Fonts and character maps are left out."""
    def stream_of(number: bytes) -> bytes:
        found = re.search(rb"(?<!\d)" + number + rb"\s+0\s+obj(.*?)endobj", data, re.S)
        body = re.search(rb"stream\r?\n(.*?)\r?\nendstream", found.group(1), re.S).group(1) if found else b""
        try:
            return zlib.decompress(body)
        except zlib.error:
            return body

    contents = []
    for single, many in re.findall(rb"/Contents\s*(?:(\d+)\s+0\s+R|\[([^\]]*)\])", data):
        numbers = [single] if single else re.findall(rb"(\d+)\s+0\s+R", many)
        contents.append(b"\n".join(stream_of(number) for number in numbers))
    return contents


def _pdf_text_and_lines(data: bytes) -> tuple[list, list]:
    """Font sizes and line widths in points as a PDF page draws them: each text run's size and each stroke's
    width, scaled by the transformation in force then (``cm`` within ``q`` … ``Q``)."""
    sizes, widths = [], []
    number = re.compile(rb"[-+]?(?:\d+\.?\d*|\.\d+)")
    token = re.compile(rb"<[0-9A-Fa-f]*>|\((?:\\.|[^\\)])*\)|[\[\]]|/[^\s/\[\]<>()]+|[-+]?(?:\d+\.?\d*|\.\d+)"
                       rb"|[A-Za-z'\"*]+")
    for content in _page_contents(data):
        saved, scale, line, text_scale, font, operands = [], 1.0, 1.0, 1.0, 0.0, []
        for item in token.findall(content):
            if number.fullmatch(item):
                operands.append(float(item))
                continue
            if item == b"q":
                saved.append((scale, line))
            elif item == b"Q" and saved:
                scale, line = saved.pop()
            elif item in (b"cm", b"Tm") and len(operands) >= 6:
                a, b, c, d = operands[-6:-2]
                if item == b"cm":
                    scale *= math.sqrt(abs(a * d - b * c))
                else:
                    text_scale = math.sqrt(abs(a * d - b * c))
            elif item == b"BT":
                text_scale = 1.0
            elif item == b"Tf" and operands:
                font = operands[-1]
            elif item == b"w" and operands:
                line = operands[-1]
            elif item in (b"S", b"s", b"B", b"B*", b"b", b"b*"):
                widths.append(round(line * scale, 2))
            elif item in (b"Tj", b"TJ"):
                sizes.append(round(font * text_scale * scale, 2))
            if not item.startswith((b"/", b"<", b"(", b"[", b"]")):
                operands = []
    return sizes, widths


def _painting(data: bytes) -> str:
    """What the page's content draws with: the painting operators and line widths counted (for a failure)."""
    import collections

    counts, pages = collections.Counter(), _page_contents(data)
    for content in pages:
        counts.update(item.decode() for item in re.findall(rb"(?<![A-Za-z/])(?:S|s|f\*?|F|B\*?|b\*?|n|W\*?|re|Do)(?![A-Za-z])", content))
        counts.update(f"{width.decode()} w" for width in re.findall(rb"([-+]?\d*\.?\d+) w\b", content))
    first = pages[0] if pages else b""
    where = first.find(b" w")
    return (f"painting operators and line widths in the page: {dict(counts.most_common(25))}; contents "
            f"{re.findall(rb'/Contents[^/>]*', data)}, {len(first)} bytes, BT {b'BT' in first}, cm {b' cm' in first}; "
            f"around the first width: {first[max(0, where - 200):where + 120]!r}")


def test_pdf_is_a_vector_page_one_column_wide_with_7_and_8_pt_text(plot, tmp_path: Path) -> None:
    data = export_plot(plot, tmp_path / "figure.pdf", description=CAPTION).read_bytes()
    assert data.startswith(b"%PDF")
    box = [float(value) for value in re.search(rb"/MediaBox\s*\[([^\]]*)\]", data).group(1).split()]
    assert box == [0, 0, FIGURE_WIDTH_PT, FIGURE_HEIGHT_PT]  # 8.5 cm × 6.4 cm
    assert b"/Subtype /Image" not in data  # curves, markers and text as vectors
    assert CAPTION.encode("utf-8") in data  # the record of what it shows, in its XMP metadata
    sizes, widths = _pdf_text_and_lines(data)
    assert set(sizes) == {TICK_PT, LABEL_PT}  # tick labels and the legend at 7 pt, axis titles at 8 pt
    if not widths and sys.platform == "win32":
        pytest.skip("Qt's PDF engine on Windows writes these lines as filled outlines: no line width to read")
    assert LINE_PT in widths and max(widths) < 2, _painting(data)


def test_tiff_is_rgb_at_600_dpi_with_its_description(plot, tmp_path: Path) -> None:
    from PIL import Image

    path = export_plot(plot, tmp_path / "figure.tif", description=CAPTION)
    with Image.open(path) as picture:
        assert picture.size == (EXPORT_WIDTH, round(FIGURE_HEIGHT_PT / 72 * PNG_DPI))
        assert picture.mode == "RGB" and picture.info["dpi"] == pytest.approx((PNG_DPI, PNG_DPI))
        assert picture.tag_v2.get(270)  # ImageDescription …
    assert CAPTION.encode("utf-8") in path.read_bytes()  # … in UTF-8, every character kept


def test_the_plot_on_screen_is_as_before_after_every_format(plot, tmp_path: Path) -> None:
    mode, font_pt = theme_manager().mode, theme_manager().font_pt
    try:
        apply_theme("dark")  # the light export colours and the column layout are both put back
        QApplication.processEvents()
        before = _screen(plot)
        for suffix in ("png", "tif", "svg", "pdf"):
            export_plot(plot, tmp_path / f"figure.{suffix}")
            assert _screen(plot) == before, suffix
        with pytest.raises(OSError):
            export_plot(plot, tmp_path / "missing" / "figure.pdf")
        assert _screen(plot) == before
        QApplication.processEvents()  # nothing left to happen later either
        assert _screen(plot) == before
    finally:
        apply_theme(mode, font_pt)


def test_an_item_beside_the_plot_is_left_out_of_the_figure(tmp_path: Path) -> None:
    """A plot narrower than the figure on screen reaches over what is beside it (a colour bar) while it is laid
    out; that item is not drawn into the figure and is shown again afterwards."""
    import pyqtgraph as pg

    widget = pg.GraphicsLayoutWidget()
    try:
        widget.resize(300, 300)
        widget.show()
        item = widget.addPlot(row=0, col=0)
        item.plot([0.0, 1.0], [0.0, 1.0], pen=pg.mkPen(LINE, width=2))
        beside = widget.addPlot(row=0, col=1)
        beside.plot([0.0, 1.0], [0.0, 1.0], pen=pg.mkPen("#ff0000", width=20))
        QApplication.processEvents()
        assert item.geometry().width() < FIGURE_SIZE[0]
        image = QImage(str(export_plot(item, tmp_path / "figure.png")))
        red = sum(_near(image.pixelColor(x, y), "#ff0000", 40)
                  for x in range(0, image.width(), 8) for y in range(0, image.height(), 8))
        assert red == 0
        assert beside.opacity() == 1.0 and item.geometry().width() < FIGURE_SIZE[0]
    finally:
        widget.close()
        widget.deleteLater()


def test_axis_titles_with_subscripts_stay_inside_the_figure(plot) -> None:
    """pyqtgraph places an axis title a few pixels beyond the axis' outer edge; the figure keeps that room, so
    the lower part of "q_y (Å⁻¹)" is not cut off at the bottom edge."""
    from src.gimap.app.presentation.components.plot_publication import publication_layout

    item = plot.plot
    item.setLabel("bottom", "q<sub>y</sub> (Å⁻¹)")
    item.setLabel("left", "I<sub>net</sub> (counts)")
    restore = publication_layout(item)
    try:
        frame = item.boundingRect()
        for side in ("bottom", "left"):
            label = item.getAxis(side).label
            inside = label.mapRectToItem(item, label.boundingRect())
            assert frame.contains(inside), (side, inside, frame)
    finally:
        restore()
