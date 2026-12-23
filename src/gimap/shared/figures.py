"""Publication figures rendered with Matplotlib (no pyplot state).

The format follows the file suffix: PNG/TIFF (600 dpi raster), SVG or PDF
(vector).  Sizes default to one journal column (8.5 cm wide).  Used by the
Analyze and Fitting figure exports, so both look the same.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CM_PER_INCH = 2.54
CM = 1.0 / CM_PER_INCH
COLUMN_WIDTH_CM = 8.5
RASTER_DPI = 600
RASTER_SUFFIXES = frozenset({".png", ".tif", ".tiff", ".jpg", ".jpeg"})
GAP_FACTOR = 5.0
"""A step this many times the local point spacing is a gap in the data, not a step of the curve."""
FIGURE_FILE_FILTER = "PNG image (*.png);;TIFF image (*.tif);;SVG vector (*.svg);;PDF (*.pdf)"
"""Save-dialog filter for the formats :func:`save_figure` writes."""


def publication_figure(width_cm: float = COLUMN_WIDTH_CM, height_cm: float = COLUMN_WIDTH_CM * 0.75, *,
                       fixed_aspect: bool = False):
    """A detached figure (Agg canvas, constrained layout) of the given size in cm.

    ``fixed_aspect``: for an image drawn with square pixels (``aspect="equal"``) that does not fill the width
    of the room the layout gives its axes. The constrained layout then places labels and colour bar for the
    wrong box: a label cut off at the figure's edge, the picture off-centre. Matplotlib's “compressed” layout
    places them for the box that is drawn; the figure keeps its size. It also makes a colour bar no longer
    than that box, so an image much wider than tall is better left to the constrained layout.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(width_cm / CM_PER_INCH, height_cm / CM_PER_INCH),
                    layout="compressed" if fixed_aspect else "constrained")
    FigureCanvasAgg(figure)
    return figure


def style_publication_axes(axes) -> None:
    """Inward ticks on all sides, thin spines and 7–8 pt text (the labels of minor ticks too: a log axis spanning less
    than a decade labels them, at the default size otherwise)."""
    axes.tick_params(direction="in", top=True, right=True, labelsize=7, length=3, width=0.6)
    axes.tick_params(which="minor", direction="in", top=True, right=True, labelsize=7, length=1.8, width=0.5)
    for spine in axes.spines.values():
        spine.set_linewidth(0.6)
    axes.xaxis.label.set_size(8)
    axes.yaxis.label.set_size(8)


def break_at_gaps(x, y) -> tuple[np.ndarray, np.ndarray]:
    """``x, y`` with a NaN point inserted wherever the data has a gap, so a line is not drawn across it.

    A curve has no point for a bin without pixels (a detector gap, a masked χ range, the missing
    wedge); joining its neighbours draws data that was never measured. A gap is a step more than
    ``GAP_FACTOR`` times the local spacing — the larger of the typical spacing and the smaller of
    the steps just before and after (so the wider spacing of merged sparse bins is not a gap).
    Only for drawing: the values are unchanged and no point is added or removed.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    gaps = gap_steps(x)
    if gaps.size == 0:
        return x, y
    return np.insert(x, gaps + 1, np.nan), np.insert(y, gaps + 1, np.nan)


def gap_steps(x) -> np.ndarray:
    """The indices i at which the step from ``x[i]`` to ``x[i + 1]`` is a gap, as ``break_at_gaps`` finds them."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size < 3:
        return np.zeros(0, dtype=int)
    step = np.abs(np.diff(x))
    usable = np.isfinite(step) & (step > 0)
    if not usable.any():
        return np.zeros(0, dtype=int)
    typical = float(np.median(step[usable]))
    before = np.concatenate([[np.inf], step[:-1]])
    after = np.concatenate([step[1:], [np.inf]])
    local = np.minimum(before, after)
    local = np.where(np.isfinite(local), local, typical)
    return np.flatnonzero(usable & (step > GAP_FACTOR * np.maximum(local, typical)))


def gap_ranges(x) -> list[tuple[float, float]]:
    """The measured points on either side of each gap of ``x`` (``gap_steps``), ``[(before, after), …]``: the ranges
    a curve has no point in, as its CSV header and record name them."""
    x = np.asarray(x, dtype=np.float64).ravel()
    return [(float(x[i]), float(x[i + 1])) for i in gap_steps(x)]


CJK_FONTS = ("Microsoft YaHei", "Noto Sans SC", "Noto Sans CJK SC", "Source Han Sans SC", "SimHei",
             "PingFang SC", "Hiragino Sans GB", "PingFang HK", "Heiti TC", "Songti SC", "Arial Unicode MS",
             "WenQuanYi Zen Hei")
"""Fonts with Chinese glyphs, in order of preference (Matplotlib's own font has none). Matplotlib knows a
font collection by its first face only: on macOS that is “PingFang HK” for PingFang, never “PingFang SC”,
so the fonts every Mac has are named too (Hiragino Sans GB first: a Simplified Chinese design)."""


def _has_wide_text(text: str) -> bool:
    return any(ord(character) >= 0x2E80 for character in text)  # CJK and full-width punctuation


def cjk_fallback(figure, texts=None) -> int:
    """Texts of ``figure`` with Chinese characters get a Chinese font after Matplotlib's own, so they are
    not drawn as empty boxes (Matplotlib falls back glyph by glyph; Latin letters keep their font).

    Other texts are left as they are, so an English figure is unchanged. Returns how many texts changed.
    ``texts``: only these texts of the figure are looked at — for a figure drawn again many times a second
    (looking for every text builds every tick of every axis, a tenth of a second for a few axes).
    """
    from matplotlib import font_manager
    from matplotlib.text import Text

    candidates = figure.findobj(Text) if texts is None else [text for text in texts if text is not None]
    texts = [text for text in candidates if _has_wide_text(text.get_text() or "")]
    if not texts:
        return 0
    names = {font.name for font in font_manager.fontManager.ttflist}
    fallback = next((name for name in CJK_FONTS if name in names), None)
    if fallback is None:
        return 0
    for text in texts:
        family = text.get_fontfamily()
        text.set_fontfamily(list(dict.fromkeys([*family, fallback])))
    return len(texts)


def fit_axis_label(axes, *, smallest: float = 6.0) -> None:
    """The y label of ``axes`` within the height of its axes: broken before the parenthesis nearest its middle, then
    smaller (down to ``smallest`` pt). A long label of a short panel (a trace under a map, with the window it is of)
    ran off the figure."""
    figure, label = axes.figure, axes.yaxis.label
    if not label.get_text():
        return
    cjk_fallback(figure)  # (Chinese text measured and drawn in a Chinese font)

    def too_tall() -> bool:
        figure.canvas.draw()  # (the layout places the axes and the label)
        renderer = figure.canvas.get_renderer()
        return label.get_window_extent(renderer).height > axes.get_window_extent(renderer).height

    if not too_tall():
        return
    text = label.get_text()
    opens = [index + 1 for index in range(1, len(text) - 1) if text[index:index + 2] == " ("]
    opens += [index for index in range(1, len(text)) if text[index] == "（"]  # (a Chinese parenthesis)
    if opens and "\n" not in text:  # (before the parenthesis nearest the middle: two lines of a like length)
        cut = min(opens, key=lambda index: abs(index - len(text) / 2))
        label.set_text(text[:cut].rstrip() + "\n" + text[cut:])
    size = float(label.get_size())
    while too_tall() and size > smallest:
        size = max(smallest, size - 0.5)
        label.set_size(size)


def _broken(text: str) -> str:
    """``text`` on two lines, at the ", " or " (" nearest its middle (unchanged when it has neither or is broken)."""
    if "\n" in text:
        return text
    cuts = [index + 1 for index in range(1, len(text) - 1) if text[index:index + 2] in (", ", " (")]
    cuts += [index + 1 for index in range(1, len(text) - 1) if text[index] in "，；"]
    cuts += [index for index in range(1, len(text) - 1) if text[index] == "（"]  # (before the parenthesis)
    if not cuts:
        return text
    cut = min(cuts, key=lambda index: abs(index - len(text) / 2))
    return text[:cut].rstrip() + "\n" + text[cut:].lstrip()


def legend_within(owner, handles, *, columns: int, smallest: float = 5.0, **options):
    """A legend of ``handles`` on ``owner`` (axes or figure) that stays inside the figure: fewer columns (down to two),
    then long labels on two lines (from the most columns again, down to one), then a smaller font (down to
    ``smallest`` pt). The handles' own labels are left as they are. A phase named with an edited cell made the legend
    under the panel wider than the figure, and both its ends were cut off in the file."""
    from matplotlib.figure import FigureBase

    figure = owner if isinstance(owner, FigureBase) else owner.figure
    cjk_fallback(figure)
    size = float(options.pop("fontsize", 7.0))
    labels = [str(handle.get_label()) for handle in handles]
    most = max(1, min(columns, len(handles)))

    def place(ncols: int, names: list[str]):
        legend = owner.legend(handles=handles, labels=names, ncols=ncols, fontsize=size, **options)
        figure.canvas.draw()  # (the layout places the legend)
        box, width = legend.get_window_extent(figure.canvas.get_renderer()), figure.bbox.width
        return legend, box.x0 >= -0.5 and box.x1 <= width + 0.5

    broken = [_broken(label) for label in labels]
    trials = [(ncols, labels) for ncols in range(most, 1, -1)] + [(ncols, broken) for ncols in range(most, 0, -1)]
    legend = None
    for ncols, names in trials:
        if legend is not None:
            legend.remove()
        legend, inside = place(ncols, names)
        if inside:
            return legend
    while size > smallest:
        legend.remove()
        size = max(smallest, size - 0.5)
        legend, inside = place(1, broken)
        if inside:
            break
    return legend


def save_figure(figure, path: str | Path, *, dpi=None) -> Path:
    """Write ``figure``; raster formats at :data:`RASTER_DPI`, vector formats as vectors.

    Titles and labels in Chinese (the interface language) are written with a Chinese font."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raster = path.suffix.lower() in RASTER_SUFFIXES
    cjk_fallback(figure)
    if dpi is None and raster:
        dpi = RASTER_DPI
    figure.savefig(path, dpi=dpi)
    return path


__all__ = [
    "CJK_FONTS",
    "CM",
    "COLUMN_WIDTH_CM",
    "FIGURE_FILE_FILTER",
    "GAP_FACTOR",
    "RASTER_DPI",
    "break_at_gaps",
    "cjk_fallback",
    "fit_axis_label",
    "legend_within",
    "publication_figure",
    "save_figure",
    "style_publication_axes",
]
