"""Matplotlib rendering for XRR detector and curve projections."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from src.gimap.app.presentation.i18n import tr
from src.gimap.app.presentation.theme.figures import restyle_figure, theme_figure
from src.gimap.shared.figures import cjk_fallback

from .pixel_coordinates import image_extent, image_limits


class XrrPlotPresenter:
    def __init__(self, live_panel, curve_panel, *, on_detector_click):
        self.live_figure = Figure(figsize=(7, 5), tight_layout=True)
        self.live_canvas = FigureCanvasQTAgg(self.live_figure)
        self.live_axis = self.live_figure.add_subplot(111)
        live_panel.set_plot_widget(self.live_canvas)
        live_panel.show_empty()
        self.curve_figure = Figure(figsize=(7, 4), tight_layout=True)
        self.curve_canvas = FigureCanvasQTAgg(self.curve_figure)
        self.curve_axis = self.curve_figure.add_subplot(111)
        curve_panel.set_plot_widget(self.curve_canvas)
        curve_panel.show_empty()
        # Screen colours follow the light/dark theme; the exported CSV has no figure.
        theme_figure(self.live_figure, self.live_canvas)
        theme_figure(self.curve_figure, self.curve_canvas)
        self._live_panel = live_panel
        self._curve_panel = curve_panel
        self.live_canvas.mpl_connect("button_press_event", on_detector_click)

    def render_detector(
        self,
        image,
        full_shape,
        *,
        roi_center: tuple[float, float] | None,
        radius_px: int,
        direct_center: tuple[float, float],
        title: str,
    ) -> None:
        """Draw the frame of ``full_shape`` from ``image`` (the frame, or every n-th pixel of it).

        The axes, ``roi_center`` and ``direct_center`` are the pixels of the window (``pixel_coordinates``):
        pixel j is drawn over j…j+1, and a marker lies on the point its numbers name.
        """
        values = np.asarray(image, dtype=float)
        x_limits, y_limits = image_limits(full_shape)
        finite = values[np.isfinite(values)]
        if finite.size:
            low, high = np.nanpercentile(finite, (1.0, 99.5))
            if not np.isfinite(high) or high <= low:
                low, high = float(np.nanmin(finite)), float(np.nanmax(finite) + 1.0)
        else:
            low, high = 0.0, 1.0
        display = np.log1p(np.clip(values - min(0.0, low), 0.0, None))
        display_low = np.log1p(max(0.0, low - min(0.0, low)))
        display_high = np.log1p(max(1.0, high - min(0.0, low)))

        axis = self.live_axis
        axis.clear()
        axis.imshow(
            display,
            cmap="viridis",
            origin="upper",
            extent=image_extent(values.shape, full_shape),
            interpolation="nearest",
            vmin=display_low,
            vmax=display_high,
            aspect="equal",
        )
        axis.plot(
            [direct_center[0]],
            [direct_center[1]],
            marker="+",
            markersize=13,
            markeredgewidth=2,
            color="#00d9ff",
            label="Direct beam",
        )
        if roi_center is not None and np.isfinite(roi_center).all():
            circle = Circle(
                roi_center,
                max(0.55, float(radius_px)),
                fill=False,
                linewidth=2.0,
                edgecolor="#ff4d8d",
                label="Specular ROI",
            )
            axis.add_patch(circle)
            axis.plot(roi_center[0], roi_center[1], ".", color="#ff4d8d", markersize=4)
        axis.set_xlim(*x_limits)
        axis.set_ylim(*y_limits)
        axis.set_xlabel("Detector x (pixel)")
        axis.set_ylabel("Detector y (pixel)")
        axis.set_title(title)
        axis.legend(loc="upper right")
        # The title names the frame in the interface language and holds the file's name: Matplotlib's
        # own font has no Chinese glyphs (empty boxes), so such a title gets a font that has them.
        cjk_fallback(self.live_figure)
        restyle_figure(self.live_figure)
        self._live_panel.show_plot()
        self.live_canvas.draw_idle()

    def render_curve(self, result, *, log_y: bool) -> int:
        """Return the number of finite points omitted from an otherwise visible log plot."""
        axis = self.curve_axis
        axis.clear()
        if result is None or not result.points:
            restyle_figure(self.curve_figure)
            self._curve_panel.show_empty(tr("No XRR points"), tr("Run extraction to build the curve point by point."))
            self.curve_canvas.draw_idle()
            return 0
        qz = result.qz
        intensity = result.intensity
        omitted = 0
        if log_y:
            finite = np.isfinite(intensity)
            positive = finite & (intensity > 0)
            if not positive.any():
                self._curve_panel.show_empty(
                    tr("No positive intensities"),
                    tr("Turn off Log intensity to see zero and negative values. Check the table for missing points."),
                )
                return 0
            omitted = int(np.count_nonzero(finite & ~positive))
            # Break the line at missing or nonpositive points instead of clipping it to the axis.
            intensity = np.where(positive, intensity, np.nan)
        axis.plot(qz, intensity, "o-", color="#2f7ed8", markersize=4, linewidth=1.2)
        axis.set_xlabel("qz (Å⁻¹)")
        axis.set_ylabel(tr("Extracted intensity"))
        axis.grid(True, which="major")
        axis.grid(True, which="minor", alpha=0.45)
        if log_y:
            axis.set_yscale("log")
        restyle_figure(self.curve_figure)
        cjk_fallback(self.curve_figure)
        self._curve_panel.show_plot()
        self.curve_canvas.draw_idle()
        return omitted


__all__ = ["XrrPlotPresenter"]
