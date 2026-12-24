"""Export part of the Analyze view model: curves, fit input, batches and figures."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Optional

from src.gimap.app.presentation.i18n import current_language, tr

from ..application import (
    AnalysisRequest,
    CorrectSeriesFrame,
    FrameAnalysis,
    SeriesMap,
    export_series_map,
    export_series_stages,
    export_series_track,
    write_frame_images,
    row_label,
    series_row,
)
from ..application.gisaxs_model_free import numbers_without_model
from ..application.series_reproduction import spool_row

EXPORT_FOLDER = "gimap_analysis"
EXPORT_FOLDER_KEY = "export_folder"
"""The folder Export Curves… wrote to last (settings ``analyze``): where its question starts next time."""


class ExportedFiles(list):
    """Exported paths with an optional native Series row from the same reduction (no second read)."""

    def __init__(self, paths: list[Path], *, live_key: str, live_row: Optional[tuple], live_error: str = ""):
        super().__init__(paths)
        self.live_key, self.live_row = live_key, live_row
        self.live_error = live_error


class ExportModelMixin:
    """Needs ``state``, ``_analyze_frame``, ``_export``, ``figures``, ``fit_side`` and ``request_for``."""

    export_nxcansas = False
    """Export, the curves of a plot and the export while watching also write the curves against q as NXcanSAS
    (the Export step's “Also as NXcanSAS (.h5)”)."""

    _series_recipe_dir = None

    @property
    def series_spool(self):
        directory = self._series_recipe_dir
        return None if directory is None else directory.name

    def begin_series_spool(self, *, replace_existing):
        if replace_existing:
            self.release_series_spool()
        if self._series_recipe_dir is None:
            self._series_recipe_dir = TemporaryDirectory(prefix="gimap-series-records-")

    def release_series_spool(self):
        if self._series_recipe_dir is not None:
            self._series_recipe_dir.cleanup()
            self._series_recipe_dir = None

    # -- export ------------------------------------------------------------------------

    export_notes: dict = {}
    """What the page knows that an export records too and the frame's analysis does not (an αi carried over from
    another folder and not yet kept for this one: ``bindings/incidence.py``)."""
    review_notes: dict = {}
    """What the person settled for the frame on screen (a header distance the calibration was kept against:
    ``bindings/distance_review.py``), recorded with the export too."""
    lattice_notes: dict = {}
    """The lattice drawn over the frame (``lattice_overlay``: the Lattice window, ``bindings/lattice.py``), recorded
    with the export so that a figure made from it says which structure and spacing were drawn."""

    def default_export_dir(self) -> Optional[Path]:
        path = self.current_path
        return path.parent / EXPORT_FOLDER if path is not None else None

    def last_export_folder(self) -> Optional[Path]:
        """The folder Export Curves… wrote to last (any session), while it is there; ``None``: none yet."""
        stored = self._read_setting("analyze", EXPORT_FOLDER_KEY, None)
        return Path(str(stored)) if stored and Path(str(stored)).is_dir() else None

    def remember_export_folder(self, folder: Path) -> None:
        if self.settings is not None:
            self.settings.set("analyze", EXPORT_FOLDER_KEY, str(folder))

    def settings_geometry_source(self, analysis):
        """The file the active geometry came from, only while that same profile is in use."""
        source = getattr(self, "_settings_geometry", None)
        if source and analysis is not None and analysis.resolution.profile == source[0]:
            return source[1]
        return None

    def export(self, destination: Optional[Path] = None, *, extra_metadata: Optional[dict] = None) -> list[Path]:
        analysis = self.state.analysis
        if analysis is None:
            raise ValueError("Open a frame first.")
        target = Path(destination) if destination is not None else self.default_export_dir()
        source = self.settings_geometry_source(analysis)
        if source:
            extra_metadata = {**(extra_metadata or {}), "settings_geometry_source": dict(source)}
        extra_metadata = {**(extra_metadata or {}), **self.export_notes, **self.review_notes,
                          **self.lattice_notes, **numbers_without_model(analysis)} or None
        # its curve for Fitting says the Cuts step's halves
        return self._export(analysis, target, extra_metadata, halves=self.fit_side, nxcansas=self.export_nxcansas,
                            methods_translate=tr if current_language() == "zh" else None)  # the Methods in both

    def export_q_map(self, path: Path) -> Path:
        analysis = self.state.analysis
        if analysis is None:
            raise ValueError("Open a frame first.")
        return self._export.q_map(analysis, Path(path))

    def series_row(self, request: AnalysisRequest, key: str) -> tuple:
        """Thread-safe: ``(x, intensity, x_label, row label, (path, frame_index))`` of one frame's curve."""
        analysis = self.analyze(replace(request, with_map=False))  # one curve per frame: no q map
        return self.series_row_of(analysis, key)

    def series_row_of(self, analysis: FrameAnalysis, key: str) -> tuple:
        """The same row of a frame already analysed (the one on screen): nothing is read again."""
        x, intensity, x_label = series_row(analysis, key)
        label = spool_row(self.series_spool, analysis, key, row_label(analysis, key))
        return x, intensity, x_label, label, (Path(analysis.path), int(analysis.frame_index))

    def cake(self, analysis: FrameAnalysis):
        """Thread-safe: the frame unwrapped onto χ–q."""
        return self._analyze_frame.cake(analysis)

    def export_cake(self, analysis: FrameAnalysis, cake, path: Path) -> Path:
        return self._export.cake(analysis, cake, Path(path))

    def export_curves(self, keys, destination: Path) -> list[Path]:
        """The named curves of the frame on screen, one CSV each, with the JSON record (and NXcanSAS when chosen)."""
        analysis = self.state.analysis
        if analysis is None or analysis.reduction is None:
            raise ValueError("Open a frame with a geometry first.")
        return self._export.curves(analysis, list(keys), Path(destination), {**self.export_notes, **self.review_notes} or None,
                                   nxcansas=self.export_nxcansas)

    def export_series_track(self, series: SeriesMap, track, path: Path, no_peak=()) -> Path:
        return export_series_track(self._export.writer, series, track, Path(path), no_peak=no_peak)

    def export_series_map(self, series: SeriesMap, path: Path) -> Path:
        return export_series_map(self._export.writer, series, Path(path))

    def export_series_stages(self, series: SeriesMap, stages, path: Path) -> Path:
        return export_series_stages(self._export.writer, series, stages, Path(path))

    def write_fit_input(self, folder: Optional[Path] = None) -> Path:
        """Write the curve for Fitting in ``folder`` (the folder Export writes to; ``None``: next to the data) and
        return its path."""
        analysis = self.state.analysis
        if analysis is None:
            raise ValueError("Open a frame first.")
        # The halves of the Cuts step go with the file (mean / q > 0 / q < 0; “both halves on |qy|” is for looking
        # and is not written): a folder of such files opens in Fitting ▸ In-situ series on them.
        return self._export.fit_input(analysis, folder or self.default_export_dir(), halves=self.fit_side)

    def analyze_and_export(
        self,
        request: AnalysisRequest,
        destination: Path,
        series=None,
        series_state: Optional[dict] = None,
        save_images: bool = False,
        live_key: Optional[str] = None,
    ) -> list[Path]:
        """Batch helper: reduce one file with a fresh load and export it.

        ``series`` applies the reference-peak corrections of an in-situ run;
        ``series_state`` (one dict per batch) carries the first frame's
        normalisation factor to the following frames.
        ``live_key`` adds its native curve row to a list-compatible ``ExportedFiles`` result, without
        reducing twice. A frame without that curve still exports its other results, with ``live_error``.
        """
        info: dict = {}
        if series is None or series.is_identity:
            analysis = self._analyze_frame(request)
        else:
            factor = None if series_state is None else series_state.get("factor")
            analysis, info = CorrectSeriesFrame(self._analyze_frame)(request, series, factor=factor)
            if series_state is not None and "normalization_factor" in info and not series.per_frame:
                series_state.setdefault("factor", info["normalization_factor"])
        if analysis.reduction is None:
            raise ValueError(analysis.messages[0] if analysis.messages else "No geometry.")
        written = self._export(analysis, Path(destination), {"series": info} if info else None, halves=self.fit_side,
                               nxcansas=self.export_nxcansas)
        if save_images and self.figures is not None:
            written.extend(self._save_frame_images(analysis, Path(destination)))
        if live_key is not None:
            if live_key == "default":
                live_key = "horizontal" if analysis.kind == "gisaxs" else "radial"
            try:
                row = self.series_row_of(analysis, live_key)
            except ValueError as exc:
                return ExportedFiles(written, live_key=live_key, live_row=None, live_error=str(exc))
            return ExportedFiles(written, live_key=live_key, live_row=row)
        return written

    def _save_frame_images(
        self, analysis: FrameAnalysis, destination: Path, *, detector: bool = True, q_map: bool = True,
        suffix: str = "png",
    ) -> list[Path]:
        """The detector frame and/or the q map as PNG next to the curves (each only when asked for)."""
        return write_frame_images(self.figures, analysis, destination, detector=detector, q_map=q_map, suffix=suffix)

    def save_image_figure(self, path: Path, image, **display) -> Path:
        """The image as displayed (log, colour map, levels) as a publication figure."""
        if self.figures is None:
            raise ValueError("Figure export is not available in this session.")
        return self.figures.write_image(image, Path(path), **display)

    def write_window_table(self, path: Path, result) -> Path:
        """The peaks of Fit Peaks in a Window as a table, with its record beside it."""
        from ..application.peak_window_table import write_window_table
        from ..application.peak_window_provenance import window_frame_record

        frame = window_frame_record(self.state.analysis, result.source, result.setup.curve)
        written = write_window_table(self._export.writer, result, Path(path), frame)
        self.remember_export_folder(Path(path).parent)
        return written

    def write_ring_spacing(self, path: Path, result, window, geometry) -> Path:
        """d of one peak along its ring (sectors of χ, d⊥ and d∥) as a table, with its record beside it."""
        from ..application.ring_spacing import write_ring_spacing

        written = write_ring_spacing(self._export.writer, result, window, geometry, Path(path))
        self.remember_export_folder(Path(path).parent)
        return written

    def write_phase_ranking(self, path: Path, record: dict) -> Path:
        """Rank Phases as a table, with its record (peaks, what was ranked) beside it."""
        from ..application.phase_ranking import write_phase_ranking

        written = write_phase_ranking(self._export.writer, Path(path), record)
        self.remember_export_folder(Path(path).parent)
        return written

    def save_map_and_trace_figure(self, path: Path, image, **parts) -> Path:
        """The Series map with the run along x and its trace under it (one figure, one x)."""
        if self.figures is None:
            raise ValueError("Figure export is not available in this session.")
        return self.figures.write_map_and_trace(image, Path(path), **parts)

    def save_image_and_plots_figure(self, path: Path, image, **parts) -> Path:
        """The image as shown and the plots (each plot's ``figure_state()``) as one figure, two columns wide."""
        if self.figures is None:
            raise ValueError("Figure export is not available in this session.")
        return self.figures.write_image_and_plots(image, Path(path), **parts)

    def save_curves_figure(self, path: Path, curves, **labels) -> Path:
        if self.figures is None:
            raise ValueError("Figure export is not available in this session.")
        if not curves:
            raise ValueError("The plot shows no curve.")
        return self.figures.write_curves(curves, Path(path), **labels)


__all__ = ["EXPORT_FOLDER", "ExportedFiles", "ExportModelMixin"]
