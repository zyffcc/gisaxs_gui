"""Save All of Compare: both tables with their records, the plots and a README, in a new folder ``compare/``
(``compare_2/`` … when one is there) inside the folder chosen — nothing written before is replaced. When every row
is a sample (one curve each), the table of every series and the curves plot: samples have no frames, changes or
paths to save."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import QUrl
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.version import SOFTWARE

from ..application import METHOD, compared_range_text
from .samples import samples_only

FOLDER = "compare"
README = """GIMaP Compare - {when}
Written by {software}.
Series: {series}.

Files:
compare_series.csv (+ .json)  one row per series: frames, odd frames, stages, the frames by which half and 90 % of its
                              change had happened, its largest step (sudden or gradual), group, differences at the end
                              and at the start; the JSON record holds the method, the settings and every source file
compare_frames.csv (+ .json)  one row per frame of every series: odd and why, stage, place along the main changes
{changes}compare_paths.png             each series through main changes 1 and 2: o its first kept frame, filled square its last
compare_end_states.png        the mean intensity of the last frames of each series, over the compared range

{compared}
Method: {method}
"""
SAMPLES_README = """GIMaP Compare - {when}
Written by {software}.
Samples: {series}.

Files:
compare_series.csv (+ .json)  one row per sample: group and how far it is from every other; the JSON record holds the
                              method, the settings and every source file
compare_curves.png            the curve of each sample over the compared range

{compared}
Method: {method}
"""
CHANGE_LINE = "{name}{pad}how far each series changed along main change {n} ({share} % of the variation), against {x}\n"
AGAINST = {"frame": "frame", "share": "the share of the series (0-1)", "time": "the time since its first frame (s)"}


def _new_folder(parent: Path) -> Path:
    folder, number = parent / FOLDER, 1
    while folder.exists():
        number += 1
        folder = parent / f"{FOLDER}_{number}"
    return folder


class CompareSaveAllMixin:
    """Needs the savers of ``CompareRenderMixin`` (``save_series_table``, ``save_frames_table``, ``_save_plot``,
    ``_written``), the plots, ``component_combo``, ``x_axis_combo``, ``comparison`` and ``comparison_current()``."""

    def save_all(self, folder=None) -> Optional[Path]:
        if self.comparison is None:
            return None
        if not self.comparison_current():
            self._status(lambda: tr("The series or settings changed: save when they are compared again."), "warning")
            return None
        start = Path(self._suggest_export(FOLDER)).parent
        folder = folder or QFileDialog.getExistingDirectory(self, tr("Save All: Choose a Folder"), str(start))
        if not folder or not self.comparison_current():
            return None
        target = _new_folder(Path(folder))
        comparison, combo = self.comparison, self.component_combo
        shown = combo.currentIndex()
        self._saving_all = []  # ``_written`` collects instead of telling each file
        changes = ""
        only = samples_only(comparison)
        try:
            target.mkdir(parents=True)
            done = (self.save_series_table(target / "compare_series.csv") is not None
                    and (only or self.save_frames_table(target / "compare_frames.csv") is not None))
            for index in range(0 if only else min(2, combo.count())):
                if not done:
                    break
                combo.setCurrentIndex(index)  # the change plot along this main change
                name = f"compare_change_main{index + 1}.png"
                done = self._save_plot(self.change_plot, "change", target / name) is not None
                changes += CHANGE_LINE.format(name=name, pad=" " * max(1, 30 - len(name)), n=index + 1,
                                              share=f"{100.0 * float(comparison.explained[index]):.0f}",
                                              x=AGAINST.get(self.x_axis_combo.currentData(), "frame"))
            if done and not only and comparison.results[0].scores.shape[1] >= 2:
                done = self._save_plot(self.paths_plot, "paths", target / "compare_paths.png") is not None
            if done:
                name = "curves" if only else "end_states"  # (samples: their curves, no end states)
                done = self._save_plot(self.end_plot, name, target / f"compare_{name}.png") is not None
            if done:
                series = ", ".join(result.name if result.rows < 2 else f"{result.name} ({result.rows} frames)"
                                   for result in comparison.results)
                (target / "README.txt").write_text((SAMPLES_README if only else README).format(
                    when=datetime.now().strftime("%Y-%m-%d %H:%M"), software=SOFTWARE, series=series,
                    changes=changes, compared=compared_range_text(comparison), method=" ".join(METHOD.split())),
                    encoding="utf-8")
        except OSError as exc:
            done = False
            self._status(lambda error=str(exc): tr("Could not save: {error}").format(error=error), "error")
        finally:
            written, self._saving_all = self._saving_all, None
            if combo.currentIndex() != shown and shown >= 0:
                combo.setCurrentIndex(shown)
        if not done:
            return None  # the step that failed said why
        count = len(written) + sum(1 for path in written if path.suffix == ".csv") + 1  # records and README
        self._status(lambda: trf("Saved {n} files to {folder}.", n=count, folder=target.name), "ok", toast=True,
                     action=(tr("Open Folder"), lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))))
        self._export_folder = target.parent
        return target


__all__ = ["CompareSaveAllMixin"]
