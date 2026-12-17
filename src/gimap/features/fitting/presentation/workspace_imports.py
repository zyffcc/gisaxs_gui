"""Import selected curve tables into the ordinary batch-fitting workspace."""

from pathlib import Path

from PyQt5.QtWidgets import QDialog, QFileDialog

from src.gimap.app.presentation.peak_table import show_peak_table
from src.gimap.app.presentation.i18n import tr

from .curve_import import CurveImportDialog
from .single.page import CURVE_FILTER


class CurveImportMixin:
    """Composition of the import preview and the two fitting pages."""

    def import_curves(self, paths=None, *, on_accept=None) -> bool:
        """Stay on Start until the user confirms an import (``on_accept``: Start opened it; one curve then opens in
        Single analysis). A cancelled preview leaves both workspaces alone."""
        parent = self.ui if on_accept else self.context_container
        if self.series_page.running:
            self.series_page._status(tr("Stop the batch fit before importing curves."), "warning")
            return False
        if not paths:
            paths, _ = QFileDialog.getOpenFileNames(
                parent, tr("Import Curves"),
                str(self.fit_page._remembered("folder") or ""), CURVE_FILTER)
        if not paths:
            return False
        if show_peak_table(parent, paths):
            return True
        dialog = CurveImportDialog(
            paths, self.view_model.inspect_curve_table, parent,
            q_unit=self.fit_page.unit_setting(), folder_unit=self.fit_page.folder_unit(*paths))
        if (on_accept and len(paths) == 1 and self.fit_page.session.curve is None
                and not self.fit_page.reviewing_unit() and not self.fit_page.fit_running()):
            dialog.single_reader = self.view_model.read_series_curve
        try:
            if dialog.exec_() != QDialog.Accepted or dialog.import_plan is None:
                return False
            plan = dialog.import_plan
            unit = "nm" if plan.q_unit in {"nm", "nm^-1"} else "angstrom"
            if plan.unit_chosen:
                self.fit_page.remember_folder_unit(unit, *paths)
            if getattr(dialog, "single_curve", None) is not None:
                source = plan.sources[0]
                if not self.fit_page.show_imported_curve(source, dialog.single_curve):
                    return False
                on_accept()
                self.show_context("single")
                return True
            if self.series_page.open_imported_sources(
                    plan.sources, independent=plan.independent, q_unit=unit):
                self.fit_page._remember(folder=str(Path(paths[0]).parent))
                if on_accept:
                    on_accept()
                self.show_context("insitu")
                return True
            return False
        finally:
            dialog.dispose()
            dialog.deleteLater()
