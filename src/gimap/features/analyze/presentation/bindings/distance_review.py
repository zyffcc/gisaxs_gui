"""A header distance the calibration disagrees with (``shared/geometry/header_check``), settled in the Geometry step.

The Geometry step names the two distances and says what to do: the calibration was fitted on a standard and normally
holds, a header's distance is often the nominal motor setting; keep the calibration unless it comes from another
set-up, else choose the right one. Keep Calibration settles it for the session for one data folder, one calibration
file (path and SHA-256; a calibration without a file: its instrument profile) and one header distance: every frame of
that folder with that calibration and that header distance is settled without another click, while another folder
(a sibling too), another calibration or another header distance asks again. The step turns from “Check distance” to
settled, the automatic analysis decides instead of asking
(``geometry.header_distance_kept`` of its status), and the export record keeps both distances with the decision
(``header_distance_review``). The distance used is never changed here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.gimap.app.presentation.i18n import language_changed, trf
from src.gimap.app.presentation.theme import set_role
from src.gimap.shared.geometry.header_check import HEADER_DISTANCE_WHY, header_distance_disagreement

from ...application.geometry_checks import geometry_checks, header_conflicts
from .opened_calibration import frame_folder

KEPT_LINE = "Calibration kept: {used} mm is used; the file header's {header} mm is taken as nominal."
KEPT_STATUS = ("Calibration kept for the frames in {folder} with this calibration and a header distance of {header} mm "
               "(taken as nominal).")
KEPT, NOT_REVIEWED = "calibration kept", "not reviewed"
"""The decision the export record gives (``header_distance_review.decision``)."""


def calibration_identity(analysis) -> tuple:
    """The calibration file the geometry comes from (path, SHA-256); without one, its instrument profile."""
    profile = analysis.resolution.profile if analysis.resolution is not None else None
    if profile is None:
        return ("",)
    ref = profile.poni_reference or {}
    if ref.get("path") and ref.get("sha256"):
        return str(ref["path"]), str(ref["sha256"])
    return profile.name, profile.source


def distance_apart(analysis) -> Optional[dict]:
    """``{"header", "used", "percent"}`` (as printed) when the frame's header distance disagrees with the one used."""
    status, header, used, _member = geometry_checks(analysis)[0]
    return header_distance_disagreement(header, used) if status == "conflict" else None


class DistanceReviewMixin:
    """Needs ``distance_review``, ``distance_review_label``, ``keep_calibration_button``, ``load_poni_button``,
    ``view_model``, ``load_poni``, ``_show_geometry_state`` and ``_status``."""

    _kept_distances: Optional[set] = None

    def _connect_calibration_files(self) -> None:
        """Load .poni… and Keep Calibration of the Geometry step."""
        self._kept_distances = set()
        self.load_poni_button.clicked.connect(lambda _checked=False: self.load_poni())
        self.keep_calibration_button.clicked.connect(lambda _checked=False: self.keep_calibration())
        self.analysisShown.connect(self._show_distance_review)
        language_changed().connect(self._distance_review_language)  # a method: Qt drops it with the page

    def _distance_review_language(self, *_) -> None:
        self._show_distance_review(self.view_model.state.analysis)

    def _distance_key(self, analysis) -> tuple:
        """Data folder, calibration file and header distance: the scope of Keep Calibration."""
        header = geometry_checks(analysis)[0][1]
        return frame_folder(analysis.path), calibration_identity(analysis), float(header)

    def distance_kept(self, analysis) -> bool:
        """Whether the person kept the calibration against this frame's header distance (this session)."""
        apart = distance_apart(analysis) if analysis is not None and analysis.geometry is not None else None
        return apart is not None and self._distance_key(analysis) in (self._kept_distances or ())

    def _header_conflicts(self, analysis) -> tuple:
        """``header_conflicts`` with a distance the person kept the calibration against left out."""
        distance, wave = header_conflicts(analysis)
        return (distance and not self.distance_kept(analysis)), wave

    def keep_calibration(self) -> None:
        analysis = self.view_model.state.analysis
        apart = distance_apart(analysis) if analysis is not None and analysis.geometry is not None else None
        if apart is None:
            return
        self._kept_distances.add(self._distance_key(analysis))
        self._show_distance_review(analysis)
        self._show_geometry_state(analysis)
        self._status(trf(KEPT_STATUS, folder=Path(frame_folder(analysis.path)).name, header=apart["header"]), "ok")
        self.geometryReviewed.emit()

    def _show_distance_review(self, analysis) -> None:
        """The block in the Geometry step and the export record's ``header_distance_review``."""
        apart = distance_apart(analysis) if analysis is not None and analysis.geometry is not None else None
        kept = apart is not None and self.distance_kept(analysis)
        self.view_model.review_notes = {} if apart is None else {"header_distance_review": {
            "header_mm": float(apart["header"]), "used_mm": float(apart["used"]), "percent_apart": float(apart["percent"]),
            "decision": KEPT if kept else NOT_REVIEWED}}
        self.distance_review.setVisible(apart is not None)
        if apart is None:
            return
        self.distance_review_label.setText(trf(KEPT_LINE, **apart) if kept else trf(HEADER_DISTANCE_WHY, **apart))
        set_role(self.distance_review_label, "muted" if kept else "warning")
        self.distance_review_hint.setVisible(not kept)
        self.keep_calibration_button.setVisible(not kept)


__all__ = ["DistanceReviewMixin", "KEPT", "KEPT_LINE", "KEPT_STATUS", "NOT_REVIEWED", "calibration_identity",
           "distance_apart"]
