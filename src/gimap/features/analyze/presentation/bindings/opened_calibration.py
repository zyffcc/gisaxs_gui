"""A ``.poni`` opened together with frames — dropped with them, or selected with them in the open dialog — is their
calibration, as if chosen with Load .poni…: once the first of those frames is shown, the file is read, checked against
it and saved as the instrument profile used for them, its source saying it was opened with the frames
(``shared/geometry/calibration_origin``: ``opened_with_frames``; Analyze's records and the automatic analysis's
report keep that origin, so the run never calls it a calibration its search found). Nothing is asked while the frames
open: a file for another detector, or one without a wavelength, is not used and the status line says why. Several
``.poni`` files opened at once name no calibration: none is used.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.gimap.app.presentation.i18n import tr

SEVERAL = "Several .poni files were opened with the frames: none is used. Choose one with Load .poni…."
ONLY_CALIBRATION = "Open the frames together with the .poni, or open the frames first and choose Load .poni…."


def is_calibration(path) -> bool:
    return Path(str(path)).suffix.lower() == ".poni"


def frame_folder(path) -> str:
    """The resolved folder of a frame (or the folder itself), so a link in the path (macOS ``/var``) still matches."""
    path = Path(str(path))
    try:
        path = path.resolve()
    except OSError:
        pass
    return str(path if path.is_dir() else path.parent)


class OpenedCalibrationMixin:
    """Needs ``load_poni`` (``geometry_files``), ``_status``; ``_opened_calibration`` holds the file until the first of
    its frames is shown."""

    _opened_calibration: Optional[tuple[str, frozenset]] = None
    """``(the .poni, the folders of the frames it was opened with)`` until one of those frames is shown."""

    def _split_calibration(self, paths) -> tuple[list, Optional[str], Optional[str]]:
        """``(frames, the .poni opened with them, why none is taken)`` of what was opened."""
        calibrations = [str(path) for path in paths if is_calibration(path)]
        frames = [path for path in paths if not is_calibration(path)]
        if not calibrations:
            return frames, None, None
        if not frames:
            return frames, None, ONLY_CALIBRATION
        return frames, (calibrations[0] if len(calibrations) == 1 else None), (SEVERAL if len(calibrations) > 1 else None)

    def _hold_opened_calibration(self, calibration: Optional[str], frames) -> None:
        """Keep ``calibration`` for the frames just listed (from the folders of ``frames``)."""
        if calibration is None:
            self._opened_calibration = None
            return
        folders = frozenset(frame_folder(path) for path in frames)
        self._opened_calibration = (calibration, folders)

    def _use_opened_calibration(self, analysis) -> None:
        """When a frame of the folders the ``.poni`` was opened with is shown: use the file for it (once)."""
        held = self._opened_calibration
        if held is None or analysis is None:
            return
        path, folders = held
        if frame_folder(analysis.path) not in folders:
            return
        self._opened_calibration = None
        self.load_poni(path, opened=True)

    def _say_calibration_refused(self, why: Optional[str]) -> None:
        if why:
            self._status(tr(why), "warning")


__all__ = ["ONLY_CALIBRATION", "OpenedCalibrationMixin", "SEVERAL", "frame_folder", "is_calibration"]
