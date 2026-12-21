"""The beam centre of the right detector position, for frames of Combine Detector Positions.

A centre set by hand holds for every frame of the detector in the session (Beam centre ▸ Back to Profile Centre ends
it). After Combine Detector Positions the frames of one sample were taken at two or more detector positions, so one
centre cannot be right for all of them. The combined frame's record gives each moved frame's whole shift; with it the
Geometry step says, with a button that sets the right one:

* a **moved frame** shown with the beam centre of the reference (whose frames the combined one is on): where its own
  centre is (x − Δcol, y − Δrow);
* the **reference or the combined frame** shown with the centre of a moved frame (set by hand for it): where theirs is.

The shifts are known for frames combined in this session and for a combined frame opened (from its record).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.gimap.app.presentation.i18n import trf

MOVED_FRAME = ("Detector moved by {rows} rows, {cols} columns from {reference}, whose beam centre is in use: "
               "this frame's is at x {x}, y {y} px")
OTHER_POSITION = ("The beam centre in use was set for {moved}, taken with the detector moved by {rows} rows, {cols} "
                  "columns: this frame's is at x {x}, y {y} px")
POSITION_RAIL = "Beam centre of {name} in use (detector moved)"
USE_CENTRE = "Use This Frame's Beam Centre (x {x}, y {y} px)"
TOLERANCE_PX = 0.5
"""A centre within half a pixel of another position's is that one (the shifts are whole pixels)."""


def _key(path) -> str:
    return str(Path(path).resolve())


def positions_of(path, center, record=None) -> tuple[dict, dict]:
    """From the record of the combined frame ``path`` (``record``: its file name, as the frame's header gives it;
    default: the frame's name with ``.json``): ``(moved, same)``. ``moved``: each frame taken with the detector moved
    → (the reference's name, Δrow, Δcol, the reference's centre x, y, the other moved frames as in ``same``);
    ``same``: the reference and the combined frame → ((moved frame's name, Δrow, Δcol, x, y), …). ``center``: the
    reference's beam centre (x, y)."""
    import json

    if center is None:
        return {}, {}
    x, y = (float(value) for value in center)
    path = Path(path)
    try:
        source = path.parent / Path(record).name if record else path.with_suffix(".json")
        inputs = json.loads(source.read_text(encoding="utf-8"))["inputs"]
        reference = Path(inputs[0]["file"])
        files, shifts = [], []
        for item in inputs[1:]:
            rows, cols = int(item["applied_px"]["rows"]), int(item["applied_px"]["cols"])
            if rows or cols:
                files.append(_key(item["file"]))
                shifts.append((Path(item["file"]).name, rows, cols, x, y))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return {}, {}
    moved = {file: (reference.name, *shift[1:], tuple(other for other in shifts if other[1:3] != shift[1:3]))
             for file, shift in zip(files, shifts)}  # (frames at one position share a centre: not another's)
    same = {_key(reference): tuple(shifts), _key(path): tuple(shifts)} if shifts else {}
    return moved, same


class PositionCentreMixin:
    """Needs ``view_model``, ``position_note_label``, ``position_center_button``, ``set_session_center`` and
    ``reset_center``."""

    _moved_frames: dict = {}
    """Frames taken with the detector moved: path → (reference, Δrow, Δcol, the reference's centre x, y)."""
    _position_shifts: dict = {}
    """The reference and combined frames: path → ((moved frame, Δrow, Δcol, the reference's centre x, y), …)."""
    _position_target: Optional[tuple] = None

    def _connect_position_centre(self) -> None:
        self.position_center_button.clicked.connect(self._use_position_centre)

    def register_positions(self, path, center, record=None) -> None:
        """The frames of the combined frame ``path`` and their shifts (``center``: the reference's beam centre;
        ``record``: the name of its JSON record, ``positions_of``)."""
        moved, same = positions_of(path, center, record)
        self._moved_frames = {**self._moved_frames, **moved}
        self._position_shifts = {**self._position_shifts, **same}

    def position_note(self, analysis) -> str:
        """The Geometry step's note when the centre in use is that of another detector position (``""``: none); the
        sentence and the button under the beam centre say where this frame's is."""
        found = self._other_position(analysis)
        label, button = self.position_note_label, self.position_center_button
        if found is None:
            self._position_target = None
            label.hide()
            button.hide()
            return ""
        rail, sentence, target = found
        self._position_target = target
        label.setText(sentence)
        button.setText(trf(USE_CENTRE, x=f"{target[0]:.1f}", y=f"{target[1]:.1f}"))
        label.show()
        button.show()
        return rail

    def _other_position(self, analysis) -> Optional[tuple]:
        geometry = getattr(analysis, "geometry", None)
        if geometry is None:
            return None
        key = _key(analysis.path)
        combined = (analysis.metadata or {}).get("combined_positions")
        if combined and key not in self._position_shifts:
            profile = analysis.resolution.profile if analysis.resolution is not None else None
            if profile is not None:  # (a combined frame opened: the reference's calibration was copied beside it)
                self.register_positions(analysis.path, (profile.geometry.beam_center_x_px,
                                                        profile.geometry.beam_center_y_px), combined.get("record"))
        cx, cy = geometry.beam_center_x_px, geometry.beam_center_y_px
        entry = self._moved_frames.get(key)
        if entry is not None:
            reference, rows, cols, x, y, others = entry
            own = (x - cols, y - rows)
            if abs(cx - own[0]) <= TOLERANCE_PX and abs(cy - own[1]) <= TOLERANCE_PX:
                return None
            if abs(cx - x) <= TOLERANCE_PX and abs(cy - y) <= TOLERANCE_PX:
                return (trf(POSITION_RAIL, name=reference),
                        trf(MOVED_FRAME, rows=rows, cols=cols, reference=reference, x=f"{own[0]:.1f}",
                            y=f"{own[1]:.1f}"), own)
            for moved, other_rows, other_cols, *_centre in others:  # (three or more positions: another moved one's)
                if abs(cx - (x - other_cols)) <= TOLERANCE_PX and abs(cy - (y - other_rows)) <= TOLERANCE_PX:
                    return (trf(POSITION_RAIL, name=moved),
                            trf(OTHER_POSITION, moved=moved, rows=other_rows, cols=other_cols, x=f"{own[0]:.1f}",
                                y=f"{own[1]:.1f}"), own)
        for moved, rows, cols, x, y in self._position_shifts.get(key, ()):
            if abs(cx - (x - cols)) <= TOLERANCE_PX and abs(cy - (y - rows)) <= TOLERANCE_PX:
                return (trf(POSITION_RAIL, name=moved),
                        trf(OTHER_POSITION, moved=moved, rows=rows, cols=cols, x=f"{x:.1f}", y=f"{y:.1f}"), (x, y))
        return None

    def _use_position_centre(self) -> None:
        """This frame's centre: the profile's again when it is that one, else one set for this session."""
        target = self._position_target
        if target is None:
            return
        profile = self.view_model.center_state()["profile_center"]
        if profile is not None and abs(profile[0] - target[0]) < 1e-6 and abs(profile[1] - target[1]) < 1e-6:
            self.reset_center()
        else:
            self.set_session_center(*target)


__all__ = ["MOVED_FRAME", "OTHER_POSITION", "POSITION_RAIL", "PositionCentreMixin", "USE_CENTRE", "positions_of"]
