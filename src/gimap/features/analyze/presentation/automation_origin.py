"""What the status of the frame on screen says of its calibration for the automatic analysis: who picked it
(``shared/geometry/calibration_origin``) and whether the person kept it against the header's distance
(``bindings/distance_review``), so the run neither calls a calibration opened with the frames one its search found
nor asks again about a distance already settled."""

from __future__ import annotations

from ..application.export_record import calibration_origin


class GeometryOriginAutomationMixin:
    """Needs ``_page`` (the Analyze page)."""

    def geometry_origin(self, analysis) -> dict:
        kept = getattr(self._page, "distance_kept", None)
        return {"calibration_origin": calibration_origin(analysis),
                "header_distance_kept": bool(kept(analysis)) if kept is not None else False}


__all__ = ["GeometryOriginAutomationMixin"]
