"""Reconcile structured AI claims with the run's actual outputs.

Presence of a result is necessary, never validation of a model's prose or
of the quality, completeness or interpretation of a measurement. A calculation
that ran and found nothing (a peak search without peaks, a size the peak
width does not determine) is a result too.

Nothing the model wrote is hidden while the run computed something: the parts
that cannot be matched to this run's results are marked (``unsupported``,
``missing``, ``summary_unchecked``) and shown as not checked. Only a report that
claims results of a run that computed nothing at all loses its text.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from .models import GOALS, AssistantReport, ReportItem, RunResults

NOT_CHECKED = "Not checked against this run's results"
"""The note beside the model's text that no calculation of this run backs."""


@dataclass(frozen=True)
class ReportReview:
    report: Optional[AssistantReport]
    unsupported: tuple[str, ...] = ()
    """Results the model reports as done or partial that no calculation of this run produced."""
    missing: tuple[str, ...] = ()
    """Requested results the model neither reported nor any calculation produced."""
    withheld: bool = False
    """The run computed nothing at all, yet the model reported results: its text is not shown."""

    @property
    def needs_review(self) -> bool:
        return bool(self.unsupported or self.missing)

    @property
    def summary_unchecked(self) -> bool:
        """The summary may repeat a claim no calculation backs (one of ``unsupported`` or ``missing``)."""
        return self.needs_review

    def record(self) -> dict:
        return {
            "unsupported": list(self.unsupported),
            "missing": list(self.missing),
            "summary_unchecked": self.summary_unchecked,
            "model_text_withheld": self.withheld,
            "check": "tool output present by result type only; model text is not verified",
        }


def _outputs(results: RunResults) -> dict[str, bool]:
    small = results.gisaxs
    fit = bool((small.get("fit") or {}).get("solutions"))
    return {
        "peaks": bool(results.peak_searches),
        "orientation": bool(results.sector_rows),
        "ring_orientation": bool(results.rings),
        "crystallite_size": bool(results.sizes),
        # Cut settings alone do not show that the curve was read.
        "gisaxs_cut": small.get("halves") is not None or "spacing" in small or fit,
        "in_plane_spacing": "spacing" in small,  # the search ran; ``None``: no length scale found
        "gisaxs_fit": fit,
    }


def _computed(results: RunResults, outputs: dict[str, bool]) -> bool:
    """Whether the run computed anything the report could rest on."""
    return any(outputs.values()) or bool(results.calibrations or results.geometry_used or results.pipeline)


def review_report(results: RunResults) -> ReportReview:
    report = results.report
    if report is None:
        return ReportReview(None)
    outputs = _outputs(results)
    declared = {item.item for item in report.items}
    unsupported = tuple(dict.fromkeys(
        item.item for item in report.items
        if item.item in GOALS and item.status != "not_available" and not outputs[item.item]
    ))
    missing = tuple(goal for goal in results.requested_goals if goal not in declared and not outputs[goal])
    withheld = bool(unsupported) and not _computed(results, outputs)
    if withheld:
        # Nothing to check any sentence against: keep only the structured statuses.
        items = tuple(
            ReportItem(item.item, "not_available" if item.item in unsupported else item.status, "", "", "")
            for item in report.items
        )
        report = AssistantReport("", items, (), ())
    if missing:
        omitted = tuple(ReportItem(goal, "not_available", "", "", "") for goal in missing)
        report = replace(report, items=report.items + omitted)
    return ReportReview(report, unsupported, missing, withheld)


__all__ = ["NOT_CHECKED", "ReportReview", "review_report"]
