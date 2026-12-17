"""Distinguish a completed radial search from missing evidence in reports and tool replies."""

from src.gimap.shared.radial_peaks import MIN_POINTS

SKIPPED = "Peak search skipped · {points} of {minimum} required points"
FAILED = "Peak search failed"
MORE_DATA = "Check the mask and radial sampling. Use a higher resolution frame if needed."
RETRY = "Check the radial curve and the failed step, then run the analysis again."
EMPTY = "No peaks detected in this q range at the current thresholds"
CAUTION = "This does not rule out crystallinity."


def search_record(search):
    if search is None:
        return {"status": "failed", "peak_count": None}
    enough = search.points >= MIN_POINTS
    return {
        "status": "completed" if enough else "insufficient_points",
        "min_points": MIN_POINTS,
        "points": search.points,
        "peak_count": len(search.peaks) if enough else None,
    }


def search_problem(report, word=str):
    return problem_text(report.get("peak_search") or {}, word)


def problem_text(search, word=str):
    if search.get("status") == "failed":
        return word(FAILED)
    if search.get("status") == "insufficient_points":
        return word(SKIPPED).format(points=search["points"], minimum=search["min_points"])
    return ""


def no_detection(report):
    return (report.get("peak_search") or {}).get("status") == "completed" and not report.get("peaks")


def comparison_problem(start, end, word=str):
    for report, template in ((start, "Cannot compare peaks at the start. {reason}"),
                             (end, "Cannot compare peaks at the end. {reason}")):
        if reason := search_problem(report, word):
            return word(template).format(reason=reason)
    return ""
