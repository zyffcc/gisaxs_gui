"""CSV of the measured GIWAXS peaks, their fit errors and candidate reflections."""

from __future__ import annotations

import csv
import io
import json
import math

from src.gimap.shared.geometry.header_check import (
    HEADER_DISTANCE_ITEM, HEADER_WAVELENGTH_ITEM, header_distance_disagreement, header_wavelength_disagreement,
    incidence_evidence,
)
from src.gimap.shared.peak_tables import EXTRACT, REGULAR
from src.gimap.shared.version import SOFTWARE


def reported_incidence(report):
    """Earlier reports kept the original angle only in the captured status table."""
    status = (report.get("tables") or {}).get("status") or {}
    header = status.get("header") or {}
    if "header_incidence_deg" in report:
        header = {"incidence_deg": report["header_incidence_deg"],
                  "incidence_source": report.get("header_incidence_source")}
    return incidence_evidence(header, (report.get("geometry") or {}).get("incidence_deg"))


def peak_table_csv(report: dict) -> str:
    """Use the numbers in the finished report, including unassigned peaks and ambiguous alternatives."""
    output = io.StringIO(newline="")
    # Keep the reduction and the indexing inputs with the table when it leaves the project.
    for key in ("frame", "frames", "software_version", "created", "inputs", "analysis_record",
                "geometry", "header_wavelength_A", "header_distance_mm", "mask", "peak_search", "error_model"):
        if key in report:
            output.write(f"# {key}: {json.dumps(_compact(key, report[key]), ensure_ascii=False)}\n")
    for key, value in reported_incidence(report).items():
        output.write(f"# {key}: {json.dumps(value, ensure_ascii=False)}\n")
    # Keep a compact decision when the report has no embedded Analyze record.
    measurement = report.get("incidence_measurement") or {}
    if measurement:
        fields = ("deg", "error_deg", "reference_deg", "reference_source", "override_deg", "override_source",
                  "applied_deg", "decision")
        evidence = {key: measurement[key] for key in fields if key in measurement}
        output.write(f"# incidence_measurement: {json.dumps(evidence, ensure_ascii=False)}\n")
    output.write(_check_lines(report))
    assignment = {key: value for key, value in (report.get("phase_assignment") or {}).items()
                  if key in ("phases", "rule", "q_axis")}
    output.write(f"# phase_assignment: {json.dumps(assignment, ensure_ascii=False)}\n")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(REGULAR)
    for peak in report.get("peaks") or ():
        fit = peak.get("fit") or {}
        writer.writerow((peak.get("q"), fit.get("q_err"), peak.get("d_A"), fit.get("d_err_A"),
                         peak.get("fwhm"), fit.get("fwhm_err"), fit.get("area"), fit.get("area_err"), peak.get("snr"),
                         peak.get("orientation"), peak.get("size_nm"), peak.get("size_is_lower_bound"),
                         peak.get("size_note"), ", ".join(peak.get("flags") or ()), peak.get("caveat"),
                         peak.get("phase"), peak.get("hkl"), peak.get("delta_q"), peak.get("ambiguous"),
                         peak.get("tentative"), json.dumps(peak.get("alternatives") or [], ensure_ascii=False)))
    return output.getvalue()


REPRODUCTION_ELSEWHERE = ("the recipe to repeat the reduction (its reference values, about 100-200 kB) is in the "
                          "report's record (Save Report..., report.json), not in this table")


def _compact(key, value):
    """The Analyze record without its reproduction recipe: the table keeps how the curve was made (geometry, mask,
    corrections, incidence), the report keeps how to repeat it (a header line of 0.2 MB opens badly)."""
    if key != "analysis_record" or not isinstance(value, dict) or "reproduction" not in value:
        return value
    return {**{name: item for name, item in value.items() if name != "reproduction"},
            "reproduction": REPRODUCTION_ELSEWHERE}


def _number(value):
    # Reject even numeric strings. A local identifier or spreadsheet formula can occur in a text field.
    return value if type(value) is int or (type(value) is float and math.isfinite(value)) else None


def geometry_checks(report):
    """Fixed status words only. Missing evidence cannot establish agreement."""
    geometry = report.get("geometry") or {}
    points = report.get("needs_attention") or ()

    def check(field, item, compare):
        if any(isinstance(point, dict) and point.get("item") == item for point in points):
            return "conflict"
        header = _number(report.get("header_" + field))
        used = _number(geometry.get(field))
        if header is None or used is None or header <= 0 or used <= 0:
            return "unverified"
        return "conflict" if compare(header, used) else "within_tolerance"

    return (check("wavelength_A", HEADER_WAVELENGTH_ITEM, header_wavelength_disagreement),
            check("distance_mm", HEADER_DISTANCE_ITEM, header_distance_disagreement))


def _check_lines(report):
    wavelength, distance = geometry_checks(report)
    line = f"# header_wavelength={wavelength} header_distance={distance}\n"
    incidence = reported_incidence(report)["header_incidence_status"]
    line += f"# header_incidence={incidence}\n"
    if "conflict" in (wavelength, distance, incidence):
        line += "# Verify conflicting geometry against the measurement log before comparing q or d.\n"
    return line


def peak_copy_csv(report: dict, *, review_angle: bool) -> str:
    """An extract for sharing, with no free text or local identifiers. Keep the full record separately."""
    output = io.StringIO(newline="")
    search = report.get("peak_search") or {}
    review_angle = review_angle or reported_incidence(report)["header_incidence_status"] == "conflict"
    output.write(f"# {SOFTWARE} GIWAXS peak extract; sources redacted; not for replay\n")
    output.write(f"# review_angle={str(bool(review_angle)).lower()} truncated={str(bool(search.get('truncated'))).lower()}\n")
    output.write(_check_lines(report))
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(EXTRACT)
    for peak in report.get("peaks") or ():
        fit = peak.get("fit") or {}
        values = (peak.get("q"), fit.get("q_err"), peak.get("d_A"), fit.get("d_err_A"),
                  peak.get("fwhm"), fit.get("fwhm_err"), fit.get("area"), fit.get("area_err"), peak.get("snr"))
        numbers = [_number(value) for value in values]
        flags = peak.get("flags") or ()
        codes = [key for key in ("at_edge", "resolution_limited", "overlap", "poor_fit") if key in flags]
        if (peak.get("caveat") or len(codes) != len(flags) or numbers[0] is None
                or any(v is not None and n is None for v, n in zip(values, numbers))):
            codes.append("review")
        writer.writerow((*numbers, " ".join(codes)))
    return output.getvalue()
