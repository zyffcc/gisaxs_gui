"""The ring-orientation table of a finished GIWAXS run: one row per analysed ring with the measured Hermans f, its
systematic range and f_iso, the pole fit (oriented fraction, direction, width, χ²) or why it is not determined, the
shares of a ring with two directions, rDoC and the settings the ring was measured with (Physics and Methods 7.7,
7.11–7.13)."""

from __future__ import annotations

import csv
import io
import json
import math

from src.gimap.shared.orientation_notes import resolved_part, two_directions_found

COLUMNS = (
    "q (1/A)", "q low (1/A)", "q high (1/A)", "f measured", "f measured err (stat)", "f range low", "f range high",
    "f_iso", "texture", "pole fit", "model", "oriented fraction", "oriented fraction err", "oriented part resolved",
    "chi0 (deg)", "chi0 err (deg)", "chi0 set", "FWHM (deg)", "FWHM err (deg)", "reduced chi2",
    "fraction parallel", "fraction parallel err", "fraction parallel range low", "fraction parallel range high",
    "fraction perpendicular", "fraction perpendicular err", "fraction perpendicular range low",
    "fraction perpendicular range high", "fraction random", "fraction random err", "fraction random range low",
    "fraction random range high", "rDoC", "rDoC err", "background (counts/pixel)", "polarization",
    "polarization source", "min exit angle (deg)", "chi coverage")
"""Fractions are of the ring's crystallites (0–1); f, rDoC and the fractions carry their statistical 1σ; the range of
f is its systematic range over the measured selections and fills, that of a fraction over the exit-angle cut and the
background, each fit with its 1σ, given only where those settings move the fraction by more than its 1σ."""


def _number(value):
    if value is None:
        return ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    return "" if not math.isfinite(value) else f"{value:.6g}"


def _ends(limits) -> tuple:
    try:
        low, high = limits
    except (TypeError, ValueError):
        return "", ""
    return _number(low), _number(high)


def _row(ring: dict) -> list:
    pole = ring.get("pole_figure") or {}
    systematics = pole.get("systematics") or {}
    limits = systematics.get("range") or (None, None)
    window = ring.get("q_window") or (None, None)
    reasons = pole.get("quality_reasons") or ()
    status = ("no ring above the background" if pole.get("ring_not_determined")
              else "not determined: " + "; ".join(str(reason) for reason in reasons) if reasons
              else "determined" if pole.get("ok") else "not determined")
    two = systematics.get("two_directions") or {}
    shares = two if two_directions_found(systematics) and not two.get("reasons") else {}
    crystallinity = pole.get("relative_crystallinity") or {}
    return [
        _number(ring.get("q")), _number(min(window) if None not in window else None),
        _number(max(window) if None not in window else None), _number(ring.get("herman")),
        _number(ring.get("herman_err")), _number(limits[0]), _number(limits[1]), _number(ring.get("herman_isotropic")),
        ring.get("texture") or "", status, pole.get("model") or "", _number(pole.get("oriented_fraction")),
        _number(pole.get("oriented_fraction_err")), "yes" if resolved_part(pole) else "no",
        _number(pole.get("chi0_deg")), _number(pole.get("chi0_deg_err")),
        "yes" if "chi0_deg" in (pole.get("fixed") or ()) else "no", _number(pole.get("fwhm_deg")),
        _number(pole.get("fwhm_deg_err")), _number(pole.get("reduced_chi2")),
        *(cell for name in ("along_normal", "in_plane", "random") for cell in (
            _number(shares.get(name)), _number(shares.get(f"{name}_err")), *_ends(shares.get(f"{name}_range")))),
        _number(crystallinity.get("measured")), _number(crystallinity.get("measured_err")),
        _number(pole.get("background")), _number(pole.get("polarization")), pole.get("polarization_source") or "",
        _number(pole.get("min_exit_deg")), _number(ring.get("weighted_coverage")),
    ]


def ring_table_csv(report: dict) -> str:
    """The table of ``report["rings"]`` with the run's source, software and geometry in ``#`` lines; "" without
    an analysed ring."""
    rings = report.get("rings") or ()
    if not rings:
        return ""
    output = io.StringIO(newline="")
    output.write("# GIMaP ring orientation (fractions of the ring's crystallites; errors are statistical 1 sigma; "
                 "the ranges of f and of the fractions are systematic; a fraction's range is given where other "
                 "settings move it by more than its 1 sigma)\n")
    for key in ("frame", "frames", "software_version", "created", "inputs", "geometry", "error_model"):
        if key in report:
            output.write(f"# {key}: {json.dumps(report[key], ensure_ascii=False, default=str)}\n")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(COLUMNS)
    for ring in rings:
        writer.writerow(_row(ring))
    return output.getvalue()


__all__ = ["COLUMNS", "ring_table_csv"]
