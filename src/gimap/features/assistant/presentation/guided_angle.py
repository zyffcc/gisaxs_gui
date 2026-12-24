"""αi under the bar above the image: the nominal angle, the frame estimate with its features, the angle in use, and
one click for either angle (Review αi).

The record is Analyze's (``status()["incidence_measurement"]``, ``analyze/application/incidence_record.py``): the
estimate of every feature, the agreeing group and its weights, the nominal angle and the decision.
"""

from __future__ import annotations

import math
from typing import Optional

from PyQt5.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from src.gimap.app.presentation import theme
from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.shared.geometry.incidence_support import (FEATURES, FRAME_SOURCE, adopted_from_frame, leading_feature,
                                                         supporting_features)
from src.gimap.shared.numbers import format_number

from .guided_text import label

FEATURE_LABELS = {"specular": "specular-like spot", "horizon": "shadow edge", "yoneda": "Yoneda band"}
SPOT_ON_BAND = "(on the Yoneda band's row: the band's crest unless αi equals its αc)"
"""A specular-like spot kept at the band's row for want of an αc (``frame_incidence._on_band``)."""
SOURCE_LABELS = {"entered": "Entered", "Analyze command bar": "Entered", "given": "Your answer", "the notes": "Notes",
                 "profile": "Instrument profile", FRAME_SOURCE: "Frame estimate, entered"}
"""Where a nominal αi came from (Analyze's ``nominal_incidence``, the run's sources); a source starting “file name”
is the frame's file name, any other the image header or its side file."""


def source_label(source: str) -> str:
    """The words for where a nominal αi came from (``SOURCE_LABELS``; ``""``: nominal)."""
    if not source:
        return tr("nominal")
    if "file name" in str(source):  # (one frame's, or "all summed file names")
        return tr("File name")
    return tr(SOURCE_LABELS.get(source, "Image header"))
IN_USE = {
    "disagreement": "frame estimate: two features each exclude the nominal αi",
    "measured": "frame estimate: no αi was given",
    "agreement": "nominal αi: the frame estimate agrees within 3σ",
    "uncorroborated": "nominal αi: the frame estimate rests on one feature",
    "user_override": "kept by request",
    "unresolved": "nominal αi: no frame estimate",
}
"""Why the angle in use is the one it is, by the record's decision."""
ADOPTED_IN_USE = "frame estimate, entered by request"
ADOPTED_LINE = "Entered αi {value}° · from the frame estimate (Use frame αi)"
REPLACED_LINE = "It replaces αi {value}° ({source})"


def nominal(record: dict) -> tuple[Optional[float], str]:
    """The nominal αi the record compares with and where it came from (``None`` without one)."""
    value = record.get("override_deg", record.get("reference_deg"))
    source = record.get("override_source", record.get("reference_source")) or ""
    if value is None or value <= 0:
        return None, ""
    return float(value), source_label(source)


def features_text(record: dict) -> str:
    """The features the frame estimate rests on: “specular-like spot only”, or “specular-like spot + Yoneda band”."""
    reference = nominal(record)[0]
    resolved = list(supporting_features(record))  # features of the agreeing group that resolve the angle on their own
    names = resolved or list(record.get("used_estimators") or ())
    if record.get("decision") in ("uncorroborated", "user_override", "disagreement") and reference is not None:
        names = list(supporting_features(record, reference)) or resolved  # those that exclude the nominal angle
    if not names and leading_feature(record):
        names = [leading_feature(record)]
    names = [name for name in names if name in FEATURE_LABELS]
    if len(names) == 1:
        return trf("{feature} only", feature=tr(FEATURE_LABELS[names[0]]))
    return " + ".join(tr(FEATURE_LABELS[name]) for name in names)


def kept_line(record: dict) -> str:
    """“Entered αi 0.075° kept · frame suggests 0.501 ± 0.012° (specular-like spot only)”: a nominal angle kept by request,
    or for want of a second feature, while the frame estimate differs by more than 3σ."""
    value, source = nominal(record)
    key = record.get("override_source", record.get("reference_source"))
    error = record.get("error_deg")  # the frame value as the Results line gives it (``0.501 ± 0.012``)
    frame = format_number(record["deg"], error) if error else f"{record['deg']:.4g}"
    values = dict(value=f"{value:g}", frame=frame, features=features_text(record))
    template = "Entered αi {value}° kept · frame suggests {frame}°" if SOURCE_LABELS.get(key) == "Entered" else \
        "αi {value}° ({source}) kept · frame suggests {frame}°"
    if values["features"]:
        template += " ({features})"
    return trf(template, source=source, **values)


def _feature_values(record: dict) -> str:
    shown = []
    for name in FEATURES:
        estimate = record.get(name)
        if not estimate:
            continue
        value = format_number(estimate["deg"], estimate["error_deg"]) + "°"
        if not estimate["deg"] > 3 * estimate["error_deg"]:
            value += " " + tr("(not resolved)")
        if name == "specular" and record.get("specular_on_band"):
            value += " " + tr(SPOT_ON_BAND)
        shown.append(f"{tr(FEATURE_LABELS[name])} {value}")
    return " · ".join(shown)


def comparison_lines(record: Optional[dict], used: Optional[float], given=(None, None)) -> list[str]:
    """The nominal αi, the frame estimate with its features, and the angle in use with why. ``given``: the αi of
    the bar and its source (``(value, source)``), said while no frame estimate names a nominal αi."""
    record = record or {}
    value, source = nominal(record)
    if value is None and given[0] not in (None, ""):
        try:
            value, source = float(given[0]), given[1] or ""
        except (TypeError, ValueError):
            value = None
        if value is not None and not (math.isfinite(value) and value > 0):
            value = None
    adopted = adopted_from_frame(record) and value is not None
    lines = [trf(ADOPTED_LINE, value=f"{value:g}") if adopted else
             trf("Nominal αi {value}° · {source}", value=f"{value:g}", source=source) if value is not None
             else tr("No αi given")]
    if adopted and record.get("replaced_deg") is not None:
        replaced = record.get("replaced_source") or ""
        lines.append(trf(REPLACED_LINE, value=f"{float(record['replaced_deg']):g}",
                         source=source_label(replaced)))
    if not record:
        lines.append(tr("No frame estimate yet · Run Automatic Analysis, or Measure from frame in the Geometry step"))
    elif record.get("deg") is not None:
        lines.append(trf("Frame estimate {value}° · {features}", value=format_number(record["deg"], record["error_deg"]),
                         features=features_text(record)))
    else:
        lines.append(tr("Frame estimate: no feature resolves the angle"))
    detail = _feature_values(record)
    if detail:
        lines.append(detail)
    if used is not None:
        why = ADOPTED_IN_USE if adopted and record.get("decision") == "user_override" else \
            IN_USE.get(record.get("decision"), "")
        if record.get("decision") == "unresolved" and value is None:
            why = "no αi given and no frame estimate"
        lines.append(trf("In use: αi {value}° · {why}", value=f"{used:.5g}", why=tr(why)) if why
                     else trf("In use: αi {value}°", value=f"{used:.5g}"))
    return lines


KEEP_NOMINAL_TIP = ("Keep the reference angle and answer the point on the frame's αi: ticks Keep entered αi (shown "
                    "also when the reference angle is already in use, to settle the point)")


class AngleReview(QWidget):
    """Review αi: what the bar's αi is made of, with Use frame αi and Keep nominal αi."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        self.text = label("", self)
        self.text.setObjectName("guidedAngleReview")
        layout.addWidget(self.text)
        row = QHBoxLayout()
        self.use_frame = QPushButton(self)
        self.use_frame.setObjectName("guidedUseFrameAngle")
        self.keep_nominal = QPushButton(self)
        self.keep_nominal.setObjectName("guidedKeepNominalAngle")
        self.edit = QPushButton(self)
        self.edit.setObjectName("guidedEditAngle")
        for button in (self.use_frame, self.keep_nominal, self.edit):
            row.addWidget(button)
        row.addStretch(1)
        layout.addLayout(row)
        self.hide()

    def show_record(self, record: Optional[dict], used: Optional[float], given=(None, None)) -> None:
        record = record or {}
        self.text.setText("\n".join(comparison_lines(record, used, given)))
        theme.set_role(self.text, "warning" if record.get("decision") == "uncorroborated" else None)
        frame, (value, _source) = record.get("deg"), nominal(record)
        self.use_frame.setVisible(frame is not None and (used is None or abs(used - round(frame, 3)) > 5e-4))
        if frame is not None:
            self.use_frame.setText(trf("Use frame αi {value}°", value=f"{round(frame, 3):g}"))
            self.use_frame.setToolTip(tr("Enter the frame estimate as αi for this frame and keep it"))
        self.keep_nominal.setVisible(value is not None and used is not None and (
            abs(used - value) > 1e-9 or record.get("decision") == "uncorroborated"))
        if value is not None:
            self.keep_nominal.setText(trf("Keep nominal αi {value}°", value=f"{value:g}"))
            self.keep_nominal.setToolTip(tr(KEEP_NOMINAL_TIP))
        self.edit.setText(tr("Edit αi…"))
        self.edit.setToolTip(tr("Type αi in the field of the bar above the image"))


__all__ = ["AngleReview", "comparison_lines", "features_text", "kept_line", "nominal"]
