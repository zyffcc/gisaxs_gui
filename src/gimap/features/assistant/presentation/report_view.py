"""The run report as HTML: the model's findings per requested result and the computed tables.

Tables are rendered from the tool results (``RunResults``), never from text the
model wrote, so every number in them is the one the tools computed.
"""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

from src.gimap.app.presentation.i18n import translate
from src.gimap.shared.numbers import format_number, size_text as bound_size
from src.gimap.shared.orientation_notes import (
    CRYSTALLINITY_NOTE, POLE_DIAGNOSTIC, POLE_RESULT, coverage_warning, crystallinity_text, measured_f_text,
    one_direction_text, orientation_notes, polarization_text, TILT_SOLID_ANGLE, two_directions_found, two_fit_line,
)

from ..application.calibration_report import calibration_rms
from ..application.pipeline_layers import search_layers
from ..application.pipeline_phases import pole_estimate
from ..application.report_evidence import NOT_CHECKED, review_report
from ..application import BILLING_SUBSCRIPTION, GOALS, RunOutcome

STATUS_COLORS = {"done": "#2e7d32", "partial": "#ef6c00", "not_available": "#c62828"}
ITEM_TITLES = {
    "peaks": "Peak table",
    "orientation": "Orientation (in-plane vs out-of-plane)",
    "ring_orientation": "Ring orientation distribution",
    "crystallite_size": "Crystallite size",
    "gisaxs_cut": "GISAXS cut",
    "in_plane_spacing": "Length scale 2π/q*",
    "gisaxs_fit": "GISAXS fit",
    "other": "Other",
}
CHECK = "AI text is unverified. Check values, units and warnings in the tool results before citing them."
"""Shown only when part of the report has no calculation of this run behind it."""
WITHHELD = "AI text hidden: this run computed nothing it could rest on. Run the analysis before quoting it."
UNCHECKED_COLOR = "#888888"
"""Model text no calculation of this run backs: grey, legible on the light and the dark report background."""
UNCHECKED_STATUS = "#757575"
SIZE_HINT = "For size, select a resolved peak and check instrumental broadening before using the Scherrer result."
POOR_FIT = "poor_fit means the peak shape fits poorly. Check its width and any size derived from it."
CHINESE = {
    POOR_FIT: "poor_fit 表示峰形拟合欠佳。请复核该峰的宽度和由此得到的尺寸。",
    "Missing calculation": "缺少计算结果",
    CHECK: "AI 文字未经核实。引用前，请在工具计算结果中核对数值、单位和警告。",
    WITHHELD: "本次运行没有可作依据的计算结果，已隐藏 AI 文字。请先做相应的分析，再引用结果。",
    NOT_CHECKED: "未与本次计算结果核对",
    SIZE_HINT: "要估算晶粒尺寸，请选取可分辨的峰，核对仪器展宽后再使用谢乐公式的结果。",
    "Peak table": "峰位表",
    "Orientation (in-plane vs out-of-plane)": "取向（面内 vs 面外）",
    "Ring orientation distribution": "单个环的取向分布",
    "Crystallite size": "晶粒尺寸",
    "GISAXS cut": "GISAXS 水平切线",
    "Length scale 2π/q*": "特征长度 2π/q*",
    "GISAXS fit": "GISAXS 拟合",
    "Other": "其他",
    "done": "完成",
    "partial": "部分",
    "not available": "无法得到",
    "Summary": "摘要",
    "No report": "没有报告",
    "Why:": "原因：",
    "Evidence:": "依据：",
    "Computed results": "计算结果（来自工具）",
    "Caveats": "注意事项",
    "Suggestions": "建议",
    "Missing capabilities noted": "记录的缺失功能",
    "Files written": "写出的文件",
    "AI report": "AI 报告",
}
"""Fixed headings of a report requested in 中文; tables keep their units and symbols."""


def report_title(name: str, language: str = "English") -> str:
    """The saved report's title: the same whichever AI provider ran (the footer names the model)."""
    words = CHINESE if language == "中文" else {}
    return f"{words.get('AI report', 'AI report')} – {name}"


def _e(text) -> str:
    return html.escape(str(text if text is not None else ""))


def _n(value, digits: int = 4) -> str:
    return format_number(value, digits=digits)


def _table(headers, rows) -> str:
    head = "".join(f"<th align='left'>{_e(item)}</th>" for item in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table cellspacing='0' cellpadding='4' border='1'><tr>{head}</tr>{body}</table>"


LAYER_LINE = "Layer period: "


def _peak_tables(results, t, compact=False) -> str:
    parts = []
    for curve, search in results.peak_searches.items():
        title = f"<h4>Peaks of '{_e(curve)}' (q = {_n(search.x_range[0])}–{_n(search.x_range[1])} Å⁻¹)</h4>"
        if not search.peaks:
            parts.append(title + f"<p>{_e(search.reason)}</p>")
            continue
        rows = [
            [
                str(index + 1), format_number(peak.q, peak.q_err), format_number(peak.d, peak.d_err), format_number(peak.fwhm, peak.fwhm_err),
                _n(peak.height), _n(peak.area), _n(peak.snr, 3), _e(", ".join(peak.flags)),
            ]
            for index, peak in enumerate(search.peaks)
        ]
        warning = f"<p>{t(POOR_FIT)}</p>" if any("poor_fit" in peak.flags for peak in search.peaks) else ""
        hints = "".join(f"<li>{_e(LAYER_LINE + layer['text'])}</li>" for layer in search_layers(search))
        hints += "".join(f"<li>{_e(hint)}</li>" for hint in search.series)
        cut = (f"<p>{search.candidates} candidate peaks found; the {search.max_peaks} most prominent were fitted, and "
               "the series hints use these only.</p>") if search.truncated else ""
        headers = ["#", "q (Å⁻¹)", "d (Å)", "FWHM (Å⁻¹)", "height", "area", "SNR", "flags"]
        # Keep each number intact and the flags next to q in the narrow dock.
        groups = ((0, 1, 7), (0, 2, 3), (0, 4, 5, 6)) if compact else (range(len(headers)),)
        tables = "<br>".join(_table([headers[i] for i in cols], [[row[i] for i in cols] for row in rows])
                             for cols in groups)
        parts.append(title + tables + warning + cut + (f"<ul>{hints}</ul>" if hints else ""))
    return "".join(parts)


def _sector_table(results) -> str:
    if not results.sector_rows:
        return ""
    rows = [
        [
            _n(row.q), format_number(row.in_plane, row.in_plane_err), format_number(row.out_of_plane, row.out_of_plane_err),
            format_number(row.ratio, row.ratio_err), _e(row.preference), _e(row.note),
        ]
        for row in results.sector_rows
    ]
    return "<h4>In-plane versus out-of-plane</h4>" + _table(
        ["q (Å⁻¹)", "in-plane (net)", "out-of-plane (net)", "ratio out/in", "preference", "note"], rows
    )


def _ring_tables(results, language) -> str:
    def label(template):
        return (translate(template, "zh") or template) if language == "中文" else template

    def format_text(template, **values):
        return label(template).format(**values)

    parts = []
    for ring in results.rings:
        low, high = ring.q_window
        title = f"<h4>Ring q = {_n(low)}–{_n(high)} Å⁻¹</h4>"
        parts.append(title)
        pole = ring.pole_figure
        systematics = pole.get("systematics") or {}
        warning = coverage_warning(systematics, format_text, pole=pole)
        if ring.herman is not None and warning:
            parts.append("<p><strong>" + _e(warning) + "</strong></p>")
        reasons = ", ".join(label(reason) for reason in pole.get("quality_reasons") or ())
        two = pole.get("ok") and two_directions_found(systematics)
        if two:
            parts.append("<p>" + _e(one_direction_text(reasons, format_text)) + "</p>")
            parts.append("<p>" + _e(two_fit_line(systematics, format_text)) + "</p>")
        elif reasons:
            parts.append("<p>" + _e(label("Pole fit not determined ({reasons}).").format(reasons=reasons)) + "</p>")
        if pole.get("ok") and not two:
            estimate = label(POLE_DIAGNOSTIC if reasons else POLE_RESULT)
            parts.append("<p>" + _e(estimate.format(f=pole_estimate(pole, "herman"),
                                                    fraction=pole_estimate(pole, "oriented_fraction"))) + "</p>")
        crystallinity = crystallinity_text(pole.get("relative_crystallinity"), format_text)
        if crystallinity:
            parts.append("<p>" + _e(crystallinity + ". " + label(CRYSTALLINITY_NOTE)) + "</p>")
        settings = ring.orientation_settings
        if settings.get("min_exit_deg") is not None:
            selection = label("Excluded αf < {angle}°. Polarisation {factor}.").format(
                angle=f"{settings['min_exit_deg']:g}", factor=polarization_text(settings, format_text, label))
            if settings.get("tilt_solid_angle"):
                selection += " " + label(TILT_SOLID_ANGLE)
            parts.append("<p>" + _e(selection) + "</p>")
        notes = orientation_notes(settings, systematics, format_text)
        parts.extend("<p>" + _e(note) + "</p>" for note in notes)
        if ring.reason:
            parts.append(f"<p>{_e(ring.reason)}</p>")
            continue
        moment = (measured_f_text(ring.herman, ring.herman_err, systematics.get("range"),
                                  stat_label=label("stat"), isotropic=ring.herman_isotropic)
                  if ring.herman is not None else "–")
        maxima = "; ".join(
            f"|χ| = {_n(item['chi'], 3)}° (FWHM {_n(item['fwhm'], 3)}°)" for item in ring.maxima
        ) or "none above the noise"
        missing = ", ".join(f"{_n(a, 3)}–{_n(b, 3)}°" for a, b in ring.missing) or "none"
        parts.append(_table(
            ["texture", "Hermans f", "⟨cos²χ⟩", "maxima", "χ coverage", "unmeasured |χ|"],
            [[_e(ring.texture), _e(moment), _n(ring.cos2, 3), _e(maxima),
              f"{ring.coverage:.0%}", _e(missing)]],
        ))
    return "".join(parts)


def _size_table(results) -> str:
    if not results.sizes:
        return ""
    rows = []
    for size in results.sizes:
        if size.size is None:
            rows.append([_n(size.q), _n(size.fwhm), "–", _e(size.reason)])
            continue
        value = bound_size(size.size / 10.0, None if size.size_err is None else size.size_err / 10.0, size.lower_bound)
        rows.append([_n(size.q), _n(size.fwhm), value, _e(" ".join(size.notes[1:]))])
    return "<h4>Crystallite size (Scherrer, K = 0.9)</h4>" + _table(["q (Å⁻¹)", "FWHM (Å⁻¹)", "L (nm)", "note"], rows)


def _geometry_section(results, language) -> str:
    def label(template, **values):
        text = (translate(template, "zh") or template) if language == "中文" else template
        return text.format(**values)

    parts = []
    used = results.geometry_used
    if used:
        rows = [[
            _e(used.get("source", "")), _n(used.get("distance_mm")),
            f"{_n(used.get('beam_center_x_px'))}, {_n(used.get('beam_center_y_px'))}",
            _n(used.get("wavelength_angstrom")), _n(used.get("incidence_deg")) if used.get("incidence_deg") is not None else "–",
        ]]
        parts.append("<h4>Geometry used for this frame</h4>" + _table(
            ["from", "distance (mm)", "beam centre (px)", "λ (Å)", "αi (°)"], rows,
        ))
    if results.calibrations:
        rows = [
            [
                str(index), _e(item.get("standard", "")), _e(Path(str(item.get("source_image", ""))).name),
                str(item.get("matched_rings", "–")), _e(calibration_rms(item, label)) or "–", _e(item.get("confidence", "")),
                format_number(item.get("distance_mm"), (item.get("uncertainty") or {}).get("distance_mm")),
            ]
            for index, item in enumerate(results.calibrations)
        ]
        parts.append("<h4>Calibration fits</h4>" + _table(
            ["#", "standard", "image", "rings", label("Automatic fit residual"), "confidence", "distance (mm)"], rows,
        ))
    return "".join(parts)


_MARK = "<sup>†</sup>"


def _unchecked(body: str, unchecked: bool) -> str:
    """Model text that no calculation of this run backs: grey (with the † note below the report's text)."""
    return f"<div style='color:{UNCHECKED_COLOR}'>{body}</div>" if unchecked else body


def report_html(
    outcome: RunOutcome,
    *,
    cost: Optional[float] = None,
    elapsed: Optional[float] = None,
    language: str = "English",
    compact: bool = False,
) -> str:
    words = CHINESE if language == "中文" else {}

    def t(text: str) -> str:
        return _e(words.get(text, text))

    results = outcome.results
    review = review_report(results)
    report = review.report
    parts = []
    if report is not None:
        if review.needs_review:
            absent = review.unsupported + review.missing
            names = ", ".join(t(ITEM_TITLES[key]) for key in absent)
            parts.append(f"<h3>{t('Missing calculation')} — {names}</h3>")
            if review.withheld:
                parts.append(f"<p>{t(WITHHELD)}</p>")
            if "crystallite_size" in absent:
                parts.append(f"<p>{t(SIZE_HINT)}</p>")
            if not review.withheld:
                parts.append(f"<p><b>{t(CHECK)}</b></p>")
        if not review.withheld:
            parts.append(_unchecked(f"<h3>{t('Summary')}{_MARK if review.summary_unchecked else ''}</h3>"
                                    f"<p>{_e(report.summary)}</p>", review.summary_unchecked))
        for item in report.items:
            unchecked = item.item in review.unsupported and not review.withheld
            color = UNCHECKED_STATUS if unchecked else STATUS_COLORS.get(item.status, "#616161")
            label = item.status.replace("_", " ")
            parts.append(_unchecked(
                f"<h4>{t(ITEM_TITLES.get(item.item, item.item))} "
                f"<span style='background:{color}; color:white'>&nbsp;{t(label)}&nbsp;</span>"
                f"{_MARK if unchecked else ''}</h4>"
                f"<p>{_e(item.findings)}</p>"
                + (f"<p><i>{t('Why:')}</i> {_e(item.reason)}</p>" if item.reason else "")
                + (f"<p><small>{t('Evidence:')} {_e(item.evidence)}</small></p>" if item.evidence else ""),
                unchecked,
            ))
        if not review.withheld and (review.summary_unchecked or review.unsupported):
            parts.append(_unchecked(f"<p><small>† {t(NOT_CHECKED)}</small></p>", True))
    else:
        parts.append(f"<h3>{t('No report')}</h3><p>{_e(outcome.message)}</p>")
    sections = (
        ("geometry", _geometry_section(results, language)), ("find_peaks", _peak_tables(results, t, compact)),
        ("compare_sectors", _sector_table(results)), ("ring_orientation", _ring_tables(results, language)),
        ("crystallite_size", _size_table(results)),
    )
    tables = "".join(f"<a name='{name}'></a>{body}" for name, body in sections if body)
    if tables:
        parts.append(f"<h3>{t('Computed results')}</h3>" + tables)
    if report is not None and report.caveats:
        parts.append(f"<h3>{t('Caveats')}</h3><ul>" + "".join(f"<li>{_e(text)}</li>" for text in report.caveats) + "</ul>")
    if report is not None and report.suggestions:
        parts.append(
            f"<h3>{t('Suggestions')}</h3><ul>" + "".join(f"<li>{_e(text)}</li>" for text in report.suggestions) + "</ul>"
        )
    if results.feature_requests:
        parts.append(
            f"<h3>{t('Missing capabilities noted')}</h3><ul>"
            + "".join(f"<li>{_e(entry['capability'])}: {_e(entry['reason'])}</li>" for entry in results.feature_requests)
            + "</ul>"
        )
    if results.exports:
        parts.append(f"<h3>{t('Files written')}</h3><ul>" + "".join(f"<li>{_e(path)}</li>" for path in results.exports) + "</ul>")
    usage = outcome.usage
    footer = (
        f"{_e(outcome.model or 'model')} · {usage.input_tokens + usage.cache_read_input_tokens + usage.cache_creation_input_tokens:,} "
        f"input and {usage.output_tokens:,} output tokens"
    )
    if results.provider:
        footer = f"{_e(results.provider)} · {footer}"
    if outcome.billing == BILLING_SUBSCRIPTION:
        footer += " · your Claude plan" + (f" (≈ ${cost:.2f} at API prices)" if cost is not None else "")
    elif cost is not None:
        footer += f" · ≈ ${cost:.2f}"
    if elapsed is not None:
        footer += f" · {elapsed:.0f} s"
    parts.append(f"<p><small>{footer} · {len(outcome.steps)} tool calls · {_e(outcome.message)}</small></p>")
    return "".join(parts)


def requested_titles(goals) -> list[str]:
    return [GOALS[goal] for goal in goals]


__all__ = ["CHINESE", "ITEM_TITLES", "report_html", "report_title", "requested_titles"]
