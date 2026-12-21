"""An explicitly limited peak copy must not inherit the full local record."""
import csv
import json

from PyQt5.QtWidgets import QPushButton

from src.gimap.features.assistant.application import peak_export
from src.gimap.features.assistant.presentation.guided_analysis import GuidedAnalysis


def sample(folder):
    return dict(ok=True, procedure="giwaxs", frame=str(folder / "private_label.tif"),
                geometry={"source": "private_label.poni", "incidence_deg": .075},
                peak_search={"max_peaks": 12, "min_snr": 3., "truncated": True},
                incidence_measurement=dict(deg=.501, error_deg=.012, decision="user_override", reference_deg=.075),
                peaks=[dict(q=.044, d_A=142.8, fwhm=.003, snr=20., fit=dict(area=123., q_err=.001),
                            flags=["poor_fit"], phase="private_label", caveat="private_label")])


def test_limited_csv_uses_closed_fields_only(tmp_path):
    report = sample(tmp_path)
    full = peak_export.peak_table_csv(report)
    assert json.dumps(str(tmp_path))[1:-1] in full and "private_label.poni" in full  # the header line is JSON
    injection = "=private_label/secret"
    report.update(software_version=injection, notes=injection, inputs=[injection])
    ref = {"file": "calibration.poni", "path": str(tmp_path / "calibration.poni"), "sha256": "b7" * 32}
    report["geometry"]["poni_reference"] = ref
    report["analysis_record"] = {"input_sha256": [ref], "instrument_profile": {"poni_reference": ref}}
    report["peaks"][0].update(orientation=injection, flags=["poor_fit", injection], alternatives=[injection])
    report["peaks"].append(dict(q=1.2, fit=dict(area=injection), fwhm=float("inf")))
    text = peak_export.peak_copy_csv(report, review_angle=True)
    assert "private_label" not in text and str(tmp_path) not in text
    assert ref["file"] not in text and ref["sha256"] not in text
    assert "review_angle=true" in text and "truncated=true" in text
    rows = list(csv.DictReader(line for line in text.splitlines() if not line.startswith("#")))
    assert len(rows) == 2 and rows[0]["q (A^-1)"] == "0.044"
    assert rows[0]["area"] == "123.0" and rows[0]["sigma_q (A^-1)"] == "0.001"
    assert "poor_fit" in rows[0]["flags"] and "review" in rows[0]["flags"]
    assert rows[1]["area"] == rows[1]["FWHM (A^-1)"] == "" and "review" in rows[1]["flags"]


def test_peak_copy_preview_no_sidecars_no_overwrite_and_stale_guard(tmp_path):
    guided = GuidedAnalysis(lambda: None)
    report = sample(tmp_path)
    guided._finished(report)
    try:
        shortcut = guided.results.findChild(QPushButton, "guidedCopyPeaks")
        assert shortcut.isEnabled()
        guided.results.set_actions_enabled(False)
        assert not shortcut.isEnabled()
        from src.gimap.features.assistant.presentation.peak_copy import PeakCopyDialog
        first = PeakCopyDialog(guided, tmp_path)
        first.reject()
        assert not list(tmp_path.iterdir())
        dialog = PeakCopyDialog(guided, tmp_path)
        content = dialog.preview.toPlainText()
        assert dialog.preview.isReadOnly() and "private_label" not in content and "review_angle=true" in content
        dialog.accept()
        assert dialog.result() == dialog.Accepted
        assert list(tmp_path.iterdir()) == [tmp_path / "peaks_share.csv"]
        assert dialog.target.read_text(encoding="utf-8") == content
        second = PeakCopyDialog(guided, tmp_path)
        assert second.target.name == "peaks_share_2.csv"
        second.target.write_text("someone else's file", encoding="utf-8")
        second.accept()
        assert not second.result() and (tmp_path / "peaks_share_2.csv").read_text(encoding="utf-8") == "someone else's file"
        assert second.target.name == "peaks_share_3.csv"
        guided.report = dict(report)
        second.accept()
        assert not second.result() and not second.target.exists()
    finally:
        guided.results.close()
        guided.controls.close()
        guided.progress_panel.close()


def test_the_share_button_saves_only_the_preview(tmp_path, monkeypatch):
    from src.gimap.features.assistant.presentation import peak_copy

    guided = GuidedAnalysis(lambda: None)
    report = sample(tmp_path)
    guided._finished(report)
    calls = []

    def save(dialog):
        calls.append(dialog.content)
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(peak_copy.PeakCopyDialog, "exec_", save)
    monkeypatch.setattr(peak_copy, "saved_toast", lambda *_: None)
    try:
        guided.results.findChild(QPushButton, "guidedCopyPeaks").click()
        exports = tmp_path / "gimap_analysis"  # Analyze's export folder, never the data folder itself
        assert (exports / "peaks_share.csv").read_text(encoding="utf-8") == calls[0]
        guided.results.findChild(QPushButton, "guidedCopyPeaks").click()
        assert (exports / "peaks_share_2.csv").read_text(encoding="utf-8") == calls[1] == calls[0]
        assert len(list(exports.iterdir())) == 2 and list(tmp_path.iterdir()) == [exports]
        monkeypatch.setattr(guided, "_busy", lambda: True)
        guided.results.findChild(QPushButton, "guidedCopyPeaks").click()
        assert len(calls) == 2
    finally:
        guided.results.close()
        guided.controls.close()
        guided.progress_panel.close()


def test_write_failure_does_not_leave_a_truncated_peak_copy(tmp_path, monkeypatch):
    from pathlib import Path
    from src.gimap.features.assistant.presentation.peak_copy import PeakCopyDialog

    original = Path.open

    def disk_full(path, *args, **kwargs):
        handle = original(path, *args, **kwargs)
        if path.name == "peaks_share.csv" and handle.writable():
            write = handle.write

            def short_write(text):
                write(text[:7])
                raise OSError("disk full")

            handle.write = short_write
        return handle

    guided = GuidedAnalysis(lambda: None)
    guided._finished(sample(tmp_path))
    try:
        dialog = PeakCopyDialog(guided, tmp_path)
        monkeypatch.setattr(Path, "open", disk_full)
        dialog.accept()
        assert not dialog.result() and "disk full" in dialog.error.text()
        assert not list(tmp_path.iterdir())
    finally:
        guided.results.close()
        guided.controls.close()
        guided.progress_panel.close()


def test_peak_tables_keep_wavelength_warning_without_sharing_geometry(tmp_path):
    report = sample(tmp_path)
    report.update(header_wavelength_A=1.24213, header_distance_mm=159.124)
    report["geometry"].update(wavelength_A=1.54197, distance_mm=159.222)
    before = peak_export.peak_copy_csv(sample(tmp_path), review_angle=True)
    full = peak_export.peak_table_csv(report)
    copy = peak_export.peak_copy_csv(report, review_angle=True)
    for data in (full, copy):
        assert "header_wavelength=conflict header_distance=within_tolerance" in data
        assert "before comparing q or d" in data
    assert "1.24213" in full and "159.124" in full
    for secret in ("1.24213", "159.124", "1.54197", "159.222", "private_label"):
        assert secret not in copy
    assert [s for s in copy.splitlines() if not s.startswith("#")] == [
        s for s in before.splitlines() if not s.startswith("#")]


def test_missing_header_is_unverified_and_legacy_conflict_is_retained(tmp_path):
    report = sample(tmp_path)
    report["geometry"].update(wavelength_A=1.23, distance_mm=150.)
    for invalid in ("=identifier", "1.23", None, -1.0, False, float("inf"), float("nan")):
        report.update(header_wavelength_A=invalid, header_distance_mm=invalid)
        assert peak_export.geometry_checks(report) == ("unverified", "unverified")
        assert "identifier" not in peak_export.peak_copy_csv(report, review_angle=False)
    report["needs_attention"] = [{"item": "detector distance", "why": "private_label"}]
    assert peak_export.geometry_checks(report) == ("unverified", "conflict")
    report.update(header_wavelength_A=1.23, header_distance_mm=150.)
    assert peak_export.geometry_checks(report) == ("within_tolerance", "conflict")
    report["needs_attention"] = []
    report["header_distance_mm"] = 225.
    assert peak_export.geometry_checks(report) == ("within_tolerance", "conflict")


def test_the_full_table_keeps_how_the_curve_was_made_and_leaves_the_replay_recipe_to_the_report(tmp_path):
    """The recipe's reference values (some 0.2 MB) made one header line that spreadsheets open badly."""
    report = sample(tmp_path)
    report["analysis_record"] = {"corrections": {"solid_angle": True}, "reproduction": {"reference": "x" * 200_000}}
    full = peak_export.peak_table_csv(report)
    line = next(text for text in full.splitlines() if text.startswith("# analysis_record:"))
    record = json.loads(line.split(": ", 1)[1])
    assert record["corrections"] == {"solid_angle": True} and len(line) < 1000
    assert record["reproduction"] == peak_export.REPRODUCTION_ELSEWHERE and "report.json" in record["reproduction"]
