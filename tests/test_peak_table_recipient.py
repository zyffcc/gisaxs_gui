"""Positions and their uncertainties must never become an intensity profile."""
from pathlib import Path

import pytest
from PyQt5.QtCore import Qt

from src.gimap.features.assistant.application.peak_export import peak_copy_csv, peak_table_csv
from src.gimap.features.compare.infrastructure.files import TextCurveReader
from src.gimap.features.fitting.infrastructure.adapters.curve_tables import inspect_curve_table
from src.gimap.features.fitting.infrastructure.adapters.workflow_v5 import read_curve
from tests.test_peak_copy import sample


def _write(path: Path, *, full=False, flags=True):
    report = sample(path.parent)
    report.update(header_incidence_deg=.321, header_wavelength_A=1.01, header_distance_mm=190.)
    report["geometry"].update(wavelength_A=1.31, distance_mm=190.)
    peak = report["peaks"][0]
    report["peaks"] = [dict(peak, q=i * .1, flags=["poor_fit"] if i == 12 and flags else [],
                            caveat="", phase="") for i in range(1, 13)]
    text = peak_table_csv(report) if full else peak_copy_csv(report, review_angle=False)
    path.write_text(text, encoding="utf-8-sig")
    return path


@pytest.mark.parametrize("reader", [read_curve, inspect_curve_table, TextCurveReader().read, TextCurveReader().read_table])
@pytest.mark.parametrize("full", [True, False])
def test_exported_peaks_are_never_intensity(tmp_path, reader, full):
    path = _write(tmp_path / "renamed.csv", full=full, flags=False)
    with pytest.raises(ValueError, match="peak table"):
        reader(path)


def test_full_and_extract_keep_independent_geometry_checks_and_all_rows(tmp_path):
    from src.gimap.shared.peak_tables import read_peak_table

    for full in (True, False):
        path = _write(tmp_path / "table.csv", full=full)
        table = read_peak_table(path)
        assert table.limited != full and len(table.rows) == 12
        assert table.checks == ("conflict", "within_tolerance", "conflict") and table.truncated
        assert table.rows[-1][-1] == "poor_fit" and not table.rows[0][-1]
        assert "private_label" not in repr(table)


def test_missing_checks_stay_unknown_and_broken_rows_cannot_look_complete(tmp_path):
    from src.gimap.shared.peak_tables import read_peak_table

    path = _write(tmp_path / "table.csv")
    body = "\n".join(s for s in path.read_text(encoding="utf-8-sig").splitlines() if not s.startswith("#"))
    path.write_text("# header_incidence=<unknown>\n" + body, encoding="utf-8")
    table = read_peak_table(path)
    assert table.checks == ("unverified",) * 3 and table.truncated is None
    for extra in ("1,2,3", body, "=SUM()," + body.splitlines()[-1].partition(",")[2]):
        path.write_text(body + "\n" + extra, encoding="utf-8")
        with pytest.raises(ValueError, match="peak table"):
            read_peak_table(path)
    for header in ("q (A^-1),I,sigma", "q (A^-1),sigma_q (A^-1),I", "q (A^-1),I_1,I_2"):
        path.write_text(header + "\n1,2,3\n2,3,4\n3,4,5\n", encoding="utf-8")
        assert read_peak_table(path) is None


def test_single_file_routes_show_read_only_table_without_loading_as_curve(tmp_path, monkeypatch):
    from src.gimap.app.presentation.peak_table import PeakTableDialog
    from tests.test_project import _window

    path = _write(tmp_path / "results.csv")
    w = _window()
    c = w.components
    seen = []

    def inspect(dialog):
        from src.gimap.app.presentation.components.table_copy import table_text
        seen.append(dialog.name)
        assert dialog.table.itemDelegate().displayText("2.567891234e-10", None) == "2.56789e-10"
        assert "0.30000000000000004" in table_text(dialog.table)
        assert dialog.table.model().rowCount() == 12
        assert dialog.table.model().index(11, 2).data() == "poor_fit"
        assert not dialog.table.model().index(0, 0).flags() & Qt.ItemIsEditable
        assert "conflict" in dialog.checks.text()
        assert "limit" in dialog.warning.text() and "I(q)" in dialog.note.text()
        return 0

    monkeypatch.setattr(PeakTableDialog, "exec_", inspect)
    try:
        assert c._start_curve_selection([str(path)])
        assert c.fitting_workspace.fit_page.open_curve_file(str(path))
        c.compare_page.add_files([str(path)])
        c.compare_page.add_dropped([path])
        assert seen == [path.name] * 4
        assert not c.compare_page.series and c.fitting_workspace.fit_page.session.curve is None
    finally:
        w.close()


def test_damaged_extract_is_still_refused_when_the_column_header_is_lost(tmp_path):
    from src.gimap.shared.peak_tables import read_peak_table

    path = _write(tmp_path / "table.csv")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    path.write_text("\n".join(line for line in lines if not line.startswith("q (")), encoding="utf-8")
    for reader in (read_peak_table, inspect_curve_table, TextCurveReader().read, read_curve):
        with pytest.raises(ValueError, match="peak table"):
            reader(path)


def test_one_dimensional_batch_cannot_fit_uncertainties_as_intensities(tmp_path):
    import numpy as np
    from src.gimap.features.fitting.infrastructure.adapters.workflow_v5 import run_workflow_job

    peaks = [dict(q=float(q), d_A=float(2 * np.pi / q), fwhm=.001, snr=40,
                  fit={"q_err": float(.0005 / (1 + q * 100)), "area": 21})
             for q in np.geomspace(.008, .34, 24)]
    path = tmp_path / "peaks.csv"
    path.write_text(peak_copy_csv({"peaks": peaks}, review_angle=False), encoding="utf-8")
    result = run_workflow_job({"output_dir": str(tmp_path / "out"), "files": [str(path)],
                               "options": {"q_unit": "A^-1"}}, lambda *a: None, lambda: False)
    assert result["summary"]["exit_code"] == 1 and not result["candidates"]
    assert "peak table" in result["records"][0]["error"]
    assert not list(tmp_path.rglob("solutions.json"))


def test_the_area_has_its_error_and_a_table_exported_before_it_is_still_read(tmp_path):
    """sigma_area follows area in both exports; a table without that column (exported earlier) is still recognised as
    a peak table and read with an empty sigma_area, never as a curve."""
    from src.gimap.shared.peak_tables import read_peak_table

    for full in (True, False):
        path = _write(tmp_path / "table.csv", full=full)
        header = next(line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.startswith("q ("))
        assert ",area,sigma_area,SNR," in header + ","
        assert len(read_peak_table(path).rows[0]) == 10
        earlier = path.read_text(encoding="utf-8-sig").splitlines()
        start = earlier.index(header)
        rows = [line.split(",") for line in earlier[start:]]
        index = rows[0].index("sigma_area")
        old = earlier[:start] + [",".join(row[:index] + row[index + 1:]) for row in rows]
        old_path = tmp_path / "earlier.csv"
        old_path.write_text("\n".join(old) + "\n", encoding="utf-8-sig")
        table = read_peak_table(old_path)
        assert len(table.rows) == 12 and table.rows[0][7] == "" and table.limited != full
        with pytest.raises(ValueError, match="peak table"):
            read_curve(old_path)
