"""Analyze's Phases window and the phase steps of the automatic GIWAXS analysis.

- phases given to the page draw their reflections on the detector, the q map and I(q); the window lists the phases
  and the reflections, fits the pole figure of a reflection's ring and exports it as CSV with a JSON record;
- every text of the window has its Chinese;
- on the public P08 frame the automatic analysis with ``phases`` assigns the rings (a decision line, the peak rows,
  a report section) and fits the pole figure of each analysed ring next to its Hermans factor.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtWidgets import QFileDialog

from src.gimap.app.presentation.i18n import ZH, apply_language
from src.gimap.app.presentation.i18n.zh_indexing import INDEXING_ZH
from tests.test_analyze_workspace import _context, _done, _page
from tests.test_crystal_indexing import MAPI_CIF, PBI2_CIF
from tests.test_review_analyze_run_and_clear import _frames, _profiles

ANALYZE = Path(__file__).resolve().parents[1] / "src/gimap/features/analyze"
P08 = Path(__file__).parent / "data" / "external" / "giwaxs_p08_mapi"
FRAME, PONI = "S121_MAI_A2_00841.tif", "LaB6_2021_12_DESY_P08.poni"


def _close(page) -> None:
    page.tasks.wait(30)
    page.dispose()
    page.close()


def test_phases_are_drawn_listed_fitted_and_exported(tmp_path: Path, monkeypatch) -> None:
    apply_language("en")
    paths = _frames(tmp_path, 1)  # a synthetic GIWAXS frame with a ring at q = 1.1 Å⁻¹
    (tmp_path / "mapi.cif").write_text(MAPI_CIF, encoding="utf-8")
    page = _page(_context(_profiles()))
    try:
        page.set_mode_choice("giwaxs")
        page.add_paths([str(paths[0])])
        _done(page)
        assert page.reflection_count() == 0  # no phases: nothing drawn
        automation = page.automation()
        result = automation.set_phases([
            {"name": "cubic", "cell": (9.8935, 9.8935, 9.8935), "centring": "F", "orientation": "plane", "indices": (1, 1, 1)},
            str(tmp_path / "mapi.cif"),
        ])
        assert [phase["name"] for phase in result["phases"]] == ["cubic", "MAPbI3 (tetragonal)"]
        on_detector = page.reflection_count()
        assert on_detector > 0 and page._curve_reflections.shown > 0  # spots on the image, ring lines on I(q)
        for view in (1, 2):  # the q map, then the cake (made on the task runner)
            page.set_view(view)
            _done(page)
            assert page.reflection_count() > 0, view
        page.set_view(1)
        _done(page)
        found = automation.assign_peaks([{"q": 1.1, "q_err": 0.001, "fwhm": 0.04}])
        assert found["assignments"][0]["phase"] == "cubic" and found["assignments"][0]["hkl"] == "111"  # at 1.1000 Å⁻¹
        panel = page.open_indexing()
        assert panel.phase_table.rowCount() == 2 and panel.reflection_table.rowCount() > 10
        assert page.phases_button.isChecked()
        # Hide the second phase: its reflections leave the table and the image.
        panel.phase_table.cellWidget(1, 0).setChecked(False)
        assert all(panel.reflection_table.item(row, 0).text() == "cubic" for row in range(panel.reflection_table.rowCount()))
        # The pole figure of the ring at 1.1 Å⁻¹ (an isotropic ring: almost no oriented fraction).
        page.view_model.set_chi_window(1.07, 1.13)
        page.run_analysis()
        _done(page)
        panel.model_combo.setCurrentIndex(panel.model_combo.findData("gaussian_mosaic"))
        panel.fit_pole()
        _done(page)
        pole = page.indexing.last_pole
        assert pole is not None and pole.fit.ok and pole.fit.values["oriented_fraction"] < 0.2
        assert "oriented fraction" in panel.result_label.text() and panel.pole_plot.curve_count() >= 2
        reference = pole.fit.herman_isotropic
        result_text = panel.result_label.text()
        measured = next(line for line in result_text.splitlines() if "Measured f =" in line)
        assert f"Isotropic reference f_iso = {reference:#.3g}" in measured
        for end in ("min", "max"):
            assert pole.systematics["range_sources"][end]["scenario"] in result_text
        target = tmp_path / "out" / "film_pole_figure.csv"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_args, **_kw: (str(target), "")))
        panel.export_button.click()
        text = target.read_text(encoding="utf-8")
        assert "# columns: chi_deg  N  sigma  measured  model" in text and len(text.splitlines()) > 90
        # Save ▸ Plot as Figure… writes the pole figure as shown (light colours), named for the frame.
        figure = tmp_path / "out" / "film_pole_figure.png"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_args, **_kw: (str(figure), "")))
        assert panel.pole_plot.save_button.isEnabled()
        panel.pole_plot.saveFigureRequested.emit()
        assert figure.exists() and figure.stat().st_size > 1000
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *_args, **_kw: (str(target), "")))
        summary = next(line for line in text.splitlines() if line.startswith("# pole figure summary:"))
        assert "measured f =" in summary
        assert float(summary.split("f_iso = ")[1].replace("−", "-")) == pytest.approx(reference, rel=.005)
        record = json.loads((tmp_path / "out" / "film_indexing.json").read_text(encoding="utf-8"))
        assert record["pole_figure"]["model"] == "gaussian_mosaic"
        assert record["pole_figure"]["herman_isotropic"] == reference
        csv_record = next(line.removeprefix("# pole figure: ") for line in text.splitlines()
                          if line.startswith("# pole figure: "))
        assert json.loads(csv_record)["herman_isotropic"] == reference
        assert record["pole_figure"]["values"]["oriented_fraction"] == pytest.approx(pole.fit.values["oriented_fraction"])
        assert [phase["name"] for phase in record["indexing"]["phases"]] == ["cubic", "MAPbI3 (tetragonal)"]
        assert record["analysis"]["geometry"]
        apply_language("zh", [panel])
        assert panel.windowTitle() == "物相与指标化" and panel.fit_button.text() == "拟合极图"
        assert f"各向同性参考值 f_iso = {reference:#.3g}" in panel.result_label.text()
        for end in ("min", "max"):
            assert ZH[pole.systematics["range_sources"][end]["scenario"]] in panel.result_label.text()
        panel.refresh()
        assert panel.phase_table.item(0, 4).text() == "(1 1 1) 平行于衬底"
        apply_language("en", [panel])
        # The frame analysed again (here at another αi): the figure of the analysis before goes, and Export has none.
        page._use_incidence(0.3)
        _done(page)
        assert page.indexing.last_pole is None and panel.pole_plot.curve_count() == 0
        assert panel.result_label.text() == "The frame was analysed again: press Fit Pole Figure for its pole figure."
    finally:
        apply_language("en")
        _close(page)


def test_every_text_of_the_phases_window_has_its_chinese() -> None:
    sources = [ANALYZE / name for name in (
        "presentation/views/indexing_view.py", "presentation/indexing_panel.py", "presentation/indexing_texts.py",
        "presentation/bindings/indexing.py", "application/pole_figure.py", "domain/ring_background.py",
        "domain/crystal/phase_library.py", "presentation/bindings/project.py", "presentation/cell_system.py",
        "presentation/views/phase_ranking_view.py", "presentation/phase_ranking_dialog.py",
        "application/phase_ranking.py")]
    text = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    for english, chinese in INDEXING_ZH.items():
        assert ZH[english] == chinese, english
        assert english.split("{")[0][:28] in text, english


def test_assignment_and_pole_fit_warnings_are_visible_in_both_languages():
    from src.gimap.features.analyze.application.pole_figure import PoleFigure
    from src.gimap.features.analyze.domain.crystal.pole_figure import PoleFit
    from src.gimap.features.analyze.presentation.indexing_texts import pole_result_text
    from src.gimap.features.assistant.presentation.guided_tables import assignment_cells

    fit = PoleFit(True, "gaussian", values={"fwhm_deg": 120.}, chi2_red=6.2, at_bound=("fraction_iso",),
                  converged=True)
    result = PoleFigure(fit, (0.98, 1.02), 1.2, "given", False, 0.0)
    peak = {"phase": "A", "hkl": "002", "ambiguous": True, "delta_q": -0.006, "relative_d": 0.006}
    try:
        for language, label, unmatched, headline, reasons in (
            ("en", "002 (ambiguous)", "Unassigned", "⚠ Pole fit not determined",
             ("reduced χ² exceeds 5", "FWHM exceeds 100°", "isotropic fraction at a bound")),
            ("zh", "002（多种可能）", "未指认", "⚠ 极图拟合未能确定取向",
             ("约化 χ² 大于 5", "半高宽大于 100°", "各向同性分数达到边界")),
        ):
            apply_language(language)
            cells = assignment_cells(peak)
            assert cells[1][0] == label and "Δd/d = +0.600%" in cells[2][1]
            assert assignment_cells({"phase": None})[0] == unmatched
            first = pole_result_text(result).splitlines()[0]
            assert first.startswith(headline) and all(reason in first for reason in reasons)
    finally:
        apply_language("en")


@pytest.mark.skipif(not (P08 / FRAME).is_file(), reason="the public P08 frame is not in this checkout")
def test_the_automatic_analysis_assigns_the_rings_and_fits_their_pole_figures(tmp_path: Path) -> None:
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.features.assistant.application import PipelineOptions, pipeline_markdown

    data = tmp_path / "data"
    data.mkdir()
    for name in (FRAME, PONI):
        shutil.copy2(P08 / name, data / name)
    (tmp_path / "mapi.cif").write_text(MAPI_CIF, encoding="utf-8")
    (tmp_path / "pbi2.cif").write_text(PBI2_CIF, encoding="utf-8")
    session = open_headless_session(data / FRAME, saved_profiles=False, out_dir=tmp_path / "out")
    try:
        report = session.run_pipeline(PipelineOptions(
            # Reproduce the notebook-angle pole-figure reference. The measured-angle
            # reduction has a different exit-angle cut and different Hermans coverage.
            calibration=str(data / PONI), incidence_deg=0.075, keep_incidence=True, follow_detection=True,
            phases=(str(tmp_path / "mapi.cif"), str(tmp_path / "pbi2.cif")),
        ))
        decision = next(item for item in report["decisions"] if item["what"] == "phase assignment")
        # 002 and 110 of the tetragonal cell both lie under the 1.0 Å⁻¹ peak: one label, by q, in every frame
        assert "MAPbI3 (tetragonal) 002/110" in decision["decision"] and "PbI2 001" in decision["decision"]
        assert "max(3 σ(q0), FWHM/2)" in decision["why"]
        rows = {round(row["q"], 2): row for row in report["peaks"]}
        assert rows[1.0]["hkl"] == "110" and abs(rows[1.0]["delta_q"]) < 0.006
        assert rows[1.0]["ambiguous"] and any(alt["hkl"] == "002" for alt in rows[1.0]["alternatives"])
        assert rows[1.0]["relative_d"] == pytest.approx(rows[1.0]["q_hkl"] / rows[1.0]["q"] - 1)
        assert report["phase_assignment"]["q_axis"]["kind"] == "kinematic"
        assert report["phase_assignment"]["phases"][1]["name"] == "PbI2"
        assert any(item["what"] == "pole figure" for item in report["decisions"])
        reliable = [peak for peak in report["peaks"] if not peak["caveat"] and "at_edge" not in peak["flags"]]
        largest = max(reliable, key=lambda peak: peak["fit"]["area"])
        marked = [ring["q"] for ring in report["rings"] if ring.get("strongest_by_area")]
        assert marked == pytest.approx([largest["q"]])
        for ring in report["rings"]:  # next to the Hermans factor of every analysed ring
            pole = ring["pole_figure"]
            assert ring.get("herman") is not None and pole["ok"]
            assert 0.0 <= pole["oriented_fraction"] <= 1.0 and pole["oriented_fraction_err"] >= 0.0
        markdown = pipeline_markdown(report)
        assert "## Phase assignment" in markdown and "pole figure (Gaussian + isotropic)" in markdown
        assert "## Refined unit cells" in markdown and "Metric rank 1/2" in markdown
        cell = report["cell_refinement"][0]
        assert cell["system"] == "tetragonal" and not cell["ok"]
        assert cell["metric_rank"] == 1 and cell["metric_parameters"] == 2
        assert {tuple(s["hkl"]) for s in cell["seeds"]} == {(2, 0, 2), (4, 0, 4)}
        assert cell["excluded"] and not cell["values"] and not cell["strain"]
        assert "Expanded sites per cell" in markdown and "CIF sum formula × Z" in markdown
        assert "## Crystal orientation" in markdown and "measured ring f" in markdown
        from src.gimap.features.assistant.application.pipeline_report import compact_report

        ring = compact_report(report)["crystal_orientation"][0]["rings"][0]
        assert "fitted" not in ring and "values" not in ring["components"][0]
        assert ring["components"][0]["hkl"] and ring["effective_dof"] > 0
        assert "Phases: the nearest reflection of the phases given" in markdown
        assert "ambiguous" in markdown and "Δd/d =" in markdown and "Å⁻¹ unassigned" in markdown
        assert session.page.reflection_count() > 0  # the phases given are drawn in Analyze too
    finally:
        session.close()


def test_a_cif_phase_shows_the_lattice_letter_of_its_space_group(tmp_path: Path) -> None:
    """A CIF phase's extinctions come from its symmetry operations: Centring shows the space group's letter (I of
    I4/mcm), greyed, instead of the P of a typed cell; the symmetry text has its own line below the controls."""
    from src.gimap.features.analyze.application.indexing import PhaseSpec
    from src.gimap.features.analyze.presentation.indexing_texts import centring_shown, lattice_letter

    cif = tmp_path / "mapi.cif"
    cif.write_text(MAPI_CIF, encoding="utf-8")
    page = _page(_context(_profiles()))
    try:
        page.indexing.add_cif(str(cif))
        page.indexing.add(PhaseSpec("typed", (6.0, 6.0, 6.0, 90.0, 90.0, 90.0), centring="F"))
        panel = page.open_indexing()
        panel.phase_table.selectRow(0)
        combo = panel.centring_combo
        assert combo.currentText() == "I" and not combo.isEnabled() and "space group" in combo.toolTip()
        # Its own line under the grid of controls (a style may draw a combo's frame a pixel past its cell: compare
        # with the combo's middle, not its last pixel).
        label = panel.symmetry_label
        assert label.parentWidget().layout().indexOf(label) > 0
        assert label.geometry().top() > panel.orientation_combo.geometry().center().y()
        panel.name_edit.setText("perovskite")
        panel.name_edit.editingFinished.emit()
        assert page.indexing.phases[0].name == "perovskite" and page.indexing.phases[0].centring == "P"  # unchanged
        panel.phase_table.selectRow(1)
        assert combo.currentText() == "F" and combo.isEnabled() and "typed in" in combo.toolTip()
        loose = PhaseSpec("loose", (6.0,) * 3 + (90.0,) * 3, space_group="Fm-3m", symmetry="none")
        assert centring_shown(loose)[:2] == ("", "No symmetry operations: every hkl is listed")
        assert lattice_letter(PhaseSpec("x", (6.0,) * 3 + (90.0,) * 3, space_group=" R -3 c H")) == "R"
        assert lattice_letter(PhaseSpec("x", (6.0,) * 3 + (90.0,) * 3)) == ""
    finally:
        _close(page)


def test_an_open_phases_window_follows_the_phases_and_settings_a_project_brings(tmp_path: Path) -> None:
    from src.gimap.features.analyze.application.indexing import PhaseSpec, saved_phase

    page = _page(_context(_profiles()))
    try:
        page.indexing.add(PhaseSpec("before", (6.0,) * 3 + (90.0,) * 3))
        panel = page.open_indexing()
        typed = saved_phase(PhaseSpec("from the project", (4.0, 4.0, 6.0, 90.0, 90.0, 120.0)))
        broken = {**typed, "name": "broken", "cell": [4.0, 4.0, -6.0, 90.0, 90.0, 120.0]}
        notes = page.restore_phases([typed, broken], {"q_max": 2.0, "refraction": True, "critical_angle_deg": 0.2})
        assert [panel.phase_table.item(row, 1).text() for row in range(panel.phase_table.rowCount())] == [
            "from the project"]
        assert len(notes) == 1 and "broken" in notes[0]  # refused when read, not when drawn
        assert panel.q_max_spin.value() == 2.0 and panel.refraction_check.isChecked()
        assert panel.critical_spin.isEnabled() and panel.critical_spin.value() == pytest.approx(0.2)
        page.restore_phases((), None)  # Close Project
        assert panel.phase_table.rowCount() == 0 and not panel.refraction_check.isChecked()
    finally:
        _close(page)


def test_a_cubic_cell_keeps_b_and_c_with_a_and_return_adds_no_phase(tmp_path: Path, monkeypatch) -> None:
    """Phases ▸ Selected Phase: the crystal system read from the cell ties b and c to a (greyed) for a cubic cell,
    another system frees them; Return in a cell length enters it and presses no button (not Add from CIF…)."""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QPushButton

    from src.gimap.features.analyze.presentation.cell_system import system_of, tied

    assert system_of((5.0, 5.0, 5.0, 90.0, 90.0, 90.0)) == "cubic"
    assert system_of((4.5, 4.5, 6.9, 90.0, 90.0, 120.0)) == "hexagonal"
    assert system_of((5.0, 5.0, 5.0, 60.0, 60.0, 60.0)) == "rhombohedral"
    assert system_of((5.0, 6.0, 7.0, 90.0, 101.0, 90.0)) == "monoclinic"
    assert tied((6.3, 1.0, 2.0, 80.0, 70.0, 60.0), "tetragonal") == (6.3, 6.3, 2.0, 90.0, 90.0, 90.0)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a, **_k: pytest.fail("Add from CIF… pressed"))
    page = _page(_context(_profiles()))
    try:
        panel = page.open_indexing()
        assert not any(button.isDefault() or button.autoDefault() for button in panel.findChildren(QPushButton))
        panel.add_cell_button.click()
        assert panel.system_combo.currentData() == "cubic"
        a, b, c = panel.cell_spins
        assert a.isEnabled() and not b.isEnabled() and not c.isEnabled()
        a.setValue(6.46)
        assert page.indexing.phases[-1].cell[:3] == pytest.approx((6.46, 6.46, 6.46))
        QTest.keyClick(a, Qt.Key_Return)  # (Add from CIF… would open its file dialog)
        assert len(page.indexing.phases) == 1
        panel.system_combo.setCurrentIndex(panel.system_combo.findData("tetragonal"))
        assert c.isEnabled() and not b.isEnabled()
        c.setValue(9.1)
        assert page.indexing.phases[-1].cell[:3] == pytest.approx((6.46, 6.46, 9.1))
        panel.phase_table.selectRow(0)  # selected again: the system read from the cell
        assert panel.system_combo.currentData() == "tetragonal"
    finally:
        _close(page)


def test_a_cif_cell_edited_renames_the_phase_and_its_peaks_say_both_spacing_differences() -> None:
    """A trial cell typed over a CIF's (here a = 6.9 Å over bulk PbTe's) renames the phase in every table, plot and
    report (``…, cell edited: a = 6.9 Å``), and each assigned peak also gives Δd/d against the CIF's own cell, so
    a match to the trial cell does not read as one to the published structure. The CIF's cell again: its name."""
    import math

    from src.gimap.features.analyze.application.indexing import assign_peaks, edited_name

    assert edited_name("X", (4.0, 4.0, 6.5, 90, 90, 120), (4.1, 4.1, 6.5, 90, 90, 120)) == "X, cell edited: a = 4 Å"
    assert edited_name("X", (4.0, 4.0, 6.5, 90, 90, 90), (4.0, 4.3, 6.5, 90, 90, 90)) == "X, cell edited: b = 4 Å"
    assert edited_name("X", (4.2, 4.2, 6.5, 90, 90, 90), (4.0, 4.3, 6.5, 90, 90, 90)) == (
        "X, cell edited: a = 4.2 Å, b = 4.2 Å")  # (b was not a in the CIF: kept)
    assert edited_name("X, cell edited: a = 4 Å", (4.1, 4.2, 6.5, 90, 91, 120), (4.1, 4.1, 6.5, 90, 90, 120)) == (
        "X, cell edited: b = 4.2 Å, β = 91°")
    assert edited_name("typed", (5.0,) * 3 + (90.0,) * 3, None) == "typed"
    cif = P08.parent / "giwaxs_xeuss_pbte" / "PbTe_bulk_reference.cif"
    page = _page(_context(_profiles()))
    try:
        page.indexing.add_cif(str(cif))
        base = page.indexing.phases[0].name
        own = page.indexing.phases[0].cell[0]
        panel = page.open_indexing()
        panel.phase_table.selectRow(0)
        panel.cell_spins[0].setValue(6.9)
        spec = page.indexing.phases[0]
        assert spec.name == f"{base}, cell edited: a = 6.9 Å" and spec.cell_edited
        assert panel.phase_table.item(0, 1).text() == spec.name
        q200 = 2 * math.pi / (6.9 / 2)
        record = assign_peaks([{"q": q200, "q_err": 1e-4, "fwhm": 0.01}], page.indexing.phases)["assignments"][0]
        assert record["phase"] == spec.name and record["relative_d"] == pytest.approx(0.0, abs=1e-9)
        assert record["relative_d_reference"] == pytest.approx(6.9 / own - 1.0, rel=1e-9)
        panel.cell_spins[0].setValue(own)
        assert page.indexing.phases[0].name == base and not page.indexing.phases[0].cell_edited
        record = assign_peaks([{"q": q200, "q_err": 1e-4, "fwhm": 0.5}], page.indexing.phases)["assignments"][0]
        assert "relative_d_reference" not in record
    finally:
        _close(page)


def test_the_unit_cell_tab_points_to_the_calibration_when_every_length_is_off_the_same_way() -> None:
    page = _page(_context(_profiles()))
    try:
        panel = page.open_indexing()
        fit = {"ok": True, "reason": "", "system": "cubic", "zero_shift": None, "zero_shift_error": None,
               "chi2_red": 1.2, "residuals": [{"hkl": (2, 0, 0), "q": 1.84, "sigma": 0.001, "residual": 0.0}],
               "values": {"a": 6.83}, "errors": {"a": 0.002}, "reference": {"a": 6.462}, "reference_errors": {},
               "strain": {"a": 0.057}, "strain_errors": {"a": 0.0003}, "q_axis": {}, "metric_rank": 1,
               "metric_parameters": 1, "excluded": [], "seeds": [], "uniform_change": (0.057, 0.057)}
        panel._cells = [fit]
        panel.cell_phase_combo.clear()
        panel.cell_phase_combo.addItem("PbTe")
        panel._show_cell()
        text = panel.cell_calibration_label.text()
        assert not panel.cell_calibration_label.isHidden() and "larger than the reference (+5.7 %)" in text
        assert "Distance from a known peak" in text
        assert panel.cell_fibre_label.text().startswith("± is from the peak positions alone: a wavelength 1 % off")
        panel._cells = [{**fit, "strain": {"a": 0.004}, "uniform_change": None}]
        panel._show_cell()
        assert panel.cell_calibration_label.isHidden()
        edited = {**fit, "phase": "PbTe", "phase_spec": {"cell": [6.9] * 3 + [90] * 3,
                                                         "reference_cell": [6.462] * 3 + [90] * 3}}
        panel._cells = [edited]
        panel._show_cell()
        text = panel.cell_calibration_label.text()
        assert "Starting cell edited from the CIF: a = 6.9 Å" in text and "(CIF a = 6.462 Å" in text
        assert "larger than the reference" in text
        from src.gimap.features.analyze.presentation.cell_refinement_panel import cell_notes

        notes = [template.format(**values) for template, values in cell_notes(edited)]  # what Export writes
        assert notes[0].startswith("Starting cell edited") and "Every cell length is larger" in notes[1]
    finally:
        _close(page)
