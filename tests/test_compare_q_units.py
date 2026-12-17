"""Cross-unit comparison must preserve the evidence for its common q axis."""
from pathlib import Path

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from src.gimap.features.compare.bootstrap import create_compare_service
from src.gimap.features.compare.domain import compare
from src.gimap.features.compare.infrastructure import TextCurveReader


def test_commented_q_units_are_normalised_before_odd_frame_detection(tmp_path: Path):
    service = create_compare_service()
    q = np.arange(1, 201) * .001
    for sample in "AB":
        folder = tmp_path / sample
        folder.mkdir()
        for i in range(1, 13):
            y = 24 + 800 * np.exp(-.5 * ((q - .055 - .001 * i) / .008) ** 2)
            x, intensity, unit = (q, y, "A^-1") if sample == "A" else (10 * q, 3 * y, "nm^-1")
            np.savetxt(folder / f"frame_{i}.dat", np.c_[x, intensity], header=f"q ({unit}) I", fmt="%.12g")
    series = [service.series_from_folder(tmp_path / name) for name in "AB"]
    np.testing.assert_allclose(series[1].x, q, rtol=1e-14)
    shape = compare(series)
    assert not any(result.odd for result in shape.results)
    assert shape.distance[0, 1] == pytest.approx(0, abs=1e-8)
    assert compare(series, shape_only=False).distance[0, 1] == pytest.approx(200)
    record = service.record(series, shape)
    assert record["series"][1]["inputs"][0]["q_unit"] == "nm"
    assert record["series"][0]["inputs"][0]["q_unit"] == "angstrom"


@pytest.mark.parametrize("heading,axis,factor", [
    ("# qy [nm⁻¹] I", "qy (Å⁻¹)", .1),
    ("# q in 1/nm", "q (Å⁻¹)", .1),
    ("# sample A-1\n# columns: q (1/A)  I (nm^-1)", "q (Å⁻¹)", 1),
    ("q (1/A),I,nm^-1", "q (Å⁻¹)", 1),
    ("# q in 1/nm\nchi (deg),I", "χ (°)", 1),
    ("# qz (1/nm) I\nq (1/A),I", "q (Å⁻¹)", 1),
])
def test_unit_applies_only_to_the_first_column(tmp_path, heading, axis, factor):
    file = tmp_path / "test.dat"
    file.write_text(heading + "\n1 2\n2 4\n3 8\n", encoding="utf-8-sig")
    x, _, label = TextCurveReader().read(file)
    assert label == axis
    np.testing.assert_allclose(x, np.arange(1, 4) * factor)


@pytest.mark.parametrize("heading, column", [
    ("Intensity I versus q for sample K-7", 1),  # a sentence: the columns are read by place
    ("# Sample K-7: I against q\n# q I sigma", 1),
    ("# q sigma I", 2),  # names: I is the third column
    ("q (1/A)  Intensity (a.u.)  Error", 1),
])
def test_a_description_line_is_not_taken_for_column_names(tmp_path, heading, column):
    file = tmp_path / "curve.dat"
    rows = np.array([[.01, 5., .3], [.02, 4., .2], [.03, 3., .1], [.04, 2., .1]])
    file.write_text(heading + "\n" + "\n".join(" ".join(map(str, row)) for row in rows) + "\n", encoding="utf-8")
    x, intensity, _ = TextCurveReader().read(file)
    np.testing.assert_allclose(x, rows[:, 0])
    np.testing.assert_allclose(intensity, rows[:, column])


def test_one_conflicting_unit_must_not_silently_drop_a_frame(tmp_path):
    for i, unit in enumerate(["A", "A", "nm"]):
        (tmp_path / f"frame_{i}.dat").write_text(f"# q in 1/A\n# q (1/{unit}) I\n1 2\n2 4\n3 8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="frame_2.dat"):
        create_compare_service().series_from_folder(tmp_path)


def _asked(monkeypatch, answer=None):
    """Stand in for the one question about files without a q unit; the names asked are recorded."""
    from src.gimap.features.compare.presentation import reading

    calls = []

    def ask(_parent, names):
        calls.append(list(names))
        return answer

    monkeypatch.setattr(reading, "ask_q_unit", ask)
    return calls


def test_files_without_a_unit_are_asked_about_once_and_compared_as_angstrom_until_chosen(tmp_path, monkeypatch):
    import json
    from src.gimap.app.presentation.i18n import apply_language
    from tests.test_compare import _close, _idle, _shown_page, _wait

    asked = _asked(monkeypatch)
    page = _shown_page()
    q = np.arange(1, 81) * .001
    ready = lambda: _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current())
    try:
        for folder, factor, title in [("A", 1, ""), ("B", 10, "q (1/nm) I")]:
            root = tmp_path / folder
            root.mkdir()
            for i in range(5):
                np.savetxt(root / f"{i}.dat", np.c_[factor * q, 30 + 8 * np.cos(q * 100 + .05 * i)], header=title)
            page.add_series(page.service.series_from_folder(root))
        ready()
        assert asked == [["A"]]  # once, for the series whose files state no unit
        assert page.comparison.names == ["A", "B"] and page.save_button.isEnabled()  # compared meanwhile
        assert "No q unit stated in the curve files of A: compared as Å⁻¹" in page.restore_note.text()
        assert page.restore_note.isVisible() and page.q_unit_button.isVisible()
        np.testing.assert_allclose(page.series[1].x, q, rtol=1e-14)
        assert page.comparison.distance[0, 1] == pytest.approx(0, abs=1e-8)
        path = page.save_series_table(tmp_path / "assumed.csv")
        assert "assumed" in path.read_text(encoding="utf-8") and "assumed" in path.with_suffix(".json").read_text(encoding="utf-8")
        page.hide()
        page.show()
        QApplication.processEvents()
        assert asked == [["A"]]
        project = tmp_path / "saved.gimap"
        state = json.loads(json.dumps(page.project_state(project)))
        assert "missing_q_unit" not in state["series"][0]
        page.change_missing_unit(page.series[0], "nm")
        ready()
        np.testing.assert_allclose(page.series[0].x, q / 10, rtol=1e-14)
        page.change_missing_unit(page.series[0], "angstrom")
        ready()
        np.testing.assert_allclose(page.series[0].x, q, rtol=1e-14)
        assert page.restore_note.isHidden()
        assert "Å⁻¹ for B" in page.summary_label.text() and "A · chosen for files without units: Å⁻¹" in page.summary_label.text()
        chosen = page.save_frames_table(tmp_path / "chosen.csv")
        assert json.loads(chosen.with_suffix(".json").read_text(encoding="utf-8"))["series"][0]["missing_q_unit"] == "angstrom"
        state = page.project_state(project)
        assert state["series"][0]["missing_q_unit"] == "angstrom"
        page.apply_project_state(state, project)
        ready()
        assert asked == [["A"]]  # the unit is in the project now
        assert page.comparison.distance[0, 1] == pytest.approx(0, abs=1e-8)
        apply_language("zh")
        page.refresh_language()
        assert "手动指定为 Å⁻¹" in page.summary_label.text() and "B 的 q 已从 nm⁻¹" in page.summary_label.text()
    finally:
        apply_language("en")
        _close(page)


def test_an_older_project_without_units_is_asked_once_and_keeps_the_answer_in_memory(tmp_path, monkeypatch):
    from tests.test_compare import _close, _idle, _shown_page, _wait

    asked = _asked(monkeypatch, "nm")
    q = np.arange(1, 81) * .001
    files = []
    for i in range(5):
        files.append(tmp_path / f"curve_{i}.dat")
        np.savetxt(files[-1], np.c_[q * 10, 30 + 8 * np.cos(q * 100 + .05 * i)])
    saved = (tmp_path / "older.gimap")
    page = _shown_page()
    try:
        page.apply_project_state({"series": [{"name": "B", "files": [str(path) for path in files]}]}, saved)
        _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current()
              and page.series[0].missing_q_unit == "nm")
        assert asked == [["B"]] and not saved.exists()  # opening never writes the project
        np.testing.assert_allclose(page.series[0].x, q, rtol=1e-14)
        assert page.restore_note.isHidden()
        assert page.project_state(saved)["series"][0]["missing_q_unit"] == "nm"
    finally:
        _close(page)

def test_only_files_without_units_use_the_series_choice(tmp_path):
    service = create_compare_service()
    q = np.arange(1, 81) * .001
    for i, unit in enumerate(["", "A^-1", "nm^-1"]):
        x = q if i == 1 else q * 10
        np.savetxt(tmp_path / f"curve_{i}.dat", np.c_[x, np.arange(80)],
                   header=f"q ({unit}) I" if unit else "")
    sample = service.series_from_files(list(tmp_path.glob("*.dat")), missing_q_unit="nm")
    np.testing.assert_allclose(sample.x, q)
    np.testing.assert_allclose(sample.image, [np.arange(80)] * 3, atol=1e-10)
    assert sample.file_q_units == (None, "angstrom", "nm")
    assert sample.missing_q_unit == "nm"


def test_an_older_project_whose_headers_state_nm_is_converted_and_said_once(tmp_path, monkeypatch):
    from src.gimap.app.presentation.components import visible_toasts
    from tests.test_compare import _close, _idle, _shown_page, _wait

    asked = _asked(monkeypatch)
    q = np.arange(1, 81) * .001
    files = []
    for i in range(5):
        files.append(tmp_path / f"curve_{i}.dat")
        np.savetxt(files[-1], np.c_[q * 10, 30 + 8 * np.cos(q * 100 + .05 * i)], header="q (1/nm) I")
    page = _shown_page()
    try:
        page.apply_project_state({"series": [{"name": "B", "files": [str(path) for path in files]}]})
        _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current())
        np.testing.assert_allclose(page.series[0].x, q, rtol=1e-14)
        assert not asked and page.restore_note.isHidden()
        text = "q of B read as nm⁻¹ from the file headers and converted to Å⁻¹."
        assert sum(text in toast.text() for toast in visible_toasts(page)) == 1
        for toast in visible_toasts(page):
            toast.close()
        page.apply_project_state(page.project_state())  # now with checksums: nothing more to say
        _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current())
        assert not any(text in toast.text() for toast in visible_toasts(page))
    finally:
        _close(page)


def test_a_unit_chosen_after_a_file_changed_reads_it_as_it_is_now(tmp_path, monkeypatch):
    from src.gimap.app.presentation.components import visible_toasts
    from tests.test_compare import _close, _idle, _shown_page, _wait

    _asked(monkeypatch)
    page = _shown_page()
    q = np.arange(1, 81) * .001
    try:
        for i in range(5):
            np.savetxt(tmp_path / f"curve_{i}.dat", np.c_[q * 10, 30 + 8 * np.cos(q * 100 + .05 * i)])
        page.add_series(page.service.series_from_folder(tmp_path).renamed("B"))
        _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current())
        source = tmp_path / "curve_3.dat"
        source.write_bytes(source.read_bytes() + b"\n")
        menu = page.q_unit_button.menu()
        menu.aboutToShow.emit()
        next(a for a in menu.actions() if a.data() == "nm").trigger()
        _wait(page, lambda: not page._reading and _idle(page) and page.comparison_current())
        assert len(page.series) == 1 and page.series[0].missing_q_unit == "nm" and page.series[0].name == "B"
        np.testing.assert_allclose(page.series[0].x, q)
        assert any("curve_3.dat changed on disk" in toast.text() for toast in visible_toasts(page))
    finally:
        _close(page)


def test_removing_the_series_without_units_clears_its_note(tmp_path, monkeypatch):
    from tests.test_compare import _close, _idle, _shown_page, _wait

    _asked(monkeypatch)
    page = _shown_page()
    try:
        for folder, title in [("A", "q (1/A) I"), ("B", "")]:
            root = tmp_path / folder
            root.mkdir()
            q = np.arange(1, 81) * .001
            for i in range(5):
                np.savetxt(root / f"{i}.dat", np.c_[q, 30 + 8 * np.cos(q * 100 + .05 * i)], header=title)
            page.add_series(page.service.series_from_folder(root))
            _wait(page, lambda: _idle(page))
        _wait(page, lambda: _idle(page) and page.comparison_current())
        assert page.comparison.names == ["A", "B"] and page.restore_note.isVisible()
        page.series_table.selectRow(1)
        page.remove_selected()
        _wait(page, lambda: _idle(page) and page.comparison_current())
        assert page.comparison.names == ["A"] and page.q_unit_button.isHidden() and page.restore_note.isHidden()
    finally:
        _close(page)
