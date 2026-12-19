"""The common phases shipped with GIMaP (Phases ▸ Add Common Phase): each a Crystallography Open Database entry,
unchanged below its header, read without warnings; recorded as ``library:<key>`` so that a saved set-up finds it."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from src.gimap.features.analyze.application.indexing import phase_from_cif
from src.gimap.features.analyze.domain.crystal.composition import NO_HYDROGEN, phase_composition
from src.gimap.features.analyze.domain.crystal.phase_library import GROUPS, LIBRARY, library_phase
from src.gimap.features.analyze.domain.crystal.reflections import reflections

HYBRIDS = {"mapbi3", "fapbi3_alpha", "fapbi3_delta"}
"""X-ray structures with the organic cation but no hydrogen sites."""


@pytest.mark.parametrize("entry", LIBRARY, ids=[entry.key for entry in LIBRARY])
def test_every_phase_is_its_database_entry_read_without_warnings(entry) -> None:
    text = entry.path.read_text(encoding="utf-8")
    header, body = re.match(r"((?:#[^\n]*\n)+?)(#-+\n#\$Date.*)", text, re.S).groups()
    assert f"entry {entry.cod} " in header and "unchanged below this header" in header
    assert f"data_{entry.cod}" in body and re.search(rf"_cod_database_code\s+{entry.cod}\b", body)
    spec = phase_from_cif(entry.source)
    assert spec.name == entry.name and spec.source == f"library:{entry.key}" and not spec.warnings
    assert spec.reference == entry.citation() and f"COD {entry.cod}" in spec.reference
    assert spec.record()["reference"] == spec.reference and spec.atoms and not spec.positions_only
    composition = spec.composition
    assert composition["composition_check"] == "consistent"
    assert (composition["composition_note"] == NO_HYDROGEN) == (entry.key in HYBRIDS)
    assert entry.group in GROUPS


def test_the_strongest_lines_are_where_the_cells_put_them() -> None:
    """The cell and the symmetry of the files at work: allowed and extinct reflections of a few phases."""
    def q_of(key, hkl):
        spec = phase_from_cif(f"library:{key}")
        found = reflections(spec.phase(), 3.2)
        rows = [i for i, row in enumerate(found.hkl.tolist()) if row == list(hkl)]
        return (float(found.q[rows[0]]), float(found.f2[rows[0]])) if rows else None

    a_si = 5.430941
    q111, f111 = q_of("si", (1, 1, 1))
    assert q111 == pytest.approx(2 * math.pi * math.sqrt(3) / a_si) and f111 > 0
    assert q_of("si", (2, 0, 0)) is None or q_of("si", (2, 0, 0))[1] < 1e-6 * f111  # diamond: (200) is extinct
    assert q_of("au", (1, 1, 1))[0] == pytest.approx(2 * math.pi * math.sqrt(3) / 4.07825)
    assert q_of("pbi2", (0, 0, 1))[0] == pytest.approx(2 * math.pi / 6.977)
    q110, _f = q_of("mapbi3", (1, 1, 0))
    assert q110 == pytest.approx(2 * math.pi * math.sqrt(2) / 8.849)
    assert q_of("mapbi3", (1, 0, 0)) is None  # body centred


def test_missing_hydrogen_and_rounded_occupancies_are_no_mismatch() -> None:
    """An X-ray structure without hydrogen sites, with occupancies printed to two decimals (0.17 for 1/6), agrees with
    its sum formula; atoms really missing from the sites still do not (only the Pb–I framework of MAPbI₃)."""
    alpha = phase_from_cif("library:fapbi3_alpha")
    sites = alpha.composition["site_atoms_per_cell"]
    assert sites["N"] == pytest.approx(2.04) and "H" not in sites  # 12 × 0.17
    assert alpha.composition["composition_check"] == "consistent"
    framework = alpha.phase()
    framework = type(framework)(framework.name, framework.cell, framework.operations,
                                tuple(atom for atom in framework.atoms if atom.element in ("Pb", "I")),
                                framework.formula_sum, framework.formula_units_z)
    composition = phase_composition(framework)
    assert composition["composition_check"] == "mismatch" and composition["composition_note"] == NO_HYDROGEN


def test_a_library_source_is_found_again_and_an_unknown_one_says_so() -> None:
    from src.gimap.features.analyze.presentation.automation_indexing import phase_of

    again = phase_of({"cif": "library:zno", "orientation": "plane", "indices": [0, 0, 2]}, 0)
    assert again.name == "ZnO (wurtzite)" and again.orientation == "plane" and again.indices == (0, 0, 2)
    assert np.allclose(again.cell, (3.249308, 3.249308, 5.205709, 90, 90, 120))
    with pytest.raises(ValueError, match="no phase copper"):
        library_phase("library:copper")


def test_add_common_phase_lists_the_library_and_adds_with_its_reference(tmp_path, monkeypatch) -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from tests.test_analyze_workspace import _context, _page
    from tests.test_indexing_panel import _close
    from tests.test_review_analyze_run_and_clear import _profiles

    page = _page(_context(_profiles()))
    try:
        panel = page.open_indexing()
        actions = [action for action in panel.library_menu.actions() if not action.isSeparator()]
        assert [action.data() for action in actions] == [entry.key for entry in LIBRARY]
        assert [action.text() for action in panel.library_menu.actions() if action.isSeparator()] == list(GROUPS)
        assert "COD 4335638" in actions[[a.data() for a in actions].index("mapbi3")].toolTip()
        next(action for action in actions if action.data() == "mapbi3").trigger()
        spec = page.indexing.phases[0]
        assert spec.name == "MAPbI₃ (tetragonal)" and spec.source == "library:mapbi3"
        assert panel.status_label.text().startswith("Added MAPbI₃ (tetragonal): Stoumpos")
        assert "Structure: Stoumpos" in panel.symmetry_label.text() and "No hydrogen sites" in panel.symmetry_label.text()
        apply_language("zh", [panel])
        assert [action.text() for action in panel.library_menu.actions() if action.isSeparator()] == [
            "衬底和电极", "钙钛矿及其前驱体"]
        assert next(a for a in actions if a.data() == "tio2_anatase").text() == "TiO₂（锐钛矿）"
        next(action for action in actions if action.data() == "tio2_anatase").trigger()
        assert page.indexing.phases[1].name == "TiO₂（锐钛矿）" and panel.status_label.text().startswith("已添加 TiO₂（锐钛矿）")
        assert "结构：Horn" in panel.symmetry_label.text()
    finally:
        apply_language("en", [panel])
        _close(page)


def test_a_run_records_a_common_phase_by_name_and_digest_and_reproduce_checks_it(tmp_path, monkeypatch) -> None:
    """A recipe lists the person's files as inputs; a common phase is part of GIMaP: the recipe keeps its source
    and SHA-256 only, and Reproduce compares that digest with the entry of the GIMaP it runs in."""
    from dataclasses import dataclass, field

    from src.gimap.app import reproduce_automatic
    from src.gimap.features.assistant.application.automatic_recipe import automatic_recipe

    @dataclass
    class Options:
        notes_source: dict = field(default_factory=dict)
        geometry: object = None

    spec = phase_from_cif("library:pbi2")
    phase = {"name": spec.name, "cell": list(spec.cell), "centring": "P", "orientation": "powder",
             "indices": [0, 0, 1], "cif": spec.source, "sha256": spec.source_sha256}
    state = {"inputs": {}, "summed_files": [], "import_selections": {}, "frame_index": 0, "settings": {},
             "phases": [phase], "indexing": {}}
    report = {"steps": [], "phase_assignment": {"phases": [spec.record()]}, "frame": "film.tif",
              "procedure": "giwaxs", "geometry": {}}
    recipe = automatic_recipe(report, Options(), state, state)
    assert recipe["phases"] == [phase] and not any(key.startswith("library:") for key in recipe["inputs"])

    checked = []
    monkeypatch.setattr(reproduce_automatic, "verified_path", lambda ref, folder, **_kw: checked.append(ref) or tmp_path)
    recipe = {**recipe, "summed_files": [], "options": {"geometry": {"x": 1}}, "calibration_file": None,
              "settings": {"corrections": {}}, "frame": None}
    try:
        reproduce_automatic._prepare(recipe, tmp_path)
    except (KeyError, ValueError) as error:  # later checks of this bare recipe: not about the phase
        assert "phase" not in str(error) and "library" not in str(error)
    edited = {**recipe, "phases": [{**phase, "sha256": "0" * 64}]}
    with pytest.raises(ValueError, match="common phase library:pbi2 of this GIMaP differs"):
        reproduce_automatic._prepare(edited, tmp_path)


def test_a_project_keeps_a_phase_by_its_cif_or_its_cell_and_says_when_the_cif_changed_or_is_gone(tmp_path):
    import shutil
    from dataclasses import replace

    from src.gimap.features.analyze.application.indexing import PLANE, PhaseSpec, phase_from_saved, saved_phase

    common = replace(phase_from_cif("library:si", orientation=PLANE, indices=(1, 1, 1)), cell=(5.44, 5.44, 5.44, 90,
                                                                                                90, 90))
    typed = PhaseSpec("my cell", (4.0, 5.0, 6.0, 90.0, 95.0, 90.0), "C", orientation=PLANE, indices=(0, 1, 0),
                      visible=False)
    for spec in (common, typed):
        back, changed = phase_from_saved(saved_phase(spec))
        assert not changed and saved_phase(back) == saved_phase(spec)
    assert back.centring == "C" and back.visible is False
    assert phase_from_saved(saved_phase(common))[0].reference_cell.as_tuple() == pytest.approx(
        phase_from_cif("library:si").cell)  # the edited cell, the library's kept as the reference
    own = tmp_path / "si.cif"
    shutil.copy(library_phase("si").path, own)
    record = saved_phase(replace(phase_from_cif(own), cell=(5.5, 5.5, 5.5, 90, 90, 90)))
    own.write_text(own.read_text(encoding="utf-8").replace("_cell_length_a", "_cell_length_a 5.45 #", 1),
                   encoding="utf-8")
    back, changed = phase_from_saved(record)
    assert changed and back.cell != (5.5, 5.5, 5.5, 90, 90, 90)  # changed since: the file's cell, not the one saved
    own.unlink()
    with pytest.raises(OSError):
        phase_from_saved(record)
