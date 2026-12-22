"""The material table: polymers and Kapton beside the substrates, where each is offered and where it is not."""

from __future__ import annotations

import math

import pytest

from src.gimap.features.analyze.application import sample_roll
from src.gimap.features.assistant.application.tool_specs import tool_specs
from src.gimap.features.assistant.domain.notes import substrate_from_notes
from src.gimap.features.assistant.presentation.guided_questions import SUBSTRATE_LABELS
from src.gimap.features.fitting.application.substrate_level import LAYER_CHOICES, SUBSTRATE_CHOICES
from src.gimap.shared.material_optics import FILMS, MATERIALS, SUBSTRATES, critical_angle_deg, optical_constants

CU_KALPHA_NM = 0.15406


@pytest.mark.parametrize(("key", "expected_deg"), [
    ("PS", 0.154), ("PMMA", 0.164), ("kapton", 0.175), ("cellulose", 0.183),  # bulk densities, Cu Kα
    ("Si", 0.223), ("SiO2", 0.216),
])
def test_critical_angles_at_cu_k_alpha_match_the_usual_values(key, expected_deg) -> None:
    assert critical_angle_deg(key, CU_KALPHA_NM) == pytest.approx(expected_deg, abs=0.0015)


def test_polymer_mass_fractions_come_from_their_formulas() -> None:
    for key in ("kapton", "PS", "PMMA", "cellulose"):
        assert math.fsum(MATERIALS[key].mass_fractions.values()) == pytest.approx(1.0, abs=1e-12)
    styrene = 8 * 12.011 + 8 * 1.008
    assert MATERIALS["PS"].mass_fractions == pytest.approx({"C": 8 * 12.011 / styrene, "H": 8 * 1.008 / styrene})
    delta, beta = optical_constants("PS", CU_KALPHA_NM)
    assert 3.5e-6 < delta < 3.7e-6 and 4e-9 < beta < 6e-9


def test_the_alpha_i_review_compares_only_substrates_unless_a_polymer_is_chosen() -> None:
    assert SUBSTRATES == ("Si", "SiO2", "glass", "Au", "kapton") and FILMS == ("PS", "PMMA", "cellulose")
    assert tuple(sample_roll._material_angles(1.0)) == SUBSTRATES
    angle, error = sample_roll._material_angle("PS", 1.0)
    assert error is None and angle == pytest.approx(critical_angle_deg("PS", 0.1))


def test_substrates_are_offered_as_substrates_and_every_material_as_a_top_layer() -> None:
    assert [key for key, _label in SUBSTRATE_CHOICES] == ["", *SUBSTRATES, "custom"]
    assert [key for key, _label in LAYER_CHOICES] == [*MATERIALS, "custom"]
    assert list(SUBSTRATE_LABELS) == list(SUBSTRATES)


def test_notes_name_a_foil_substrate_and_ask_for_the_wafer_under_a_polymer_film() -> None:
    assert substrate_from_notes("substrate: Kapton\n") == "kapton"
    assert substrate_from_notes("衬底：polyimide") == "kapton"
    assert substrate_from_notes("substrate: Kapton (polyimide)") == "kapton"
    assert substrate_from_notes("substrate: fused quartz") == "SiO2"
    with pytest.raises(ValueError, match="Polystyrene is a film material: give the wafer"):
        substrate_from_notes("substrate = PS")
    with pytest.raises(ValueError, match="Unsupported substrate material sapphire"):
        substrate_from_notes("substrate: sapphire")


def test_the_assistant_tools_accept_every_material_of_the_table() -> None:
    def schemas(node):
        if isinstance(node, dict):
            yield node
            for value in node.values():
                yield from schemas(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                yield from schemas(value)

    enums = [schema["enum"] for spec in tool_specs(allow_images=False) for schema in schemas(spec.schema)
             if isinstance(schema, dict) and schema.get("enum") and "Si" in schema["enum"]]
    assert enums and all(set(MATERIALS) <= set(enum) for enum in enums)


def test_the_command_line_offers_substrates_and_every_yoneda_material() -> None:
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tools" / "gimap_agent.py"
    spec = importlib.util.spec_from_file_location("gimap_agent_for_materials", path)
    agent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(agent)
    auto = next(action for action in agent.parser()._actions
                if getattr(action, "choices", None) and "auto" in action.choices)
    options = {action.dest: action.choices for action in auto.choices["auto"]._actions if action.choices}
    assert tuple(options["substrate"]) == SUBSTRATES and tuple(options["yoneda_material"]) == tuple(MATERIALS)


def test_a_polystyrene_top_layer_takes_the_table_values_at_the_beam_energy() -> None:
    from src.gimap.features.fitting.presentation.predict_substrate import PredictSubstrateDialog

    cut = {"grazing": {"wavelength": CU_KALPHA_NM, "alpha_i": 0.4, "alpha_f": 0.2}, "substrate": {"material": "Si"}}
    dialog = PredictSubstrateDialog(cut, batch=True)
    try:
        dialog.coated.setChecked(True)
        dialog.thickness.setText("120")
        dialog.layer_material.setCurrentIndex(dialog.layer_material.findData("PS"))
        assert dialog.layer_delta.isReadOnly()
        layer = dialog.cut()["substrate"]["layers"][0]
        assert (layer["delta"], layer["beta"]) == pytest.approx(optical_constants("PS", CU_KALPHA_NM), rel=1e-12)
        again = PredictSubstrateDialog(dialog.cut(), batch=True)
        try:
            assert again.layer_material.currentData() == "PS"
        finally:
            again.deleteLater()
    finally:
        dialog.deleteLater()


def test_the_film_material_message_reads_in_chinese_with_the_film_named() -> None:
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.presentation.guided_words import words

    with pytest.raises(ValueError) as raised:
        substrate_from_notes("substrate: polystyrene")
    apply_language("zh")
    try:
        shown = words(str(raised.value))
    finally:
        apply_language("en")
    assert shown.startswith("聚苯乙烯 是薄膜材料：") and "晶片或玻片" in shown
