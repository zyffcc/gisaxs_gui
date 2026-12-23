"""The export of a GISAXS frame records the numbers Results shows without a model (thickness from fringes, in-plane
structure), and its Methods paragraph says how they were read (invented values; Physics and Methods 8.4, 8.8)."""

from src.gimap.shared.methods_text import (FRINGES_GIVEN, FRINGES_RANGE, ROD_CONTINUES, STRUCTURE_INDEXED, _numbers,
                                          render)


def _record(critical=None):
    fringes = {"determined": True, "window_alpha_f_deg": [0.669, 1.286], "critical_angle_deg": critical,
               "critical_angle_upper_deg": 0.0546,
               "extrema": [{"kind": "max"}, {"kind": "min"}] * 4 + [{"kind": "max"}]}
    structure = {"structure": "hexagonal", "name": "hexagonally packed cylinders", "ratios": "1:√3:√7"}
    return {"numbers_without_model": {"fringes": fringes, "in_plane_structure": structure}}


def test_methods_say_how_the_thickness_and_the_structure_were_read():
    given = _numbers(_record(critical=0.103))
    assert [phrase.template for phrase in given] == [FRINGES_GIVEN, STRUCTURE_INDEXED]
    text = " ".join(render(phrase) for phrase in given)
    assert "9 fringe maxima and minima" in text and "α_f = 0.669–1.29°" in text and "α_c = 0.103°" in text
    assert "indexed as hexagonally packed cylinders" in text and "1:√3:√7 × q₁" in text
    unknown = _numbers(_record())
    assert unknown[0].template == FRINGES_RANGE and "from 0 to 0.0546°" in render(unknown[0])


def test_methods_say_the_rod_was_followed_when_it_was():
    record = _record(critical=0.103)
    rod = {"verdict": "rods", "q1_inv_A": 0.025083, "qz_range_inv_A": [0.0445, 0.0643]}
    record["numbers_without_model"]["rod_or_ring"] = rod
    said = _numbers(record)
    assert [phrase.template for phrase in said][-1] == ROD_CONTINUES
    assert "q_y = 0.02508 Å⁻¹ continues as a rod from q_z = 0.0445 to 0.0643 Å⁻¹" in render(said[-1])
    record["numbers_without_model"]["rod_or_ring"] = {**rod, "verdict": "not_rod"}
    assert ROD_CONTINUES not in [phrase.template for phrase in _numbers(record)]


def test_nothing_is_said_of_numbers_that_were_not_read():
    record = _record()
    record["numbers_without_model"]["fringes"]["determined"] = False
    record["numbers_without_model"]["in_plane_structure"] = None
    assert _numbers(record) == [] and _numbers({}) == []


def test_the_structure_is_said_in_chinese_too():
    from src.gimap.app.presentation.i18n import ZH, tr  # noqa: F401  (the tables load with the module)
    from src.gimap.shared.methods_text import render as rendered

    phrase = _numbers(_record(critical=0.103))[1]
    text = rendered(phrase, lambda template: ZH.get(template, template))
    assert "六方堆积柱" in text and "指标化" in text


from tests.test_lattice_overlay import page  # noqa: E402,F401  (a GISAXS frame on the Analyze page)


def test_the_analysis_record_of_an_export_holds_the_numbers(page, tmp_path):
    import json

    written = page.view_model.export(tmp_path / "out")
    path = next(path for path in written if path.name.endswith("_analysis.json"))
    record = json.loads(path.read_text(encoding="utf-8"))
    numbers = record["numbers_without_model"]
    assert {"fringes", "in_plane_length", "in_plane_structure", "yoneda", "inputs"} <= set(numbers)
