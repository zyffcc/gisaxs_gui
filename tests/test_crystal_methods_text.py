"""Copy Methods Text of the Unit Cell tab and of d Along the Ring: what the paragraph says follows the fit's record
(Physics and Methods 7.12, 7.15), every template has its Chinese, and the buttons copy the frame's paragraph first."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.analyze.application.crystal_methods import (
    TEMPLATES, cell_methods_sentences, cell_methods_text, spacing_methods_text,
)


def _cell(**changes):
    """A cell fit as ``frame_cell_refinement`` records it (made-up values)."""
    fit = {"ok": True, "phase": "Tetragonal film", "system": "tetragonal", "zero_shift_fitted": True,
           "residuals": [{"hkl": [1, 0, 0], "q": 0.6286, "sigma": 2e-5, "q_parallel": None, "qz": None},
                         {"hkl": [0, 0, 2], "q": 0.7854, "sigma": 2e-5, "q_parallel": None, "qz": None},
                         {"hkl": [1, 1, 0], "q": 0.8886, "sigma": 2e-5, "q_parallel": None, "qz": None},
                         {"hkl": [2, 0, 0], "q": 1.2566, "sigma": 3e-5, "q_parallel": None, "qz": None}],
           "excluded": [{"q": 1.1855, "reason": "Several reflection families share this peak window."}],
           "q_axis": {"kind": "kinematic", "critical_angle_deg": 0.0},
           "refraction_sensitivity": {"available": False, "reason": "No film critical angle available."},
           "phase_spec": {"cell": [10.0, 10.0, 16.0, 90, 90, 90], "reference_cell": [10.0, 10.0, 16.0, 90, 90, 90],
                          "reference_cell_errors": [], "source": "tetragonal_film.cif"}}
    fit.update(changes)
    return fit


def test_the_cell_paragraph_says_what_the_fit_did() -> None:
    text = cell_methods_text(_cell())
    assert text.startswith("The tetragonal unit cell of Tetragonal film was refined by weighted least squares")
    assert "4 assigned peaks (100, 002, 110 and 200)" in text
    assert "with an additive zero shift of q fitted with it" in text
    assert "One peak whose window holds reflections of more than one family was left out" in text
    assert "The positions are kinematic q; refraction in the film was not included." in text
    assert "relative to the cell of the CIF (a = 10 Å, b = 10 Å, c = 16 Å)." in text
    assert "gives the sensitivity to any single assignment." in text
    assert text.endswith("sample–detector distance, which scale every length by nearly the same fraction.")
    assert "Directional strains" not in text and "\n" not in text


def test_the_cell_paragraph_follows_refraction_the_shift_and_the_reference() -> None:
    refracted = cell_methods_text(_cell(q_axis={"kind": "refracted_transmitted", "critical_angle_deg": 0.1},
                                        zero_shift_fitted=False, excluded=[]))
    assert "transmitted into a film of critical angle αc = 0.1°" in refracted
    assert "too few peaks to fit an additive zero shift of q with it, so none was applied" in refracted
    assert "more than one family" not in refracted and "further measured" not in refracted
    trial = cell_methods_text(_cell(refraction_sensitivity={"available": True, "critical_angle_deg": 0.21,
                                                            "source": "Henke f1 and f2; CIF composition"}))
    assert "refitted with refraction in a film of αc = 0.21° (from the composition and density of the CIF)." in trial
    typed = cell_methods_text(_cell(refraction_sensitivity={"available": True, "critical_angle_deg": 0.18,
                                                            "source": "indexing or map setting"}))
    assert "αc = 0.18°." in typed and "composition and density" not in typed
    edited = cell_methods_text(_cell(phase_spec={"cell": [10.1, 10.1, 16.0, 90, 90, 90], "source": "film.cif",
                                                 "reference_cell": [10.0, 10.0, 16.0, 90, 90, 90]}))
    assert ("assigned with a cell edited from that of the CIF (a = 10.1 Å, b = 10.1 Å, c = 16 Å); strains are given "
            "relative to the cell of the CIF (a = 10 Å, b = 10 Å, c = 16 Å).") in edited  # (refined from the CIF's)
    errors = cell_methods_text(_cell(phase_spec={"reference_cell": [10.0, 10.0, 16.0, 90, 90, 90], "source": "f.cif",
                                                 "reference_cell_errors": [0.002, 0.002, 0.003]}))
    assert "whose uncertainties are included in those of the strains" in errors
    no_errors = cell_methods_text(_cell(phase_spec={"reference_cell": [10.0, 10.0, 16.0, 90, 90, 90],
                                                    "source": "f.cif", "reference_cell_errors": [None] * 6}))
    assert "uncertainties are included" not in no_errors
    typed = cell_methods_text(_cell(phase_spec={"cell": [10.0, 10.0, 16.0, 90, 90, 90], "source": "",
                                                "reference_cell": [10.0, 10.0, 16.0, 90, 90, 90]}))
    assert "relative to the cell entered (a = 10 Å, b = 10 Å, c = 16 Å)." in typed and "CIF" not in typed
    negative = [dict(row, hkl=hkl) for row, hkl in zip(_cell()["residuals"], ([1, 0, -2], [0, 0, 12], [1, 1, 0],
                                                                              [2, 0, 0]))]
    assert "(1 0 -2, 0 0 12, 110 and 200)" in cell_methods_text(_cell(residuals=negative))
    fibre = cell_methods_text(_cell(fibre_strain={"ok": True, "axis_hkl": [0, 0, 1]}))
    assert "with the fibre axis (0 0 1) of the pole figure held fixed" in fibre
    spots = [dict(row, q_parallel=0.3, qz=0.5) for row in _cell()["residuals"]]
    assert "assigned spots on the detector" in cell_methods_text(_cell(residuals=spots))


def test_no_paragraph_without_a_refined_cell() -> None:
    assert cell_methods_sentences(_cell(ok=False)) == [] and cell_methods_text({}) == ""
    assert cell_methods_text(_cell(residuals=[])) == ""


def _spacing(**changes):
    record = {"window_q_inv_A": [0.9, 1.1], "peak_q_inv_A": 1.0, "sectors_used": 7, "sin2_psi_range": [0.02, 0.97],
              "critical_angle_deg": None, "halo": False, "sides_apart": False}
    record.update(changes)
    return record


def test_the_spacing_paragraph_says_what_the_fit_did() -> None:
    text = spacing_methods_text(_spacing())
    assert text.startswith("The spacing of the reflection at q = 1 Å⁻¹ was measured along its ring: the window "
                           "q = 0.9–1.1 Å⁻¹ was fitted again in sectors of 10° of χ")
    assert "with the peak shapes of the fit of the full ring" in text
    assert "(7 directions, sin²ψ = 0.02–0.97)" in text
    assert "q_z was not corrected for refraction in the film." in text
    assert "two sides of the beam differed" not in text
    more = spacing_methods_text(_spacing(halo=True, sides_apart=True, critical_angle_deg=0.2))
    assert "the peak shapes and the amorphous halo of the fit" in more
    assert "only the directions measured on both sides entered the line" in more
    assert "q_z was corrected for refraction in a film of critical angle αc = 0.2°." in more
    assert spacing_methods_text(_spacing(not_determined="too few directions")) == ""


def test_every_template_has_its_chinese() -> None:
    assert [template for template in TEMPLATES if not translate(template, "zh")] == []
    chinese = cell_methods_text(_cell(), lambda text: translate(text, "zh") or text)
    assert chinese.startswith("Tetragonal film 的四方晶系晶胞由 4 个已指认峰（100、002、110 和 200）")
    assert "同时拟合一个加性的 q 零点偏移" in chinese and "\n" not in chinese


@pytest.fixture
def stack(tmp_path: Path):
    from src.gimap.features.analyze.application import AnalysisRequest, AnalyzeFrame
    from src.gimap.features.analyze.infrastructure.adapters import DetectorIoFrameSource
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from tools.benchmarks.cell_series import make_stack

    path, _, _, _, profile, phase, _, _ = make_stack(tmp_path)
    analysis = AnalyzeFrame(DetectorIoFrameSource(), InMemoryInstrumentProfileRepository([profile]))(
        AnalysisRequest(path, mode="giwaxs", with_map=False))
    return analysis, phase


def test_a_real_cell_fit_gives_its_paragraph(stack) -> None:
    from src.gimap.features.analyze.application.cell_refinement import frame_cell_refinement
    from src.gimap.features.analyze.application.indexing import IndexingSettings

    analysis, phase = stack
    fit, = frame_cell_refinement(analysis, [phase], IndexingSettings())
    text = cell_methods_text(fit)
    assert text.startswith("The tetragonal unit cell of ") and f"{len(fit['residuals'])} assigned peaks" in text
    assert "kinematic q" in text and "more than one family was left out" in text  # the stack's 112/003 multiplet
    refracted, = frame_cell_refinement(analysis, [phase], IndexingSettings(refraction=True, critical_angle_deg=.1))
    assert "αc = 0.1°" in cell_methods_text(refracted)
