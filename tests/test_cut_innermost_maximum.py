"""2π/q* of a horizontal GISAXS cut is read at its innermost maximum (the interference maximum of particles that do
not overlap lies inside the first side maximum of their form factor), and a more significant maximum farther out is
named beside it in Analyze ▸ Results, report.md and the guided panel (invented cuts)."""
from __future__ import annotations

import numpy as np
import pytest

from src.gimap.shared.cut_spacing import cut_spacing

Q = np.linspace(-0.2, 0.2, 801)
Q = Q[Q != 0]


def _cut(inner: float, outer: float = 300.0):
    """A central peak falling into two side maxima: ``inner`` counts at |qy| 0.045 Å⁻¹, ``outer`` at 0.13 Å⁻¹."""
    q = np.abs(Q)
    intensity = (2000 * np.exp(-q / 0.012) + inner * np.exp(-0.5 * ((q - 0.045) / 0.007) ** 2)
                 + outer * np.exp(-0.5 * ((q - 0.13) / 0.015) ** 2) + 10)
    pixels = np.full(Q.size, 10.0)
    counts = np.random.default_rng(3).poisson(intensity * pixels) / pixels
    return Q, counts, np.sqrt(np.maximum(counts * pixels, 1)) / pixels, pixels


def test_the_innermost_maximum_gives_the_length_and_a_stronger_one_farther_out_is_named() -> None:
    spacing = cut_spacing(*_cut(100.0)).spacing
    assert spacing.kind == "broad_maximum" and spacing.q == pytest.approx(0.041, abs=0.004)
    assert spacing.outer is not None and spacing.outer[0] == pytest.approx(0.129, abs=0.003)
    assert spacing.outer[1] > 10 * spacing.snr  # the outer one is far more significant, and still not the length
    alone = cut_spacing(*_cut(0.0)).spacing
    assert alone.q == pytest.approx(0.129, abs=0.003) and alone.outer is None


def test_results_and_the_report_name_the_outer_maximum(qt_application) -> None:
    from src.gimap.app.presentation.i18n import apply_language, tr
    from src.gimap.features.analyze.application.gisaxs_model_free import _in_plane_row
    from src.gimap.features.analyze.application.model_free import row_text
    from src.gimap.features.assistant.application.gisaxs_report import gisaxs_sections

    row = _in_plane_row(cut_spacing(*_cut(100.0)))
    text = row_text(row)
    assert text.startswith("15.3 nm at a broad peak of the horizontal cut (|qy| = 0.041 Å⁻¹)")
    assert "a more significant maximum lies farther out, at |qy| = 0.1293 Å⁻¹ (2π/q 4.86 nm): another length" in text
    assert not _in_plane_row(cut_spacing(*_cut(0.0))).notes
    apply_language("zh")
    try:
        assert "更外侧的 |qy| = 0.1293 Å⁻¹ 处还有一个更显著的极大（2π/q 为 4.86 nm）" in row_text(row, tr)
    finally:
        apply_language("en")
    spacing = {"kind": "broad_maximum", "distance_nm": 15.3, "q": 0.041,
               "outer_maximum": {"q": 0.1293, "distance_nm": 4.859, "significance": 472.0}}
    lines = gisaxs_sections({"gisaxs": {"spacing": spacing}})
    assert ("- A more significant maximum lies farther out, at |qy| = 0.1293 Å⁻¹ (2π/q 4.86 nm): another length of "
            "the sample, a maximum of the form factor or a second order; a model fit tells which.") in lines


def test_a_resolved_inner_peak_keeps_its_error_and_a_weaker_outer_bump_is_not_named() -> None:
    from types import SimpleNamespace

    from src.gimap.shared.cut_spacing import broad_maxima, spacing_from_peaks

    q, counts, error, _pixels = _cut(100.0)
    positive = q > 0
    cut = (q[positive], counts[positive], error[positive])
    inner = SimpleNamespace(q=0.045, q_err=0.0004, fwhm=0.016, snr=20.0, flags=())
    outer = SimpleNamespace(q=0.13, q_err=0.001, fwhm=0.035, snr=100.0, flags=())
    spacing = spacing_from_peaks([inner, outer], q_min=0.01, cut=cut)
    assert spacing.kind == "maximum" and spacing.q == pytest.approx(0.045) and spacing.q_err == pytest.approx(0.0004)
    # the outer maximum must be more significant than the reading itself, not only than the maxima inside it
    maxima = broad_maxima(*cut, 0.01)
    beyond = max(item[1] for item in maxima if item[0] > 0.1)
    strong = SimpleNamespace(q=0.045, q_err=0.0004, fwhm=0.016, snr=beyond + 1.0, flags=())
    assert spacing_from_peaks([strong, outer], q_min=0.01, cut=cut).outer is None
