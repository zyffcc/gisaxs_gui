"""Fit Peaks in a Window on the full ring of a GIWAXS frame: Xc out of plane and in plane, each sector fitted with the
ring's shapes and the amorphous halo as the internal standard, so that a textured ring, whose 1D Xc follows the
texture as well as the crystalline fraction, says so, and a batch whose texture changes says so too."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.application import FIT_WINDOW, BatchChoices
from src.gimap.features.analyze.application.peak_window import WindowCurve, WindowSetup, fit_peaks_in_window
from src.gimap.features.analyze.application.peak_window_batch import window_comments, window_row
from src.gimap.app.presentation.i18n import apply_language
from src.gimap.features.analyze.application.peak_window_texture import (
    TEXTURE_COLUMNS,
    texture_change_line,
    texture_note,
    sector_line,
    textured_values,
)
from src.gimap.features.analyze.presentation.texts import message_text
from src.gimap.features.analyze.domain.peak_fit import shape
from src.gimap.features.analyze.domain.peak_window import HALO_GAUSSIAN, fit_window
from src.gimap.features.analyze.domain.peak_window_sectors import (
    IN_PLANE,
    OUT_OF_PLANE,
    texture_changes,
    window_texture,
)
from tests.test_batch_export import batch_page  # noqa: F401  (the fixture)
from tests.test_giwaxs_workspace import _settle

Q = np.linspace(1.0, 2.2, 240)
WINDOW, SEEDS = (1.05, 2.15), (1.38, 1.65)
PEAKS = ((1.38, 0.05, 600.0), (1.65, 0.07, 400.0))
EXPOSURE = 20.0


def _curve(peaks=1.0, halo=1.0, shift=0.0, seed=0):
    """An invented polymer window: a straight background, a halo 0.45 Å⁻¹ wide and two pseudo-Voigt peaks, the
    peaks scaled by ``peaks`` and everything by ``halo`` (absorption scales both alike), with Poisson noise."""
    rng = np.random.default_rng(seed)
    y = 30 + 10 * (Q - 1.0) + 4000.0 * shape(Q, 1.45, 0.45, 0.0, "gaussian")
    for centre, width, area in PEAKS:
        y = y + peaks * area * shape(Q, centre + shift, width, 0.5, "pseudo_voigt")
    y = halo * y
    counts = rng.poisson(y * EXPOSURE) / EXPOSURE
    return counts, np.sqrt(np.maximum(counts, 1.0) / EXPOSURE)


def _ring():
    return fit_window(Q, *_curve(), WINDOW, SEEDS, halo=HALO_GAUSSIAN, halo_min_fwhm=0.25)


def _texture(fit, out_of_plane, in_plane):
    return window_texture(fit, {OUT_OF_PLANE: (Q, *out_of_plane), IN_PLANE: (Q, *in_plane)})


def test_crystallites_without_a_direction_give_one_xc_in_both_sectors_whatever_scales_them() -> None:
    fit = _ring()
    assert fit.ok and abs(fit.crystallinity - 0.20) < 0.01
    plain = _texture(fit, _curve(seed=1), _curve(seed=2))
    absorbed = _texture(fit, _curve(halo=0.6, seed=3), _curve(seed=4))  # the halo is the internal standard
    for texture in (plain, absorbed):
        assert texture.determined and not texture.textured
        assert abs(texture.out_of_plane.value - texture.in_plane.value) < 3 * texture.difference_error + 1e-3
        assert abs(texture.out_of_plane.value - fit.crystallinity) < 0.01


@pytest.mark.parametrize("out_of_plane, in_plane", [(1.8, 0.2), (2.0, 0.0), (1.3, 0.7), (0.17, 0.03)])
def test_peaks_stronger_in_one_direction_are_named_textured(out_of_plane, in_plane) -> None:
    """Edge-on lamellae, a ring seen only out of plane, peaks twice as strong out of plane (Xc 0.25 against 0.15),
    and a film of low Xc whose peaks are 6 times as strong out of plane (Xc 4 % against 0.7 %: a difference below
    0.05, a factor above 2)."""
    texture = _texture(_ring(), _curve(peaks=out_of_plane, seed=5), _curve(peaks=in_plane, seed=6))
    assert texture.determined and texture.textured and texture.stronger == OUT_OF_PLANE
    assert texture.out_of_plane.error > 0 and texture.in_plane.error > 0  # also where no peak shows: σ(C_s) > 0
    values = textured_values(texture)
    assert values is not None and "±" in values["out"]
    assert sector_line(texture).startswith(f"Xc is {values['out']} out of plane") and "textured" in sector_line(texture)


def test_the_dialog_says_the_sectors_also_when_they_are_alike_or_not_determined() -> None:
    fit = _ring()
    alike = _texture(fit, _curve(peaks=1.1, seed=12), _curve(peaks=0.9, seed=13))  # Xc 0.22 against 0.18
    assert alike.determined and not alike.textured
    line = sector_line(alike)
    assert line.startswith("Xc is ") and line.endswith(" in plane.") and "textured" not in line  # said, not silent
    moved = _texture(fit, _curve(shift=0.03, seed=7), _curve(seed=8))
    assert sector_line(moved) == texture_note(moved) and sector_line(None) == ""
    apply_language("zh", [])
    try:
        assert message_text(line).startswith("面外 Xc 为 ") and message_text(sector_line(moved)).startswith("扇区的 Xc 未确定")
    finally:
        apply_language("en", [])


def test_a_sector_that_does_not_keep_the_ring_s_shapes_or_holds_no_halo_is_not_determined() -> None:
    fit = _ring()
    moved = _texture(fit, _curve(shift=0.03, seed=7), _curve(seed=8))  # refraction moves the out-of-plane peaks
    assert not moved.determined and "do not keep the shapes of the full ring" in moved.out_of_plane.reason
    assert moved.in_plane.determined and not moved.textured
    short = (Q[Q < 1.4], *(part[Q < 1.4] for part in _curve(seed=9)))  # the missing wedge eats the window
    narrow = window_texture(fit, {OUT_OF_PLANE: short, IN_PLANE: (Q, *_curve(seed=10))})
    assert "the sector covers 31% of the window" in narrow.out_of_plane.reason
    bare = 30 + 10 * (Q - 1.0) + 900.0 * shape(Q, 1.38, 0.05, 0.5, "pseudo_voigt")  # no halo at all
    none = window_texture(fit, {OUT_OF_PLANE: (Q, bare, np.sqrt(bare / EXPOSURE)), IN_PLANE: (Q, *_curve(seed=11))})
    assert "no amorphous halo in the sector above 3σ" in none.out_of_plane.reason
    note = texture_note(moved)
    assert note.startswith("Xc of the sectors not determined: out of plane: the sector's peaks do not keep")
    apply_language("zh", [])
    try:  # each sector's reason in the interface language too
        said = message_text(note)
        assert said.startswith("扇区的 Xc 未确定：面外：该扇区的峰与整个环的峰形不符") and "the sector" not in said
    finally:
        apply_language("en", [])


def test_a_batch_whose_texture_changes_beyond_the_errors_is_flagged() -> None:
    steady = [{"difference": 0.02, "difference_err": 0.01, "log_ratio": 0.10, "log_ratio_err": 0.05},
              {"difference": 0.05, "difference_err": 0.02, "log_ratio": 0.20, "log_ratio_err": 0.05}]
    assert texture_changes(steady) is None and texture_change_line(steady) == ""
    turning = steady + [{"difference": 0.30, "difference_err": 0.02, "log_ratio": 1.5, "log_ratio_err": 0.05}]
    assert texture_changes(turning) == {"by": "difference", "low": 0.02, "high": 0.30}
    assert texture_change_line(turning).startswith("CHECK: the texture changes across the frames: Xc out of plane "
                                                  "minus Xc in plane runs from +0.02 to +0.30")
    faint = [{"difference": 0.01, "difference_err": 0.002, "log_ratio": 0.0, "log_ratio_err": 0.05},
             {"difference": 0.03, "difference_err": 0.002, "log_ratio": 1.2, "log_ratio_err": 0.05}]  # low Xc
    assert texture_changes(faint)["by"] == "ratio" and "1 to 3.3 times as strong" in texture_change_line(faint)
    assert texture_changes([{}, None, steady[0]]) is None  # one frame with a texture: nothing to compare


def test_the_trend_figure_draws_the_sectors_beside_the_ring_s_xc() -> None:
    from src.gimap.features.analyze.application import FitTable
    from src.gimap.features.analyze.presentation.batch_model import _trend_panels

    table = FitTable(FIT_WINDOW)
    for number, (ring, out_of_plane, in_plane) in enumerate(((0.11, 0.02, 0.38), (0.16, 0.14, 0.23)), start=1):
        table.add({"frame": f"f{number}", "Xc": ring, "Xc err": 0.001, "Xc out of plane": out_of_plane,
                   "Xc out of plane err": 0.001, "Xc in plane": in_plane, "Xc in plane err": 0.001}, number)
    (label, curves), = [panel for panel in _trend_panels(table, FIT_WINDOW) if panel[0] == "Xc"]
    assert [curve[0] for curve in curves] == ["Xc (full ring)", "Xc out of plane", "Xc in plane"]
    assert curves[1][2].tolist() == [0.02, 0.14] and curves[2][3].tolist() == [0.001, 0.001]
    plain = FitTable(FIT_WINDOW)
    plain.add({"frame": "f1", "Xc": 0.2, "Xc err": 0.01}, 1)  # no sectors: Xc alone, as before
    assert [curve[0] for curve in _trend_panels(plain, FIT_WINDOW)[0][1]] == ["Xc"]


def test_the_batch_row_carries_both_sectors_and_names_a_textured_ring() -> None:
    setup = WindowSetup(window=WINDOW, seeds=SEEDS, halo=HALO_GAUSSIAN, halo_min_fwhm=0.25, curve="radial",
                        curve_title="I(q)", sectors=True)

    def curve(peaks=1.0, seed=0):
        y, sigma = _curve(peaks=peaks, seed=seed)
        return WindowCurve("radial", "I(q)", Q, y, sigma, "film.cbf", grazing=True)

    sectors = {OUT_OF_PLANE: curve(1.8, 12), IN_PLANE: curve(0.2, 13)}
    result = fit_peaks_in_window(curve(), setup, sectors=sectors)
    assert result.ok and result.texture is not None and result.texture.textured
    row = window_row("frame 1", setup, result)
    assert all(math.isfinite(row[column]) for column in TEXTURE_COLUMNS)
    assert row["Xc out of plane"] > row["Xc"] > row["Xc in plane"]
    assert "textured: Xc out of plane 0.3" in row["note"]
    assert result.record()["sectors"]["textured"] is True
    plain = WindowSetup(window=WINDOW, seeds=SEEDS, halo=HALO_GAUSSIAN, halo_min_fwhm=0.25, curve="radial")
    assert not any(column in window_row("frame 1", plain, fit_peaks_in_window(curve(), plain)) for column in
                   TEXTURE_COLUMNS)  # not the full ring of a GIWAXS frame: no such columns
    lines = window_comments(setup, "previous", [{"texture": result.texture.summary()},
                                                {"texture": {"difference": 0.0, "difference_err": 0.01,
                                                             "log_ratio": 0.0, "log_ratio_err": 0.05}}])
    assert any(line.startswith("Xc out of plane, Xc in plane: ") for line in lines)
    assert any(line.startswith("CHECK: the texture changes across the frames") for line in lines)


def test_a_giwaxs_batch_on_the_full_ring_writes_the_sector_columns(batch_page, tmp_path: Path) -> None:  # noqa: F811
    page = batch_page
    page.view_model.peak_window_setup = WindowSetup(window=(0.95, 1.25), seeds=(1.10,), halo=HALO_GAUSSIAN,
                                                    curve="radial", curve_title="I(q)", sectors=True)
    target = tmp_path / "out"
    page.run_batch(target, BatchChoices(tables=False, fit=FIT_WINDOW, fit_start="previous"), stem="run_08")
    _settle(page, lambda: not page._batch and (target / "README.txt").exists())
    lines = (target / "run_08_window_fits.csv").read_text(encoding="utf-8").splitlines()
    header = next(line for line in lines if not line.startswith("#")).split(",")
    assert all(column in header for column in TEXTURE_COLUMNS)
    assert any(line.startswith("# Xc out of plane, Xc in plane: ") for line in lines)
    assert any(line.startswith("# area: the integral of a peak over q") for line in lines)  # its unit
