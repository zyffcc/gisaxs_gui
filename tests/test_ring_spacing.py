"""d Along the Ring (Fit Peaks in a Window): one peak fitted in sectors of χ, d against sin²ψ, d⊥, d∥ and their
relative difference, the refusals, and how far the geometry moves the answer. Synthetic curves and frames only."""

from __future__ import annotations

import json
import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.domain.peak_fit import PSEUDO_VOIGT, shape
from src.gimap.features.analyze.domain.peak_window import HALO_GAUSSIAN, fit_window
from src.gimap.features.analyze.domain.ring_spacing import (
    NOT_LINEAR, POOR_FIT, SIDES, SIDES_FAR, SPAN, TOO_FEW, WEAK, along_ring, fit_sector, sectors_of_chi,
)

Q = np.linspace(0.90, 1.10, 201)
D_PERP = 6.30  # Å
EXPOSURE = 4.0


def _curve(d: float, amplitude: float = 400.0, seed: int = 0, neighbour: float = 0.0):
    """I(q) of one sector: a pseudo-Voigt at 2π/d, a broad halo and a sloping background, with Poisson noise
    (``neighbour``: the height of a narrow peak at 1.05 Å⁻¹ that the window's fit does not have)."""
    centre = 2 * math.pi / d
    mean = (50 + 30 * (Q - 1) + amplitude * 0.012 * shape(Q, centre, 0.012, 0.3, PSEUDO_VOIGT)
            + 80 * 0.3 * shape(Q, 1.0, 0.3, 0.0, "gaussian")
            + neighbour * 0.008 * shape(Q, 1.05, 0.008, 0.3, PSEUDO_VOIGT))
    counts = np.random.default_rng(seed).poisson(np.clip(mean, 0, None) * EXPOSURE) / EXPOSURE
    return counts, np.sqrt(np.maximum(counts, 1) / EXPOSURE)


def _ring_fit(relative: float):
    ring = np.mean([_curve(D_PERP * (1 + relative * math.sin(math.radians(p)) ** 2), seed=p + 200)[0]
                    for p in range(5, 90, 10)], axis=0)
    fit = fit_window(Q, ring, np.sqrt(np.maximum(ring, 1) / EXPOSURE / 9), (0.92, 1.08), [1.0],
                     profile=PSEUDO_VOIGT, halo=HALO_GAUSSIAN, halo_min_fwhm=0.1)
    assert fit.ok
    return fit


def _sectors(fit, d_of_chi, amplitude_of_chi=lambda chi: 400.0, wedge: float = 10.0, neighbour=lambda chi: 0.0):
    sectors = []
    for number, (low, high) in enumerate(sectors_of_chi()):
        middle = 0.5 * (low + high)
        if abs(middle) < wedge:  # the missing wedge next to q_z: no pixels
            sectors.append(fit_sector(fit, 0, (low, high), Q[:3], Q[:3], None))
            continue
        intensity, sigma = _curve(d_of_chi(middle), amplitude_of_chi(middle), seed=number,
                                  neighbour=neighbour(middle))
        sectors.append(fit_sector(fit, 0, (low, high), Q, intensity, sigma))
    return sectors


def _biaxial(relative: float, sides: float = 0.0):
    """d(χ) of a biaxially strained film; ``sides``: a relative shift in opposite directions on the two sides."""
    def d(chi: float) -> float:
        return D_PERP * (1 + relative * math.sin(math.radians(chi)) ** 2) * (1 + math.copysign(sides, chi))
    return d


def test_a_biaxially_strained_film_gives_d_perp_d_par_and_their_difference_within_the_errors() -> None:
    fit = _ring_fit(0.003)
    result = along_ring(0, _sectors(fit, _biaxial(0.003)), {"beam": [1e-4] * 18})
    assert result.determined, result.reason.format(**result.values)
    assert result.used == 8 and result.span[1] - result.span[0] > 0.8  # the wedge |χ| < 10° holds nothing
    assert abs(result.d_perp - D_PERP) < 3 * result.d_perp_err
    assert abs(result.d_par - D_PERP * 1.003) < 3 * result.d_par_err
    assert abs(result.relative - 0.003) < 3 * result.relative_err < 0.0003
    assert result.notes == () and abs(result.sides) < 3 * result.sides_err
    assert math.isfinite(result.changes["beam"])  # a shift of every centre moves the answer
    record = result.record()
    assert record["relative_difference_pct"] == pytest.approx(100 * result.relative)
    assert len(record["sectors"]) == 18 and "left_out" in record["sectors"][9]


def test_the_two_sides_disagreeing_is_said_and_the_mean_of_the_sides_still_gives_the_strain() -> None:
    fit = _ring_fit(0.003)
    result = along_ring(0, _sectors(fit, _biaxial(0.003, sides=0.004)))
    assert result.determined and result.notes == (SIDES,)
    assert result.sides == pytest.approx(0.008, abs=5 * result.sides_err)  # d(+χ)/d(−χ) − 1
    assert abs(result.relative - 0.003) < 3 * result.relative_err  # opposite shifts cancel in the mean


def test_a_textured_ring_seen_in_too_few_directions_is_not_determined() -> None:
    fit = _ring_fit(0.0)
    result = along_ring(0, _sectors(fit, _biaxial(0.0), lambda chi: 400.0 if abs(chi) < 40 else 4.0))
    assert result.reason == TOO_FEW and result.values["count"] == 3
    assert any(sector.reason == WEAK for sector in result.sectors)
    assert math.isnan(result.relative)


def test_sectors_near_the_normal_only_would_extrapolate_d_par_and_are_refused() -> None:
    fit = _ring_fit(0.0)
    sectors = [sector for sector in _sectors(fit, _biaxial(0.002), wedge=0.0) if abs(sector.chi_mid) <= 40]
    result = along_ring(0, sectors)
    assert result.reason == SPAN and float(result.values["high"]) < 0.4


def test_where_the_peak_is_absent_its_centre_does_not_move_onto_a_neighbouring_reflection() -> None:
    fit = _ring_fit(0.0)  # one peak at 0.997 Å⁻¹; in the plane only an unseeded one at 1.05 Å⁻¹ (4 FWHM away)
    sectors = _sectors(fit, _biaxial(0.0), lambda chi: 400.0 if abs(chi) < 50 else 0.0,
                       neighbour=lambda chi: 0.0 if abs(chi) < 50 else 3000.0)
    in_plane = [sector for sector in sectors if abs(sector.chi_mid) > 50]
    assert all(not sector.used for sector in in_plane)
    assert all(abs(sector.center - 2 * math.pi / D_PERP) < 0.035 for sector in in_plane if math.isfinite(sector.center))


def test_a_sector_whose_fit_is_poor_is_left_out() -> None:
    fit = _ring_fit(0.0)
    sectors = _sectors(fit, _biaxial(0.0), neighbour=lambda chi: 3000.0 if 40 < chi < 50 else 0.0)
    poor = [sector for sector in sectors if sector.reason == POOR_FIT]
    assert [sector.chi_mid for sector in poor] == [45.0]
    assert along_ring(0, sectors).determined


def test_a_geometry_shift_unknown_in_some_sectors_moves_nothing_by_itself() -> None:
    fit = _ring_fit(0.003)
    sectors = _sectors(fit, _biaxial(0.003))
    shift = [math.nan if abs(sector.chi_mid) > 70 else 0.0 for sector in sectors]
    result = along_ring(0, sectors, {"none": shift, "all": [math.nan] * len(sectors)})
    assert result.determined and result.changes["none"] == pytest.approx(0.0, abs=1e-12)
    assert math.isnan(result.changes["all"])


def test_two_sides_differing_by_more_than_2_percent_are_refused_with_how_far_a_shift_moves_them() -> None:
    fit = _ring_fit(0.0)
    sectors = _sectors(fit, _biaxial(0.0, sides=0.015))
    shift = [1e-4 * math.copysign(1.0, sector.chi_mid) for sector in sectors]  # opposite on the two sides
    result = along_ring(0, sectors, {"x": shift})
    assert result.reason == SIDES_FAR and result.sides == pytest.approx(0.03, abs=0.003)
    assert result.side_changes["x"] < 0  # q(+χ) up, q(−χ) down: d(+χ)/d(−χ) falls


def test_d_that_is_not_linear_in_sin2psi_is_refused() -> None:
    fit = _ring_fit(0.0)
    bent = lambda chi: D_PERP * (1 + 0.01 * math.sin(math.radians(2 * chi)) ** 2)  # noqa: E731  (largest at 45°)
    result = along_ring(0, _sectors(fit, bent))
    assert result.reason == NOT_LINEAR and result.chi2_red > 4


# -- the frame, through Fit Peaks in a Window ------------------------------------------------------------------------


def _strained_frame(path: Path, relative: float, beam_dx: float = 0.0) -> None:
    """A GIWAXS frame with one ring whose d = d⊥ (1 + relative sin²χ), drawn with the beam ``beam_dx`` pixels off the
    centre the profile gives."""
    from src.gimap.features.analyze.domain.giwaxs import giwaxs_maps
    from src.gimap.shared.geometry import DetectorGeometry
    from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH, save_tiff

    maps = giwaxs_maps(SHAPE, DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0] + beam_dx, CENTER[1], WAVELENGTH,
                                               0.2))
    q, chi = maps.q.astype(float), maps.chi_deg.astype(float)
    centre = 1.10 / (1 + relative * np.sin(np.radians(chi)) ** 2)
    image = 30.0 + 300.0 * np.exp(-q / 0.25) + 400 * np.exp(-4 * np.log(2) * (q - centre) ** 2 / 0.03 ** 2)
    save_tiff(path, np.random.default_rng(4).poisson(image).astype(np.float32))


def _page(path: Path):
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import AnalyzePage
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
    from tests.test_analyze_workspace import _app, _context
    from tests.test_assistant_calibration import CENTER, DISTANCE_M, PIXEL, SHAPE, WAVELENGTH
    from tests.test_giwaxs_workspace import _settle

    _app()
    geometry = DetectorGeometry(PIXEL, PIXEL, DISTANCE_M, CENTER[0], CENTER[1], WAVELENGTH, 0.2)
    profile = InstrumentProfile("synthetic", geometry, None, SHAPE)
    page = AnalyzePage(create_analyze_view_model(_context(InMemoryInstrumentProfileRepository([profile]))))
    page.resize(1300, 850)
    page.show()
    page.set_mode_choice("giwaxs")
    page.add_paths([str(path)])
    _settle(page, lambda: page.view_model.state.analysis is not None and page.view_model.state.analysis.reduction
            is not None)
    return page


def _fitted_window(page):
    from src.gimap.features.analyze.presentation.peak_window_dialog import open_peak_window
    from tests.test_giwaxs_workspace import _settle

    window = open_peak_window(page)
    window._set_window(1.00, 1.20)
    window.set_seeds([1.10])
    assert not window.ring_button.isEnabled()  # (before a fit)
    window.fit()
    _settle(page, lambda: window._result is not None)
    return window


def _ring_dialog(page, window):
    from PyQt5.QtWidgets import QApplication

    from tests.test_giwaxs_workspace import _settle

    window.along_ring()
    dialog = next(widget for widget in QApplication.topLevelWidgets() if type(widget).__name__ == "RingSpacingDialog")
    _settle(page, lambda: dialog._result is not None or bool(dialog._failed))
    return dialog


def test_the_window_gives_d_perp_and_d_par_of_a_strained_frame_and_says_how_far_the_geometry_moves_them(
        tmp_path: Path, monkeypatch) -> None:
    from PyQt5.QtCore import QEvent
    from PyQt5.QtWidgets import QApplication, QFileDialog

    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.analyze.application.ring_spacing import (
        BEAM_Y, CRITICAL, INCIDENCE, REFRACTION, refraction_matters, ring_spacing,
    )

    path = tmp_path / "film_00001.tif"
    _strained_frame(path, 0.005)
    page = _page(path)
    window = dialog = None
    try:
        window = _fitted_window(page)
        assert window.ring_button.isEnabled()
        dialog = _ring_dialog(page, window)
        result = dialog._result
        assert result is not None and result.determined, dialog._failed
        d_perp = 2 * math.pi / 1.10
        assert abs(result.d_perp - d_perp) < 3 * result.d_perp_err + 2e-4  # (the bins of the frame)
        assert abs(result.relative - 0.005) < 3 * result.relative_err + 2e-4
        assert result.changes[BEAM_Y] > 0.002  # 1 px lower: about cos χ in q, as a stress does
        assert result.changes[REFRACTION] < -0.005 and refraction_matters(result)  # αi 0.2° and αc not set
        answer = dialog.result_label.text()  # refraction could move it by more than itself: a range first
        assert answer.startswith("(d∥ − d⊥)/d⊥ not settled until the film's αc is set: between ")
        assert "for αc from 0 to 0.250°" in answer
        before = dialog.before_label.text()  # what to do first: one orange line; the effects in grey under it
        assert dialog.before_label.isVisibleTo(dialog) and dialog.before_label.property("gimapRole") == "warning"
        assert before.startswith("Before quoting: set the film's αc")
        assert "Mask & corrections ▸ Corrections ▸ Refraction in the film, αc, then Fit again" in before
        assert "make sure of Beam centre y" in before
        assert dialog.geometry_label.property("gimapRole") == "muted"
        assert "in percentage points" in dialog.geometry_label.text()
        assert dialog.key_label.text().startswith("Filled points +χ, open −χ")
        assert not dialog.details_section.content.isVisible()  # the method folded, one click away
        apply_language("zh")
        assert dialog.result_label.text().startswith("设置薄膜的 αc 之前")
        assert dialog.before_label.text().startswith("引用之前：") and "掩膜与校正 › 校正 › 薄膜内的折射" in \
            dialog.before_label.text()
        apply_language("en")
        target = tmp_path / "out" / "ring.csv"
        target.parent.mkdir()
        offered = []
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda *args, **kwargs: offered.append(args[2]) or (str(target), ""))
        dialog.save_table()
        assert Path(offered[0]).parent == page.export_target()  # (where the other exports start)
        lines = target.read_text(encoding="utf-8").splitlines()
        assert any(line.startswith("# source: film_00001.tif") for line in lines)
        assert any(line.startswith("# software: ") for line in lines)
        assert any(line.startswith("# d_perp = ") for line in lines)
        assert any("moves by" in line and "critical angle" in line for line in lines)
        assert any(line.startswith("# CHECK: (d_par - d_perp)/d_perp is not settled") for line in lines)
        header = next(line for line in lines if not line.startswith("#"))
        assert header.startswith("chi from (deg),chi to (deg),sin2 psi,q (1/A)")
        record = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
        assert record["kind"] == "d along the ring" and record["critical_angle_deg"] is None
        assert record["relative_difference_pct"] == pytest.approx(100 * result.relative)
        assert record["halo"] is False and record["sides_apart"] is False
        assert dialog.methods_button.isEnabled()  # Copy Methods Text: the frame, the window, then d along the ring
        dialog.copy_methods_text()
        paragraphs = QApplication.clipboard().text().split("\n\n")
        assert len(paragraphs) == 3 and "(GIWAXS)" in paragraphs[0]
        assert paragraphs[1].startswith("The peaks in q = 1–1.2 Å⁻¹")
        centre = window._result.fit.peaks[result.peak].center  # the peak of the window's fit
        assert paragraphs[2].startswith(f"The spacing of the reflection at q = {centre:.4g} Å⁻¹ was measured")
        assert "q_z was not corrected for refraction in the film." in paragraphs[2]
        analysis = page.view_model.state.analysis  # with αc set, q_z inside the film moves with αc and with αi
        refracted = replace(analysis, resolution=replace(analysis.resolution, geometry=replace(
            analysis.geometry, critical_angle_deg=0.03)))  # small: the frame was drawn without refraction
        corrected = ring_spacing(refracted, window._result.fit, 0)
        assert REFRACTION not in corrected.changes and not refraction_matters(corrected)
        assert math.isfinite(corrected.changes[CRITICAL]) and math.isfinite(corrected.changes[INCIDENCE])
        dialog._result = corrected  # with αc set: the answer is the number, and how αc and αi move it
        dialog._show()
        assert "% larger than d⊥." in dialog.result_label.text()
        assert "for αc 0.01° higher" in dialog.geometry_label.text()
        dialog.close()
        app = QApplication.instance()
        app.sendPostedEvents(None, QEvent.DeferredDelete)
        apply_language("zh")  # the closed dialog no longer listens
        dialog = None
    finally:
        apply_language("en")
        for widget in (dialog, window):
            if widget is not None:
                widget.close()
        page.tasks.wait(10)
        page.dispose()


def test_a_beam_centre_off_in_x_is_said_and_cancelled_on_the_frame(tmp_path: Path) -> None:
    from src.gimap.features.analyze.application.ring_spacing import beam_x_correction

    path = tmp_path / "film_00001.tif"
    _strained_frame(path, 0.005, beam_dx=1.5)
    page = _page(path)
    window = dialog = None
    try:
        window = _fitted_window(page)
        dialog = _ring_dialog(page, window)
        result = dialog._result
        assert result.determined and result.notes == (SIDES,)
        assert abs(result.relative - 0.005) < 3 * result.relative_err + 2e-4
        assert dialog.geometry_label.text().startswith("d on the two sides of the beam differs by ")
        assert beam_x_correction(result) == pytest.approx(1.5, abs=0.3)  # drawn 1.5 px to the right
        assert "correct Beam centre x by +1.5 px in Geometry" in dialog.before_label.text()
        assert dialog.key_label.text().startswith("Filled points +χ, open −χ, error bars 1σ; diamonds")
    finally:
        for widget in (dialog, window):
            if widget is not None:
                widget.close()
        page.tasks.wait(10)
        page.dispose()


def test_a_pixel_shift_is_written_without_an_exponent() -> None:
    from src.gimap.features.analyze.application.ring_spacing import pixels

    assert [pixels(value) for value in (1.46, -0.3, 12.4, 130.0)] == ["+1.5", "-0.3", "+12", "+130"]


def test_d_along_the_ring_needs_a_giwaxs_frame_with_its_incidence_angle() -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.application.ring_spacing import NEEDS_GIWAXS, NEEDS_INCIDENCE, ring_spacing
    from src.gimap.features.analyze.domain.models import GIWAXS

    fit = _ring_fit(0.0)
    with pytest.raises(ValueError, match=re.escape(NEEDS_GIWAXS)):
        ring_spacing(None, fit, 0)
    no_angle = SimpleNamespace(geometry=object(), kind=GIWAXS, incidence_preview=True)  # αi fell back to 0°
    with pytest.raises(ValueError, match=re.escape(NEEDS_INCIDENCE)):
        ring_spacing(no_angle, fit, 0)
