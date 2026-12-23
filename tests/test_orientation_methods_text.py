"""Crystal orientation ▸ Copy Methods Text: a Methods paragraph said only from the fit records of the phases."""

from src.gimap.app.presentation.i18n import translate
from src.gimap.shared.orientation_methods import TEMPLATES, orientation_methods_text


def _ring(q, **extra):
    settings = {"polarization": 0.99, "background_chi": {"active": False}, "exit_angle_source": "refracted film waves",
                "min_exit_deg": 0.0}
    return {"q": q, "q_window": [q - 0.02, q + 0.02], "q_window_source": "automatic", "profile_settings": settings,
            **extra}


def _phase(**extra):
    return {"phase": "Invented perovskite", "ok": True, "determined": True, "family_weights": "kinematic",
            "structure_factor_source": "CIF atom sites", "width_bounds_deg": [2.0, 120.0], "min_delta_bic": 6.0,
            "max_reduced_chi2": 5.0, "search_settings": {"axis_index_limit": 2, "relative_systematic_floor": 0.02},
            "film_optics": {"available": True, "model": "refracted waves", "delta": 3.1e-6, "beta": 4.3e-7,
                            "wavelength_angstrom": 0.6888, "depth_source": "thick limit"},
            "rings": [_ring(1.0), _ring(1.42)], **extra}


def test_the_paragraph_says_how_the_rings_were_made_and_how_the_texture_was_chosen() -> None:
    text = orientation_methods_text([_phase()])
    assert text.startswith("The crystal orientation of Invented perovskite was fitted jointly to the azimuthal "
                           "profiles of its 2 assigned rings (q = 1 and 1.42 Å⁻¹), each integrated over "
                           "±max(0.75 FWHM, 2 bins) about its fitted peak")
    assert ("the polar angle of the plane normal from the surface normal, after correction for polarisation, from "
            "every exit angle above the sample horizon.") in text
    assert "δ = 3.1e-06 and β = 4.3e-07 from the composition in the CIF at λ = 0.6888 Å (thick-film limit)" in text
    assert "Gaussian mosaic distribution (FWHM 2°–120°) of a plane normal (hkl), |h|, |k|, |l| ≤ 2" in text
    assert "weights |F|² from the CIF, each symmetry-equivalent reflection counted" in text
    assert "at least 6 BIC units below the next" in text and "χ² from the statistical errors" in text
    assert "is at most 5, with 2 % of each bin's pole density before background subtraction added" in text
    assert "the total share of each oriented axis exceeds three standard errors" in text
    assert "(−0.5 in the plane, 0 random, 1 along the surface normal)" in text
    assert "Hermans factor of the crystals" in text
    assert text.endswith("the oriented share depends on them.")
    assert "band" not in text and "vary with χ" not in text  # (automatic windows, constant backgrounds)


def test_what_a_record_holds_changes_only_its_sentences() -> None:
    band = _ring(1.0, q_window_source="the I(χ) band", q_window=[0.97, 1.04],
                 profile_settings={"polarization": None, "background_chi": {"active": True}, "min_exit_deg": 0.4,
                                   "exit_angle_source": "2 × αc"})
    one = _phase(rings=[band], family_weights="free",
                 film_optics={"available": True, "model": "refracted waves", "delta": 3e-6, "beta": 4e-7,
                              "wavelength_angstrom": 1.0, "depth_source": "frame thickness", "thickness_nm": 250.0})
    text = orientation_methods_text([one, {"phase": "Not fitted", "ok": False, "rings": []}])
    assert "fitted to the azimuthal profile of its assigned ring (q = 1 Å⁻¹), integrated over the band q = " \
           "0.97–1.04 Å⁻¹ chosen on I(q)" in text and "Not fitted" not in text and "instead" not in text
    two = orientation_methods_text([_phase(rings=[band, _ring(1.42)])])
    assert "The ring at q = 1 Å⁻¹ was integrated over the band q = 0.97–1.04 Å⁻¹ chosen on I(q) instead." in two
    assert "it was taken to vary with χ" in text and "polarisation" not in text
    assert "from exit angles of at least 0.4° (twice the critical angle)." in text
    assert "(film thickness 250 nm)" in text and "fitted family weights" in text
    corrected = orientation_methods_text([_phase(film_optics={"model": "frame corrected with refracted waves",
                                                              "available": True, "delta": 3e-6, "beta": 4e-7})])
    assert "The frame had been corrected for the refracted waves in the film (δ = 3e-06, β = 4e-07)" in corrected
    missing = orientation_methods_text([_phase(film_optics={"available": False, "model": "unavailable"})])
    assert "the optical constants of the phase were not available" in missing
    unit = orientation_methods_text([_phase(structure_factor_source="unit intensity per allowed reflection")])
    assert "equal weights per allowed reflection (the CIF has no atom sites)" in unit
    assert orientation_methods_text([]) == "" and orientation_methods_text([{"ok": False}]) == ""



def test_a_fit_up_to_a_chi_below_90_degrees_is_said() -> None:
    assert "up to |χ|" not in orientation_methods_text([_phase(fitted_up_to_chi_deg=90.0)])
    text = orientation_methods_text([_phase(fitted_up_to_chi_deg=75.0)])
    assert ("every exit angle above the sample horizon. The fit, and the Hermans factor of each ring, used the bins up "
            "to |χ| = 75°.") in text
    two = orientation_methods_text([_phase(fitted_up_to_chi_deg=75.0), _phase(phase="Invented iodide")])
    assert "For Invented perovskite the fit, and the Hermans factor of each ring, used the bins up to |χ| = 75°." in two
    zh = orientation_methods_text([_phase(fitted_up_to_chi_deg=75.0)], lambda text: translate(text, "zh") or text)
    assert "拟合和每个环的 Hermans 因子只用了 |χ| ≤ 75° 的格点。" in zh


def test_a_phase_whose_orientation_met_no_criterion_is_named_as_not_determined() -> None:
    """A number quoted from its table (an oriented share, a ring's f) is then not read as an orientation."""
    assert "not determined" not in orientation_methods_text([_phase()])
    one = orientation_methods_text([_phase(determined=False), _phase(phase="Invented iodide")])
    assert ("For Invented perovskite no candidate met these criteria, so its orientation is reported as not "
            "determined.") in one and "Invented iodide no candidate" not in one
    two = orientation_methods_text([_phase(determined=False), _phase(phase="Invented iodide", determined=False)])
    assert "For Invented perovskite and Invented iodide no candidate met these criteria, so their orientations" in two
    zh = orientation_methods_text([_phase(determined=False)], lambda text: translate(text, "zh") or text)
    assert "Invented perovskite 没有任何候选模型满足这些判据，因此其取向报告为未确定。" in zh


def test_every_sentence_has_its_chinese() -> None:
    assert [template for template in TEMPLATES if not translate(template, "zh")] == []
    zh = orientation_methods_text([_phase()], lambda text: translate(text, "zh") or text)
    assert zh.startswith("Invented perovskite 的晶体取向由指认给它的 2 个衍射环（q = 1 和 1.42 Å⁻¹）")
    assert "厚膜极限" in zh and "已做偏振校正" in zh


def test_report_md_gives_the_orientation_paragraph_after_the_frames() -> None:
    from src.gimap.features.assistant.application import pipeline_report

    lines = []
    original = pipeline_report.methods_text
    try:
        pipeline_report.methods_text = lambda record: "Frame paragraph."
        phase = _phase(populations=[], reasons=[], axes=[], runner_up_axes=None, delta_bic=None, reduced_chi2=1.0,
                       fraction_iso=1.0, fraction_iso_err=0.01, oriented_fraction=0.0, oriented_fraction_err=0.01,
                       herman_crystal=0.0, near_random=[],
                       rings=[_ring(q, reduced_chi2=1.0, herman_measured=0.1, components=[]) for q in (1.0, 1.42)])
        lines = pipeline_report.pipeline_markdown({"ok": True, "crystal_orientation": [phase]}).splitlines()
    finally:
        pipeline_report.methods_text = original
    start = lines.index("Frame paragraph.")
    assert lines[start + 2].startswith("The crystal orientation of Invented perovskite was fitted jointly")


def test_the_crystal_orientation_tab_copies_the_frame_and_the_orientation_paragraphs(tmp_path, monkeypatch) -> None:
    from PyQt5.QtWidgets import QApplication

    from src.gimap.features.analyze.application import crystal_orientation
    from tests.test_analyze_workspace import _context, _done, _page
    from tests.test_indexing_panel import _close
    from tests.test_review_analyze_run_and_clear import _frames, _profiles

    app = _page(_context(_profiles()))
    try:
        app.set_mode_choice("giwaxs")
        app.add_paths([str(_frames(tmp_path, 1)[0])])
        _done(app)
        panel = app.open_indexing()
        assert panel.orientation_methods_button.isHidden()
        app.automation().set_phases([{"name": "Invented perovskite", "cell": (5, 5, 8)}])
        panel.model_combo.setCurrentIndex(panel.model_combo.findData("crystal_orientation"))
        button = panel.orientation_methods_button
        assert not button.isHidden() and not button.isEnabled()
        ring = dict(_ring(1.1), chi_deg=[20., 21.], fitted=[4., 5.], observed=[4.2, 5.], sigma=[1., 1.],
                    measured=[True, True], reduced_chi2=1., herman_measured=.3, components=[])
        phase = dict(_phase(rings=[ring]), axes=[[0, 0, 1]], populations=[], runner_up_axes=None, delta_bic=12.,
                     reduced_chi2=1., reasons=[], fraction_iso=1., fraction_iso_err=.01, oriented_fraction=0.,
                     oriented_fraction_err=.01, herman_crystal=0.)
        monkeypatch.setattr(crystal_orientation, "frame_crystal_orientation", lambda *_a, **_kw: [phase])
        panel.fit_button.click()
        _done(app)
        assert button.isEnabled()
        button.click()
        copied = QApplication.clipboard().text()
        frame = app.methods_text_of_frame("en")
        assert frame and copied.startswith(frame + "\n\n")
        assert "The crystal orientation of Invented perovskite was fitted to the azimuthal profile" in copied
        assert "晶体取向" in panel.orientation_methods("zh")
        # The notice shows on the Phases window, not behind it on the main window.
        from src.gimap.app.presentation.components.toast import Toast
        assert panel.findChildren(Toast) and not [t for t in app.findChildren(Toast) if t.window() is app.window()]
    finally:
        _close(app)
