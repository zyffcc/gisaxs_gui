"""Fit Peaks in a Window ▸ Copy Methods Text: how the peaks were fitted, said from the fit's record alone.

A materials scientist writing a paper needs the profile, the halo, how Xc is defined, how the sizes were made and
whether they are lower bounds; these sentences say only what the record holds, and say the state of the sizes.
"""

from __future__ import annotations

import numpy as np

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.analyze.application.window_methods import TEMPLATES, window_methods_text
from tests.test_peak_window_dialog import _fit, _ring_window, page  # noqa: F401


def _record(**setup) -> dict:
    base = {"curve": "radial", "curve_title": "I(q)", "window_q_A^-1": [1.2, 1.6], "peak_shape": "pseudo-Voigt",
            "halo": "none", "scherrer_K": 0.9, "instrument_fwhm_A^-1": None}
    return {"ok": True, "setup": {**base, **setup}, "peaks": [{"number": 1}, {"number": 2}]}


def test_a_plain_fit_says_its_profiles_and_that_its_sizes_are_lower_bounds() -> None:
    text = window_methods_text(_record())
    assert text.startswith("The peaks in q = 1.2–1.6 Å⁻¹ of the curve I(q) were fitted by weighted least squares "
                           "(weights 1/σ² of the points) with 2 pseudo-Voigt profiles sharing one mixing parameter η "
                           "on a straight-line background.")
    assert "without subtracting an instrumental width, so they are lower bounds" in text
    assert text.endswith("moved by 5 % of its width. Calibration uncertainties of the distance and the wavelength "
                         "are not included.")
    assert "halo" not in text and "Xc" not in text
    # At grazing incidence the footprint is not removed either: said once, in the same sentence.
    grazing = window_methods_text({**_record(), "grazing": True})
    assert "without subtracting an instrumental width or the broadening by the beam footprint on the sample at " \
           "grazing incidence, so they are lower bounds." in grazing and grazing.count("lower bounds") == 1
    zh = window_methods_text({**_record(), "grazing": True}, lambda text: translate(text, "zh") or text)
    assert zh.count("下限") == 1 and "也没有扣除掠入射时样品上光束足迹造成的展宽" in zh


def test_a_halo_a_calibrant_and_phases_are_said() -> None:
    record = _record(peak_shape="Gaussian", halo="broad Gaussian", **{"halo_fwhm_at_least_A^-1": 0.25,
                     "instrument_fwhm_A^-1": 0.0042, "instrument_fwhm_from": {"q_c": 1.4}})
    record.update(halo={"area": 1.0}, sectors={"op": {}}, crystallinity={"substrate": "glass or SiO2"},
                  reflections={"phases": [{"name": "PE"}, {"name": "iPP"}], "peaks": [{"assigned": True}, None]})
    text = window_methods_text(record)
    assert "with 2 Gaussian profiles" in text
    assert "as a Gaussian at least 0.25 Å⁻¹ wide (FWHM), the background kept non-negative." in text
    assert "Xc = C / (C + H)" in text and "not corrected for preferred orientation" in text
    assert "so H also holds any scattering of an amorphous substrate" in text
    assert "in an out-of-plane and an in-plane sector with the peak and halo shapes of this fit held fixed" in text
    assert "Apparent crystallite sizes (coherence lengths, microstrain broadening neglected)" in text
    assert "the instrumental FWHM of 0.0042 Å⁻¹ measured on the rings of a calibrant." in text
    assert "assigned to the nearest powder reflection of PE and iPP within" in text and "lower bounds" not in text
    record["reflections"]["matched_by"] = "matched by |q| only: check χ on the q map"  # (a χ sector)
    assert "assigned by |q| alone to the nearest powder reflection of PE and iPP" in window_methods_text(record)


def test_a_removed_footprint_and_a_lateral_cut_say_what_the_size_is() -> None:
    record = _record()
    record["footprint"] = {"removed": True, "lit_length_fwhm_mm": 9.6, "incidence_deg": 0.2}
    text = window_methods_text(record)
    assert "lit length 9.6 mm at αi = 0.2°" in text and "so the sizes are lower bounds" in text
    record["footprint"]["removed"] = False  # (the footprint given did not fit: the record says why)
    assert "footprint" not in window_methods_text(record)
    lateral = {**_record(), "size_is": "lateral coherence length"}
    assert "The peaks in q_y = 1.2–1.6 Å⁻¹" in window_methods_text(lateral)
    assert "L∥ = 2πK/FWHM(q_y), K = 0.9" in window_methods_text(lateral)
    assert window_methods_text({**_record(), "ok": False}) == "" and window_methods_text({}) == ""
    unweighted = window_methods_text({**_record(), "weighted": False})
    assert "by unweighted least squares (the curve has no point uncertainties)" in unweighted
    assert "scaled by the residual variance;" in unweighted and "max(1, χ²ᵣ)" not in unweighted


def test_every_sentence_has_its_chinese() -> None:
    assert [template for template in TEMPLATES if not translate(template, "zh")] == []
    zh = window_methods_text(_record(), lambda text: translate(text, "zh") or text)
    assert zh.startswith("曲线 I(q) 在 q = 1.2–1.6 Å⁻¹ 内的峰用 2 个共用一个混合参数 η 的赝 Voigt 峰形加直线背景，"
                         "以加权最小二乘（权重为数据点的 1/σ²）拟合。")


def test_the_dialog_copies_how_the_curve_was_made_and_how_its_peaks_were_fitted(  # noqa: F811
        page, monkeypatch) -> None:
    from PyQt5.QtWidgets import QApplication

    dialog = page.peak_window_dialog()
    assert not dialog.methods_button.isEnabled()
    low, high = _ring_window(dialog)
    dialog._set_window(low, high)
    dialog._window_typed()
    dialog.find_peaks()
    _fit(page, dialog)
    assert dialog.methods_button.isEnabled()
    dialog.copy_methods_text()
    text = QApplication.clipboard().text()
    frame, fit = text.split("\n\n")
    assert frame == page.methods_text_of_frame("en") and "The data were reduced with GIMaP" in frame
    low, high = dialog._window()
    assert fit.startswith(f"The peaks in q = {low:.4g}–{high:.4g} Å⁻¹ of the curve") and np.isfinite(low)
    # The arrow of the button: the other language, as in Export (a Chinese program copies English for a paper).
    dialog.methods_chinese.trigger()
    assert QApplication.clipboard().text().split("\n\n")[-1].startswith("曲线")
    dialog.methods_english.trigger()
    assert QApplication.clipboard().text() == text
