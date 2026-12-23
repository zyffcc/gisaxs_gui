"""A ring random within its errors is said to have no preferred orientation: its f agrees with an isotropic ring
over the measured χ (within 0.03 or 3σ_f), its I(χ) is flat within its errors, it has no second direction, and the
pole fit finds no oriented part (or one broader than 100°). The maxima of its I(χ) and the tiny share such a fit gives
are its noise, not a texture."""
from __future__ import annotations

from types import SimpleNamespace

from src.gimap.features.assistant.domain.orientation import NO_ORIENTED_PART, random_texture
from src.gimap.features.assistant.presentation.guided_glance import _ring_row


def test_a_powder_ring_is_said_to_be_random_and_a_weakly_oriented_ring_is_not() -> None:
    def ring(excess, err=0.0023, flat=1.1):
        return SimpleNamespace(herman_excess=excess, herman_err=err, flat_chi2=flat)

    powder = ring(-0.0021)
    noise = {"ok": True, "oriented_fraction": 0.0107, "oriented_fraction_err": 0.0048, "fwhm_deg": 6.7}
    said = random_texture(powder, noise)
    assert said == NO_ORIENTED_PART.format(detail="1 − φ = 1.07 ± 0.48 %")
    assert random_texture(powder, {"ok": True, "oriented_fraction": 0.3, "oriented_fraction_err": 0.2,
                                   "fwhm_deg": 120.0}).endswith("(FWHM > 100°) and f agrees with a random ring over "
                                                                 "the measured |χ|")
    # 5 % of the crystallites within 12°: f still near f_iso, but the pole fit finds the oriented part
    weak = {"ok": True, "oriented_fraction": 0.0494, "oriented_fraction_err": 0.0005, "fwhm_deg": 12.1}
    assert random_texture(ring(0.034, flat=4.2), weak) is None
    assert random_texture(ring(0.2), noise) is None
    # a broad but real texture: f 33σ above f_iso, FWHM 105°
    broad = {"ok": True, "oriented_fraction": 0.4, "oriented_fraction_err": 0.05, "fwhm_deg": 105.0}
    assert random_texture(ring(0.066, err=0.002), broad) is None
    # maxima at χ ≈ 0° and 90°: f ≈ f_iso, but I(χ) is not flat, or the fit finds the two directions
    assert random_texture(ring(0.004, flat=9.0), noise) is None
    assert random_texture(ring(0.004), {**noise, "systematics": {"two_directions": {"found": True}}}) is None
    # a few-count ring whose fit takes a noise spike (1.7°, 63 ± 1300 %): its flat I(χ) says it, without the share
    spike = {"ok": True, "oriented_fraction": 0.63, "oriented_fraction_err": 13.1, "fwhm_deg": 1.7,
             "quality_reasons": ["fit parameters are not identifiable"]}
    assert random_texture(ring(-0.011, err=0.0067), spike) == ("no preferred orientation: I(χ) is flat within its "
                                                               "errors and f agrees with a random ring over the "
                                                               "measured |χ|")
    assert random_texture(ring(-0.011, err=0.0067, flat=3.0), spike) is None
    assert random_texture(ring(-0.0021), {**noise, "quality_reasons": ["reduced χ² exceeds 5"]}) is None
    gone = {**noise, "oriented_fraction": 0.0, "quality_reasons": ["isotropic fraction at a bound"]}
    assert random_texture(ring(-0.0021), gone).startswith("no preferred orientation")
    row = _ring_row({"q": 1.42, "herman": 0.0116, "herman_err": 0.0023, "herman_isotropic": 0.0137, "texture": said,
                     "pole_figure": noise})
    assert row.value.startswith("no preferred orientation: f = 0.0116 ± 0.0023") and "FWHM" not in row.value
    assert row.mark == "ok"


def test_a_pole_fit_whose_share_is_uncertain_by_more_than_its_range_is_not_determined() -> None:
    from src.gimap.features.analyze.domain.crystal.pole_figure import PoleFit

    values = {"fraction_iso": 0.37, "width": 1.7, "scale": 1.0}
    spike = PoleFit(True, "gaussian", values=values, errors={"fraction_iso": 13.1, "width": 10.7, "scale": 0.1},
                    chi2_red=1.0, converged=True)
    assert "fit parameters are not identifiable" in spike.quality_reasons
    held = PoleFit(True, "gaussian", values=values, errors={"fraction_iso": 0.2, "width": 0.4, "scale": 0.1},
                   chi2_red=1.0, converged=True)
    assert held.quality_reasons == ()


def test_the_flatness_of_a_ring_is_measured_on_its_i_chi() -> None:
    import numpy as np

    from src.gimap.features.assistant.domain.orientation import ring_orientation
    from src.gimap.shared.profiles import Profile

    chi = np.arange(-89.5, 90.0, 1.0)
    rng = np.random.default_rng(7)
    flat = 100.0 + 400.0 + rng.normal(0.0, 2.0, chi.size)
    two = 500.0 + 240.0 * (np.exp(-0.5 * (chi / 8.0) ** 2) + np.exp(-0.5 * ((np.abs(chi) - 90) / 8.0) ** 2))
    sigma = np.full(chi.size, 2.0)
    values = [ring_orientation(Profile.of(chi, y, sigma), q_window=(0.99, 1.01), background=100.0).flat_chi2
              for y in (flat, two)]
    assert values[0] < 2.5 < values[1]
