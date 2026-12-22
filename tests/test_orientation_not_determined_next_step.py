"""A phase whose crystal orientation is not determined because its fit misses the rings says where it misses and what
to try: near the horizon, a lower Fit up to χ; elsewhere, a look at the pole figure there. Other reasons give no
such step."""

from src.gimap.features.assistant.presentation.guided_glance import CHECK, _phase_row


def _fit(chi: float, sigma: float, reasons=("joint or ring reduced χ² exceeds 5",)) -> dict:
    ring = {"reduced_chi2": 9.0, "largest_residual": {"chi_deg": chi, "observed_minus_fit_sigma": sigma}}
    quiet = {"reduced_chi2": 1.1, "largest_residual": {"chi_deg": 20.0, "observed_minus_fit_sigma": 40.0}}
    return {"phase": "PbI2", "determined": False, "reasons": list(reasons), "max_reduced_chi2": 5.0,
            "rings": [quiet, ring], "populations": []}


def test_a_misfit_near_the_horizon_suggests_a_lower_fit_limit_and_elsewhere_where_to_look() -> None:
    row = _phase_row(_fit(-88.0, 12.0))
    assert row.mark == CHECK and row.value.startswith("not determined (")
    assert row.value.endswith("the fit misses most at χ = 88°, near the horizon: set Fit up to χ to about 75° in "
                              "Pole Figure with Crystal orientation (from phase), and fit again")
    # (the ring whose χ² is within its limit is no place to look, however large its largest residual)
    assert _phase_row(_fit(30.0, -9.0)).value.endswith(
        "the fit misses most at χ = 30° (-9σ): look at the pole figure there (Pole Figure)")
    other = _phase_row(_fit(88.0, 12.0, reasons=("the competing orientation is within 6 BIC units or unavailable",)))
    assert "misses most" not in other.value
