"""The cut model's complex products give the same bits wherever the arrays lie in memory (``cut_model.exact_complex``).

NumPy's arm64 complex product rounds its last place differently when its output buffer touches an input buffer, so
a table average of discs repeated in one process changed its last digit on most calls, and Predict on a cut with
nearly equal solutions led with another model from one run to the next."""
from __future__ import annotations

import numpy as np

from src.gimap.features.fitting.domain.cut_model import exact_complex, tables


def test_the_products_are_numpys_to_the_last_place():
    rng = np.random.default_rng(3)
    a = rng.uniform(-3, 3, 500) + 1j * rng.uniform(-3, 3, 500)
    b = rng.uniform(-3, 3, 500) + 1j * rng.uniform(-3, 3, 500)
    np.testing.assert_allclose(exact_complex.multiply(a, b), a * b, rtol=4e-16, atol=1e-300)
    np.testing.assert_allclose(exact_complex.square(a), a * a, rtol=4e-16, atol=1e-300)
    np.testing.assert_allclose(exact_complex.real_product(a, np.conj(b)), np.real(a * np.conj(b)), rtol=0, atol=1e-14)
    np.testing.assert_allclose(exact_complex.power(a), np.abs(a) ** 2, rtol=1e-15)  # |a| rounds once more
    assert exact_complex.multiply(1j, a).shape == a.shape


def test_a_disc_average_repeats_bit_for_bit():
    xbar = np.linspace(2.0, 19.6, 832)[None, :]
    rel = np.array([0.27087296])
    first = tables._tabulated("number_gauss", "disc", xbar, rel, True)
    for _ in range(40):
        again = tables._tabulated("number_gauss", "disc", xbar.copy(), rel.copy(), True)
        np.testing.assert_array_equal(again[0], first[0])
        np.testing.assert_array_equal(again[1], first[1])
