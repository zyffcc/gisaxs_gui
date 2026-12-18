"""Complex products in real arithmetic, in a fixed order.

NumPy's complex multiply (and its absolute value) can take a fused multiply-add on some processors (arm64) except
where the output buffer touches an input buffer, so its last digit depends on where the arrays happen to lie in
memory: the same values give another last digit from one run to the next, and a fit on a cut with nearly equal
solutions can then take other steps. Real multiplications and additions round the same wherever the arrays are.
The order of operations is that of NumPy's own unfused product, so processors without the fused path (64-bit x86)
keep their numbers.
"""

from __future__ import annotations

import numpy as np


def multiply(a, b) -> np.ndarray:
    """a·b element by element (broadcast): (aᵣbᵣ − aᵢbᵢ) + i (aᵣbᵢ + aᵢbᵣ)."""
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    out = np.empty(np.broadcast_shapes(a.shape, b.shape), complex)
    out.real = a.real * b.real - a.imag * b.imag
    out.imag = a.real * b.imag + a.imag * b.real
    return out


def square(a) -> np.ndarray:
    """a² element by element: (aᵣ² − aᵢ²) + i 2aᵣaᵢ."""
    a = np.asarray(a, complex)
    out = np.empty(a.shape, complex)
    out.real = a.real * a.real - a.imag * a.imag
    out.imag = a.real * a.imag + a.imag * a.real
    return out


def real_product(a, b) -> np.ndarray:
    """Re(a·b) = aᵣbᵣ − aᵢbᵢ."""
    a, b = np.asarray(a, complex), np.asarray(b, complex)
    return a.real * b.real - a.imag * b.imag


def power(a) -> np.ndarray:
    """|a|² = aᵣ² + aᵢ²."""
    a = np.asarray(a, complex)
    return a.real * a.real + a.imag * a.imag


__all__ = ["multiply", "power", "real_product", "square"]
