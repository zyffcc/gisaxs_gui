"""Series ▸ Film: the line names where δ and β came from (a composition, a CIF, αc or typed values)."""

from __future__ import annotations

from types import SimpleNamespace

WAVELENGTH_ANGSTROM = 12.398419843320026 / 12.0


class _Label:
    def __init__(self) -> None:
        self.text = ""

    def setText(self, text: str) -> None:
        self.text = text


def _line(film) -> str:
    from src.gimap.features.analyze.presentation.bindings.series_depth import SeriesDepthMixin

    stub = SimpleNamespace(_series_film=film, series_film_label=_Label())
    SeriesDepthMixin._series_say_film(stub)
    return stub.series_film_label.text


def test_a_film_from_its_composition_is_not_said_to_come_from_the_critical_angle_or_typing() -> None:
    from src.gimap.features.analyze.application.series_depth import (
        film_entered, film_from_critical_angle, film_from_formula,
    )

    polymer = _line(film_from_formula("C8H8", 1.05, WAVELENGTH_ANGSTROM))  # (polystyrene: H and C have both factors)
    assert "C8H8" in polymer and "typed" not in polymer and "from αc" not in polymer
    sulphur = _line(film_from_formula("C10H14S", 1.10, WAVELENGTH_ANGSTROM))  # (no f₂ of S: β assumed)
    assert "C10H14S" in sulphur and "from αc" not in sulphur and "β assumed δ / 100" in sulphur
    assert "from αc 0.150°" in _line(film_from_critical_angle(0.15))
    assert _line(film_entered(4.0e-6, 2.0e-8)).endswith("typed")
