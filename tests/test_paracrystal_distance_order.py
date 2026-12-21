"""A paracrystal distance D whose disorder σnn/D ended at the upper end of its range is not determined: the structure
factor then has no peak, and the curve does not fix D. Fitting's Results and the saved report say so first, instead of
a number with a ± (Physics and Methods 9.5). Invented model."""

from __future__ import annotations

from types import SimpleNamespace

from src.gimap.features.fitting.application.fit_uncertainty import NO_ORDER, disordered_distances
from src.gimap.features.fitting.domain.fit_model import FitModel, new_component


def _model(sigma_nn: float, free_distance: bool = True) -> FitModel:
    model = FitModel((new_component("sphere", radius=5.0, distance=20.0, structure=True),))
    model = model.with_parameter((0, "sigma_nn"), value=sigma_nn)
    return model.with_parameter((0, "D"), free=free_distance)


def test_a_distance_without_neighbour_order_is_not_determined() -> None:
    top = _model(1.0)
    assert disordered_distances(top, SimpleNamespace(at_bounds=((0, "sigma_nn"),))) == [(0, "D")]
    low = _model(0.01)  # the lower end: sharp order, D is what the peak says
    assert disordered_distances(low, SimpleNamespace(at_bounds=((0, "sigma_nn"),))) == []
    assert disordered_distances(top, SimpleNamespace(at_bounds=())) == []
    assert disordered_distances(_model(1.0, free_distance=False), SimpleNamespace(at_bounds=((0, "sigma_nn"),))) == []
    assert disordered_distances(top, None) == []
    assert "does not determine the distance D" in NO_ORDER.format(name="D (nm)")
