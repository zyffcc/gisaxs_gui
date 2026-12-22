"""What the single-curve page holds (no Qt): the curve, which of its points are fitted, the model,
the last fit, the solutions of the other methods, and the undo history — of the model, the fitting
range and the left-out points together (``Snapshot``), each step named (``Snapshot.label``: what Undo
takes back, said in the status line and the buttons' tooltips)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

from src.gimap.app.presentation.i18n import tr

from ...application.saved_fit import SavedFit
from ...application.single_fit import (
    FAMILIES, INFO, Curve, FitData, FitModel, FitResult, new_component, parameter_info, prepare_curve,
)

HISTORY = 50
COALESCE_SECONDS = 1.0
"""Range changes this close together (a drag of the band, typing, the arrows of a spin box) are one step of Undo."""
SEARCH_ANGLES = ("alpha_i", "alpha_f", "wavelength")
"""The values of Model that Predict parameters searches with besides the points and the substrate."""


def search_inputs(model) -> tuple:
    """The substrate and angles a search of Predict parameters was made with: its solutions are of the models that
    share them (``FitSession.searched_for_model``)."""
    angles = tuple(getattr(model.globals.get(key), "value", None) for key in SEARCH_ANGLES)
    return (model.substrate, *angles)


@dataclass(frozen=True)
class SolutionState:
    """Only solution switches replace the active fit with a prediction in the same list."""
    solutions: list
    side: str
    result: Optional[FitResult]
    selection: Optional[tuple]
    refined_from: Optional[dict]
    model_from: Optional[int]


@dataclass(frozen=True)
class Snapshot:
    """One step of Undo: the model, the fitting range and the left-out points — the last two of ``curve``
    (going back past another curve brings back only the model)."""

    model: FitModel
    q_range: Optional[tuple]
    excluded: frozenset
    curve: object = field(default=None, compare=False)
    switch: Optional[SolutionState] = field(default=None, compare=False, repr=False)
    label: tuple = field(default=(), compare=False)
    """The change that came after this state: ``(template, values)`` in English (``"the fit ({method})"``), what
    Undo takes back and Redo brings again; ``()``: a change not named."""
    fit: Optional[tuple] = field(default=None, compare=False, repr=False)
    """``(result, result_selection, refined_from)`` then: Undo back to this state on this curve brings its fit back
    with it (after Undo of a fit that made it worse, the box showed the χ²ᵣ of the fit taken back)."""


@dataclass(frozen=True)
class Solution:
    """One solution of Predict parameters or of Analyze, as a model."""

    model: FitModel
    chi2: float
    source: str
    deviation: float = 0.0
    """How much the model's curve differs from the solution's own."""
    probability: Optional[float] = None
    """Normalized mode weight, from the evidence or from BIC when the comparison fell back."""
    intervals: tuple = ()
    """Predict parameters: (name, (best, median, low68, high68, low95, high95, error)) of every value."""
    flags: tuple = ()
    points: tuple = ()
    """Predict parameters: (fitted, given, below the network's q window, unusable) — the points its χ²ᵣ is of."""
    q_min: Optional[float] = None
    """Predict parameters: the lowest q it fitted (nm⁻¹), when it left points below the network's q window."""
    tried: Optional[int] = None
    """Predict parameters: how many compositions were given to try (1: the particles in Model); None: a choice."""
    composition: str = ""
    """Predict parameters: the composition's name (``sphere (S) + vertical cylinder (S)``), as records keep it."""
    ess: Optional[float] = None
    """Predict parameters: the effective samples of its posterior."""
    incomplete: bool = False
    """Predict parameters was stopped before every solution's posterior was sampled: this one was finished, and its
    probability is over the solutions finished."""

    diagnostics: dict = field(default_factory=dict)
    posterior_summary: dict = field(default_factory=dict)
    importance_starts: tuple = field(default=(), compare=False, repr=False)

    @property
    def label(self) -> str:
        """Its families (“Sphere”), in the interface language of now — not of when it was found."""
        return model_label(self.model)


def model_label(model: FitModel) -> str:
    """“Sphere”, “Random cylinder + Sphere”: the families of a model, in the interface language."""
    return " + ".join(tr(FAMILIES[component.family][0]) for component in model.components) or tr("no particle")


def path_name(model: FitModel, path: tuple, *, unit: bool = False, translate: bool = True, full: bool = False) -> str:
    """“R” for a model of one particle, “1·Sphere R” for one of several (``full``: always so), or
    “background” for a global value, in the interface language (and its unit); ``translate=False`` for
    the axes of a figure. Shown only: the saved tables and records name every value in full."""
    owner, key = path
    say = tr if translate else str
    info = INFO[key] if owner == "globals" or owner >= len(model.components) else parameter_info(model.components[owner], key)
    label = say(info.label) + (f" ({info.unit})" if unit and info.unit else "")
    if owner == "globals" or owner >= len(model.components) or (len(model.components) == 1 and not full):
        return label
    return f"{owner + 1}·{say(FAMILIES[model.components[owner].family][0])} {label}"


def starting_model() -> FitModel:
    """A sphere without S(q): the simplest model (S(q) is turned on where the curve shows an interference peak)."""
    return FitModel((new_component("sphere", structure=False),))


@dataclass
class FitSession:
    curve: Optional[Curve] = None
    saved_fit: Optional[SavedFit] = None
    side: str = "mean"
    q_range: Optional[tuple] = None
    """|q| from–to in nm⁻¹; ``None``: every point."""
    model: FitModel = field(default_factory=starting_model)
    result: Optional[FitResult] = None
    result_selection: Optional[tuple] = None
    """The points the last fit was made on: ``selection()`` when it started."""
    solutions: list = field(default_factory=list)
    solutions_selection: Optional[tuple] = None
    """The points the solutions' χ² is of: ``selection()`` when their search started; ``None`` for a
    solution of Analyze (no search on this page; its χ² is Analyze's)."""
    edited: bool = False
    """Whether the person or a fit has changed the starting model."""
    model_from: Optional[int] = None
    """The solution (its place in ``solutions``) last put into Model; a later edit keeps it (``refined_from``)."""
    refined_from: Optional[dict] = None
    """Where the last fit (``result``) started: ``{"solution": n (1-based), "method": "local"/"global", "edited":
    bool}`` when it started from a solution (Refine These Values), else ``None``."""
    predict_run: Optional[dict] = None
    """The last run of Predict parameters: the network, seconds, and whether it was stopped (``stopped``,
    ``finished``/``total`` solutions sampled)."""
    last_step: tuple = ()
    """The label of the step the last Undo or Redo took back or brought again (``Snapshot.label``)."""
    excluded: set = field(default_factory=set)
    """Points left out of the fit (``point_key`` of their |q|)."""
    _undo: list = field(default_factory=list)
    _redo: list = field(default_factory=list)
    _last_kind: str = ""
    """What the last step recorded was (``record``): range changes in a burst are one step."""
    _last_time: float = float("-inf")

    # -- the points ---------------------------------------------------------------------

    def data(self, *, predict: bool = False) -> Optional[FitData]:
        """The points fitted (the halves chosen, inside the range)."""
        if self.curve is None:
            return None
        return prepare_curve(self.curve, self.side, self.q_range, self.excluded,
                             weighting="file" if predict else self.model.weighting,
                             resolution="constant" if predict else self.model.resolution_mode)

    def all_points(self) -> Optional[FitData]:
        """Every point of the halves chosen (also those outside the range or left out)."""
        if self.curve is None:
            return None
        return prepare_curve(self.curve, self.side, None, weighting=self.model.weighting)

    def selection(self) -> tuple:
        """Which points are fitted: the halves, the range and the left-out points."""
        return self.side, self.q_range, frozenset(self.excluded)

    def clear_curve(self) -> None:
        """Close every result of a curve, while keeping its model."""
        self.set_curve(None)
        self.clear_history()

    def set_curve(self, curve: Optional[Curve]) -> None:
        self.curve = curve
        self.saved_fit = None
        self.q_range = None
        self.result = None
        self.result_selection = None
        self.solutions = []  # the solutions of the curve before
        self.solutions_selection = None
        self.model_from = self.refined_from = self.predict_run = None
        self.excluded = set()
        self._last_kind = ""  # a range change on this curve is a step of its own
        if curve is None or not curve.signed:
            self.side = "mean"

    # -- the model ----------------------------------------------------------------------

    def set_model(self, model: FitModel, *, record: bool = True, label: tuple = ()) -> bool:
        """``label``: what the change is (``Snapshot.label``), named by Undo."""
        if model == self.model:
            return False
        if record:
            self.record(label=label or ("a change of Model", {}))
        self.model = model
        self.edited = True
        return True

    def set_range(self, q_range, *, record: bool = True, coalesce: bool = False) -> bool:
        """The fitting range (``None``: every point); ``coalesce``: a drag or typing, one step with the
        range changes just before it. ``False`` when it is the range already."""
        q_range = None if q_range is None else tuple(sorted(float(value) for value in q_range))
        if q_range == self.q_range:
            return False
        if record:
            self.record("range" if coalesce else "", label=("the fitting range", {}))
        self.q_range = q_range
        return True

    def set_excluded(self, excluded) -> bool:
        """The left-out points (one step of Undo); ``False`` when they are these already."""
        excluded = set(excluded)
        if excluded == self.excluded:
            return False
        self.record(label=("the left-out points", {}))
        self.excluded = excluded
        return True

    # -- undo -----------------------------------------------------------------------------

    def snapshot(self, label: tuple = (), *, switching=False) -> Snapshot:
        state = (SolutionState(self.solutions, self.side, self.result, self.result_selection,
                               self.refined_from, self.model_from) if switching else None)
        return Snapshot(self.model, self.q_range, frozenset(self.excluded), self.curve, switch=state, label=label,
                        fit=(self.result, self.result_selection, self.refined_from))

    def use_solution(self, index: int) -> None:
        model = self.solutions[index].model
        if self.result is None and self.model == model and self.model_from == index:
            return
        self.record("solution", label=("solution {number} in Model", {"number": index + 1}))
        self.result = self.refined_from = self.result_selection = None
        self.model_from = index
        self.set_model(model, record=False)

    def _same_search(self, snapshot: Snapshot) -> bool:
        state = snapshot.switch
        return (state is not None and snapshot.curve is self.curve and self.solutions is state.solutions
                and self.side == state.side)

    def steps_to_fit(self) -> int:
        """Only consecutive switches on this curve, never step over edits or another run."""
        if self.result is not None:
            return 0
        steps = 0
        for step in reversed(self._undo):
            if not self._same_search(step) or step.model.weighting != self.model.weighting:
                return 0
            state = step.switch
            if (state.side, step.q_range, step.excluded) != self.selection():
                return 0
            steps += 1
            if state.result is not None:
                if state.result.model == step.model and state.selection == self.selection():
                    return steps
                return 0
        return 0

    def record(self, kind: str = "", *, now: Optional[float] = None, label: tuple = ()) -> None:
        """Remember the model, range and left-out points before a change (``label``: what the change is). A change
        of the same ``kind`` (``"range"``) within ``COALESCE_SECONDS`` of the last one continues that step."""
        now = time.monotonic() if now is None else now
        continuing = kind == "range" and kind == self._last_kind and now - self._last_time < COALESCE_SECONDS and self._undo
        self._last_kind, self._last_time = kind, now
        if continuing:
            self._redo.clear()
            return
        self._undo.append(self.snapshot(label, switching=kind == "solution"))
        del self._undo[:-HISTORY]
        self._redo.clear()

    def _is_current(self, snapshot: Snapshot) -> bool:
        """Bringing ``snapshot`` back would change nothing."""
        if self._same_search(snapshot) and (snapshot.switch.result is not self.result
                                            or snapshot.switch.model_from != self.model_from):
            return False
        if snapshot.model != self.model:
            return False
        return snapshot.curve is not self.curve or (
            snapshot.q_range == self.q_range and snapshot.excluded == frozenset(self.excluded))

    def _bring_back(self, snapshot: Snapshot) -> None:
        if self._same_search(snapshot):
            state = snapshot.switch
            self.result, self.result_selection = state.result, state.selection
            self.refined_from, self.model_from = state.refined_from, state.model_from
        elif snapshot.fit is not None and snapshot.curve is self.curve:  # the fit of that state (or none yet)
            self.result, self.result_selection, self.refined_from = snapshot.fit
        self.model = snapshot.model
        if snapshot.curve is self.curve:  # the range and points of another curve mean nothing for this one
            self.q_range = snapshot.q_range
            self.excluded = set(snapshot.excluded)
        self._last_kind = ""  # the next change is a step of its own

    def _step(self, source: list, target: list) -> bool:
        while source and self._is_current(source[-1]):
            source.pop()  # a burst that came back where it started: nothing to undo there
        if not source:
            return False
        back = source.pop()
        target.append(self.snapshot(back.label, switching=self._same_search(back)))
        self._bring_back(back)
        self.last_step = back.label
        return True

    def _next_label(self, source: list) -> tuple:
        return next((snapshot.label for snapshot in reversed(source) if not self._is_current(snapshot)), ())

    def undo_label(self) -> tuple:
        """What Undo would take back (``()``: nothing, or a step not named)."""
        return self._next_label(self._undo)

    def redo_label(self) -> tuple:
        return self._next_label(self._redo)

    def clear_history(self) -> None:
        """No step to undo or redo (a project opened: a new start, not a change of the work before)."""
        self._undo.clear()
        self._redo.clear()
        self._last_kind = ""

    def can_undo(self) -> bool:
        return any(not self._is_current(snapshot) for snapshot in self._undo)

    def can_redo(self) -> bool:
        return any(not self._is_current(snapshot) for snapshot in self._redo)

    def undo(self) -> bool:
        """The model, range and left-out points before the last change (a fit, an edit, points left out …)."""
        return self._step(self._undo, self._redo)

    def redo(self) -> bool:
        return self._step(self._redo, self._undo)

    def result_model_is_current(self) -> bool:
        return self.result is not None and self.result.model == self.model

    def result_selection_is_current(self) -> bool:
        return self.result is not None and self.result_selection == self.selection()

    def result_is_current(self) -> bool:
        """The last fit is of this model on these points (its quality and errors hold)."""
        return self.result_model_is_current() and self.result_selection_is_current()

    def solutions_searched(self) -> bool:
        """The solutions come from a search on this page (not from Analyze)."""
        return bool(self.solutions) and self.solutions_selection is not None

    def searched_for_model(self) -> bool:
        """The solutions were searched with the substrate and angles in Model (not before an edit or an Undo of
        them)."""
        return bool(self.solutions) and search_inputs(self.solutions[0].model) == search_inputs(self.model)

    def solutions_are_current(self) -> bool:
        """The solutions were searched on these points, with the substrate and angles in Model (their χ² holds)."""
        return (self.solutions_searched() and self.solutions_selection == self.selection()
                and self.searched_for_model())


__all__ = ["COALESCE_SECONDS", "FitSession", "SEARCH_ANGLES", "Snapshot", "Solution", "model_label", "path_name",
           "search_inputs", "starting_model"]
