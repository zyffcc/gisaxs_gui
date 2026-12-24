"""The model of one curve as cards: one per particle component, one for background and resolution, one for the
spheres in grazing incidence, and one for links and constraints.

Each parameter is one line (``parameter_row``): name (unit), value, ± error of the last fit, min and max (when ranges
are shown), fit (free or fixed) and its link button. A card's header chooses the family, switches the interference
between neighbours S(q) on or off, and removes the component; under its parameters, the size distribution and (with
S(q)) the interference function and the coupling. Every edit emits ``edited`` with the new model, its links applied;
values typed outside their range widen the range.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping, Optional

from PyQt5.QtCore import QSignalBlocker, Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from src.gimap.app.presentation import install_safe_wheel_behavior
from src.gimap.app.presentation.i18n import tr, trf

from ...application.fit_uncertainty import linked, prune_links, renumbered
from ...application.single_fit import (
    BASE_GLOBALS,
    FAMILIES,
    GRAZING,
    INTERFERENCES,
    NETWORK_FAMILIES,
    RESOLUTION,
    SIZE_LAWS,
    Component,
    FitModel,
    grazing,
    new_component,
    with_interference,
)
from ...application.substrate_level import with_substrate
from .model_links import add_constraint, links_card, remove_constraint
from .parameter_row import ParameterRow, header, label_text
from .substrate_row import SubstrateControls

MANUAL_ONLY = "For Refine and Search: Predict parameters does not propose this family"
FAMILY_TIPS = {
    "cylinder": "Cylinders in every orientation, as in a solution or a bulk sample: radius R (half the thickness) and "
                "height h",
    "vertical_cylinder": "Cylinders standing upright on the substrate (pillars): radius R; the height from the vertical "
                         "cut",
    "lying_cylinder": "Rods or wires lying flat on the substrate in any in-plane direction: radius R (half the "
                      "thickness) and number-mean length L",
}
"""The tooltip of each cylinder in the family list: the three differ by orientation only."""
STRUCTURE_HINT = ("Turn on S(q) when the particles are dense or the curve shows an interference peak; for a "
                  "dilute sample leave it off.")
"""Beside S(q) (its tooltip). A new particle starts without S(q): with it, a curve of dilute particles gets a false
interference peak; Predict parameters decides with and without S(q) by itself."""
UPRIGHT_HEIGHT = ("Height: a horizontal cut does not show it. To fit it, fit the vertical cut as well: "
                  "Analyze ▸ Send Both Cuts to Fitting, or Fitting ▸ Fit Several Curves Together….")
"""Under a Vertical cylinder card without a given height, where the parameters are only R and σR/R (grazing
incidence: a curve measured in transmission has no vertical cut)."""
GRAZING_TITLE = "Grazing incidence and substrate"
HEMISPHEROID_FLAT = ("H/R: without the cut's angles a hemispheroid scatters like a sphere of the same radius, so the "
                     "fit keeps H/R at its value. Enter αi, αf and λ of the cut under "
                     "<a href=\"grazing\">Grazing incidence and substrate</a> to fit it.")
HEMISPHEROID_TRADE = ("H/R: with no substrate, the reflection coefficient |r|, arg r is fitted as well and takes over "
                      "part of the effect of the height, so H/R comes out poorly determined. Choose the substrate "
                      "under <a href=\"grazing\">Grazing incidence and substrate</a>, or fit a vertical cut as well "
                      "(Fitting ▸ Fit Several Curves Together…).")
HEMISPHEROID_SEEN = "H/R is fitted from this cut (its angles and the substrate)."
HEMISPHEROID_SEEN_R = "H/R is fitted from this cut (its angles, with |r| and arg r as set)."
"""Under a Hemispheroid card: what its height needs in the model as it stands, or that it is fitted
(``FitModelEditor._aspect_note``); a link shows the card of the angles."""
DROPPED = "Links or constraints that no longer hold were removed: {items}"
SIZES_TIP = ("Choose the size distribution for this population. The parameter labels give its location and width. "
             "Results also show the mean radius and relative spread by number and by intensity.")
RESOLUTION_CHOICES = {"constant": "Constant σ_q", "file": "Resolution from the file"}
WEIGHT_CHOICES = {"file": "σ from the file", "relative": "Relative (σ = I)", "poisson": "Poisson (σ = √I)",
                  "none": "None (fit ln I)"}
INTERFERENCE_TIP = ("1D paracrystal: neighbours along a line (Hosemann). 2D hexagonal paracrystal: a disordered "
                    "hexagonal lattice in the plane, averaged over its orientation. Hard spheres: the Percus–Yevick "
                    "liquid of radius R_HS and volume fraction φ. The last two are for Refine and Search only.")
COUPLING_TIP = ("LMA: every size sits among neighbours of its own size. DA: sizes and positions are independent, so "
                "the size spread adds scattering that the spacing does not modulate.")


def _narrow(box: QComboBox) -> None:
    """A combo that does not ask for the width of its longest item (the Model panel is narrow)."""
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(10)


class FitModelEditor(QWidget):
    edited = pyqtSignal(object)
    """The model after an edit by the person (``FitModel``)."""
    message = pyqtSignal(str, str)
    """(text, level): a link or constraint that could not be made, or that was removed."""

    def __init__(self, parent: Optional[QWidget] = None, *, commit_inputs=None):
        super().__init__(parent)
        self._commit_inputs = commit_inputs
        self.setObjectName("fitModelEditor")
        self.model = FitModel()
        self.show_ranges = False
        self._errors: Mapping = {}
        self._at_bounds: tuple = ()
        self._rows: dict[tuple, ParameterRow] = {}
        self._shape: tuple = ()
        self._links_card: Optional[QFrame] = None
        self._links_shape: tuple = ()
        self._substrate: Optional[SubstrateControls] = None
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(8)
        self._rebuild()

    # -- from the page ------------------------------------------------------------------

    def set_model(self, model: FitModel, errors: Optional[Mapping] = None, at_bounds=()) -> None:
        self.model = model
        self._errors, self._at_bounds = dict(errors or {}), tuple(at_bounds)
        if self._structure(model) != self._shape:
            self._rebuild()
        self._refresh_rows()  # (new rows too: the errors and the bounds of the fit)

    def set_show_ranges(self, on: bool) -> None:
        self.show_ranges = bool(on)
        for row in self._rows.values():
            row.show_range(self.show_ranges)
        for title in self.findChildren(QLabel, "fitRangeTitle"):
            title.setVisible(self.show_ranges)

    def refresh_language(self) -> None:
        """After a switch of the interface language: the cards again (names with their units, families, tips)."""
        self._rebuild()
        self._refresh_rows()

    def _ready(self) -> bool:
        """Finish numeric edits before a selector replaces their widgets."""
        return self._commit_inputs is None or self._commit_inputs()

    def _connect_choice(self, box, change):
        previous = box.currentIndex()

        def choose(index):
            nonlocal previous
            if not self._ready():
                with QSignalBlocker(box):
                    box.setCurrentIndex(previous)
                return
            previous = index
            change(box.currentData())

        box.currentIndexChanged.connect(choose)

    def add_component(self, family: str) -> None:
        if not self._ready():
            return
        radius = self.model.components[-1].value("R") if self.model.components else None
        component = new_component(family, radius=radius * 2 if radius else None, structure=False)  # S(q): off, as at the start
        self._emit(replace(self.model, components=(*self.model.components, component)))

    def path_title(self, path: tuple) -> str:
        """“1·Sphere σR/R”, “Background”: a parameter in the link menu."""
        owner, key = path
        if owner == "globals":
            return label_text(key)
        component = self.model.components[owner]
        return f"{owner + 1}·{tr(FAMILIES[component.family][0])} {label_text(key, component)}"

    # -- edits --------------------------------------------------------------------------

    def change(self, path: tuple, **changes) -> None:
        self._errors = {key: value for key, value in self._errors.items() if key != path}
        self._at_bounds = tuple(key for key in self._at_bounds if key != path)  # (a value typed: not the fit's)
        self._emit(self.model.with_parameter(path, **changes), rebuild=False)

    def link(self, path: tuple, expression: Optional[str]) -> None:
        """Link ``path`` to ``expression`` (``None``: unlink; it keeps its value, fixed)."""
        try:
            model = linked(self.model, path, expression)
        except ValueError as exc:
            self.message.emit(trf("Could not link: {reason}", reason=str(exc)), "warning")
            return
        self._errors, self._at_bounds = {}, ()
        self._emit(model)

    def set_contact(self, on: bool) -> None:
        self._emit(replace(self.model, contact=bool(on)))

    def set_substrate(self, material: str, delta: float = 0.0, beta: float = 0.0) -> None:
        """The substrate under the particles: a material of the table, ``custom`` δ and β, or none (``""``)."""
        try:
            model = with_substrate(self.model, material, delta, beta)
        except ValueError as exc:
            self.message.emit(str(exc), "warning")
            return
        self._emit(model, rebuild=False)

    def add_constraint(self, text: str) -> None:
        try:
            model = add_constraint(self.model, text)
        except ValueError as exc:
            self.message.emit(trf("Could not add the constraint: {reason}", reason=str(exc)), "warning")
            return
        self._emit(model)

    def remove_constraint(self, index: int) -> None:
        self._emit(remove_constraint(self.model, index))

    def _replace_component(self, index: int, component: Optional[Component]) -> None:
        model = self.model
        if component is None:
            model = renumbered(model, index)  # links to later components move down; to this one they go
        components = list(model.components)
        if component is None:
            del components[index]
        else:
            components[index] = component
        self._errors, self._at_bounds = {}, ()
        self._emit(replace(model, components=tuple(components)))

    def set_family(self, index: int, family: str) -> None:
        old = self.model.components[index]
        if family == old.family:
            return
        fresh = new_component(family, structure=old.structure, law=old.law, interference=old.interference)
        params = {key: old.params.get(key, value) for key, value in fresh.params.items()}
        if "aspect" in params and "h" in old.params and old.value("R") > 0:  # an upright cylinder's height and radius
            aspect = params["aspect"]
            params["aspect"] = replace(aspect, value=min(max(old.value("h") / old.value("R"), aspect.lower),
                                                         aspect.upper))
        if "L" in params and "L" not in old.params:  # a cylinder's height, else at least twice the diameter
            length = params["L"]
            start = old.value("h") if "h" in old.params else max(length.value, 4.0 * params["R"].value)
            params["L"] = replace(length, value=min(max(start, length.lower), length.upper))
        self._replace_component(index, replace(fresh, params=params, coupling=old.coupling))

    def _interference(self, index: int, kind: str) -> None:
        if kind != self.model.components[index].interference:
            self._replace_component(index, with_interference(self.model.components[index], kind))

    def _emit(self, model: FitModel, *, rebuild: bool = True) -> None:
        model, dropped = prune_links(model)  # linked values follow; links that lost a name go
        if dropped:
            self.message.emit(trf(DROPPED, items="; ".join(dropped)), "warning")
        self.model = model
        if rebuild and self._structure(model) != self._shape:
            self._rebuild()
        else:
            self._refresh_rows()
        self.edited.emit(model)

    def _refresh_rows(self) -> None:
        for row in self._rows.values():
            row.refresh(self._errors, self._at_bounds)
        self._refresh_aspect_notes()
        if self._substrate is not None:
            self._substrate.refresh()
        if self._links_signature(self.model) != self._links_shape:
            self._replace_links_card()

    # -- cards --------------------------------------------------------------------------

    @staticmethod
    def _structure(model: FitModel) -> tuple:
        return (tuple((c.family, c.structure, c.interference, c.heights, c.law, c.coupling) for c in model.components),
                model.resolution_mode, model.weighting)

    @staticmethod
    def _links_signature(model: FitModel) -> tuple:
        ties = tuple((path, p.tie) for path, p in model.parameters() if p.tie)
        return ties, tuple(model.inequalities), model.contact

    def _rebuild(self) -> None:
        while self._layout.count():
            widget = self._layout.takeAt(0).widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._rows = {}
        self._height_notes = ()
        self._aspect_notes = ()
        self._shape = self._structure(self.model)
        for index, component in enumerate(self.model.components):
            self._layout.addWidget(self._component_card(index, component))
        if not self.model.components:
            empty = QLabel(tr("No particle yet: add one above, or let Fit ▸ Predict parameters find them."), self)
            empty.setWordWrap(True)
            empty.setProperty("gimapRole", "muted")
            self._layout.addWidget(empty)
        self._layout.addWidget(self._globals_card())
        self._grazing = self._grazing_card()
        self._grazing.setVisible(self.grazing_shown)
        self._layout.addWidget(self._grazing)
        self._links_card = links_card(self)
        self._links_shape = self._links_signature(self.model)
        self._layout.addWidget(self._links_card)
        install_safe_wheel_behavior(self)
        self.set_show_ranges(self.show_ranges)

    def _replace_links_card(self) -> None:
        card = links_card(self)
        if self._links_card is not None:
            self._layout.replaceWidget(self._links_card, card)
            self._links_card.setParent(None)
            self._links_card.deleteLater()
        else:
            self._layout.addWidget(card)
        self._links_card, self._links_shape = card, self._links_signature(self.model)
        install_safe_wheel_behavior(card)

    def _card(self, name: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame(self)
        card.setObjectName(name)
        card.setProperty("gimapInfoCard", True)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(4)
        return card, layout

    def _grid(self, card: QFrame, keys, owner) -> QGridLayout:
        """One line per parameter of ``owner`` under the column titles."""
        grid = QGridLayout()
        grid.setHorizontalSpacing(3)
        grid.setVerticalSpacing(1)
        grid.setColumnStretch(2, 1)  # the ± column takes what is left (its text is cut with “…”, the tooltip has it)
        header(grid, card)
        for column in (3, 4):
            title = grid.itemAtPosition(0, column)
            if title is not None and title.widget() is not None:
                title.widget().setObjectName("fitRangeTitle")
        for line, key in enumerate(keys):
            self._rows[(owner, key)] = ParameterRow(self, grid, line, (owner, key), card)
        return grid

    def _component_card(self, index: int, component: Component) -> QFrame:
        card, layout = self._card(f"fitComponent_{index}")
        top = QHBoxLayout()
        title = QLabel(f"{index + 1}", card)
        title.setProperty("gimapRole", "strong")
        family = QComboBox(card)
        family.setObjectName(f"fitFamily_{index}")
        _narrow(family)
        for key, (name, _keys) in FAMILIES.items():
            family.addItem(tr(name), key)
            tips = ([tr(FAMILY_TIPS[key])] if key in FAMILY_TIPS else []) + ([] if key in NETWORK_FAMILIES
                                                                            else [tr(MANUAL_ONLY)])
            if tips:
                family.setItemData(family.count() - 1, "\n".join(tips), Qt.ToolTipRole)
        family.setCurrentIndex(family.findData(component.family))
        family.setToolTip(tr(FAMILY_TIPS[component.family]) if component.family in FAMILY_TIPS else "")
        self._connect_choice(family, lambda value: self.set_family(index, value))
        structure = QCheckBox("S(q)", card)
        structure.setObjectName(f"fitStructure_{index}")
        structure.setToolTip(tr("Interference between neighbours (a structure factor): choose its kind below the "
                                "parameters") + "\n" + tr(STRUCTURE_HINT))
        structure.setChecked(component.structure)

        def toggle_structure(on):
            if not self._ready():
                with QSignalBlocker(structure):
                    structure.setChecked(self.model.components[index].structure)
                return
            self._replace_component(index, replace(self.model.components[index], structure=bool(on)))

        structure.toggled.connect(toggle_structure)
        remove = QToolButton(card)
        remove.setObjectName(f"fitRemove_{index}")
        remove.setText("×")
        remove.setAutoRaise(True)
        remove.setToolTip(tr("Remove this component"))
        remove.clicked.connect(lambda: self._ready() and self._replace_component(index, None))
        top.addWidget(title)
        top.addWidget(family, 1)
        top.addWidget(structure)
        top.addWidget(remove)
        layout.addLayout(top)
        layout.addLayout(self._grid(card, component.keys(), index))
        if component.family == "vertical_cylinder" and not component.heights:
            note = QLabel(tr(UPRIGHT_HEIGHT), card)
            note.setObjectName(f"fitUprightHeight_{index}")
            note.setWordWrap(True)
            note.setProperty("gimapRole", "muted")
            note.setVisible(self.grazing_shown)
            layout.addWidget(note)
            self._height_notes = (*self._height_notes, note)
        if component.family == "hemispheroid":
            note = QLabel(card)
            note.setObjectName(f"fitHemispheroidNote_{index}")
            note.setWordWrap(True)
            note.setProperty("gimapRole", "muted")
            note.linkActivated.connect(lambda _link: self.show_grazing())
            layout.addWidget(note)
            self._aspect_notes = (*self._aspect_notes, (index, note))
            self._refresh_aspect_notes()
        laws = {key: label for key, label in SIZE_LAWS.items()
                if key not in ("lognormal", "number_gauss") or key == component.law}
        layout.addLayout(self._choice(card, "Sizes", f"fitSizes_{index}", laws, component.law, index, "law",
                                      SIZES_TIP))
        if component.structure:
            kinds = {key: name for key, (name, _keys) in INTERFERENCES.items()}
            layout.addLayout(self._choice(card, "Interference", f"fitInterference_{index}", kinds,
                                          component.interference, index, "interference", INTERFERENCE_TIP))
            layout.addLayout(self._choice(card, "Coupling", f"fitCoupling_{index}",
                                          {"lma": "LMA: P·S", "da": "DA: P + |⟨F⟩|²(S − 1)"}, component.coupling,
                                          index, "coupling", COUPLING_TIP))
        return card

    def _choice(self, card, label: str, name: str, items: dict, current: str, index: Optional[int], field: str,
                tip: str) -> QHBoxLayout:
        """One labelled choice for a population or the whole manual model."""
        row = QHBoxLayout()
        box = QComboBox(card)
        box.setObjectName(name)
        _narrow(box)
        for key, text in items.items():
            box.addItem(tr(text), key)
        box.setToolTip(tr(tip))
        box.setCurrentIndex(max(0, box.findData(current)))
        if index is None:
            self._connect_choice(box, lambda value: self._emit(replace(self.model, **{field: value})))
        elif field == "interference":
            self._connect_choice(box, lambda value: self._interference(index, str(value)))
        else:
            self._connect_choice(box, lambda value: self._replace_component(
                index, replace(self.model.components[index], **{field: str(value)})))
        row.addWidget(QLabel(tr(label), card))
        row.addWidget(box, 1)
        return row

    def _globals_card(self) -> QFrame:
        card, layout = self._card("fitGlobals")
        title = QLabel(tr("Background and beam tail"), card)
        title.setProperty("gimapRole", "strong")
        title.setToolTip(tr("I(q) = BG + k·[Σ particles + A/(1 + (|q|/w)^ν)]: the peak is the direct and "
                            "reflected beam's tail and the resolution near q = 0"))
        layout.addWidget(title)
        keys = BASE_GLOBALS + (RESOLUTION if self.model.resolution_mode == "constant" else ())
        layout.addLayout(self._grid(card, keys, "globals"))
        layout.addLayout(self._choice(card, "Resolution", "fitResolutionMode", RESOLUTION_CHOICES,
                                      self.model.resolution_mode, None, "resolution_mode",
                                      "Refine and Search smear the particle terms using constant σ_q or each point’s dQ."))
        layout.addLayout(self._choice(card, "Weights", "fitWeighting", WEIGHT_CHOICES, self.model.weighting, None,
                                      "weighting", "Refine and Search use these weights. Without a file σ, the default "
                                      "fits ln I with equal weights."))
        return card

    grazing_shown = True
    """Grazing incidence and substrate is shown (not for an I(q) measured in transmission whose model holds no angles
    and no substrate: ``set_grazing_shown``)."""
    _grazing = None
    _height_notes: tuple = ()
    """The lines under Vertical cylinder cards on where their height comes from (``UPRIGHT_HEIGHT``)."""
    _aspect_notes: tuple = ()
    """(component index, line) under Hemispheroid cards (``_aspect_note``)."""

    def set_grazing_shown(self, on: bool) -> None:
        self.grazing_shown = bool(on)
        if self._grazing is not None:
            self._grazing.setVisible(self.grazing_shown)
        for note in self._height_notes:
            note.setVisible(self.grazing_shown)
        self._refresh_aspect_notes()

    def _aspect_note(self, index: int) -> str:
        """What a hemispheroid's H/R needs as the model stands: the cut's angles, or something that sets |r|; that it
        is fitted from this curve; empty when it is held fixed."""
        component = self.model.components[index] if index < len(self.model.components) else None
        if component is None or component.family != "hemispheroid" or not self.grazing_shown:
            return ""
        aspect = component.params["aspect"]
        if not aspect.free or aspect.tie:
            return ""
        if grazing(self.model) is None:
            return HEMISPHEROID_FLAT
        globals_ = self.model.globals
        if self.model.substrate is None and (globals_["refl_amp"].free or globals_["refl_phase"].free):
            return HEMISPHEROID_TRADE
        return HEMISPHEROID_SEEN if self.model.substrate is not None else HEMISPHEROID_SEEN_R

    def show_grazing(self) -> None:
        """Scroll to the card of the angles and the substrate and put the cursor in αi."""
        if self._grazing is None or self._grazing.isHidden():
            return
        scroll = self.parentWidget()
        while scroll is not None and not isinstance(scroll, QScrollArea):
            scroll = scroll.parentWidget()
        if scroll is not None:
            scroll.ensureWidgetVisible(self._grazing, 0, 8)
        row = self.row(("globals", "alpha_i"))
        if row is not None:
            row.value.setFocus(Qt.OtherFocusReason)

    def _refresh_aspect_notes(self) -> None:
        for index, note in self._aspect_notes:
            text = self._aspect_note(index)
            note.setText(tr(text) if text else "")
            note.setVisible(bool(text))

    def _grazing_card(self) -> QFrame:
        card, layout = self._card("fitGrazing")
        title = QLabel(tr(GRAZING_TITLE), card)
        title.setProperty("gimapRole", "strong")
        title.setToolTip(tr("The angles and wavelength set the scattering paths for spheres, hemispheroids, lying "
                            "cylinders and upright cylinders with a height distribution in DA. Choose a substrate for "
                            "the four-term DWBA. With an unknown substrate, |r| and arg r set the effective reflection "
                            "coefficient."))
        layout.addWidget(title)
        layout.addLayout(self._grid(card, GRAZING, "globals"))
        self._substrate = SubstrateControls(self, card)
        layout.addLayout(self._substrate.layout)
        return card

    def row(self, path: tuple) -> Optional[ParameterRow]:
        return self._rows.get(path)


__all__ = ["FitModelEditor"]
