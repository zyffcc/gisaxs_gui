"""Predict parameters on the single-curve page: what the proposal network is asked (the particles, the cut's q_z and
geometry) and what comes back (solutions as models, with their probability and posterior intervals)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

from src.gimap.app.jobs import JobRequest

from ..domain import fit_model as fm
from ..domain.cut_model import film as cut_film
from ..domain.posterior import inside_layer
from ..domain.posterior import encoding as E
from ..domain.posterior import network as _network

HANDLER = "src.gimap.features.fitting.infrastructure.adapters.posterior_job:run_predict"
MAX_PARTICLES = E.SLOTS
"""Predict takes one to this many populations."""


def network_available() -> bool:
    """Whether the proposal network (its weights and record) is where GIMaP looks for it."""
    return _network.available()


def network_file() -> str:
    """The file name of the proposal network's weights (for the message when it is missing)."""
    return _network.path().name

PARTICLES = (("The particles in Model", "model"),
             ("Spheres and upright cylinders (1–2)", "spheres_cylinders"),
             ("Any particles (1–3)", "any"))
"""What Predict tries: the particles of Model (their families, and a paracrystal or not), or a choice of the network
among compositions of these families."""

@dataclass(frozen=True)
class Predicted:
    """One solution of Predict: a model of Fitting, refined, with what the posterior says of it."""
    model: fm.FitModel
    chi2: float
    name: str
    probability: float
    intervals: dict = field(default_factory=dict)
    """Name (``R_1``, ``D_1``, ``tail_width`` …) → (best, median, low68, high68, low95, high95, error)."""
    flags: tuple = ()
    ess: float = 0.0
    points: Optional[dict] = None
    """The points χ² is of: ``fitted``, ``given``, ``below_window`` (below the network's q window), ``unusable``."""
    tried: Optional[int] = None
    """How many compositions were given to try (1: the particles in Model); None: the network chose among several."""
    diagnostics: dict = field(default_factory=dict)
    posterior_summary: dict = field(default_factory=dict)
    importance_starts: tuple = ()
    reproduction: Optional[dict] = None
    solution_index: int = 0


MANUAL_ONLY = ("Predict parameters knows spheres, random and upright cylinders with the 1D paracrystal: Model has a "
               "core–shell sphere, a hemispheroid, a lying cylinder or another interference function. Use Refine or "
               "Search, or set Particles to a choice.")


def predict_knows(model: fm.FitModel) -> bool:
    """Whether Predict parameters can propose the particles of Model as they are (``MANUAL_ONLY`` otherwise)."""
    return all(c.family in fm.NETWORK_FAMILIES and not (c.structure and c.interference != fm.DEFAULT_INTERFERENCE)
               for c in model.components)


def inside(model: fm.FitModel) -> bool:
    """Whether Model places the particles inside the top layer (Predict then refines its solutions there)."""
    return model.substrate is not None and model.substrate.placement != "surface"


def compositions(model: fm.FitModel, particles: str) -> dict:
    """``{"compositions": [...]}`` for the particles of Model, or ``{"allowed": [...]}`` for a choice (spheres and
    upright cylinders only when the particles are inside the top layer)."""
    if inside(model) and particles == "model" and any(c.family not in cut_film.FAMILIES for c in model.components):
        raise ValueError(cut_film.UNSUPPORTED)
    if inside(model) and particles == "any":
        particles = "spheres_cylinders"
    if particles == "model":
        if not 1 <= len(model.components) <= E.SLOTS:
            raise ValueError(f"Predict needs 1–{E.SLOTS} particles in Model, or Particles set to a choice")
        ordered = sorted(model.components, key=lambda c: c.value("R"))
        if not predict_knows(model):
            raise ValueError(MANUAL_ONLY)
        return {"compositions": [E.composition_index([(c.family, bool(c.structure)) for c in ordered])]}
    if particles == "spheres_cylinders":
        return {"allowed": E.select(("sphere", "vertical_cylinder"), 2)}
    if particles == "any":
        return {"allowed": E.select()}
    raise ValueError(f"Unknown choice of particles {particles!r}")


def cut_geometry(model: fm.FitModel) -> tuple[float, dict]:
    """(vacuum q_z of the cut in nm⁻¹, Model's grazing values to keep): q_z = k_i + k_f with the angles of Model;
    0 and nothing without them (the effective interface)."""
    geometry = fm.grazing(model)
    if geometry is None:
        return 0.0, {}
    return float(geometry.qz_born), {key: float(model.globals[key].value) for key in fm.GRAZING}


def cut_qz_minus(model: fm.FitModel) -> Optional[float]:
    """k_i − k_f of the cut in nm⁻¹. When both angles are available, a known substrate selects four fixed paths
    and an unknown substrate gives spheres a free effective reflection coefficient."""
    geometry = fm.grazing(model)
    if geometry is None or geometry.mode == "born" or geometry.qz_born <= 0:
        return None
    minus = geometry.k_i - geometry.k_f
    return float(minus) if abs(minus) < geometry.qz_born else None


def upright_distributions(model):
    """The fixed height, its width and its convention for each upright, keyed by increasing radius."""
    ordered = sorted(model.components, key=lambda c: c.value("R"))
    return {str(slot): dict(h=c.value("h"), sigma_h=c.value("sigma_h"), law=c.law, coupling=c.coupling)
            for slot, c in enumerate(ordered, 1) if c.family == "vertical_cylinder" and c.heights}


def predict_request(data, model: fm.FitModel, particles: str, *, seed: int = 0) -> JobRequest:
    qz, grazing = cut_geometry(model)
    law = model.components[0].law if model.components else "number_gauss"
    if law not in ("number_gauss", "lognormal", "intensity_gauss"):
        law = "number_gauss"
    coupling = model.components[0].coupling if model.components else "lma"
    upright = upright_distributions(model) if particles == "model" else {}
    heights = {slot: height["h"] for slot, height in upright.items()}
    minus = cut_qz_minus(model)
    support = {}
    if model.substrate is not None and grazing and min(grazing["alpha_i"], grazing["alpha_f"]) > 0:
        support["substrate"] = model.substrate.to_dict()
        if inside(model):  # (the network knows particles on a surface: inside_layer)
            support.update(substrate=inside_layer.surface(model.substrate).to_dict(),
                           inside_layer=model.substrate.to_dict())
        if heights:
            support["upright_heights"] = upright
    return JobRequest(handler=HANDLER, payload=dict(known_heights=heights, **support,
        q=data.q.tolist(), intensity=data.intensity.tolist(), sigma=None if data.sigma is None else data.sigma.tolist(),
        qz=qz, qz_minus=minus, grazing=grazing or None, seed=int(seed), law=law,
        coupling=coupling, **compositions(model, particles)), timeout_seconds=None)


def predicted(value: dict) -> list[Predicted]:
    """The solutions of a finished job, most probable first."""
    out = []
    for index, row in enumerate(value.get("solutions") or ()):
        chi2 = row.get("chi2")
        out.append(Predicted(fm.model_from_dict(row["model"]), float("nan") if chi2 is None else float(chi2),
                             str(row.get("name", "")), float(row.get("bic_weight", row.get("probability")) or 0.0),
                             {k: tuple(v) for k, v in (row.get("values") or {}).items()}, tuple(row.get("flags") or ()),
                             float("nan") if row.get("ess") is None else float(row["ess"]),  # (none: not sampled)
                             row.get("points") or value.get("points"),
                             value.get("tried"), row.get("diagnostics") or {}, row.get("posterior_summary") or {},
                             tuple(row.get("importance_starts") or ()), value.get("reproduction"), index))
    return out


GIVEN_SHAPES = ("sphere", "vertical_cylinder")
"""The particle shapes Analyze's automatic analysis can be given (Particle shape (GISAXS)), as Model's families."""


def model_signature(model: fm.FitModel) -> tuple:
    """The populations of Model as ``(family, with S(q))``, values aside."""
    return tuple((component.family, bool(component.structure)) for component in model.components)


def given_shape_model(model: fm.FitModel, family: str, structure: bool, free: bool) -> tuple[fm.FitModel, str]:
    """Model for a curve whose automatic analysis was given the particle shape ``family`` and reported one population
    of it, with S(q) or not (``structure``; Send to Fitting): ``"kept"`` when Model is that population already;
    ``"taken"``, one population of it, when Model is ``free`` (nobody edited it: no fit, edit, loaded model or
    project); ``"other"``, Model as it is, otherwise; ``""`` for no shape."""
    if family not in GIVEN_SHAPES:
        return model, ""
    if model_signature(model) == ((family, bool(structure)),):
        return model, "kept"
    if not free:
        return model, "other"
    return replace(model, components=(fm.new_component(family, structure=bool(structure)),)), "taken"


__all__ = ["GIVEN_SHAPES", "HANDLER", "MAX_PARTICLES", "PARTICLES", "Predicted", "compositions", "cut_geometry",
           "cut_qz_minus", "given_shape_model", "inside", "model_signature", "network_available", "network_file",
           "predict_request", "predicted"]
