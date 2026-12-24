"""Predict parameters on the single-curve page: GIMaP's proposal network and the posterior it starts, in a job process
(``application/single_predict.py``, ``infrastructure/adapters/posterior_job.py``).

The particles to try (those of Model, or a choice of families for the network to choose among) are shown under the
method; every solution is refined by least squares (``domain.posterior.refine.predict``, one path). The solutions go
to Results with their probability, the most probable into Model; the refined values of the solution in Model with
their 68 % intervals, the points its χ²ᵣ is of and its flags are listed in Fit details (``posterior_lines``; the
words: ``predict_texts``, the names and sentences of ``shared/fit_names``).
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Mapping, Optional

from PyQt5.QtCore import QSignalBlocker

from src.gimap.app.presentation.i18n import tr, trf
from src.gimap.app.presentation.theme import set_role

from ...application.single_predict import (PARTICLES, given_shape_model, model_signature, network_available,
                                            predict_request, predicted)
from ...application.substrate_level import (Substrate, cut_geometry_of, prediction_model, recorded_cut_geometry,
                                             same_geometry, with_cut_geometry)
from ..predict_substrate import INSIDE_DEPTH, INSIDE_SPREAD, INSIDE_THICK, ON_SUBSTRATE, PredictSubstrateDialog
from .predict_progress import PredictProgressMixin, as_solutions, preview_grid
from .predict_texts import solution_lines

LOG = logging.getLogger(__name__)

MISSING = "Predict parameters needs GIMaP's proposal network, which is missing in this installation ({name})."
CUT_FROM_ANALYZE = "Cut from Analyze: αi {alpha_i}°, αf {alpha_f}°, λ {wavelength} nm"
CUT_IN_MODEL = "Cut: αi {alpha_i}°, αf {alpha_f}°, λ {wavelength} nm"
TWO_PATHS = "spheres: two paths, reflection fitted"
TOOK_GEOMETRY = "Cut geometry from {name}, as Analyze recorded it: αi {alpha_i}°, αf {alpha_f}°, λ {wavelength} nm."
KEPT_SUBSTRATE = "Substrate {substrate} kept from Model: Predict uses the four-term DWBA."
SHAPE_WORDS = {("sphere", False): "spheres without S(q)", ("sphere", True): "spheres with S(q)",
               ("vertical_cylinder", False): "upright cylinders without S(q)",
               ("vertical_cylinder", True): "upright cylinders with S(q)"}
TOOK_SHAPE = ("Model: one population of {shape}, as Analyze's automatic analysis of this frame fitted the particle "
              "shape it was given; Predict parameters fits the particles in Model.")
KEPT_SHAPE = ("Model holds one population of {shape}, as Analyze's automatic analysis of this frame fitted the "
              "particle shape it was given; Predict parameters fits the particles in Model.")
OTHER_SHAPE = ("Analyze's automatic analysis of this frame was given a particle shape and fitted {shape}; Model keeps "
               "its particles, as you set them.")
SHAPE_REMOVED = ("The particles taken from Analyze with the curve before are removed: this curve brings no particle "
                 "shape, so Model and Predict's particle choice are back to what they were.")
PARTICLES_BACK = ("This curve brings no particle shape from Analyze: Predict's particle choice is back to what it was "
                  "before the curve before.")
"""What Model does with the particle shape the automatic analysis of the frame sent was given
(``single_predict.given_shape_model``)."""
TOOK_SUBSTRATE = ("Substrate {substrate} from Analyze's automatic analysis of this frame, which fitted the cut on it: "
                  "Predict uses the four-term DWBA. Change it in Model ▸ Cut geometry and substrate….")
OTHER_SUBSTRATE = ("Analyze's automatic analysis fitted this frame on {analyzed}; Model keeps {substrate}, as you set "
                   "it. Change it in Model ▸ Cut geometry and substrate… to compare with Analyze.")
SUBSTRATE_REMOVED = ("Substrate {substrate}, taken from Analyze with the curve before, is removed: this curve brings "
                     "none.")
TRANSMISSION_CUT = ("Measured in transmission: no substrate or angles apply. Remove those in Model with Cut geometry "
                    "and substrate.")
GEOMETRY_REMOVED = "{name} has no recorded cut geometry: the αi, αf and λ taken from the previous cut were removed."
NOT_THE_RECORD = ("not the Analyze record of this curve (αi {alpha_i}°, αf {alpha_f}°, λ {wavelength} nm): Cut "
                  "geometry and substrate… copies it")
"""Said after Model's cut when the open curve's record holds other angles or another λ (an edit, an earlier model)."""


def _shown(geometry) -> dict:
    return {key: f"{value:.4g}" for key, value in geometry.items()}


def cut_level(substrate) -> str:
    """The model the cut line names: the four-term DWBA on the substrate, or the particles inside its top layer."""
    if substrate.placement == "surface":
        return trf(ON_SUBSTRATE, substrate=tr(substrate.label))
    if not substrate.layers:
        return trf(INSIDE_THICK, substrate=tr(substrate.label))
    template = INSIDE_SPREAD if substrate.placement == "spread" else INSIDE_DEPTH
    return trf(template, substrate=tr(substrate.label), depth=f"{substrate.depth_nm:g}")

class PredictPageMixin(PredictProgressMixin):
    def setup_predict(self) -> None:
        self._predict_job_id = None
        self._cut_record = (None, {})
        self._predict_selection = None
        self.setup_predict_progress()  # the stages, the time, and what Stop keeps (predict_progress.py)
        taken = self._remembered("cut_geometry")
        self._geometry_taken = taken if isinstance(taken, dict) and {"taken", "before"} <= set(taken) else None
        self._shape_taken = None  # (follow_given_shape)
        self.predict_substrate_button.clicked.connect(self.edit_predict_cut)
        for text, value in PARTICLES:
            self.predict_particles.addItem(tr(text), value)
        stored = self._remembered("predict_settings")
        self.apply_predict_settings(stored if isinstance(stored, dict) else {})
        self.predict_particles.currentIndexChanged.connect(
            lambda _index: self._remember(predict_settings=self.predict_settings()))

    def reset_cut_flags(self) -> None:
        """The reflected beam and measured q_z describe only the cut that was open."""
        self._cut_record = (None, {})
        self.reflected_beam.setChecked(False)
        self.measured_qz.setValue(0.0)

    def predict_settings(self) -> dict:
        return {"particles": self.predict_particles.currentData()}

    def apply_predict_settings(self, settings: dict) -> None:
        for key, combo, default in (("particles", self.predict_particles, "model"),):
            blocker = QSignalBlocker(combo)
            index = combo.findData(settings.get(key, default))
            combo.setCurrentIndex(index if index >= 0 else combo.findData(default))
            del blocker

    def predict_available(self) -> bool:
        return network_available()

    def edit_predict_cut(self) -> None:
        model = self.session.model
        cut = dict(grazing={key: model.globals[key].value for key in ("wavelength", "alpha_i", "alpha_f")},
                   substrate=None if model.substrate is None else model.substrate.to_dict())
        curve, record = self._cut_record
        if curve is self.session.curve and curve is not None:
            data = self.session.all_points()
            record = dict(record, source_points=curve.q.size, displayed_points=data.q.size if data else None)
        else:
            record = {}
        dialog = PredictSubstrateDialog(cut, self, record=record, beam_unit=getattr(self, "_beam_unit", "wavelength"))
        if dialog.exec_():
            self._beam_unit = dialog.beam_unit.currentData()  # (shown so the next time)
            self._keep_geometry(None)  # the person's geometry from now on: another curve does not take it away
            self.set_model(prediction_model(model, dialog.cut()), label=("an edit in Model", {}))
        dialog.deleteLater()

    def follow_cut_geometry(self, observation, name: str, substrate: Optional[Mapping] = None) -> None:
        """Model takes the cut geometry Analyze recorded with a curve it opens (αi, αf, λ: Predict's level 3, or 4
        with a substrate in Model). For a curve without one, a geometry taken from an earlier curve that nobody
        changed since goes back to what Model held before it; a geometry the person entered stays.

        ``substrate``: the substrate (``Substrate.to_dict``, layers included) Analyze's automatic analysis fitted
        this frame on (Send to Fitting). Model takes it with the angles unless it holds a substrate of the person's
        own; a substrate taken so for an earlier curve is replaced, or removed for a curve that brings none."""
        model = self.session.model
        recorded = recorded_cut_geometry(observation)
        held, current = self._geometry_taken, cut_geometry_of(model)
        taken_still = bool(held) and same_geometry(current, held.get("taken"))
        own_taken = (held or {}).get("substrate")
        substrate_still = bool(own_taken) and model.substrate is not None and model.substrate.to_dict() == own_taken
        theirs = None if substrate_still else model.substrate  # (the person's, or none)
        try:
            incoming = Substrate.from_dict(substrate) if recorded is not None else None
        except (KeyError, TypeError, ValueError):
            incoming = None
        if recorded is not None:
            before = held["before"] if taken_still else current
            final = theirs if theirs is not None else incoming
            self.session.model = prediction_model(model, {
                "grazing": dict(recorded), "substrate": None if final is None else final.to_dict()})
            taken = {"substrate": incoming.to_dict()} if final is not None and final is incoming else {}
            self._keep_geometry({"taken": recorded, "before": before, **taken})
            self._log(trf(TOOK_GEOMETRY, name=name, **_shown(recorded)))
            if theirs is not None:
                self._log(trf(KEPT_SUBSTRATE, substrate=tr(theirs.label)))
                if incoming is not None and incoming != theirs:
                    self._log(trf(OTHER_SUBSTRATE, analyzed=tr(incoming.label), substrate=tr(theirs.label)))
            elif incoming is not None:
                self._log(trf(TOOK_SUBSTRATE, substrate=tr(incoming.label)))
            elif substrate_still:
                self._log(trf(SUBSTRATE_REMOVED, substrate=tr(model.substrate.label)))
        elif held:
            if taken_still:
                self.session.model = with_cut_geometry(self.session.model, held["before"])
                self._log(trf(GEOMETRY_REMOVED, name=name))
            if substrate_still:
                self.session.model = prediction_model(self.session.model, {
                    "grazing": cut_geometry_of(self.session.model), "substrate": None})
                self._log(trf(SUBSTRATE_REMOVED, substrate=tr(model.substrate.label)))
            self._keep_geometry(None)

    def follow_given_shape(self, shape: Optional[Mapping]) -> None:
        """Model takes the population Analyze's automatic analysis of this frame fitted with the particle shape it was
        given (``shape``: ``{"family", "structure"}``, Send to Fitting), and Predict parameters fits the particles in
        Model; a Model someone edited keeps its particles. Particles taken so are the curve's: the next curve replaces
        them with its own, or one that brings none gives back the Model and the particle choice held before."""
        held, edited = self._shape_taken, self.session.edited  # (a fit, an edit or a loaded model or project edits it)
        still = bool(held) and not edited and model_signature(self.session.model) == held["taken"]
        family, structure = (shape or {}).get("family") or "", bool((shape or {}).get("structure"))
        model, outcome = given_shape_model(self.session.model, family, structure, not edited)
        if not outcome:
            if still:  # (only the populations: the angles, λ and substrate are this curve's, follow_cut_geometry)
                self.session.model = replace(self.session.model, components=held["before"])
                self.apply_predict_settings({"particles": held["particles"]})
                self._log(tr(PARTICLES_BACK if held.get("kept") else SHAPE_REMOVED))
            self._shape_taken = None
            return
        words = tr(SHAPE_WORDS[(family, structure)])
        if outcome == "other":
            self._shape_taken = None
            self._log(trf(OTHER_SHAPE, shape=words))
            return
        particles = self.predict_settings()["particles"]
        if outcome == "taken" or (not edited and not still and particles != "model"):  # (“kept”: the choice changes)
            before = held if still else {"before": self.session.model.components, "particles": particles,
                                         "kept": outcome == "kept"}
            self._shape_taken = {**before, "taken": model_signature(model)}
            self.session.model = model
        self.apply_predict_settings({"particles": "model"})
        self._log(trf(TOOK_SHAPE if outcome == "taken" else KEPT_SHAPE, shape=words))

    def _keep_geometry(self, held) -> None:
        self._geometry_taken = held
        self._remember(cut_geometry=held)

    def measured_in_transmission(self) -> bool:
        """The open curve is an I(q) Analyze recorded as measured in transmission."""
        curve, record = self._cut_record
        return (curve is not None and curve is self.session.curve and record.get("source") == "radial_bins"
                and record.get("measurement") == "transmission")

    def refresh_predict_cut(self) -> None:
        """The cut's angles and the level they give, under the method; without both angles, the reflected-beam
        choice of the effective interface instead. A transmission I(q) has neither: the cut settings, and Model's
        Grazing incidence and substrate, show only while Model still holds angles or a substrate, to remove them."""
        model = self.session.model
        geometry = cut_geometry_of(model)
        active = geometry["alpha_i"] > 0 and geometry["alpha_f"] > 0
        if self.measured_in_transmission():
            held = geometry["alpha_i"] > 0 or geometry["alpha_f"] > 0 or model.substrate is not None
            self.predict_substrate_note.setText(tr(TRANSMISSION_CUT) if held else "")
            for widget in (self.predict_substrate_note, self.predict_substrate_button):
                widget.setVisible(held)
            self.model_editor.set_grazing_shown(held)
            self.reflected_beam.setVisible(False)
            self.predict_qz_row.setVisible(False)
            return
        self.predict_substrate_button.setVisible(True)
        self.model_editor.set_grazing_shown(True)
        if active:
            held = self._geometry_taken
            from_record = bool(held) and same_geometry(geometry, held.get("taken"))
            level = cut_level(model.substrate) if model.substrate is not None else tr(TWO_PATHS)
            parts = [trf(CUT_FROM_ANALYZE if from_record else CUT_IN_MODEL, **_shown(geometry)), level]
            curve, record = self._cut_record
            recorded = recorded_cut_geometry(record) if curve is not None and curve is self.session.curve else None
            other = recorded is not None and not same_geometry(geometry, recorded)
            if other:
                parts.append(trf(NOT_THE_RECORD, **_shown(recorded)))
            self.predict_substrate_note.setText(" · ".join(parts))
            set_role(self.predict_substrate_note, "warning" if other else "muted")
        else:
            self.predict_substrate_note.setText("")
        self.predict_substrate_note.setVisible(active)
        self.reflected_beam.setVisible(not active)
        self.predict_qz_row.setVisible(not active and self.reflected_beam.isChecked())

    def _start_predict(self, data, model, selection, curve) -> None:
        settings = self.predict_settings()
        particles = settings["particles"]
        if particles == "model" and not model.components:
            particles = "spheres_cylinders"  # nothing in Model yet: the network chooses
        request = predict_request(data, model, particles)
        if self.reflected_beam.isChecked() and "substrate" not in request.payload:
            request.payload["reflected_beam"] = True
            if not request.payload["qz"] and self.measured_qz.value():
                request.payload["measured_qz"] = self.measured_qz.value()
        self._predict_job_id = request.job_id
        self._predict_selection = selection
        self._predict_grid = preview_grid(data.q)  # where the fits are drawn while Predict runs
        given = request.payload.get("compositions")
        self._predict_started(None if given is None else len(given))
        self.tasks.submit("fit", lambda: self._run_predict_job(request),
                          on_done=lambda value: self._predict_finished(value, curve, selection),
                          on_error=lambda message, details="": self._failed(message, details, curve))

    def _run_predict_job(self, request):
        if self._stop_event.is_set():
            raise RuntimeError("Fitting cancelled")
        result = self.view_model.context.jobs.run(request, self._predict_progress)
        if not result.succeeded:
            error = result.error
            if error is not None and error.message != "Fitting cancelled":
                LOG.warning("Predict parameters failed (%s): %s\n%s", error.exception_type or error.code,
                            error.message, error.traceback)
            raise RuntimeError(error.message if error else "Predict parameters failed")
        return result.value

    def _predict_progress(self, progress) -> None:
        if self._stop_event.is_set():
            self._cancel_predict()
        else:
            self._predict_report(progress)

    def _cancel_predict(self) -> None:
        if self._predict_job_id:
            self.view_model.context.jobs.cancel(self._predict_job_id)

    def _predict_finished(self, value, curve, selection) -> None:
        self._predict_job_id = None
        self._predict_clock.stop()
        self._predict_partial = None
        solutions = as_solutions(predicted(value))
        if curve is None or curve is self.session.curve:
            self.session.predict_run = {"stopped": False, "network": value.get("network"),
                                        "seconds": value.get("seconds"), "reproduction": value.get("reproduction")}
        self._solutions_found(solutions, curve, selection)

    def posterior_lines(self) -> list[str]:
        """Fit details of the solution in Model: its refined values with their 68 % intervals, its probability, the
        points of its χ²ᵣ and its flags (``predict_texts.solution_lines``)."""
        solution = next((s for s in self.session.solutions if s.model == self.session.model and s.intervals), None)
        if solution is None:
            return []
        return solution_lines(solution, self.session.solutions, len(self.session.model.components) > 1)


__all__ = ["MISSING", "PredictPageMixin"]
