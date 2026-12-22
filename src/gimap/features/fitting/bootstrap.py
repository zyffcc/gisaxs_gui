"""Composition root of the Fitting feature."""

from __future__ import annotations

from src.gimap.app import AppContext

from .application import (
    ExportCurveFigure,
    ExportFitResult,
    GenerateCandidates,
    LoadCurve,
    LoadCandidateResults,
    DiscoverInSituFrames,
    ManageInSituRecords,
    ManageFittingParameterFiles,
    ManageAiFittingArtifacts,
    SaveFittingLog,
    CheckFittingDependency,
    FittingAiCalculations,
    FittingCurveCalculations,
    ManualRefinementCalculations,
    FittingModelCalculations,
    MapCandidateParameters,
    ManageFittingModelParameters,
    AiFittingCatalog,
    RefineCandidates,
    ReviewCandidates,
    RunManualFit,
    InSituWorkflowCoordinator,
    CreateInSituRecipe,
    ReviseInSituRecipe,
)
from .infrastructure.adapters import (
    MixedScatteringModelAdapter,
    AiPipelinePredictor,
    LocalCurveRepository,
    JsonCandidateRepository,
    LocalFitResultRepository,
    LocalInSituFrameRepository,
    LocalInSituRecordRepository,
    MatplotlibCurveFigureWriter,
    LocalFittingParameterFileRepository,
    LocalAiFittingArtifactRepository,
    LocalFittingLogRepository,
    ImportlibFittingDependencyAvailabilityAdapter,
    FittingModelParametersAdapter,
    AiFittingCatalogAdapter,
)
from .presentation import FittingScientificViewModel, FittingViewModel


def create_fitting_view_model(context: AppContext) -> FittingViewModel:
    if context.jobs is None:
        raise ValueError("FittingViewModel requires AppContext.jobs")
    candidate_generation = GenerateCandidates(AiPipelinePredictor(), context.jobs)
    fitting_model = MixedScatteringModelAdapter()
    return FittingViewModel(
        context=context,
        discover_insitu_frames=DiscoverInSituFrames(LocalInSituFrameRepository()),
        load_curve=LoadCurve(LocalCurveRepository()),
        export_fit_result=ExportFitResult(LocalFitResultRepository()),
        export_curve_figure=ExportCurveFigure(MatplotlibCurveFigureWriter()),
        run_manual_fit=RunManualFit(fitting_model),
        generate_candidates=candidate_generation,
        refine_candidates=RefineCandidates(candidate_generation),
        review_candidates=ReviewCandidates(),
        map_candidate_parameters=MapCandidateParameters(),
        load_candidate_results=LoadCandidateResults(JsonCandidateRepository()),
        insitu_workflow=InSituWorkflowCoordinator(),
        create_insitu_recipe=CreateInSituRecipe(),
        revise_insitu_recipe=ReviseInSituRecipe(),
        insitu_records=ManageInSituRecords(LocalInSituRecordRepository()),
        parameter_files=ManageFittingParameterFiles(LocalFittingParameterFileRepository()),
        ai_artifacts=ManageAiFittingArtifacts(LocalAiFittingArtifactRepository()),
        save_fitting_log=SaveFittingLog(LocalFittingLogRepository()),
        check_dependency=CheckFittingDependency(ImportlibFittingDependencyAvailabilityAdapter()),
        model_parameters=ManageFittingModelParameters(FittingModelParametersAdapter()),
        ai_catalog=AiFittingCatalog(AiFittingCatalogAdapter()),
        scientific=FittingScientificViewModel(
            curve=FittingCurveCalculations(),
            ai=FittingAiCalculations(),
            refinement=ManualRefinementCalculations(),
            model=FittingModelCalculations(fitting_model),
        ),
    )


CURVE_FIT_SEED = 0
"""The seed of every random draw of ``create_curve_fit``'s Predict parameters (Physics and Methods 14.8)."""


def model_words(model) -> str:
    """The composition of a fitted model as Predict names it (``sphere (S) + upright cylinder``)."""
    names = {"sphere": "sphere", "vertical_cylinder": "upright cylinder", "cylinder": "random cylinder"}
    return " + ".join(names.get(c.family, c.family) + (" (S)" if c.structure else "") for c in model.components)


def exit_path_qz(grazing: dict) -> float:
    """k_i − k_f = k(sin α_i − sin α_f) in nm⁻¹ of a cut at the grazing geometry (wavelength in nm, angles in
    degrees): where the exit-reflected path of a sphere is evaluated (level 3)."""
    import math

    wavelength, incident, exit_angle = (float(grazing[key]) for key in ("wavelength", "alpha_i", "alpha_f"))
    if not (wavelength > 0 and 0 < incident < 90 and 0 < exit_angle < 90):
        raise ValueError("The exit-reflected path needs a wavelength and both positive grazing angles")
    return 2.0 * math.pi / wavelength * (math.sin(math.radians(incident)) - math.sin(math.radians(exit_angle)))


SHAPES = ("sphere", "vertical_cylinder")
"""The particle shapes a person can give the automatic fit (``curve_fit(shape=…)``): spheres, upright cylinders."""


def create_curve_fit(*, predict_settings=None):
    """Predict parameters as a plain function, for the analyses that fit one cut on their own (Run Automatic
    Analysis, Batch Export's particle model, Process with AI and the command line).

    During replay, ``predict_settings`` restores the composition policy, model and sampling options.
    The newly measured cut still supplies q_z, wavelength, grazing angles and substrate.

    ``curve_fit(q_inv_angstrom, intensity, sigma, *, components=(), distance_nm=None, report=None, cancelled=None,
    evaluated=None, halves=None, cut_qz=None, substrate=None, grazing=None, shape=None)`` finds the particles of one cut on |q|: the given composition
    (1 = sphere, 2 = random cylinder, 3 = vertical cylinder, each with a paracrystal); with a ``shape`` (``SHAPES``)
    instead, one population of that shape, with or without a paracrystal; with neither, the network's choice among
    one or two populations of spheres and upright cylinders, with or without a paracrystal (random cylinders cost far
    more time: give them as the composition). It returns the distinct solutions, most probable first, as the rows of
    the 1D Predict window (``posterior_job.curve_rows``: values, curves, ``probability``, ``at_bounds``, ``warnings``).
    Every row also names what made it: ``network`` (``{"name", "sha256"}``: the proposal network and the SHA-256 of
    its weights file, as the 1D Predict record writes them) and ``seed`` (``CURVE_FIT_SEED``).
    Units of the result: q, σ_Res in nm⁻¹; R, h, D in nm. ``distance_nm`` and ``evaluated`` are accepted for the
    callers of the former quick fit and not used (the network needs no start). ``report``, if given, hears how far
    the fit is, as dicts: ``{"stage", "done", "total"}`` (Predict's stages: ``proposals``, ``refinement``,
    ``starts``, ``search``, ``sampling``) and ``{"best": model, "chi2": χ²ᵣ}`` (the best least-squares fit so far).
    When the angles of the Yoneda cut are known, ``cut_qz`` is its vacuum q_z = k(sin α_i + sin α_f) in nm⁻¹.
    Predict fits the Born term there (level 2) and reports its reflected-beam cut flags. With the grazing geometry
    too (``grazing``: wavelength in nm, α_i and α_f in degrees) and no substrate, spheres also get the exit-reflected
    path at k_i − k_f = k(sin α_i − sin α_f) with a free effective reflection coefficient (level 3); a replayed record
    (``predict_settings``) that was fitted without it is fitted without it again. With no cut q_z it fits the
    effective interface at q_z = 0 (level 1). With a substrate record and measured grazing geometry, the fit uses
    the four-term DWBA (level 4).

    The curve is prepared first (``shared/signed_cut``), so a cut with both halves and of any length can be given.
    ``halves`` says what to fit of a cut through the beam: ``mean`` / ``positive`` / ``negative`` (``both`` and
    ``both_abs`` mean the mean); every finite point is an observation, a chosen half without any raises
    ``MissingHalf`` and under ``mean`` a cut with one half is that half. ``None``: a signed q is fitted on the mean of
    its halves, a one-sided curve as it comes (without a point at q = 0). More than ``MAX_FIT_POINTS`` points are
    merged. Every row says what was fitted: ``prepared`` (the note, in English; empty when the curve was taken as it
    came), ``preparation`` (``halves``, ``points``, ``averaged``, ``one_half``, ``merged``) and ``curve_notes``
    (``application.curve_intake``: a σ estimated for a curve without one — then the points with I ≤ 0 are left out —
    and the negative and zero intensities kept with their σ; each ``{"kind", "text", counts}``).

    A curve that cannot be fitted is a ``ValueError`` that names what was to be fitted: fewer than
    ``CURVE_FIT_MIN_POINTS`` points (``TOO_FEW_FOR_CURVE_FIT``, by the half), a σ that is not finite and positive
    (``shared/signed_cut.BAD_SIGMA``, also when points are merged), the network missing.
    """
    from types import SimpleNamespace

    import numpy as np

    from src.gimap.shared import fit_names
    from src.gimap.shared.signed_cut import PreparedCut, fit_halves, merge_points, prepare_cut

    from .application.predict_methods import predict_methods_text, run_open_flags
    from .application.single_fit import CURVE_FIT_MIN_POINTS, TOO_FEW_FOR_CURVE_FIT
    from .application.single_predict import predicted
    from .domain.fit_engine import FitData
    from .application.fit_reproduction import prediction_record
    from .application.workflow_v5 import default_options
    from .domain.posterior import encoding, network, parallel, refine
    from .infrastructure.adapters.posterior_job import batch_compositions, curve_rows, encode, fitted_points
    from .infrastructure.reproduce_fit import predict_options, prediction_plan
    from .infrastructure.adapters.workflow_v5 import prepare_sides, side_notes

    # A replayed record keeps its level: one fitted without the exit-reflected path (its k_i − k_f None) stays so;
    # settings that do not mention it (a seed alone) leave the level to the angles.
    two_paths = predict_settings is None or predict_settings.get("qz_minus", 0.0) is not None
    algorithm = {key: predict_settings[key] for key in (
        "seed", "compositions", "allowed", "shortlist", "samples", "local_samples", "refine_modes", "explored",
        "law", "coupling", "min_probability", "model_error_floor",
    ) if predict_settings is not None and key in predict_settings}

    def prepared(q, intensity, sigma, halves) -> PreparedCut:
        finite = q[np.isfinite(q)]
        if halves is not None or (np.any(finite < 0) and np.any(finite > 0)):
            return prepare_cut(q, intensity, sigma, None, fit_halves(halves), every_point=True)
        order = np.argsort(np.abs(q), kind="stable")
        order = order[q[order] != 0]  # a point at q = 0 is on neither side of the beam: the fit does not take it
        x, y, s, group = merge_points(np.abs(q)[order], intensity[order], None if sigma is None else sigma[order])
        note = f"{group} neighbouring points merged ({x.size} points for the fit)" if group > 1 else ""
        return PreparedCut(x, y, s, note, "", 0, int(order.size), group)

    def curve_fit(q_inv_angstrom, intensity, sigma, *, components=(), distance_nm=None, report=None, cancelled=None,
                  evaluated=None, halves=None, cut_qz=None, substrate=None, grazing=None, shape=None):
        if shape is not None and shape not in SHAPES:
            raise ValueError(f"The particle shape is one of {', '.join(SHAPES)}, not {shape!r}")
        options = {**default_options(), "q_unit": "A^-1", "side": "positive", "components": list(components)}
        cut = prepared(np.asarray(q_inv_angstrom, dtype=float).reshape(-1), np.asarray(intensity, float).reshape(-1),
                       None if sigma is None else np.asarray(sigma, float).reshape(-1), halves)
        if cut.points < CURVE_FIT_MIN_POINTS:
            raise ValueError(TOO_FEW_FOR_CURVE_FIT[cut.halves_used].format(points=cut.points,
                                                                           minimum=CURVE_FIT_MIN_POINTS))
        try:
            items = prepare_sides(cut.q, cut.intensity, cut.sigma, options)
        except ValueError as exc:  # "positive: …" is its name for the curve on |q| it was handed, not a half of the cut
            reason = str(exc)
            raise ValueError(reason[len("positive: "):] if reason.startswith("positive: ") else reason) from None
        item = items[0]
        chosen = (batch_compositions(list(components)) if components else
                  {"allowed": encoding.select((shape,), 1)} if shape else  # the person's shape: one population
                  {"allowed": encoding.select(("sphere", "vertical_cylinder"), 2)})
        proposals = network.load()
        if substrate is not None:
            chosen.update(substrate=substrate, grazing=grazing)
        elif grazing and cut_qz:  # the solution keeps the measured angles and λ (not their equivalent at 0.1 nm)
            chosen["grazing"] = grazing
            if two_paths:
                chosen["qz_minus"] = exit_path_qz(grazing)
        settings = predict_options({"seed": CURVE_FIT_SEED, "qz": cut_qz,
                                    "reflected_beam": True if cut_qz else None, **chosen, **algorithm})
        heard = {}
        if report is not None:
            heard = dict(progress=lambda stage, done, total: report({"stage": stage, "done": done, "total": total}),
                         preview=lambda _latest, best: best and report({"best": model_words(best[0]), "chi2": best[1]}))
        solutions = refine.predict(proposals, item["q"], item["observed"], item["sigma"],
                                   cancelled=cancelled, threads=parallel.default_threads(), **settings, **heard)
        if not solutions:
            raise ValueError("Predict parameters found no solution for this curve")
        q = np.asarray(item["q"], float)
        rows = curve_rows(item, solutions[:5], np.linspace(q.min(), q.max(), options["render_points"]),
                          chosen_by="user_composition" if components or shape else "network_choice")
        made_of = {"halves": cut.halves_used, "points": int(len(item["q"])), "averaged": cut.averaged,
                   "one_half": cut.single, "merged": cut.merged}
        # As the 1D Predict record names it: the network and the SHA-256 of its weights (checked when it is loaded).
        used = {"name": network.path().stem, "sha256": (getattr(proposals, "meta", None) or {}).get("sha256")}
        if used["sha256"]:
            plan = prediction_plan(dict(q=q.tolist(), intensity=item["observed"].tolist(), sigma=item["sigma"].tolist()),
                                   settings, network.path(), proposals.meta,
                                   display_q=np.linspace(q.min(), q.max(), options["render_points"]), limit=5)
            rows[0]["reproduction"] = prediction_record(plan, [encode(s) for s in solutions[:5]])
        for row in rows:
            row.update(prepared=cut.note, preparation=dict(made_of), network=dict(used), seed=settings["seed"],
                       curve_notes=side_notes(item, {}))  # an estimated σ, negative and zero intensities
        # (the points with their lowest q, as the rows' verdicts take them: a row keeps the counts only, and on every
        # point the Methods paragraph would count and judge points below the network's window it did not fit)
        level = (rows[0].get("diagnostics") or {}).get("substrate_level")
        rows[0]["methods"] = reported_methods(item, solutions[:5],
                                              fitted_points(item["q"], item["observed"], item["sigma"]), cut, shape,
                                              tried=1 if components else None, level=level)
        return rows

    def reported_methods(item, solutions, points, cut, shape, *, tried, level=None) -> str:
        """The Methods and Results paragraphs (English, ``predict_methods``) of the most probable solution, the one
        the analyses report; ``""`` when they cannot be made (they never stop the fit). A radius the run's answer
        calls not determined is so here too: flagged ``qzR_fail``, or ``qzR_cov`` unless the shape was given at level
        3 (where the run states the error such radii have, Physics and Methods 8.5)."""
        try:
            found = predicted({"solutions": [encode(s, points) for s in solutions], "tried": tried})
        except (AttributeError, KeyError, TypeError, ValueError):
            return ""
        if not found:
            return ""
        data = FitData(np.asarray(item["q"], float), np.asarray(item["observed"], float),
                       np.asarray(item["sigma"], float))
        signed = SimpleNamespace(q=np.array([-1.0, 1.0])) if cut.halves_used in ("mean", "positive", "negative") \
            else None  # (a cut through the beam: which halves were fitted is said)
        opened = run_open_flags(shape, level)
        return predict_methods_text(found[0], data, solutions=found, shape=shape or "", open_flags=opened,
                                    stated_error=fit_names.stated_radius_error(shape, level),
                                    sigma_estimated=item.get("sigma_level") is not None, curve=signed,
                                    side=cut.halves_used or "mean")

    return curve_fit
