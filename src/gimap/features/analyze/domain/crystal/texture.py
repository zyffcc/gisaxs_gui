"""Orientation of a phase from all its assigned ring profiles."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from .....shared.ring_profile import measured_hermans
from .film_optics import FilmAbsorption
from .pole_figure import MIN_BINS, SYSTEMATIC_FLOOR, PoleProfile
from .pole_models import GAUSSIAN_MOSAIC, hermans
from .reflections import Phase, reflections
from .texture_kernel import BIN_SAMPLES, LOG_WIDTHS, MAX_DEGREE, WIDTH_BOUNDS, PoleLibrary, candidate_axes, ring_families
from .texture_search import BIC_TIE, Hypothesis, RingData, _coefficients, multiple_poles, search


MAX_REDUCED_CHI2 = 5.
MIN_DELTA_BIC = 6.
MIN_FRACTION_SIGMA = 3.
MAX_BROAD_ISOTROPIC_CORRELATION = .99


@dataclass(frozen=True)
class TextureRing:
    """A folded profile, its fixed optical factor and an optional thickness-dependent multiplier."""

    ring_id: int
    q: float
    q_min: float
    q_max: float
    profile: PoleProfile
    transmission: np.ndarray | None = None
    absorption: FilmAbsorption | None = None


def _finite(value):
    return None if value is None or not np.isfinite(value) else float(value)


def _error(covariance, i):
    variance = covariance[i, i]
    return _finite(np.sqrt(max(0., variance))) if np.isfinite(variance) else None


def _diagnostics(problem, x):
    """Joint Jacobian incl. the profiled scales/weights, and each ring's residual degrees of freedom. χ²_red with σ
    alone scales the covariance; the joint and ring χ²_red returned add the systematic error (``SYSTEMATIC_FLOOR``)."""
    blocks, residuals, amplitudes = [], [], []
    start = len(x)
    for i, ring in enumerate(problem.rings):
        shapes = problem.shapes(x, i) if len(x) else ring.iso[None]
        coeff = _coefficients(shapes, ring.y)
        jac = np.zeros((len(ring.y), problem.parameters))
        for j in range(len(x)):
            up, down = x.copy(), x.copy()
            step = 1e-5
            up[j], down[j] = x[j] + step, x[j] - step
            jac[:, j] = coeff @ (problem.shapes(up, i) - problem.shapes(down, i)) / (2*step)
        jac[:, start:start+len(coeff)] = shapes.T
        start += len(coeff)
        amplitudes.append(coeff)
        blocks.append(jac)
        residuals.append(coeff @ shapes - ring.y)
    jac = np.concatenate(blocks)
    lengths = np.linalg.norm(jac, axis=0)
    scaled = jac / np.where(lengths > 0., lengths, 1.)
    u, s, vt = np.linalg.svd(scaled, full_matrices=False)
    rank = int(np.count_nonzero(s > np.finfo(float).eps * max(scaled.shape) * s[0]))
    leverage = np.sum(u[:, :rank]**2, axis=1)
    dof = len(jac) - problem.parameters
    red = sum(float(r @ r) for r in residuals) / dof
    covariance = np.full((problem.parameters, problem.parameters), np.nan)
    if rank == problem.parameters:
        inverse = (vt.T / s) / lengths[:, None]
        covariance = (inverse @ inverse.T) * max(red, 1.)
    local_red, local_dof = [], []
    for residual, lev in zip(residuals, np.split(leverage, np.cumsum([len(r) for r in residuals[:-1]]))):
        df = float(len(residual) - lev.sum())
        local_dof.append(df)
        local_red.append(float(residual @ residual) / df if df > 0. else None)
    judged = [r * ring.judged for r, ring in zip(residuals, problem.rings)]
    judged_red = sum(float(r @ r) for r in judged) / dof
    local_judged = [float(r @ r) / df if df > 0. else None for r, df in zip(judged, local_dof)]
    return red, covariance, amplitudes, local_red, local_dof, judged_red, local_judged


def _ring_record(data, trial, coeff, red, dof):
    ring, library = data.ring, data.library
    scale = float(coeff.sum())
    relative = coeff / scale if trial.free and scale > 0. else library.fractions
    if trial.indices:
        oriented = library.spline(trial.x[0])[trial.indices[0]]
        if len(trial.indices) == 2:
            second = library.spline(trial.x[2])[trial.indices[1]]
            oriented = trial.x[3]*oriented + (1. - trial.x[3])*second
        shape = (1. - trial.x[1])*oriented + trial.x[1]*library.isotropic
    else:
        shape = library.isotropic[None, :]
    optical_factor = ring.transmission
    if ring.absorption is not None:
        attenuation = ring.absorption.curve(trial.x[-1])
        shape = shape * attenuation
        optical_factor = optical_factor * attenuation
    contributions = scale * relative[:, None] * shape
    components = [{"hkl": f.label, "multiplicity": f.multiplicity, "q_hkl": f.q, "sum_f2": f.strength,
                   "kinematic_weight": float(kinematic), "weight": float(weight), "values": curve.tolist()}
                  for f, kinematic, weight, curve in zip(data.families, library.fractions, relative, contributions)]
    profile, use = ring.profile, data.mask
    fitted = contributions.sum(axis=0)
    residual = (profile.value[use] - fitted[use]) / profile.fit_sigma[use]
    worst = int(np.argmax(np.abs(residual)))
    f_ring, f_error, _ = measured_hermans(profile.chi[use], profile.value[use], profile.sigma[use], modes=profile.modes(use))
    return {
        "film_intensity_factor": None if optical_factor is None else optical_factor.tolist(),
        "ring_id": int(ring.ring_id), "q": float(ring.q), "q_window": [float(ring.q_min), float(ring.q_max)],
        "points": int(use.sum()), "effective_dof": dof, "reduced_chi2": _finite(red), "scale": scale,
        "herman_measured": _finite(f_ring), "herman_measured_err": _finite(f_error),
        "herman_measured_chi_max_deg": float(np.max(np.abs(profile.chi[use]))) if use.any() else None,
        "largest_residual": {"chi_deg": float(profile.chi[use][worst]), "observed_minus_fit_sigma": float(residual[worst])},
        "chi_deg": profile.chi.tolist(), "fitted": fitted.tolist(), "components": components,
    }


def _order(trial):
    """Largest fraction first, narrower width first for equal fractions."""
    if not trial.indices:
        return []
    shares = [1.] if len(trial.indices) == 1 else [float(trial.x[3]), float(1. - trial.x[3])]
    return sorted(enumerate(shares), key=lambda item: (-item[1], trial.x[2*item[0]]))


def _directions(trial, axes):
    return [list(axes[trial.indices[i]]) for i, _ in _order(trial)]


def _populations(trial, axes, covariance, trials, points):
    """Identify material that can be separated from random on the measured bins."""
    records, near_random = [], []
    gradient_resolved = np.zeros(len(trial.x))
    nonlinear = covariance[:len(trial.x), :len(trial.x)]
    by_axes = {t.indices: t for t in trials}
    for i, share in _order(trial):
        width = math.exp(trial.x[2*i])
        width_err = _error(covariance, 2*i)
        oriented = 1. - trial.x[1]
        # Propagate the covariance of (1-phi)*share, including their cross term.
        gradient = np.zeros(len(trial.x))
        gradient[1] = -share
        if len(trial.indices) == 2:
            gradient[3] = oriented if i == 0 else -oriented
        variance = gradient @ nonlinear @ gradient
        fraction = float(oriented * share)
        error = _finite(np.sqrt(max(variance, 0.)))
        product = variance * covariance[1, 1]
        correlation = _finite((gradient @ nonlinear[:, 1]) / np.sqrt(product)) if product > 0. else None
        # Every simpler hypothesis was independently optimised in the same measured bins.
        reduced = by_axes.get(trial.indices[:i] + trial.indices[i+1:])
        delta = None if reduced is None else float(reduced.bic - trial.bic)
        per_bin = None if reduced is None else float((reduced.chi2 - trial.chi2) / points)
        record = {"fwhm_deg": width, "fwhm_err_deg": None if width_err is None else width*width_err,
                  "fraction": fraction, "fraction_err": error, "delta_bic_vs_isotropic_replacement": delta,
                  "replacement_delta_chi2_per_bin": per_bin,
                  "fraction_isotropic_correlation": correlation}
        split_unresolved = (per_bin is not None and per_bin <= 1.
                            and error is not None and fraction < MIN_FRACTION_SIGMA * error
                            and correlation is not None and correlation < -np.sqrt(.5))
        # For a single axis the fractions sum to one and are always perfectly
        # anticorrelated. In a mixture, a broad share can trade with random
        # material even when the profile modulation beats a nested-model test.
        broad_trade = (len(trial.indices) == 2 and width >= math.exp(trial.x[2*(1-i)])
                       and correlation is not None and abs(correlation) > MAX_BROAD_ISOTROPIC_CORRELATION
                       and error is not None and fraction < MIN_FRACTION_SIGMA * error)
        weak_evidence = delta is not None and delta < MIN_DELTA_BIC
        if weak_evidence and len(trial.indices) == 2:
            # A one-width fit to a two-width mixture keeps the more similar width.
            # Different single axes can also explain a mixture equally well. Drop
            # only the component least supported by the two nested comparisons.
            other = by_axes.get((trial.indices[i],))
            if other is not None and other.bic < reduced.bic - BIC_TIE:
                weak_evidence = False
            elif other is not None and abs(other.bic - reduced.bic) <= BIC_TIE:
                distances = [abs(trial.x[2*j] - reduced.x[0]) for j in range(2)]
                weak_evidence = i == int(np.argmax(distances))
        if weak_evidence or split_unresolved or broad_trade:
            record["reason"] = ("isotropic replacement within 6 BIC units" if weak_evidence
                                else "fraction trades with the isotropic fraction within 3σ")
            near_random.append(record)
        else:
            records.append({**record, "axis": list(axes[trial.indices[i]])})
            gradient_resolved += gradient
    error = _finite(np.sqrt(np.maximum(0., gradient_resolved @ nonlinear @ gradient_resolved))) if records else None
    return records, near_random, error


def _weak(population) -> bool:
    error = population["fraction_err"]
    return error is not None and population["fraction"] < MIN_FRACTION_SIGMA * error


def _by_axis(populations) -> list[list[dict]]:
    """The retained populations grouped by axis: two widths about one axis (a repeated-axis hypothesis) are one
    group."""
    groups: dict = {}
    for population in populations:
        groups.setdefault(tuple(population["axis"]), []).append(population)
    return list(groups.values())


def _axis_share_weak(group, resolved_err) -> bool:
    """The share of one axis below three standard errors. For two widths about one axis the share and its error are
    those of their sum (``resolved_err``: the group holds every retained population, as a trial has at most two):
    their widths and shares trade with each other, which inflates each one's error but not that of the sum."""
    if len(group) == 1:
        return _weak(group[0])
    return resolved_err is not None and sum(p["fraction"] for p in group) < MIN_FRACTION_SIGMA * resolved_err


def fit_crystal_orientation(phase: Phase, rings: Sequence[TextureRing], *, check_cancel=None) -> dict:
    """Fit all supplied profiles of one phase. Each extraction window is in Å⁻¹.

    Relative family weights are compared by BIC; they retain the calculated
    ratios among the symmetry-equivalent poles of each family. Returned ring
    curves include the model over unmeasured bins and use the original folded
    profile's units. A cancellation callback can raise between candidates.
    """
    result = {"phase": phase.name, "ok": False, "determined": False, "parameter_status": "unavailable",
              "reasons": [], "rings": [],
              "model": GAUSSIAN_MOSAIC, "axes": [], "populations": [], "runner_up_axes": None, "delta_bic": None,
              "width_bounds_deg": list(WIDTH_BOUNDS), "max_reduced_chi2": MAX_REDUCED_CHI2,
              "min_delta_bic": MIN_DELTA_BIC, "excluded_rings": []}
    if not rings:
        result["reasons"].append("no assigned rings")
        return result
    optical_settings = {None if r.absorption is None else
                        (r.absorption.sin_incidence, r.absorption.mu_nm, r.absorption.depth_rate_nm) for r in rings}
    if len(optical_settings) != 1 or any(r.absorption is not None and r.transmission is None for r in rings):
        raise ValueError("Fitting film thickness requires one film and incidence angle across all rings.")
    axes = candidate_axes(phase)
    found = reflections(phase, max(r.q_max for r in rings))
    result.update(
        approximated_scattering_factors=list(found.approximated),
        structure_factor_source="CIF atom sites" if found.with_atoms else "unit intensity per allowed reflection",
        search_settings={"axis_index_limit": 2, "candidate_axis_count": len(axes), "max_axes_per_model": 2,
                         "width_interpolation": "cubic spline in log FWHM", "width_knots": len(LOG_WIDTHS),
                         "max_legendre_degree": MAX_DEGREE, "bin_width_deg": 1., "bin_samples": BIN_SAMPLES,
                         "selection": "BIC = chi2 + k ln(N)", "bic_tie_tolerance": BIC_TIE,
                         "axis_definition": "primitive reciprocal-lattice plane normal",
                         "mosaic_widths": "one per population; repeated axis allowed",
                         "min_distinct_axis_ring_separation_sigma": 1.,
                         "min_population_delta_bic": MIN_DELTA_BIC,
                         "max_near_random_replacement_delta_chi2_per_bin": 1.,
                         "min_separable_fraction_sigma": MIN_FRACTION_SIGMA,
                         "max_broad_isotropic_fraction_correlation": MAX_BROAD_ISOTROPIC_CORRELATION,
                         "min_isotropic_explained_variance_fraction": .5,
                         "relative_systematic_floor": SYSTEMATIC_FLOOR},
    )
    data = []
    for ring in rings:
        if check_cancel is not None:
            check_cancel()
        families = ring_families(phase, found, ring.q_min, ring.q_max)
        p = ring.profile
        mask = p.measured & np.isfinite(p.value) & np.isfinite(p.sigma) & (p.sigma > 0.)
        if not families or mask.sum() < MIN_BINS:
            reason = "no phase reflections in the extraction window" if not families else "fewer than 8 measured bins"
            result["excluded_rings"].append({"ring_id": int(ring.ring_id), "q": float(ring.q), "reason": reason})
            continue
        optics = {} if ring.transmission is None else {"transmission": ring.transmission}
        data.append(RingData(ring, families, PoleLibrary(phase, axes, families, p.chi, **optics), mask))
    if not data:
        result["reasons"].append("no assigned ring has a usable profile and a reflection in its extraction window")
        return result

    result["search_settings"]["noncollinear_poles_available"] = bool(multiple_poles(data))
    trials = search(data, len(axes), check_cancel)
    best = trials[0]
    runner = trials[1] if len(trials) > 1 else None
    problem = Hypothesis(data, best.indices, best.free)
    statistical, covariance, amplitudes, local_statistical, local_dof, red, local_red = _diagnostics(problem, best.x)
    if problem.absorption:
        index = len(best.x) - 1
        result["film_absorption"] = data[0].ring.absorption.record(best.x[index], _error(covariance, index))
    populations, near_random, resolved_err = _populations(best, axes, covariance, trials, problem.points)
    phi = float(best.x[1]) if best.indices else 1.
    phi_err = _error(covariance, 1) if best.indices else None
    delta = float(runner.bic - best.bic) if runner is not None else None
    if delta is not None and abs(delta) <= BIC_TIE:
        delta = 0.
    reasons = result["reasons"]
    if not best.indices:
        reasons.append("the isotropic model has the lowest BIC")
    elif not populations:
        reasons.append("no population can be separated from the isotropic fraction")
    if red > MAX_REDUCED_CHI2 or any(r is None or r > MAX_REDUCED_CHI2 for r in local_red):
        reasons.append("joint or ring reduced χ² exceeds 5")
    if delta is None or delta < MIN_DELTA_BIC:
        reasons.append("the competing orientation is within 6 BIC units or unavailable")
    if best.indices and (phi_err is None or any(p["fwhm_err_deg"] is None or p["fraction_err"] is None
                                                for p in populations)):
        reasons.append("fit parameters are not identifiable")
    if any(_axis_share_weak(group, resolved_err) for group in _by_axis(populations)):
        reasons.append("an oriented fraction is below three standard errors")
    for group in _by_axis(populations):
        for p in group:
            if len(group) > 1 and _weak(p):  # the axis and its share stand; the split between the widths does not
                p["share_determined"] = False
    width_at_bound = any(abs(p["fwhm_deg"] - b) < 1e-3 for p in populations for b in WIDTH_BOUNDS)
    if best.indices and (abs(phi-1.) < 1e-5 or width_at_bound):
        reasons.append("the width or isotropic limit is at a bound")
    directions = [p["axis"] for p in populations]
    fractions = [share for _, share in _order(best)]
    share_errors = ([_error(covariance, 3)]*2 if len(fractions) == 2
                    else [0.] if len(fractions) == 1 else [])
    if near_random:
        result.update(fitted_isotropic_fraction=phi, fitted_isotropic_fraction_err=phi_err)
        phi = 1. - sum(p["fraction"] for p in populations)
        phi_err = resolved_err
        fractions = [1.] if populations else []
        share_errors = [0.] if populations else []
    # In a mixed texture, f is the alignment of each population's own fibre
    # director with the surface normal, averaged over populations and isotropic material.
    result.update({
        "ok": True, "determined": bool(populations and not reasons), "axes": directions,
        "parameter_status": "conditional on the preferred candidate" if reasons else "determined",
        "populations": populations, "near_random": near_random,
        "axis_fractions": fractions, "axis_fractions_err": share_errors,
        "family_weights": "free" if best.free else "kinematic",
        "runner_up_axes": _directions(runner, axes) if runner is not None and not near_random else None,
        "runner_up_tied_axes": [_directions(t, axes) for t in trials[2:]
                                if not near_random and runner is not None and abs(t.bic-runner.bic) <= BIC_TIE],
        "runner_up_bic": float(runner.bic) if runner is not None else None, "delta_bic": delta,
        "bic": float(best.bic), "points": problem.points, "parameters": problem.parameters,
        "reduced_chi2": float(red), "reduced_chi2_statistical": float(statistical),
        "fwhm_deg": populations[0]["fwhm_deg"] if len(populations) == 1 else None,
        "fwhm_err_deg": populations[0]["fwhm_err_deg"] if len(populations) == 1 else None,
        "fraction_iso": phi, "fraction_iso_err": phi_err, "oriented_fraction": 1. - phi,
        "oriented_fraction_err": phi_err,
        "herman_crystal": sum(p["fraction"] * hermans(GAUSSIAN_MOSAIC, 0., p["fwhm_deg"], 0.)
                              for p in populations),
        "herman_crystal_reference": "each population's own fibre axis relative to the surface normal",
        "rings": [{**_ring_record(r, best, c, v, df), "reduced_chi2_statistical": _finite(w)}
                  for r, c, v, df, w in zip(data, amplitudes, local_red, local_dof, local_statistical)],
    })
    return result
