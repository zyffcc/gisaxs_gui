"""The record of a spray run: everything needed to say where a value comes from and to compute it again.

``run.jsonl`` holds one JSON object per line, in the order things happened (Physics and Methods 14.11): first the
``run`` (versions, settings, geometry, network, frames of the substrate), then ``state``, ``fit``, ``fit_failed``,
``advice``, ``decision``, ``pulses`` (all of them, when the spray log grew) and, at the end, ``end``; ``number`` is the state, from 1 as on the page. Lengths are in nm, angles in
degrees, times in seconds since 1970 (UTC).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.gimap.shared.revision import source_changes, source_commit
from src.gimap.shared.version import SOFTWARE

from ..domain.run import FrameFacts
from ..domain.spray.family import FAMILY, VERSION, parameters
from ..domain.spray.fit import MODEL_ERROR, Estimate
from .live_run import LiveRun
from .models import MISFIT_LIMIT, Advice, Decision, NetworkInfo, Result, RunSettings

SCHEMA = "gimap.spray-run/1"
UNITS = {"h_small": "nm", "R_small": "nm", "h_large": "nm", "R_large": "nm", "fractal_xi": "nm", "depth": "nm",
         "cnf_thickness": "nm", "water_film": "nm", "smear_deg": "deg"}
"""Units of the parameters that have one; the others are ratios."""


def frame_entry(facts: FrameFacts) -> dict[str, Any]:
    entry = {"file": Path(facts.path).name, "sha256": facts.sha256 or None, "alpha_i_deg": facts.alpha_deg,
             "exposure_source": "assumed_1s" if facts.exposure_assumed else "metadata",
             "alpha_i_source": facts.alpha_source, "exposure_s": facts.seconds, "end_time": facts.time,
             "end_time_source": facts.end_time_source or None}
    return entry | ({"monitors": dict(facts.monitors)} if facts.monitors else {})


def image_entry(frames: tuple[FrameFacts, ...]) -> dict[str, Any]:
    """The actual exposures used to form one angle of one state."""
    times = [frame.time for frame in frames if frame.time is not None]
    span = round(max(times) - min(times), 6) if times and len(times) == len(frames) else None
    used = sum(frame.seconds for frame in frames)
    assumed = sum(frame.exposure_assumed for frame in frames)
    return {"angle_deg": frames[-1].alpha_deg, "frame_count": len(frames), "assumed_frames": assumed,
            "exposure_s": None if assumed else used, "used_exposure_s": used, "end_span_s": span,
            "frames": [frame_entry(frame) for frame in frames]}


def estimate_entries(estimates: tuple[Estimate, ...]) -> dict[str, Any]:
    return {one.name: {"value": one.value, "low68": one.low, "high68": one.high, "logit": one.z,
                       "logit_sigma": one.sigma, "determined": one.determined, "at_edge_of_range": one.at_edge}
            for one in estimates}


def header(run: LiveRun, network: NetworkInfo | None, mask_digest: str | None) -> dict[str, Any]:
    overview, settings, geometry = run.overview, run.settings, run.overview.geometry
    bare = [{"alpha_i_deg": angle, "frames": [frame_entry(f) for f in run.bare.frames_at(angle)]}
            for angle in (run.bare.angles() if run.bare is not None else ())]
    return {
        "type": "run", "schema": SCHEMA, "software_version": SOFTWARE, "source_commit": source_commit(),
        **source_changes(),
        "processing_mode": "live" if run.live else "finished", "bare_frame_count": run.bare_frame_count,
        "folder": overview.folder, "detector": overview.detector, "shape": list(overview.shape or ()),
        "geometry": None if geometry is None else {"profile": geometry.profile, "values": geometry.values,
                                                   "energy_kev": geometry.energy_kev},
        "model": {"family": FAMILY, "version": VERSION, "substrate": settings.substrate,
                  "least_model_error": MODEL_ERROR, "model_error_limit": MISFIT_LIMIT,
                  "parameters": [{"name": p.name, "low": p.low, "high": p.high, "scale": "log" if p.log else "linear",
                                  "unit": UNITS.get(p.name, "1")} for p in parameters(settings.substrate)]},
        "network": None if network is None else {"name": network.name, "sha256": network.sha256,
                                                 "energy_kev": network.energy_kev, "angles_deg": list(network.angles)},
        "settings": {"sum_seconds": settings.sum_seconds, "context_seconds": settings.context_seconds,
                     "bare_frames": settings.bare_frames, "fit": settings.fit, "dry_film": _dry_film(settings),
                     "mask": {"file": Path(settings.mask).name, "sha256": mask_digest} if settings.mask else None},
        **_pulse_fields(run),
        "substrate_frames": bare, "substrate": "measured" if bare else "modelled",
        "left_out_pixels": [{"alpha_i_deg": one.cells.alpha_deg, **one.left_out} for one in run.references],
    }


def _dry_film(settings: RunSettings) -> dict[str, Any] | None:
    """The cellulose film before the first pulse, and which of its values the user gave."""
    if settings.substrate != "cnf":
        return None
    share, thickness = settings.dry_film
    return {"cellulose_share": share, "thickness_nm": thickness,
            "given": {"cellulose_share": settings.film_percent > 0.0, "thickness_nm": settings.film_nm > 0.0}}


def _pulse_fields(run: LiveRun) -> dict[str, Any]:
    overview = run.overview
    fields = {"spray_log": overview.pulse_file or None, "pulses": list(run.pulses.times)}
    timing = overview.pulse_timing(len(run.files))
    if timing:
        fields["pulse_timing"] = {"status": timing, "first_frame_end": overview.first_frame_end,
                                  "frames_before_first_pulse": overview.before_first_pulse,
                                  "frames": len(run.files)}
    if timing and overview.ambiguous_pulse:
        fields["pulse_timing"]["bare_source"] = "manual" if run.settings.bare_frames else "unresolved"
    elif overview.ambiguous_pulse:  # frames ending in the second of the first pulse are not taken as bare
        fields["pulse_timing"] = {"status": "same_second_not_bare", "first_frame_end": overview.first_frame_end,
                                  "frames_before_first_pulse": overview.before_first_pulse,
                                  "frames": len(run.files)}
    return fields


def pulses_entry(run: LiveRun) -> dict[str, Any]:
    return {"type": "pulses", **_pulse_fields(run)}


def state_entry(result: Result) -> dict[str, Any]:
    entry = {"type": "state", "number": result.number + 1, "frame": frame_entry(result.facts),
             "images": [image_entry(frames) for frames in result.image_frames],
             "frames": [Path(path).name for path in result.files], "angles_deg": list(result.angles),
             "pulse": result.pulse, "seconds_since_pulse": result.since_pulse, "excess": result.excess}
    if result.network is not None:
        entry["network_estimate"] = estimate_entries(result.network.estimates)
        entry["latency_s"] = result.latency
    return entry


def fit_entry(result: Result) -> dict[str, Any]:
    fit = result.fit
    return {"type": "fit", "number": result.number + 1, "angles_deg": list(fit.angles),
            "estimate": estimate_entries(fit.estimates), "log_kappa": list(fit.log_kappa), "misfit": fit.misfit,
            "model_error": fit.model_error, "indication_only": fit.model_error > MISFIT_LIMIT, "start": fit.start,
            "other_solutions": len(fit.alternatives), "substrate": "modelled" if fit.modelled_substrate else "measured",
            "seconds": fit.seconds}


def advice_entry(advice: Advice) -> dict[str, Any]:
    return {"type": "advice", "number": advice.number + 1, "based_on": advice.based_on, "exposure_s": advice.seconds,
            "computed_in_s": advice.took,
            "angles": [{"alpha_i_deg": g.alpha_deg, "gain_bits": g.bits, "low": g.low, "high": g.high,
                        "narrows": list(g.sharpened)} for g in advice.gains]}


def decision_entry(decision: Decision) -> dict[str, Any]:
    return {"type": "decision", "number": decision.number + 1, "chosen_deg": decision.chosen,
            "recommended_deg": decision.recommended, "time": decision.time}


def end_entry(run: LiveRun) -> dict[str, Any]:
    progress = run.progress
    return {"type": "end", "analysis_status": run.analysis_status, "interrupted_lanes": list(run.interrupted_lanes),
            "frames": progress.frames, "bare_frame_count": run.bare_frame_count, "remaining": progress.waiting,
            "analysed": progress.analysed, "passed_over": progress.skipped,
            "not_readable": progress.failed, "fits": sum(result.fit is not None for result in run.results)}


def table(run: LiveRun) -> tuple[list[str], list[str], list[list[str]]]:
    """(header lines, columns, rows) of the results as a table: one row per state, the fit's values where there is
    one, else the network's."""
    names = [p.name for p in parameters(run.settings.substrate)]
    columns = ["number", "frame", "end_time", "alpha_i_deg", "pulse", "seconds_since_pulse", "excess", "source",
               "model_error"]
    for name in names:
        unit = UNITS.get(name)
        columns += [f"{name}{f' ({unit})' if unit else ''}", f"{name}_low68", f"{name}_high68"]

    columns += ["image_frame_count", "image_exposure_s", "image_assumed_frames", "image_end_span_s"]

    def text(value) -> str:
        return "" if value is None else f"{value:.8g}"

    rows = []
    for result in run.results:
        source = "fit" if result.fit is not None else ("network" if result.shown else "")
        row = [str(result.number + 1), Path(result.facts.path).name,
               "" if result.facts.time is None else f"{result.facts.time:.3f}", text(result.facts.alpha_deg),
               str(result.pulse), text(result.since_pulse), text(result.excess), source,
               text(result.fit.model_error if result.fit is not None else None)]
        for name in names:
            one = result.value(name)
            row += ["", "", ""] if one is None else [text(one.value), text(one.low), text(one.high)]
        image = image_entry(result.image_frames[0] if result.image_frames else (result.facts,))
        row += [text(image[key]) for key in ("frame_count", "exposure_s", "assumed_frames", "end_span_s")]
        rows.append(row)
    lines = [f"Software: {SOFTWARE}", f"spray run ({SCHEMA}); the record is run.jsonl",
             f"folder: {run.overview.folder}", f"substrate: {run.settings.substrate}",
             f"processing_mode: {'live' if run.live else 'finished'}",
             *(f"{key}: {value}" for key, value in end_entry(run).items() if key != "type"),
             "image columns: newest angle only. Blank exposure means unknown. Each assumed frame uses 1 s.",
             "image_end_span_s: time between first and last exposure ends. See images in run.jsonl for each angle.",
             "low68 and high68: model-based 68 % interval, which can be too narrow even with a small fit error",
             "Check against independent measurements. A fit with a model error above "
             f"{MISFIT_LIMIT:.0%} gives indications only",
             "h_small and h_large are relative unless the intensity scale is calibrated"]
    return lines, columns, rows


__all__ = ["SCHEMA", "image_entry", "frame_entry", "UNITS", "advice_entry", "decision_entry", "end_entry", "fit_entry", "header", "pulses_entry",
           "state_entry", "table"]
