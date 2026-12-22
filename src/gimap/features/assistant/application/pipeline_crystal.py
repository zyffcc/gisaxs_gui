"""Crystal orientation estimates, competing models and measured ring moments in the report."""

from src.gimap.shared.numbers import format_number, fraction_at_bound, fraction_reach, fraction_text


def _fraction(value, error) -> str:
    """A fitted fraction with its error; on a bound, the bound, that it is one and how far 1σ reaches from it."""
    bound = fraction_at_bound(value, error)
    text = fraction_text(value, error)
    if bound is None:
        return text
    reach = fraction_reach(value, error)
    side = ("lower", "up") if bound == 0 else ("upper", "down")
    return f"{text} (at its {side[0]} bound" + (f", 1σ {side[1]} to {reach})" if reach else ")")


def compact_crystal(phase):
    """Keep the numerical results and family weights in the summary; profiles are in report.json."""
    rings = []
    for ring in phase.get("rings", []):
        curves = {"chi_deg", "observed", "sigma", "measured", "fit_mask", "fitted", "components",
                  "exit_transmission", "film_intensity_factor", "exit_transmission_times_absorption"}
        row = {key: value for key, value in ring.items() if key not in curves}
        row["components"] = [{k: v for k, v in c.items() if k != "values"} for c in ring["components"]]
        rings.append(row)
    return {**phase, "rings": rings}


def crystal_lines(phases: list[dict], word=str) -> list[str]:
    def axes_text(axes):
        if axes is None:
            return "unavailable"
        return " + ".join("(" + " ".join(map(str, hkl)) + ")" for hkl in axes or ()) or "isotropic"

    lines = []
    for phase in phases:
        status = "determined among the candidate axes" if phase["determined"] else "not determined"
        reasons = ", ".join(phase["reasons"])
        lines += [f"**{phase['phase']}** — {status}" + (f" ({reasons})." if reasons else "."), ""]
        if phase["ok"]:
            if not phase["determined"]:
                lines.extend(["The parameters below are conditional on the preferred candidate.", ""])
            near_random = phase.get("near_random", [])
            if near_random:
                lines.append(f"The two best profile models differ by ΔBIC = {format_number(phase.get('delta_bic'))}.")
            else:
                runner_up = phase["runner_up_axes"]
                same = bool(phase["axes"]) and bool(runner_up) and len(runner_up) != len(phase["axes"]) and \
                    {tuple(a) for a in runner_up} == {tuple(a) for a in phase["axes"]}
                runner = (f"the same axis with {'one width' if len(runner_up) == 1 else 'two widths'}" if same
                          else axes_text(runner_up))
                lines.append(f"Best model {axes_text(phase['axes'])}, runner-up {runner}, "
                             f"ΔBIC = {format_number(phase.get('delta_bic'))}.")
            if phase.get("runner_up_tied_axes"):
                tied = ", ".join(axes_text(axes) for axes in phase["runner_up_tied_axes"])
                lines.append(f"The model {tied} ties with the runner-up.")
            if phase["axes"]:
                if "populations" in phase:
                    columns = ("Planes parallel to substrate", "Mosaic FWHM (°)", "Fraction of phase")
                    lines += ["", "| " + " | ".join(map(word, columns)) + " |", "|---|---:|---:|"]
                    for population in phase["populations"]:
                        plane = axes_text([population["axis"]])
                        width = format_number(population["fwhm_deg"], population["fwhm_err_deg"], compact=True)
                        fraction = format_number(population["fraction"], population["fraction_err"], compact=True)
                        if population.get("share_determined", True) is False:  # (said below the table)
                            fraction = f"not determined ({fraction})"
                        lines.append(f"| {plane} | {width} | {fraction} |")
                    lines.append("")
                    for population in phase["populations"]:
                        if population.get("share_determined", True) is False:
                            plane = axes_text([population["axis"]])
                            lines += [f"The share of the {population['fwhm_deg']:.3g}° population is not determined "
                                      f"(below three standard errors): the {plane} orientation and its total share are "
                                      "determined, not the split between the two widths.", ""]
                else:
                    # Archived reports used a common mosaic width for all populations.
                    lines.append(f"Shared mosaic FWHM {format_number(phase['fwhm_deg'], phase['fwhm_err_deg'])}°.")
                    if len(phase["axes"]) == 2:
                        shares = phase["axis_fractions"]
                        errors = phase.get("axis_fractions_err", [None, None])
                        ratios = [format_number(s, e) for s, e in zip(shares, errors)]
                        lines.append(f"The fitted axes account for fractions {' and '.join(ratios)} "
                                     "of the oriented population.")
            if phase["axes"] or near_random:
                for p in near_random:
                    lines.append(f"A near-random component is grouped with the isotropic fraction "
                                 f"({p['reason']}, ΔBIC for replacing it with isotropic material "
                                 f"{format_number(p['delta_bic_vs_isotropic_replacement'])}).")
                category = "isotropic including near-random" if near_random else "isotropic fraction"
                oriented, isotropic = (_fraction(phase[name], phase[name + "_err"])
                                       for name in ("oriented_fraction", "fraction_iso"))
                lines.append(f"Total oriented fraction {oriented}, {category} {isotropic}. "
                             f"The fit uses {phase['family_weights']} reflection-family weights.")
            crystal = (f"Crystal f = {format_number(phase.get('herman_crystal'))}" if phase["determined"] else
                       "Crystal f not determined (the orientation is not)")
            lines += [f"{crystal}, joint χ²_red = {format_number(phase.get('reduced_chi2'))}.", ""]
            optics = phase.get("film_optics")
            if optics:
                if any(r.get("profile_settings", {}).get("pole_angle_coordinate") == "inside film" for r in phase["rings"]):
                    lines += ["The pole angle χ is measured inside the film.", ""]
                if optics.get("model") in ("refracted waves", "frame corrected with refracted waves"):
                    context = ("The frame was corrected for" if optics["model"].startswith("frame corrected")
                               else "The orientation model includes")
                    lines += [f"{context} refraction and attenuation of the incident and exit waves in the film "
                              f"(δ = {format_number(optics['delta'])}, β = {format_number(optics['beta'])}, "
                              f"{optics['depth_source']}).", ""]
                elif optics["available"]:
                    lines += [f"The fit includes the film's exit transmission |T|² "
                              f"(δ = {format_number(optics['delta'])}, β = {format_number(optics['beta'])}).", ""]
                else:
                    lines += [f"Film optics unavailable. {optics.get('reason', '')}".rstrip(), ""]
            if phase.get("search_settings", {}).get("noncollinear_poles_available") is False:
                lines += ["Only one pole direction constrains this phase. Two distinct fibre axes cannot be established.", ""]
            elif len(phase["rings"]) == 1:
                lines += ["Only one ring constrains this phase. Its polar angles provide the axis comparison.", ""]
            for ring in phase["rings"]:
                low, high = ring.get("q_window") or (None, None)
                # (Analyze's BAND_WINDOW: features do not import each other)
                band = ", the I(χ) band" if ring.get("q_window_source") == "the I(χ) band" else ""
                window = "" if low is None else f" (window {low:.4g}–{high:.4g} Å⁻¹{band})"
                line = (f"- q = {format_number(ring['q'])} Å⁻¹{window}, "
                        f"χ²_red = {format_number(ring['reduced_chi2'])}, "
                        f"measured ring f = {format_number(ring['herman_measured'], ring.get('herman_measured_err'))}.")
                residual = ring.get("largest_residual")
                if residual and ring["reduced_chi2"] is not None and ring["reduced_chi2"] > phase["max_reduced_chi2"]:
                    line += (f" Largest observed minus fitted difference {residual['observed_minus_fit_sigma']:+.1f}σ "
                             f"at χ = {residual['chi_deg']:.1f}°.")
                lines.append(line)
        for item in phase.get("excluded_rings", []):
            lines.append(f"- q = {format_number(item['q'])} Å⁻¹ excluded. {item['reason']}")
        lines.append("")
    return lines
