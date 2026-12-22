"""Fit details give the answer and its remarks first, and how the probable values were sampled (effective sample size,
log evidence and its bootstrap error, point spacing) last, under their own heading: a reader looking for the answer
does not meet the statistics first; a methods section finds them together."""

from __future__ import annotations

from types import SimpleNamespace


def _solution(diagnostics: dict, ess=None):
    # (σR/R a value with its interval and median; R at a bound, said not determined without them)
    return SimpleNamespace(flags=("at_bound:R_1",), intervals=[("R_1", (5.0, 0.1, 4.8, 5.2, None, None, 0.1)),
                                                               ("sigma_R_1", (0.2, 0.2, 0.18, 0.22, None, None, 0.01))],
                           posterior_summary={"R_1": {"median": 5.01, "low68": 4.8, "high68": 5.2},
                                              "sigma_R_1": {"median": 0.2, "low68": 0.18, "high68": 0.22}},
                           probability=0.8, tried=2, diagnostics=diagnostics, ess=ess, points=None, label="Sphere")


def test_every_sampling_template_is_one_diagnostic_lines_gives() -> None:
    from src.gimap.shared import fit_names

    everything = {"substrate_level": 4, "substrate_label": "Si", "ess_source": "network proposals",
                  "log_evidence": -10.0, "log_evidence_mc_error": 0.1, "log_evidence_source": "network",
                  "composition_bic_weight": 0.7, "composition_modes": 2, "composition_log_evidence": -9.0,
                  "composition_log_evidence_mc_error": 0.2, "composition_probability": 0.8,
                  "composition_probability_mc68": (0.7, 0.9), "composition_count": 2, "point_count": 300,
                  "peak_spacing_nm_inv": 0.01, "peak_q_nm_inv": 0.3, "validation_spacing_nm_inv": 0.005,
                  "second_search": {"seed": 2, "solutions": 3, "bic_limit": 9.2,
                                    "values": {"R_2": {"value": 9.0, "bic_difference": 1.0}}}}
    given = {template for template, _values in fit_names.diagnostic_lines(everything, ess=50.0)}
    given |= {template for template, _values in fit_names.diagnostic_lines(
        {**everything, "ess_source": "", "log_evidence_source": "",
         "second_search": {"seed": 2, "solutions": 3, "bic_limit": 9.2, "values": {}}}, ess=50.0)}
    assert fit_names.SAMPLING_DETAILS <= given  # (a template not given would leave its line above the heading)


def test_the_answer_and_its_remarks_come_before_the_sampling_details() -> None:
    from src.gimap.features.fitting.presentation.single.predict_texts import SAMPLING_HEAD, solution_lines

    diagnostics = {"substrate_level": 4, "substrate_label": "Si", "log_evidence": -10.0, "log_evidence_mc_error": 0.1,
                   "point_count": 300, "peak_spacing_nm_inv": 0.01, "peak_q_nm_inv": 0.3,
                   "validation_spacing_nm_inv": 0.005}
    lines = solution_lines(_solution(diagnostics, ess=120.0), [], False)
    head = lines.index(SAMPLING_HEAD)

    def at(start: str) -> int:
        return next(index for index, line in enumerate(lines) if line.startswith(start))

    assert at("Values in Model with their 68 % intervals") < head and at("Median of the probable values") < head
    assert "R not determined (5 nm here; at a bound of its range)" in lines[at("Values in Model")]
    assert at("four-term DWBA on Si") < head and at("⚠ R stopped at a bound") < head
    assert head < at("Effective sample size 120") and head < at("Mode log evidence") and head < at("This cut has 300")
    assert not any(line == SAMPLING_HEAD for line in solution_lines(_solution({}), [], False))  # none: no heading
