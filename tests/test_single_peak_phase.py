"""A phase that indexes one peak only: the Phases row of the Results names it (≈, with what would decide it in the
tooltip) and the report's summary says no second reflection confirms it; a phase on two peaks is not named."""

from src.gimap.features.assistant.application.giwaxs_summary import ONE_PEAK_LINE, one_peak_phases


def test_the_phases_resting_on_one_peak_are_named_in_the_order_of_the_peaks():
    matched = [{"phase": "Alpha"}, {"phase": "Beta"}, {"phase": "Alpha"}, {"phase": "Gamma"}, {"phase": None}]
    assert one_peak_phases(matched) == ["Beta", "Gamma"]
    assert one_peak_phases([{"phase": "Alpha"}, {"phase": "Alpha"}]) == []
    assert "{phases}" in ONE_PEAK_LINE


def test_the_results_row_and_the_report_name_a_phase_on_one_peak():
    from src.gimap.features.assistant.application.giwaxs_summary import result_lines
    from src.gimap.features.assistant.presentation.guided_glance import ONE_PEAK_TIP, PARTIAL, giwaxs_rows

    peaks = [{"q": 0.9, "phase": "Beta", "hkl": [0, 0, 1]}, {"q": 1.0, "phase": "Alpha", "hkl": [1, 1, 0]},
             {"q": 1.41, "phase": "Alpha", "hkl": [2, 0, 0]}]
    report = {"technique": "giwaxs", "peaks": peaks, "peak_search": {"status": "ok"}}
    row = next(row for row in giwaxs_rows(report) if row.name == "Phases")
    assert "Beta on one peak only" in row.value and "Alpha on" not in row.value
    assert row.mark == PARTIAL and row.tip == ONE_PEAK_TIP
    assert "On one peak only: Beta; no second reflection confirms the phase." in result_lines(report)[0]
    both = dict(report, peaks=[*peaks, {"q": 1.8, "phase": "Beta", "hkl": [0, 0, 2]}])
    assert "one peak" not in next(row for row in giwaxs_rows(both) if row.name == "Phases").value
