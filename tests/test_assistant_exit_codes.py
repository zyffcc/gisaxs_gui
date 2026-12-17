"""gimap_agent's exit codes: 2 only for what docs/agents/README.md lists (a missing value, a judgement, a
calibration from another folder, no geometry); a hint is said in the report with 0; a broken calculation is 1 (synthetic values)."""

from src.gimap.features.assistant.application.pipeline_rows import header_values
from tools.gimap_agent import EXIT_DONE, EXIT_FAILED, EXIT_QUESTIONS, exit_code


def test_an_unset_detector_server_header_states_no_geometry():
    assert header_values({"distance_mm": 1000.0, "wavelength_angstrom": 1.0}) == {
        "header_distance_mm": None, "header_wavelength_A": None, "header_placeholder": True}
    assert header_values({"distance_mm": 0, "wavelength_angstrom": 1.0})["header_placeholder"]
    assert header_values({"wavelength_angstrom": 1.0})["header_placeholder"]
    # One value of 1.0 beside a real other value is a value: compared as usual.
    assert header_values({"distance_mm": 1000.0, "wavelength_angstrom": 1.24}) == {
        "header_distance_mm": 1000.0, "header_wavelength_A": 1.24}
    assert header_values({"distance_mm": 230.5, "wavelength_angstrom": 1.0}) == {
        "header_distance_mm": 230.5, "header_wavelength_A": 1.0}
    assert header_values(None) == {"header_distance_mm": None, "header_wavelength_A": None}


def test_exit_codes_follow_the_report():
    done = {"ok": True, "needs_attention": [], "decisions": [{"what": "peaks", "decision": "skipped"}]}
    asked = {"ok": True, "needs_attention": [{"item": "X-ray wavelength", "option": None}]}
    broken = {"ok": True, "failed": "Peak search failed", "needs_attention": [{"item": "peak search"}]}
    assert exit_code([done]) == EXIT_DONE
    assert exit_code([done, asked]) == EXIT_QUESTIONS
    assert exit_code([asked, broken]) == EXIT_FAILED
