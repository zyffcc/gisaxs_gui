"""report.md: the comparison of the recorded αi with the angle used is said in words, not as a code."""


def test_the_recorded_angle_comparison_is_in_words() -> None:
    from src.gimap.features.assistant.application.pipeline_roll import incidence_lines

    same = incidence_lines({"header_incidence_deg": 0.12, "header_incidence_status": "within_tolerance"})
    assert same == ["- recorded αi 0.12° compared with the angle used: the same within the tolerance"]
    other = incidence_lines({"header_incidence_deg": 0.12, "header_incidence_status": "conflict"})
    assert other[0].endswith("different (check the log)")
    assert "_" not in incidence_lines({"header_incidence_deg": 0.12, "header_incidence_status": "new_state"})[0]
