"""Wording that blind novice trials found misleading or missing: the Yoneda band's exit angle before αi is known, the
orientation of GIWAXS rings no phase explains, a plain answer to "is the film textured?", and an export folder whose
path is too long for the step."""

from pathlib import Path
from types import SimpleNamespace

from src.gimap.features.analyze.presentation.bindings.display import _horizontal_where
from src.gimap.features.analyze.presentation.bindings.export_target import short_folder
from src.gimap.features.assistant.application.giwaxs_summary import result_lines


def _reduction(alpha_f=0.639):
    return SimpleNamespace(markers={"yoneda": SimpleNamespace(alpha_f_deg=alpha_f), "horizontal_source": "yoneda"})


def test_without_alpha_i_the_yoneda_band_is_named_without_its_exit_angle() -> None:
    """With αi = 0 the exit angle is measured from the direct beam (αi + αc), not from the horizon."""
    assert _horizontal_where(_reduction(), short=True, incidence=0.0) == "Yoneda band"
    assert _horizontal_where(_reduction(), short=False, incidence=0.0) == "at the Yoneda band (αf needs αi)"
    assert _horizontal_where(_reduction(0.177), short=True, incidence=0.46) == "Yoneda αf 0.177°"
    assert _horizontal_where(_reduction(0.177), short=True) == "Yoneda αf 0.177°"  # no geometry passed: as before


def _ring(q, *, herman=0.14, reasons=(), texture="no clear preferred orientation"):
    return {"q": q, "herman": herman, "herman_err": 0.003, "texture": texture,
            "pole_figure": {"quality_reasons": list(reasons), "systematics": {}}}


def test_rings_without_a_phase_say_their_orientation() -> None:
    report = {"peaks": [{"q": 1.0, "flags": []}, {"q": 2.0, "flags": []}, {"q": 2.5, "flags": []}],
              "peak_search": {"status": "ok"},
              "rings": [_ring(1.0, reasons=["reduced χ² exceeds 5"]), _ring(2.0, reasons=["reduced χ² exceeds 5"]),
                        _ring(2.5, herman=-0.3, texture="preferred in plane")]}
    lines = result_lines(report)
    ring_line = next(line for line in lines if line.startswith("Rings without a phase"))
    # A poor pole fit leaves f as measured: it only takes away the width.
    assert ring_line == ("Rings without a phase — 1.0000, 2.0000 Å⁻¹ · no clear preferred orientation (f = 0.1400 ± "
                         "0.0030) / 2.5000 Å⁻¹ · preferred in plane (f = -0.3000 ± 0.0030)")


def test_the_summary_says_whether_the_sectors_show_preferred_orientation() -> None:
    """Counted from the per-peak sector comparison; a peak whose sectors could not be compared is left out."""
    peaks = [{"q": 1.0, "flags": [], "orientation": "mainly out-of-plane"},
             {"q": 1.4, "flags": [], "orientation": "out-of-plane only"},
             {"q": 2.0, "flags": [], "orientation": "both sectors (no strong preference)"},
             {"q": 2.5, "flags": [], "orientation": "not comparable: the in-plane sector is shadowed and the "
                                                     "out-of-plane sector is not measured"}]
    lines = result_lines({"peaks": peaks, "peak_search": {"status": "ok"}})
    line = next(line for line in lines if line.startswith("Orientation, from"))
    assert line.startswith("Orientation, from the in-plane and out-of-plane sectors: of 3 peaks 2 mainly out of plane, "
                           "0 mainly in plane, 1 in both — a sign of preferred orientation (texture). Qualitative:")
    even = [{"q": 1.0, "flags": [], "orientation": "both sectors (no strong preference)"}]
    line = next(line for line in result_lines({"peaks": even, "peak_search": {"status": "ok"}})
                if line.startswith("Orientation, from"))
    assert line.endswith("1 in both — no sign of preferred orientation from this comparison (an orientation between "
                         "the two sectors is not seen by it).")
    # one peak of four preferring a sector is a weak sign
    weak = [{"q": 1.0, "flags": [], "orientation": "mainly in-plane"}] + [
        {"q": 1.5 + k, "flags": [], "orientation": "both sectors (no strong preference)"} for k in range(3)]
    line = next(line for line in result_lines({"peaks": weak, "peak_search": {"status": "ok"}})
                if line.startswith("Orientation, from"))
    assert "of 4 peaks 0 mainly out of plane, 1 mainly in plane, 3 in both — a weak sign of preferred orientation" in line
    unknown = [{"q": 1.0, "flags": [], "orientation": None}]
    assert not any(line.startswith("Orientation, from")
                   for line in result_lines({"peaks": unknown, "peak_search": {"status": "ok"}}))


def test_rings_of_an_indexed_phase_are_not_repeated() -> None:
    report = {"peaks": [{"q": 1.0, "flags": [], "phase": "Film", "hkl": "100"}], "peak_search": {"status": "ok"},
              "phase_assignment": {"phases": ["Film"]}, "rings": [_ring(1.0)]}
    assert not any(line.startswith("Rings without a phase") for line in result_lines(report))


def test_a_chosen_folder_elsewhere_is_shown_by_its_last_two_names() -> None:
    assert short_folder(Path("/data/beamtime/run_3/out")) == "…/run_3/out"
    assert short_folder(Path("/data/out")) == str(Path("/data/out"))  # whole, as the system spells it


def test_a_measured_f_outside_the_physical_range_says_it_is_no_orientation() -> None:
    """A Hermans moment of signed background-subtracted bins whose total is near zero can leave [−½, 1]: shown with
    its number, it would be copied as an orientation. Within twice its error of the range it is not flagged."""
    from src.gimap.features.assistant.application.pipeline_report import herman_texts
    from src.gimap.shared.orientation_notes import OUTSIDE_RANGE, measured_f_text, outside_physical_range

    assert measured_f_text(6.71, 0.27).endswith("(stat) — " + OUTSIDE_RANGE)
    assert OUTSIDE_RANGE not in measured_f_text(0.42, 0.03) and OUTSIDE_RANGE not in measured_f_text(1.03, 0.02)
    assert outside_physical_range(-0.6, 0.01) and not outside_physical_range(-0.52, 0.02)
    assert herman_texts({"herman": 6.71, "herman_err": 0.27, "herman_systematic_range": [2.41, 22.3]})["f"] == (
        "6.71 ± 0.27 (stat) [2.41, 22.3] — " + OUTSIDE_RANGE)
