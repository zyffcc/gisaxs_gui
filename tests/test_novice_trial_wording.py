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
                         "0.0030) / 2.5000 Å⁻¹ · preferred in plane (f = −0.3000 ± 0.0030)")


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


def test_pole_figures_answer_the_texture_question_and_the_sector_count_defers_to_them() -> None:
    """Stronger out-of-plane peaks of a mostly random film are no texture verdict: with pole figures measured, the
    sector sentence points at them, a determined crystal orientation gives the phase's oriented and random parts
    (not "no ring orientation measured"), and an undetermined one says why before its rings."""
    peaks = [{"q": 0.9, "phase": "Layered", "hkl": "001", "flags": [], "orientation": "out-of-plane only"},
             {"q": 1.0, "phase": "Film", "hkl": "100", "flags": [], "orientation": "mainly out-of-plane"},
             {"q": 1.4, "flags": [], "orientation": "both sectors (no strong preference)"}]
    crystals = [{"phase": "Layered", "ok": True, "determined": True, "reasons": [], "axes": [[0, 0, 1], [0, 0, 1]],
                 "oriented_fraction": 0.30, "oriented_fraction_err": 0.04, "fraction_iso": 0.70,
                 "fraction_iso_err": 0.04},
                {"phase": "Film", "ok": True, "determined": False, "reasons": ["joint or ring reduced χ² exceeds 5"],
                 "axes": [[1, 0, 0]], "oriented_fraction": 0.03, "fraction_iso": 0.97}]
    report = {"peaks": peaks, "peak_search": {"status": "ok"}, "crystal_orientation": crystals,
              "rings": [{"q": 1.0, "herman": 0.05, "herman_err": 0.01, "pole_figure": {}}]}
    lines = result_lines(report)
    sector = next(line for line in lines if line.startswith("Orientation, from"))
    assert "a sign of preferred orientation" not in sector and "from the pole figures" in sector
    assert ("Layered — (0 0 1) planes parallel to the substrate: 30.0 ± 4.0 % of the phase oriented, 70.0 ± 4.0 % "
            "random (pole figures)") in lines
    film = next(line for line in lines if line.startswith("Film — "))
    assert film.startswith("Film — crystal orientation not determined (joint or ring reduced χ² exceeds 5) / 100 · ")
    assert "0.03" not in film  # (an undetermined fit gives no fraction)
    # without pole figures the sector count keeps its own verdict
    alone = result_lines({"peaks": peaks, "peak_search": {"status": "ok"}})
    assert "a sign of preferred orientation (texture)" in next(line for line in alone if line.startswith("Orientation"))


def test_a_size_dash_in_the_report_says_why() -> None:
    """Only the rings analysed have a Scherrer size: a note under the peak table says why the others show —."""
    from src.gimap.features.assistant.application.pipeline_report import SIZE_ONLY_RINGS, _peak_table

    peaks = [{"q": 1.0, "d_A": 6.28, "fwhm": 0.01, "snr": 30.0, "flags": [], "size_nm": 50.0, "size_err_nm": 0.7,
              "size_is_lower_bound": True},
             {"q": 1.4, "d_A": 4.49, "fwhm": 0.012, "snr": 20.0, "flags": [], "size_nm": None}]
    lines = _peak_table(peaks)
    assert f"- {SIZE_ONLY_RINGS}" in lines
    assert f"- {SIZE_ONLY_RINGS}" not in _peak_table(peaks[:1])


def test_a_crystal_orientation_without_its_random_part_gives_the_rest_of_the_phase() -> None:
    from src.gimap.features.assistant.application.giwaxs_summary import crystal_text

    phase = {"ok": True, "determined": True, "axes": [[0, 0, 1]], "oriented_fraction": 0.3,
             "oriented_fraction_err": 0.05}
    text = crystal_text(phase, str)
    assert text.startswith("(0 0 1) planes parallel to the substrate: 30") and "70" in text and "random" in text


def test_rings_the_out_of_plane_sector_does_not_reach_say_their_thickness_is_not_measured() -> None:
    """Nanoplatelets on a laboratory detector: the out-of-plane sector reaches only the low-q superlattice peaks, so
    the summary says that the platelets' size along the normal is not in this frame (their size is along the rings)."""
    from src.gimap.features.assistant.application.giwaxs_summary import result_lines

    seen = "only the in-plane sector is measured here (peak seen)"
    peaks = [{"q": 0.22, "orientation": "mainly out-of-plane"}, {"q": 1.82, "orientation": seen},
             {"q": 1.57, "orientation": seen}, {"q": 2.0, "orientation": "only the in-plane sector is measured here "
                                                                         "(no peak)"}]
    lines = result_lines({"peaks": peaks, "peak_search": {"status": "ok"}, "geometry": {"incidence_deg": 0.2}})
    beyond = [line for line in lines if line.startswith("The out-of-plane sector does not reach")]
    assert len(beyond) == 1 and "q = 1.57, 1.82 Å⁻¹" in beyond[0] and "thickness" in beyond[0]
    one = [line for line in result_lines({"peaks": peaks[:2], "peak_search": {"status": "ok"},
                                          "geometry": {"incidence_deg": 0.2}}) if "does not reach" in line]
    assert len(one) == 1 and one[0].startswith("The out-of-plane sector does not reach the ring at q = 1.82 Å⁻¹")
    peaks = [peak for peak in peaks if peak["orientation"] != seen]
    lines = result_lines({"peaks": peaks, "peak_search": {"status": "ok"}, "geometry": {"incidence_deg": 0.2}})
    assert not any(line.startswith("The out-of-plane sector does not reach") for line in lines)


def test_every_point_a_run_asks_about_has_its_title_and_its_word_in_chinese() -> None:
    """A Chinese summary must not say “请核查：unassigned peaks, crystal orientation”: every item key the automatic
    analysis raises has a translated title (the To check panel) and a translated word (the Check line)."""
    import re

    from src.gimap.app.presentation.i18n import translate
    from src.gimap.features.assistant.application.giwaxs_summary import WARNING_TOPICS
    from src.gimap.features.assistant.presentation.guided_text import ATTENTION_TITLES

    source = Path(__file__).resolve().parents[1] / "src" / "gimap" / "features" / "assistant" / "application"
    keys = {key for path in source.glob("*.py")
            for key in re.findall(r'_attention\("([^"]+)"', path.read_text(encoding="utf-8"))}
    assert {"unassigned peaks", "crystal orientation", "phase scale"} <= keys
    missing = [key for key in sorted(keys)
               for text in (ATTENTION_TITLES.get(key, key[:1].upper() + key[1:]), WARNING_TOPICS.get(key, key))
               if not translate(text, "zh")]
    assert not missing
