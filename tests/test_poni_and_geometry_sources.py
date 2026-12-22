"""pyFAI .poni files in and out, where a frame's geometry comes from, the transmission technique and the readout.

* ``shared/geometry/poni``: reading and writing are each other's inverse (the q of every pixel to 1e-12), and the
  assistant's reader gives the numbers it gave before.
* ``analyze/application/geometry_resolution``: a profile picked for frames of another size (another detector) is
  never used silently; the .poni beside the frame is used and named; Use Anyway; a profile saved from that .poni
  wins over the file.
* ``analyze/application/technique``: a calibrant frame (complete rings, no αi) is reduced in transmission, I(χ)
  round the whole ring; an αi above 0 keeps grazing incidence.
* ``analyze/application/readout``, ``batch_geometry``, ``frame_import.other_detector``.
"""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.analyze.application import (
    AnalysisRequest,
    AnalyzeFrame,
    batch_geometry_lines,
    detector_point,
    map_point,
    poni_problem,
    q_at_position,
    read_poni_file,
    sibling_poni,
    write_poni_file,
)
from src.gimap.features.analyze.application.frame_import import ImportSource, other_detector
from src.gimap.features.analyze.application.geometry_resolution import ResolveGeometry
from src.gimap.features.analyze.infrastructure.adapters import DetectorIoFrameSource
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile, best_profile, transmission_map
from src.gimap.shared.geometry.poni import format_poni, read_poni, tilt_from_geometry

EXTERNAL = Path(__file__).resolve().parent / "data" / "external"
PONIS = sorted(EXTERNAL.glob("*/*.poni"))
AGBH = EXTERNAL / "saxs_agbh_pyfai" / "Pilatus1M.edf"
GALAXI = EXTERNAL / "gisaxs_galaxi" / "galaxi_data.tif"
requires_public = pytest.mark.skipif(not AGBH.exists() or not GALAXI.exists(), reason="public test data")


class Store:
    def __init__(self, profiles=()):
        self.profiles = list(profiles)

    def load_all(self):
        return list(self.profiles)

    def find(self, name):
        return next((profile for profile in self.profiles if profile.name == name), None)

    def save(self, profile):
        self.profiles = [p for p in self.profiles if p.name != profile.name] + [profile]

    def match(self, *, detector_name, shape):
        return best_profile(self.profiles, detector_name=detector_name, shape=shape)


# -- .poni in and out ------------------------------------------------------------------------------


@pytest.mark.parametrize("path", PONIS, ids=[path.parent.name for path in PONIS])
def test_a_poni_written_from_its_geometry_reads_back_the_same(path: Path, tmp_path: Path) -> None:
    first = read_poni(path.read_text(encoding="utf-8"))
    geometry = first.geometry(wavelength_angstrom=1.0)
    written = write_poni_file(geometry, tmp_path / "copy.poni", shape=(300, 250))
    again = read_poni_file(written)
    for name in ("distance_m", "poni1_m", "poni2_m", "rot1_rad", "rot2_rad", "rot3_rad", "pixel1_m", "pixel2_m"):
        assert getattr(again.tilt, name) == pytest.approx(getattr(first.tilt, name), rel=1e-12, abs=1e-15)
    assert again.shape == (300, 250) and "poni_version: 2.1" in written.read_text(encoding="utf-8")
    shape = (64, 48)
    q = transmission_map(shape, geometry).q
    assert np.max(np.abs(transmission_map(shape, again.geometry()).q - q)) <= 1e-12


def test_a_poni_s_own_comments_are_kept_to_be_shown_and_gimap_s_own_lines_are_not() -> None:
    """pyFAI's "Calibration done on …", "Calibrant: …" and "Image: …" say when and from what the geometry was made:
    shown beside it, never read for a value (here they name a calibrant and a frame of the sample, which the person
    can then see); the array-order note and the lines GIMaP writes are no comment of the file's maker."""
    from src.gimap.shared.geometry.poni import format_poni, poni_comments

    public = Path(__file__).parent / "data" / "external" / "giwaxs_xeuss_pbte"
    text = next(public.glob("*.poni")).read_text(encoding="utf-8")
    when, calibrant, image = read_poni(text).comments  # (pyFAI-calib2 writes the last two at the end)
    assert (when, calibrant) == ("Calibration done on Thu Apr  3 17:52:35 2025", "Calibrant: AgBh")
    assert image.startswith("Image: ") and image.endswith(".edf")
    own = format_poni(read_poni(text).geometry(), comments=("Written by GIMaP (Analyze ▸ Geometry ▸ Export .poni…)",))
    assert poni_comments(own) == ()
    many = "\n".join(f"# line {number} " + "x" * 200 for number in range(5)) + "\n" + text
    kept = poni_comments(many)
    assert len(kept) == 3 and all(len(line) == 160 and line.endswith("…") for line in kept)


def test_the_assistant_reads_a_poni_as_before() -> None:
    from src.gimap.features.assistant.domain import parse_poni

    for path in PONIS:
        old = parse_poni(path.read_text(encoding="utf-8"))
        new = read_poni(path.read_text(encoding="utf-8"))
        geometry = new.geometry(wavelength_angstrom=1.0)
        assert old.distance_mm == pytest.approx(geometry.distance_m * 1e3, rel=1e-15)
        assert (old.beam_center_x_px, old.beam_center_y_px) == (geometry.beam_center_x_px, geometry.beam_center_y_px)
        assert (old.tilt is not None) == new.tilted


def test_tilt_and_poni_are_each_others_inverse() -> None:
    geometry = DetectorGeometry(75e-6, 75e-6, 0.31, 812.4, 1003.7, 0.95, rot1_rad=0.04, rot2_rad=-0.02, rot3_rad=0.01)
    tilt = tilt_from_geometry(geometry)
    assert tilt.direct_beam_px() == pytest.approx((812.4, 1003.7), abs=1e-9)
    assert tilt.beam_distance_m == pytest.approx(0.31, rel=1e-14)
    text = format_poni(geometry, shape=(2167, 2070), detector="Detector")
    assert '"max_shape": [2167, 2070]' in text and "Wavelength: 9.5e-11" in text


def test_a_poni_of_another_detector_is_said_and_one_without_wavelength_needs_one() -> None:
    poni = read_poni(format_poni(DetectorGeometry(172e-6, 172e-6, 1.0, 10, 10, 1.0), shape=(1043, 981)))
    assert poni_problem(poni, (2048, 2048)) == "The .poni file is for 981×1043 frames; this frame is 2048×2048."
    assert poni_problem(poni, (1043, 981), (75e-6, 75e-6)).startswith("The .poni file has 172 µm pixels")
    assert poni_problem(poni, (1043, 981), (172e-6, None)) is None
    no_wavelength = read_poni("Distance: 0.1\nPoni1: 0.01\nPoni2: 0.02\nDetector: Pilatus1M\n")
    assert no_wavelength.wavelength_angstrom is None
    with pytest.raises(ValueError, match="no wavelength"):
        no_wavelength.geometry()


def test_the_poni_beside_a_frame(tmp_path: Path) -> None:
    frame = tmp_path / "run7_00012.cbf"
    frame.write_bytes(b"")
    assert sibling_poni(frame) is None
    (tmp_path / "LaB6.poni").write_text("x", encoding="utf-8")
    assert sibling_poni(frame).name == "LaB6.poni"  # the only one in the folder
    (tmp_path / "other.poni").write_text("x", encoding="utf-8")
    assert sibling_poni(frame) is None  # two unrelated files: none is taken
    (tmp_path / "run7.poni").write_text("x", encoding="utf-8")
    assert sibling_poni(frame).name == "run7.poni"  # named like the frame
    (tmp_path / "run7_00012_2.poni").write_text("x", encoding="utf-8")  # of run7_00012_2.cbf: longer, not its own
    assert sibling_poni(frame).name == "run7.poni"
    (tmp_path / "run7_00012.poni").write_text("x", encoding="utf-8")
    assert sibling_poni(frame).name == "run7_00012.poni"  # its own name comes first


# -- where the geometry comes from ---------------------------------------------------------------------


def _giwaxs_profile() -> InstrumentProfile:
    return InstrumentProfile("Perkin 2048", DetectorGeometry(200e-6, 200e-6, 0.8, 545.5, 1826.9, 0.6888), "Perkin",
                             (2048, 2048))


@requires_public
def test_a_profile_of_another_detector_is_not_used_and_the_poni_beside_the_frame_is(tmp_path: Path) -> None:
    frame = tmp_path / GALAXI.name
    shutil.copy2(GALAXI, frame)
    analyze = AnalyzeFrame(DetectorIoFrameSource(), Store([_giwaxs_profile()]))
    request = AnalysisRequest(frame, profile_name="Perkin 2048", incidence_deg=0.463)
    alone = analyze(request)
    assert alone.geometry is None and alone.resolution.refused_profile == "Perkin 2048"
    assert any("is from another detector, so it is not used" in message for message in alone.messages)
    shutil.copy2(EXTERNAL / "gisaxs_galaxi" / "galaxi_bornagain.poni", tmp_path / "galaxi_bornagain.poni")
    beside = analyze(request)
    assert beside.resolution.how == "file" and beside.resolution.profile.name == "galaxi_bornagain.poni"
    assert beside.geometry.distance_m == pytest.approx(1.73) and beside.kind == "gisaxs"
    assert str(tmp_path / "galaxi_bornagain.poni") in beside.resolution.profile.source
    forced = analyze(AnalysisRequest(frame, profile_name="Perkin 2048", incidence_deg=0.463, forced_shapes=((1043, 981),)))
    assert forced.resolution.how == "chosen" and forced.resolution.profile.name == "Perkin 2048"  # Use Anyway


def test_a_profile_saved_from_the_poni_beside_the_frames_wins_over_the_file(tmp_path: Path) -> None:
    frame = tmp_path / "f.tif"
    poni = tmp_path / "set.poni"
    poni.write_text(format_poni(DetectorGeometry(172e-6, 172e-6, 1.0, 10, 10, 1.0)), encoding="utf-8")
    from src.gimap.features.analyze.application import SiblingPoni

    stale = InstrumentProfile("lab", DetectorGeometry(172e-6, 172e-6, 2.0, 5, 5, 1.5), None, (100, 90), source="calibration")
    resolve = ResolveGeometry(Store([stale]), SiblingPoni())
    assert resolve(detector_name=None, shape=(100, 90), path=frame).how == "file"  # another experiment's profile
    saved = InstrumentProfile("lab", stale.geometry.with_beam_center(11, 12), None, (100, 90),
                              source=f"beam centre set in Analyze · from .poni beside the frame: {poni}")
    resolution = ResolveGeometry(Store([saved]), SiblingPoni())(detector_name=None, shape=(100, 90), path=frame)
    assert resolution.how == "matched" and resolution.geometry.beam_center_x_px == 11


@pytest.mark.parametrize("source", [".poni loaded: {path}", "automatic analysis: north.poni [{path}]"])
@pytest.mark.parametrize("case", ["external", "ambiguous", "other_only", "specific", "linked", "same", "rewritten", "legacy"])
def test_a_calibration_file_is_matched_in_the_folders_it_was_confirmed_for(tmp_path, source, case):
    """A profile read from a calibration file is matched for frames of its file's folder (and of folders it was
    confirmed for); in another folder it is held back, offered in one click, and gives no αi to another file."""
    from src.gimap.features.analyze.application import SiblingPoni
    from src.gimap.features.analyze.application.geometry_resolution import held_profile_message

    frame = tmp_path / "run" / "sample.tif"
    frame.parent.mkdir()
    folder = tmp_path / "run_x" if case in ("external", "linked") else frame.parent
    folder.mkdir(exist_ok=True)
    old = folder / "north.poni"
    g = DetectorGeometry(172e-6, 172e-6, 1.0, 10, 10, 1.0)
    old.write_text(format_poni(g), encoding="utf-8")
    previous = InstrumentProfile("lab", g.with_incidence(.48), None, (100, 90), source=source.format(path=old),
                                 poni_reference=read_poni_file(old).reference)
    previous = InstrumentProfile.from_dict(previous.to_dict())
    assert previous.poni_reference["sha256"] == read_poni_file(old).reference["sha256"]
    if case == "rewritten":
        old.write_text(format_poni(DetectorGeometry(172e-6, 172e-6, .8, 15, 15, 1.0)), encoding="utf-8")
    if case == "legacy":  # saved before GIMaP kept the file's digest: its source names the file
        previous = InstrumentProfile("lab", previous.geometry, None, (100, 90), source=previous.source)
    store = Store([previous])
    resolve = ResolveGeometry(store, SiblingPoni())
    if case == "linked":
        try:
            (frame.parent / old.name).symlink_to(old)
        except OSError:
            pytest.skip("Symlinks not available")
    if case in ("ambiguous", "specific", "other_only"):
        if case == "other_only":
            old.unlink()
        local = frame.parent / ("sample.poni" if case == "specific" else "south.poni")
        local.write_text(format_poni(DetectorGeometry(172e-6, 172e-6, .8, 15, 15, 1.0)), encoding="utf-8")
    kwargs = dict(detector_name=None, shape=(100, 90), path=frame)
    result = resolve(**kwargs)
    if case == "external":
        assert result.how == "missing" and result.geometry is None and result.held_profile == "lab"
        assert "comes from another folder (run_x)" in held_profile_message(result)
        store.save(previous.with_folder(frame.parent))  # Use “lab” for This Folder
        assert resolve(**kwargs).how == "matched"
        assert InstrumentProfile.from_dict(store.find("lab").to_dict()).confirmed_for(frame.parent)
    elif case == "linked":  # the file put beside the frames is used; the held profile gives it no αi
        assert result.how == "file" and result.geometry.distance_m == pytest.approx(1.0)
        assert not result.geometry.incidence_deg
    elif case == "rewritten":  # the file was written again after the profile was read from it: the file wins
        assert result.how == "file" and result.geometry.distance_m == pytest.approx(.8)
        assert result.geometry.incidence_deg == .48  # the profile confirmed for this folder still gives αi
    else:  # same, ambiguous, legacy; another file beside the frames does not replace the one read for this folder
        assert result.how == "matched" and result.geometry.incidence_deg == .48
        assert result.geometry.distance_m == pytest.approx(1.0)
    assert resolve(**kwargs, profile_name="lab").geometry == previous.geometry


def test_saving_a_calibration_file_profile_confirms_the_folder_of_its_frames(tmp_path):
    from src.gimap.features.analyze.application import SaveInstrumentProfile

    elsewhere = tmp_path / "standards" / "north.poni"
    elsewhere.parent.mkdir()
    elsewhere.write_text(format_poni(DetectorGeometry(172e-6, 172e-6, 1.0, 10, 10, 1.0)), encoding="utf-8")
    reference = read_poni_file(elsewhere).reference
    store = Store()
    save = SaveInstrumentProfile(store)
    first = save("lab", DetectorGeometry(172e-6, 172e-6, 1.0, 10, 10, 1.0), detector_name=None, shape=(100, 90),
                 source=f".poni loaded: {elsewhere}", poni_reference=reference, confirmed_folder=tmp_path / "a")
    assert first.confirmed_for(tmp_path / "a") and first.confirmed_for(elsewhere.parent)
    assert not first.confirmed_for(tmp_path / "b")
    again = save("lab", first.geometry, detector_name=None, shape=(100, 90), source=first.source,
                 poni_reference=reference, confirmed_folder=tmp_path / "b")
    assert again.confirmed_for(tmp_path / "a") and again.confirmed_for(tmp_path / "b")  # the same file: both
    elsewhere.write_text(format_poni(DetectorGeometry(172e-6, 172e-6, .9, 10, 10, 1.0)), encoding="utf-8")
    other = save("lab", first.geometry, detector_name=None, shape=(100, 90), source=first.source,
                 poni_reference=read_poni_file(elsewhere).reference, confirmed_folder=tmp_path / "c")
    assert other.confirmed_for(tmp_path / "c") and not other.confirmed_for(tmp_path / "a")  # another file: anew
    manual = InstrumentProfile("typed", first.geometry, None, (100, 90), source="entered in Analyze")
    assert manual.confirmed_for(tmp_path / "anywhere")  # a geometry entered or calibrated in GIMaP: everywhere


# -- the transmission technique ----------------------------------------------------------------------


@requires_public
def test_a_calibrant_frame_is_reduced_in_transmission_round_the_whole_ring() -> None:
    analyze = AnalyzeFrame(DetectorIoFrameSource(), Store())
    analysis = analyze(AnalysisRequest(AGBH))  # its .poni lies beside it
    assert analysis.kind == "transmission" and analysis.detected_kind == "transmission"
    assert any(message.startswith("Taken as SAXS/WAXS in transmission") for message in analysis.messages)
    keys = [curve.key for curve in analysis.reduction.curves]
    assert keys[:2] == ["radial", "azimuthal"] and "horizontal" not in keys  # no Yoneda cut through the rings
    chi = analysis.reduction.curve("azimuthal")
    assert chi.x.min() < -170 and chi.x.max() > 170  # the rings below the beam count too
    assert "horizon_row" not in analysis.reduction.markers
    cake = analyze.cake(analysis)
    assert cake.chi_range == (-180.0, 180.0)
    grazing = analyze(AnalysisRequest(AGBH, incidence_deg=0.2))  # an incidence angle: grazing incidence
    assert grazing.kind == "gisaxs"
    pinned = analyze(AnalysisRequest(AGBH, mode="giwaxs"))
    assert pinned.kind == "giwaxs" and pinned.detected_kind == "transmission"


def test_a_file_named_after_a_standard_without_incidence_is_transmission(tmp_path: Path) -> None:
    from src.gimap.features.analyze.application.technique import BY_NAME, TechniqueGuess

    geometry = DetectorGeometry(172e-6, 172e-6, 1.0, 50, 50, 1.0)
    data, valid = np.ones((100, 100), np.float32), np.ones((100, 100), bool)
    guess = TechniqueGuess()
    assert guess.detect(tmp_path / "AgBH_001.tif", (0, ()), data, valid, geometry, None) == ("transmission", BY_NAME,
                                                                                             True)
    assert guess.detect(tmp_path / "AgBH_001.tif", (0, ()), data, valid, geometry, 0.2)[0] == "gisaxs"
    # A flat frame shows nothing either way: GISAXS by the angles, without evidence against transmission.
    assert guess.detect(tmp_path / "film_001.tif", (0, ()), data, valid, geometry, None) == ("gisaxs", None, False)


# -- the readout --------------------------------------------------------------------------------------


def test_the_readout_gives_every_coordinate_of_a_point() -> None:
    geometry = DetectorGeometry(172e-6, 172e-6, 0.3, 200.0, 400.0, 1.0, 0.2, rot1_rad=0.01)
    point = detector_point(geometry, 250.0, 150.0, "giwaxs")
    exact = q_at_position(geometry, 250.0, 150.0)
    assert point["q"] == pytest.approx(exact["q"]) and point["qz"] == pytest.approx(exact["qz"])
    assert point["alpha_f_deg"] == pytest.approx(exact["alpha_f_deg"])
    assert point["d_angstrom"] == pytest.approx(2 * math.pi / exact["q"])
    assert point["chi_deg"] == pytest.approx(math.degrees(math.atan2(exact["q_parallel"], exact["qz"])))
    flat = DetectorGeometry(172e-6, 172e-6, 0.3, 200.0, 400.0, 1.0)
    side = detector_point(flat, 300.0, 400.0, "transmission")  # right of the beam: χ = 0, 2θ = atan(r/D)
    assert side["chi_deg"] == pytest.approx(0.0, abs=1e-9) and side["alpha_f_deg"] is None
    assert side["two_theta_deg"] == pytest.approx(math.degrees(math.atan(100 * 172e-6 / 0.3)))
    up = detector_point(flat, 200.0, 300.0, "transmission")
    assert up["chi_deg"] == pytest.approx(90.0)
    on_map = map_point(flat, 0.0, 0.1, "giwaxs")
    assert on_map["chi_deg"] == pytest.approx(0.0) and on_map["d_angstrom"] == pytest.approx(2 * math.pi / 0.1)


# -- Batch Export and frames of another detector ----------------------------------------------------------


def test_batch_export_says_where_each_folder_gets_its_geometry(tmp_path: Path) -> None:
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir(), second.mkdir()
    files = [first / "x1.tif", first / "x2.tif", second / "y1.tif"]
    (second / "cal.poni").write_text("x", encoding="utf-8")
    lines, possible = batch_geometry_lines(files, files[0], "profile “P”", have_profiles=True)
    assert lines[0] == ("{n} frame(s) in {folder}: {source}, as the frame on screen.",
                        {"n": 2, "folder": "a", "source": "profile “P”"})
    assert lines[1][0].endswith("geometry from {poni} beside them.") and lines[1][1]["poni"] == "cal.poni"
    (second / "cal.poni").unlink()
    _lines, possible = batch_geometry_lines(files, files[0], None, have_profiles=False)
    assert not possible  # only pixel-domain exports can proceed


def test_frames_of_another_detector_are_not_added_to_the_list() -> None:
    sources = [ImportSource(Path("g/f1.tif"), 1, (1043, 981), None), ImportSource(Path("g/f2.tif"), 1)]
    text = other_detector(sources, (2048, 2048), "Perkin")
    assert text.startswith("These frames are 981×1043 (detector not named); the frames listed are 2048×2048 (Perkin)")
    assert other_detector(sources, (1043, 981)) is None and other_detector(sources, None) is None


def test_a_folder_that_changes_all_the_time_is_not_listed_again_for_every_frame(tmp_path: Path) -> None:
    from src.gimap.features.analyze.application import geometry_files

    frame = tmp_path / "run7_00012.cbf"
    frame.write_bytes(b"")
    (tmp_path / "LaB6.poni").write_text("x", encoding="utf-8")
    assert sibling_poni(frame).name == "LaB6.poni"
    key = str(tmp_path).casefold()
    when, changed, found, _took = geometry_files._PONI_LISTINGS[key]
    geometry_files._PONI_LISTINGS[key] = (when, changed, found, 60.0)  # as if listing the folder took a minute
    geometry_files._PONI_ENTRIES[key] = 36_000  # (… of a long run: a folder of a few files is listed again at once)
    (tmp_path / "run7.poni").write_text("x", encoding="utf-8")  # the folder changed meanwhile
    assert sibling_poni(frame).name == "LaB6.poni"  # the listing before is still taken
    geometry_files._PONI_LISTINGS[key] = (when - 601.0, changed, found, 60.0)  # ten listings' time later
    assert sibling_poni(frame).name == "run7.poni"


def test_a_run_that_adopts_the_file_beside_the_frame_names_only_the_candidates_it_tried(tmp_path, monkeypatch):
    """The search lists every calibration near the frame; once the file beside the frame is adopted, the run's
    decision names it and how many further ones were not needed (a walkthrough read folders three levels up, listed
    next to the file used, as if those had been used)."""
    from src.gimap.app.headless_assistant import open_headless_session
    from src.gimap.features.assistant.application import PipelineOptions
    from src.gimap.features.assistant.application.pipeline_geometry import UNTRIED

    monkeypatch.setenv("GIMAP_HOME", str(tmp_path / "home"))
    root = tmp_path / "a" / "b" / "c" / "d"  # deep enough that the search sees no folder of another test
    (root / "sample").mkdir(parents=True)
    (root / "older").mkdir()
    shutil.copy(EXTERNAL / "gisaxs_galaxi" / "galaxi_data.tif", root / "sample")
    shutil.copy(EXTERNAL / "gisaxs_galaxi" / "galaxi_bornagain.poni", root / "sample")
    text = (EXTERNAL / "gisaxs_galaxi" / "galaxi_bornagain.poni").read_text(encoding="utf-8")
    lines = [line if not line.startswith("Distance:") else f"Distance: {float(line.split(':')[1]) * 1.1!r}"
             for line in text.splitlines()]  # another calibration, not the same one saved twice
    (root / "older" / "setup_older.poni").write_text("\n".join(lines) + "\n", encoding="utf-8")
    session = open_headless_session(root / "sample" / "galaxi_data.tif", saved_profiles=False, out_dir=tmp_path / "out")
    try:
        report = session.run_pipeline(PipelineOptions(stop_after_geometry=True, incidence_deg=0.463))
    finally:
        session.close()
    listed = next(item for item in report["decisions"] if item["what"] == "calibration candidates")
    assert listed["decision"] == UNTRIED.format(names="galaxi_bornagain.poni", n=1)
    assert "older" not in listed["decision"] and report["geometry"]["source"] == "galaxi_bornagain.poni"


def test_a_candidate_waiting_for_confirmation_is_not_named_as_tried(tmp_path) -> None:
    """A .poni of another folder that needs confirmation is never tried: an image in the frame's folder adopted after
    it names only itself, the waiting file counted among those not needed."""
    from src.gimap.features.assistant.application.pipeline_geometry import UNTRIED, _tried_only

    far = {"path": str(tmp_path / "other" / "old.poni"), "folder": "sibling folder other"}
    image = {"path": str(tmp_path / "LaB6_0001.tif"), "folder": "same folder"}
    assert _tried_only([far, image], [image], image) == UNTRIED.format(names="LaB6_0001.tif", n=1)
    assert _tried_only([image], [image], image) == "LaB6_0001.tif"
    assert _tried_only([far, image], [image], far) is None
