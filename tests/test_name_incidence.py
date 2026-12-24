"""The incidence angle of the file names (User Manual 4.1; Physics and Methods 4.1).

Headerless TIFF or CBF frames of a run at several incidence angles often say the angle in their names only
(``film_ai0.12_00031.tif``). While the frame on screen is a 0° preview, the note beside the αi field offers the angle
of the names; once taken, every frame whose header gives none takes the one of its own name, said where it came from,
until the person stops it or applies a set-up from a file.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from src.gimap.app.presentation.i18n import ZH, apply_language
from src.gimap.features.analyze.application.incidence_record import nominal_incidence
from src.gimap.features.analyze.application.name_values import name_incidence, named_angles, with_name_incidence
from src.gimap.features.analyze.bootstrap import create_analyze_view_model
from src.gimap.features.analyze.presentation.bindings import incidence_names
from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
from src.gimap.shared.detector_io import forget_layout
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile
from tests.test_analyze_workspace import _context, _done, _page
from tests.test_assistant_calibration import save_tiff
from tests.test_series_cut import GISAXS_SHAPE, _gisaxs_frame

NO_ANGLE = DetectorGeometry(172e-6, 172e-6, 1.0, 120.0, 260.0, 1.0, 0.0)
"""A GISAXS set-up whose profile gives no αi: without a header angle the curves are a 0° preview."""


@pytest.fixture(autouse=True)
def _english():
    forget_layout()
    apply_language("en")
    yield
    apply_language("en")
    forget_layout()


def _context_without_angle():
    return _context(InMemoryInstrumentProfileRepository([InstrumentProfile("no αi", NO_ANGLE, None, GISAXS_SHAPE)]))


def _files(folder: Path, names) -> list[Path]:
    return [save_tiff(folder / name, _gisaxs_frame(204, seed=index)) for index, name in enumerate(names)]


@pytest.mark.parametrize("name, value", [
    ("film_ai0.12_00031.tif", 0.12), ("PS_alpha0p20_0001.edf.gz", 0.2), ("film_alpha_i_0.15.tif", 0.15),
    ("film-alpha-i0.3-01.cbf", 0.3), ("S3_0.4deg_0005.cbf", 0.4), ("inc_0.15_x.tif", 0.15),
    ("film-aoi=0.3-01.tif", 0.3), ("Si100_AI0.2_00001.h5", 0.2), ("film_incidence0.08.tif", 0.08),
    ("film_ai0.12", 0.12), ("scan01.ai0.15.0001.tif", 0.15), ("film_ai0.2_1.5deg_C.tif", 0.2),
])
def test_a_tagged_angle_of_a_name_is_read(name, value) -> None:
    found = name_incidence(name)
    assert found is not None and found.value == pytest.approx(value)


@pytest.mark.parametrize("name", [
    "film_T150degC_0001.tif",  # a temperature
    "chain0.2_0001.tif", "P3HT_PCBM60_0001.tif", "Si100_00031.tif",  # words and sample names
    "P08_scan_0001.tif", "film_ai_p08.tif",  # a beamline, no digit before the p
    "P3HT_ai012_0001.tif", "film_ai12.tif",  # outside (0, 5]°: no grazing angle as written
    "ai0.1_ai0.2.tif",  # two different angles
    "film_chi_0.4deg.tif", "film_tilt0.5deg.tif", "film_2th_1.5deg.tif", "film_omega0.5_1.tif",  # other angles
    "film_1.5deg_C.tif", "film_2degK_1.tif",  # temperatures
])
def test_an_untagged_or_ambiguous_number_gives_none(name) -> None:
    assert name_incidence(name) is None


def test_the_names_of_a_list_and_the_metadata_of_a_frame(tmp_path: Path) -> None:
    named = named_angles(["a_ai0.1_1.tif", "a_ai0.2_2.tif", "a_ai0.2_3.tif", "dark_0001.tif"])
    assert (named.named, named.total, named.angles, named.most) == (3, 4, (0.1, 0.2), True)
    assert named.example[0] == "a_ai0.1_1.tif"
    assert with_name_incidence({}, "a_ai0.1_1.tif", False) == {}  # (not chosen: nothing)
    header = {"incidence_deg": 0.3, "incidence_source": "the image header"}
    assert with_name_incidence(dict(header), "a_ai0.1_1.tif", True) == {**header, "incidence_names_applied": True}
    assert with_name_incidence({}, "a_ai0.1_1.tif", True) == {
        "incidence_deg": 0.1, "incidence_source": "file name a_ai0.1_1.tif: ai0.1", "incidence_name_token": "ai0.1",
        "incidence_names_applied": True}


def test_frames_take_the_angle_of_their_names_once_chosen(tmp_path: Path) -> None:
    paths = _files(tmp_path, ["film_ai0.2_0001.tif", "film_ai0.2_0002.tif", "film_ai0.4_0003.tif"])
    model = create_analyze_view_model(_context_without_angle())
    model.set_mode("gisaxs")
    model.add_paths([str(path) for path in paths])
    model.select(0)
    before = model.analyze(model.request())
    assert before.incidence_preview and nominal_incidence(before)[0] is None
    model.accept(before)
    model.set_incidence_from_names(True)
    after = model.analyze(model.request())  # (read again: the frame on screen was read without the names)
    assert not after.incidence_preview and after.geometry.incidence_deg == pytest.approx(0.2)
    assert nominal_incidence(after) == (0.2, "file name film_ai0.2_0001.tif: ai0.2")
    # A sum of frames of one angle has it; of two angles, none.
    same = model.analyze(model.request_for(paths[0], summed=((paths[1], 0),)))
    assert nominal_incidence(same) == (0.2, "all summed file names")
    mixed = model.analyze(model.request_for(paths[0], summed=((paths[2], 0),)))
    assert mixed.incidence_preview and "incidence_name_token" not in mixed.metadata
    # A typed αi still takes the place of all; Batch Export's requests carry the choice.
    assert all(request.incidence_from_names for request in model.batch_requests())
    model.set_incidence(0.3)
    assert model.analyze(model.request()).geometry.incidence_deg == pytest.approx(0.3)


def test_the_note_offers_the_names_and_stops_them(tmp_path: Path) -> None:
    paths = _files(tmp_path, ["film_ai0.2_0001.tif", "film_ai0.4_0002.tif", "dark_0003.tif"])
    page = _page(_context_without_angle())
    try:
        page.set_mode_choice("gisaxs")
        page.add_paths([str(path) for path in paths])
        _done(page)
        listed = [page.file_list.item(row).text() for row in range(page.file_list.count())]
        page.file_list.setCurrentRow(next(row for row, text in enumerate(listed) if "film_ai0.2" in text))
        _done(page)
        label = page.incidence_note_label
        assert page.view_model.state.analysis.incidence_preview and not label.isHidden()
        assert label.text() == ('αi missing · 0° used · <a href="names">The file name says 0.2°: use the file '
                                'names</a>')
        page.view_model.set_incidence_from_names(True)  # before the frame is analysed again: its name gives one
        page._show_incidence_state()
        assert label.text() == 'αi from the file names · <a href="stop">Don\'t use them</a>'
        page.view_model.set_incidence_from_names(False)
        page._incidence_link("names")
        _done(page)
        assert label.toolTip() == ("αi from the file names: 0.2–0.4° (2 angles) in 2 of 3 files, e.g. "
                                   "film_ai0.2_0001.tif → 0.2°. Frames whose header and name give none stay a 0° "
                                   "preview.")
        analysis = page.view_model.state.analysis
        assert not analysis.incidence_preview and analysis.geometry.incidence_deg == pytest.approx(0.2)
        assert label.text() == 'αi from the file names · <a href="stop">Don\'t use them</a>'
        assert page.incidence_spin.toolTip() == ("αi 0.2° from the file name (ai0.2). An αi typed here takes its "
                                                 "place.")
        # A frame whose name gives none says so; a typed αi says that it is used instead.
        dark = next(row for row, text in enumerate(listed) if "dark" in text)
        page.file_list.setCurrentRow(dark)
        _done(page)
        assert label.text() == 'αi missing · 0° used: none in this file name · <a href="stop">Don\'t use them</a>'
        page.view_model.set_incidence(0.3)
        page._show_incidence_state()
        assert label.text() == 'The typed αi is used, not the file names · <a href="stop">Don\'t use them</a>'
        page.view_model.set_incidence(None)
        # A project keeps the choice; a set-up applied from a file does not, nor does Clear.
        state = page.project_state()
        assert state["incidence_from_names"] is True
        page.view_model.apply_settings(page.view_model.current_settings(), project=True)
        assert page.view_model.state.incidence_from_names is True
        notes = page.view_model.apply_settings(page.view_model.current_settings())
        assert page.view_model.state.incidence_from_names is False
        assert any("no longer taken from the file names" in note for note in notes)
        page.view_model.set_incidence_from_names(True)
        page.file_list.setCurrentRow(next(row for row, text in enumerate(listed) if "film_ai0.2" in text))
        _done(page)
        page._incidence_link("stop")
        _done(page)
        assert page.view_model.state.analysis.incidence_preview
        assert "use the file names" in label.text()
        page.file_list.setCurrentRow(dark)  # (a dark among named frames: the names of the list are offered)
        _done(page)
        assert label.text() == ('αi missing · 0° used · <a href="names">The file names give αi (e.g. 0.2°): use '
                                'them</a>')
        apply_language("zh")
        page.refresh_language()
        page._show_incidence_state()
        assert "使用文件名中的角度" in label.text()
        apply_language("en")
        page.view_model.set_incidence_from_names(True)
        page.view_model.clear_files()
        assert page.view_model.state.incidence_from_names is False
    finally:
        apply_language("en")
        page.tasks.wait(30)
        page.dispose()
        page.close()


def test_the_name_texts_have_their_chinese() -> None:
    for text in (incidence_names.NAMES_LINK, incidence_names.NAMES_LIST_LINK, incidence_names.NAMES_NONE_HERE,
                 incidence_names.NAMES_TYPED, incidence_names.FROM_NAMES_NOTE, incidence_names.STOP_LINK,
                 incidence_names.NAMES_USED, incidence_names.NAMES_USED_ONE, incidence_names.NAMES_LEFT,
                 incidence_names.NAMES_STOPPED, incidence_names.FROM_NAME_TIP, incidence_names.USE_NAME_ACTION,
                 "αi is no longer taken from the file names: take it again beside the αi field if these frames' "
                 "names give it."):
        assert ZH.get(text) and ZH[text] != text, text
