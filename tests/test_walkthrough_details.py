"""Details a blind walkthrough asked for: the Geometry step's summary gives the pixel size and the energy (to check the
detector and the beamline at a glance), the halves menu of Send to Fitting says what Fitting receives, and a save
offers a file of its own to the second fit of a curve instead of the first one's name."""

from __future__ import annotations

import shutil
from pathlib import Path


def test_the_geometry_summary_gives_the_pixel_size_and_the_energy() -> None:
    from types import SimpleNamespace

    from src.gimap.features.analyze.presentation.geometry_summary import geometry_summary, pixel_text
    from src.gimap.shared.geometry import DetectorGeometry

    square = DetectorGeometry(172e-6, 172e-6, 1.73, 500.0, 600.0, 1.34, 0.463)
    assert pixel_text(square) == "pixel 172 µm"
    assert pixel_text(DetectorGeometry(75e-6, 172e-6, 1.73, 500.0, 600.0, 1.34, 0.463)) == "pixel 75 × 172 µm"
    resolution = SimpleNamespace(profile=None, how="entered")
    analysis = SimpleNamespace(shape=(981, 1043), detector_name="", geometry=square, resolution=resolution, kind="gisaxs",
                               incidence_measurement=None, sample_roll_measurement=None, flat_detector=None)
    text = geometry_summary(analysis)
    assert "D = 1730.0 mm · pixel 172 µm · λ = 1.3400 Å (9.2526 keV)" in text
    from src.gimap.app.presentation.i18n import translate

    assert "D = 1730.0 mm · 像素 172 µm · λ" in geometry_summary(analysis, lambda english: translate(english, "zh") or english)


def test_the_halves_menu_says_what_fitting_receives(tmp_path: Path) -> None:
    from src.gimap.features.analyze.bootstrap import create_analyze_view_model
    from src.gimap.features.analyze.presentation.page import HALVES_SENT, AnalyzePage
    from src.gimap.features.analyze.presentation.views.analyze_page_view import HALVES_SECTION, HALVES_TIPS
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository
    from tests.test_analyze_workspace import CBF, _app, _context, _pilatus_profile

    _app()
    frame = tmp_path / CBF.name
    shutil.copy2(CBF, frame)
    context = _context(InMemoryInstrumentProfileRepository([_pilatus_profile()]))
    page = AnalyzePage(create_analyze_view_model(context), send_to_fitting=lambda *_: None)
    try:
        page.add_paths([frame])
        assert page.tasks.wait(60)
        menu = page.fit_button.menu()
        assert menu.actions()[0].text() == HALVES_SECTION and menu.toolTipsVisible()
        assert all(page.fit_side_actions[key].toolTip() == tip for key, tip in HALVES_TIPS.items())
        page.fit_side_actions["mean"].trigger()
        assert page.status_text() == HALVES_SENT.format(half="Mean of both halves")
        assert "pixel 172 µm · λ = 1.0332 Å (12 keV)" in page.view_model.geometry_summary()
    finally:
        page.dispose()
        page.close()


def test_a_save_offers_a_name_not_yet_in_the_folder(tmp_path: Path) -> None:
    from src.gimap.features.fitting.presentation.single.results import free_name

    assert free_name(tmp_path, "film_fit.csv") == "film_fit.csv"
    (tmp_path / "film_fit.json").write_text("{}")  # (a CSV and its JSON are written as a pair)
    assert free_name(tmp_path, "film_fit.csv") == "film_fit_2.csv"
    (tmp_path / "film_fit_2.csv").write_text("")
    assert free_name(tmp_path, "film_fit.csv") == "film_fit_3.csv"
    assert free_name(tmp_path / "not there", "film_fit.csv") == "film_fit.csv"
    assert free_name(tmp_path, "film_fit.png") == "film_fit.png"  # the plot of the first fit keeps its name
    (tmp_path / "film_fit.png").write_bytes(b"")
    assert free_name(tmp_path, "film_fit.png") == "film_fit_2.png"
    (tmp_path / "[a]_fit.csv").write_text("")  # (no pattern in a name)
    assert free_name(tmp_path, "[a]_fit.csv") == "[a]_fit_2.csv"
