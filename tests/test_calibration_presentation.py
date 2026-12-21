"""Geometry Calibration presentation ownership and Qt boundary tests."""

from __future__ import annotations

import ast
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QScrollArea

from src.gimap.app import AppContext
from src.gimap.features.calibration.bootstrap import create_calibration_view_model
from src.gimap.features.calibration.domain import (
    CalibrationCandidate,
    CalibrationResult,
    DetectorImage,
    energy_to_wavelength,
)
from src.gimap.features.calibration.presentation.dialog import GeometryCalibrationDialog
from src.gimap.features.calibration.presentation.views import (
    GeometryCalibrationDialogView,
)
from src.gimap.integrations.state import (
    InMemorySessionRepository,
    InMemorySettingsRepository,
    InMemoryUserPreferencesRepository,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _dialog_source() -> str:
    presentation = (
        PROJECT_ROOT / "src/gimap/features/calibration/presentation"
    )
    paths = [presentation / "dialog.py", presentation / "workers.py"]
    paths.extend(sorted((presentation / "bindings").glob("*.py")))
    return "\n".join(path.read_text(encoding="utf-8") for path in paths)
_TEST_APP = None


def _app() -> QApplication:
    global _TEST_APP
    _TEST_APP = QApplication.instance() or QApplication([])
    return _TEST_APP


def _context(settings=None) -> AppContext:
    return AppContext(
        settings=InMemorySettingsRepository(settings or {}),
        session=InMemorySessionRepository(),
        preferences=InMemoryUserPreferencesRepository(),
    )


def _result(source_path: Path) -> CalibrationResult:
    candidate = CalibrationCandidate(
        "agbh",
        123.5,
        234.5,
        1456.7,
        matched_ring_count=3,
    )
    return CalibrationResult(
        str(source_path),
        10,
        20,
        "abc",
        12.0,
        energy_to_wavelength(12.0),
        "Detector",
        172e-6,
        172e-6,
        candidate,
        [candidate],
        datetime.now(timezone.utc).isoformat(),
    )


def test_menu_opens_calibration_through_feature_owned_module() -> None:
    menu_source = (PROJECT_ROOT / "src/gimap/app/menus.py").read_text(encoding="utf-8")

    assert "src.gimap.features.calibration.presentation.dialog" in menu_source
    assert "from ui.geometry_calibration_dialog" not in menu_source


def test_feature_dialog_preserves_object_names_flags_controls_and_shortcuts() -> None:
    _app()
    dialog = GeometryCalibrationDialog(app_context=_context())

    assert dialog.windowTitle() == "Geometry Calibration"
    assert dialog.minimumWidth() == 900
    assert dialog.minimumHeight() == 560
    assert dialog.windowFlags() & Qt.WindowMaximizeButtonHint
    assert dialog.calibrate_button.objectName() == "primaryCalibrationButton"
    assert dialog.manual_refine_button.objectName() == "manualRefineButton"
    assert dialog.fit_image_button.objectName() == "previewActionButton"
    assert dialog.manual_group.objectName() == "manualRefinementGroup"
    assert dialog.manual_hint.objectName() == "manualHint"
    assert dialog.preview_info_label.objectName() == "previewInfo"
    assert dialog.overlay_legend.objectName() == "overlayLegend"
    assert dialog.findChild(QScrollArea, "calibrationControlsScroll") is not None
    for button in (
        dialog.open_button,
        dialog.calibrate_button,
        dialog.cancel_button,
        dialog.import_button,
        dialog.export_button,
        dialog.apply_button,
        dialog.close_button,
    ):
        assert button.shortcut().toString() == ""
    assert hasattr(dialog, "calibrationApplied")
    dialog.close()


def test_calibration_layout_is_owned_by_feature_python_view() -> None:
    view = (
        PROJECT_ROOT
        / "src/gimap/features/calibration/presentation/views"
        / "geometry_calibration_dialog_view.py"
    )
    dialog_source = _dialog_source()

    assert view.is_file()
    assert issubclass(GeometryCalibrationDialog, GeometryCalibrationDialogView)
    assert "def _build_ui(" not in dialog_source
    assert "FigureCanvas(self.figure)" in dialog_source


def test_three_ring_uncertainty_tooltips_follow_the_display_language() -> None:
    from src.gimap.app.presentation.i18n import apply_language, current_language

    _app()
    dialog = GeometryCalibrationDialog(app_context=_context())
    original_language = current_language()
    try:
        dialog.result = _result(Path("standard.edf"))
        candidate = dialog.result.selected_candidate
        candidate.tilt_refined = True
        candidate.center_x_sigma_px, candidate.center_y_sigma_px, candidate.distance_sigma_mm = 0.03, 0.04, 0.2
        candidate.rot1_sigma_deg, candidate.rot2_sigma_deg = 0.12, 0.08
        candidate.uncertainty_method = "ring jackknife and least squares"
        dialog._show_candidate(candidate)
        assert dialog.result_center_x.text() == "124.000 px"
        assert dialog.result_distance.text() == "1456.70 mm"
        # the 1σ of the three numbers Apply carries over, in view under the solution
        assert dialog.result_uncertainty.text() == ("± 1σ (ring jackknife and least squares): beam centre 0.030, "
                                                    "0.040 px · distance 0.20 mm")
        assert "0.030 px" in dialog.result_center_x.toolTip()
        assert "0.20 mm" in dialog.result_distance.toolTip()
        for language, centre_method, tilt_method in (("zh", "环的刀切法与最小二乘法", "最小二乘"),
                                                     ("en", "ring jackknife and least squares", "least squares")):
            apply_language(language, [dialog])
            for key in ("Beam center X", "Beam center Y", "Distance"):
                assert centre_method in dialog.result_labels[key].toolTip()
            tilt_tip = dialog.result_labels["Detector rotation"].toolTip()
            assert tilt_method in tilt_tip and centre_method not in tilt_tip
        # Read the method saved with older three-ring fits.
        candidate.uncertainty_method = "ring jackknife"
        dialog._show_candidate(candidate)
        assert "ring jackknife" in dialog.result_labels["Detector rotation"].toolTip()
    finally:
        apply_language(original_language, [dialog])
        dialog.close()


def test_narrow_solution_pane_shows_both_signed_tilts():
    app = _app()
    dialog = GeometryCalibrationDialog(app_context=_context())
    try:
        dialog.resize(970, 600)
        dialog.show()
        dialog.result = _result(Path("standard.edf"))
        candidate = dialog.result.selected_candidate
        candidate.tilt_refined = True
        candidate.rot1_deg, candidate.rot2_deg = 17.99895, -12.00022
        candidate.rot1_sigma_deg, candidate.rot2_sigma_deg = .00034, .00042
        dialog._show_candidate(candidate)
        for _ in range(3):
            app.processEvents()
        dialog.results_splitter.setSizes([240, 280])
        for _ in range(3):
            app.processEvents()
        label = dialog.result_rotation
        assert "17.99895 ± " in label.text() and "-12.00022 ± " in label.text()  # each with its 1σ
        assert label.text() in label.toolTip()  # both angles on one line, wrapped only in a narrow pane
        assert label.wordWrap()
        assert label.height() >= label.heightForWidth(label.width()) > 0
        assert dialog.result_form_widget.width() <= dialog.result_scroll.viewport().width()
    finally:
        dialog.close()


def test_view_model_owns_calibration_presentation_commands_without_qapplication(
    tmp_path: Path,
) -> None:
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository

    context = _context()
    context.instrument_profiles = InMemoryInstrumentProfileRepository()
    view_model = create_calibration_view_model(context)
    view_model.result = _result(tmp_path / "scan_agbh.cbf")
    view_model.apply_result()

    assert view_model.detected_standard_keys("scan_agbh.cbf") == ("agbh",)
    assert view_model.standard_display_name("agbh") == "Silver behenate (AgBH)"
    preview = view_model.display_candidate(
        manual_enabled=True,
        center_x_px=130.0,
        center_y_px=240.0,
        distance_mm=1500.0,
    )
    assert preview is not view_model.result.selected_candidate
    assert preview.center_x_px == 130.0
    assert view_model.result.selected_candidate.center_x_px == 123.5
    view_model.commit_manual_refinement(
        manual_enabled=True,
        center_x_px=130.0,
        center_y_px=240.0,
        distance_mm=1500.0,
    )
    assert view_model.result.selected_candidate.center_x_px == 130.0
    # A few pixels and 3 % in distance: not a significant change of the saved profile.
    assert view_model.significantly_changed_profile() is None
    assert view_model.default_export_path("scan.cbf") == "scan.gimap-calibration.json"


def test_feature_dialog_has_no_migrated_business_or_file_implementation() -> None:
    presentation_root = PROJECT_ROOT / "src" / "gimap" / "features" / "calibration" / "presentation"
    dialog_source = _dialog_source()
    view_model_source = (presentation_root / "view_model.py").read_text(encoding="utf-8")

    assert "ui.geometry_calibration_dialog" not in dialog_source
    assert "utils.path_utils" not in dialog_source
    assert "STANDARDS" not in dialog_source
    assert "q_to_ring_radius_m" not in dialog_source
    assert "distance_from_ring_radius" not in dialog_source
    assert "copy.deepcopy" not in dialog_source
    imported_modules = []
    for node in ast.walk(ast.parse(view_model_source)):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    assert not any(module.casefold().startswith("pyqt") for module in imported_modules)
    for qt_name in ("QWidget", "QMessageBox", "QFileDialog"):
        assert qt_name not in view_model_source


def test_feature_dialog_accepts_loaded_image_offscreen() -> None:
    _app()
    dialog = GeometryCalibrationDialog(app_context=_context())
    image = DetectorImage(
        np.ones((32, 40), dtype=np.float32),
        np.zeros((32, 40), dtype=bool),
        Path("unknown_detector.cbf"),
    )

    dialog._image_loaded(image)

    assert dialog.path_edit.text() == ""
    assert dialog.detector_combo.currentIndex() == 0
    assert "choose a detector model" in dialog.detector_label.text()
    assert not dialog.calibrate_button.isEnabled()  # the file states no energy: it must be entered first
    dialog.energy_spin.setValue(12.0)
    assert not dialog.calibrate_button.isEnabled()  # this image has no pixel size either
    dialog.pixel_x_spin.setValue(75)
    dialog.pixel_y_spin.setValue(75)
    assert dialog.calibrate_button.isEnabled()
    dialog.close()


def test_choosing_a_custom_distance_range_opens_its_bounds() -> None:
    """The bounds of *Custom* are under Advanced configuration: choosing it opens that section at the lower bound."""
    _app()
    dialog = GeometryCalibrationDialog(app_context=_context())
    assert not dialog.calibration_advanced_section.is_expanded()
    dialog.range_combo.setCurrentIndex(3)
    dialog.range_combo.activated.emit(3)
    assert dialog.calibration_advanced_section.is_expanded()
    assert dialog.calibrationAdvancedContent.isVisibleTo(dialog)
    dialog.close()


def test_a_medium_solution_says_what_keeps_it_from_high() -> None:
    from src.gimap.features.calibration.domain.models import CalibrationCandidate  # noqa: PLC0415

    _app()
    dialog = GeometryCalibrationDialog(app_context=_context())
    three = CalibrationCandidate("si", 69.9, 560.1, 140.0, matched_ring_count=3, rms_residual_px=0.05,
                                 azimuthal_coverage=0.19, confidence="Medium")
    tip = dialog._confidence_tip(three)
    assert tip.startswith("Medium: 3 rings matched (High needs at least 4)") and "ring RMS" not in tip
    alias = CalibrationCandidate("si", 82.1, 558.2, 61.9, matched_ring_count=7, rms_residual_px=0.9,
                                 azimuthal_coverage=0.30, confidence="Low")
    assert dialog._confidence_tip(alias).startswith("Low: the rings on the image support the best solution")
    partial = CalibrationCandidate("agbh", 300.0, 300.0, 2000.0, matched_ring_count=6, rms_residual_px=0.4,
                                   azimuthal_coverage=0.6, confidence="Medium")
    assert dialog._confidence_tip(partial) == ""  # Medium by the arc check: the Warning row says why
    dialog._show_solution_values(three)
    assert "0.5, 0.5" in dialog.resultCenterXTitle.toolTip()
    dialog.close()
