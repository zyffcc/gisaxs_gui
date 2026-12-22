from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from src.gimap.app import AppContext
from src.gimap.features.calibration.application import (
    ApplyCalibration,
    ExportCalibration,
    ImportCalibration,
    LoadCalibrationImage,
    LoadDetectorCatalog,
    NormalizeCalibrationPath,
    RunCalibration,
)
from src.gimap.features.calibration.domain import (
    MANUAL_REFINEMENT_WARNING,
    CalibrationCandidate,
    CalibrationRequest,
    CalibrationResult,
    DetectorImage,
    commit_manual_refinement,
    detect_standard_keys,
    energy_to_wavelength,
    geometry_change_is_significant,
    manual_ring_distance,
    preview_manual_candidate,
    standard_q_values,
    theoretical_ring_overlays,
)
from src.gimap.features.calibration.bootstrap import create_calibration_view_model
from src.gimap.integrations.state import (
    InMemorySessionRepository,
    InMemorySettingsRepository,
    InMemoryUserPreferencesRepository,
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


class ImagePortStub:
    def __init__(self, image: DetectorImage, exists: bool = True):
        self.image = image
        self.source_exists = exists
        self.loaded: list[tuple[str, str | None]] = []

    def load(self, path, dataset_path=None):
        self.loaded.append((str(path), dataset_path))
        return self.image

    def exists(self, _path):
        return self.source_exists


class RunnerPortStub:
    def __init__(self, result: CalibrationResult):
        self.result = result
        self.request = None

    def calibrate(self, request, progress=None, cancelled=None):
        self.request = request
        if progress:
            progress(100, "done")
        assert cancelled is None or not cancelled()
        return self.result


class StoragePortStub:
    def __init__(self, result: CalibrationResult):
        self.result = result
        self.saved = None

    def save(self, result, path):
        self.saved = (result, str(path))

    def load(self, _path):
        return self.result


class GeometryPortStub:
    def __init__(self):
        self.applied = None
        self.saved = False

    def current_geometry(self, defaults):
        return dict(defaults)

    def apply(self, result):
        self.applied = result
        return {"distance": result.selected_candidate.distance_mm}

    def save(self):
        self.saved = True


class CatalogPortStub:
    def load(self):
        return {"Pilatus 2M": {"pixel_size_x": 172.0}}


class PathPortStub:
    def __init__(self):
        self.received = None

    def normalize(self, path):
        self.received = path
        return f"normalized/{Path(path).name}"


def test_load_and_run_calibration_use_cases_are_port_driven(tmp_path: Path) -> None:
    image = DetectorImage(
        np.ones((8, 10), dtype=np.float32),
        None,
        tmp_path / "source.cbf",
    )
    result = _result(image.source_path)
    images = ImagePortStub(image)
    runner = RunnerPortStub(result)

    loaded = LoadCalibrationImage(images)(image.source_path, "/entry/data")
    request = CalibrationRequest(image=loaded, energy_kev=12.0)
    progress = []
    actual = RunCalibration(runner)(request, lambda value, stage: progress.append((value, stage)))

    assert actual is result
    assert images.loaded == [(str(image.source_path), "/entry/data")]
    assert runner.request is request
    assert progress == [(100, "done")]


def test_import_and_export_calibration_use_cases_use_storage_ports(tmp_path: Path) -> None:
    source_path = tmp_path / "source.cbf"
    image = DetectorImage(np.ones((4, 4), dtype=np.float32), None, source_path)
    result = _result(source_path)
    storage = StoragePortStub(result)
    images = ImagePortStub(image)
    output = tmp_path / "result.json"

    ExportCalibration(storage)(result, output)
    imported = ImportCalibration(storage, images)(output)

    assert storage.saved == (result, str(output))
    assert imported.result is result
    assert imported.image is image
    assert images.loaded == [(str(source_path), None)]


def test_apply_calibration_reads_writes_and_saves_through_port(tmp_path: Path) -> None:
    result = _result(tmp_path / "source.cbf")
    parameters = GeometryPortStub()
    use_case = ApplyCalibration(parameters)
    defaults = {"distance": 1.0, "beam_center_x": 2.0, "beam_center_y": 3.0}

    assert use_case.current_geometry(defaults) == defaults
    assert use_case(result) == {"distance": 1456.7}
    assert parameters.applied is result
    assert parameters.saved


def test_load_detector_catalog_uses_catalog_port() -> None:
    assert LoadDetectorCatalog(CatalogPortStub())() == {
        "Pilatus 2M": {"pixel_size_x": 172.0}
    }


def test_normalize_calibration_path_is_port_driven(tmp_path: Path) -> None:
    paths = PathPortStub()
    source = tmp_path / "image.cbf"

    normalized = NormalizeCalibrationPath(paths)(source)

    assert paths.received == source
    assert normalized == "normalized/image.cbf"


def test_standard_detection_preserves_legacy_filename_aliases() -> None:
    assert detect_standard_keys("scan_silver_behenate_001.cbf") == ("agbh",)
    # A mixed calibrant is fitted with both line sets first; the single standards stay as alternatives.
    assert detect_standard_keys("scan_lab6_ceo2_001.nxs") == ("lab6_ceo2", "lab6", "ceo2")
    assert detect_standard_keys("unknown.cbf") == ()
    # AgBe is how many beamlines spell silver behenate; only as a word of its own (not inside "ragbeam").
    assert detect_standard_keys("AgBe_20s_SAXS_0000.edf") == ("agbh",)
    assert detect_standard_keys("AgBehenate-01.tif") == ("agbh",)
    assert detect_standard_keys("ragbeam_0001.tif") == ()


def test_ring_geometry_preserves_overlay_and_manual_distance_results(tmp_path: Path) -> None:
    result = _result(tmp_path / "source.cbf")
    overlays = theoretical_ring_overlays(result.selected_candidate, result)

    assert len(overlays) == len(standard_q_values("agbh"))
    radius_px = overlays[0].width_px / 2.0
    recovered = manual_ring_distance(result, radius_px, standard_q_values("agbh")[0])
    assert recovered == pytest.approx(result.selected_candidate.distance_mm)


def test_manual_refinement_preview_commit_and_significant_change_are_stable(
    tmp_path: Path,
) -> None:
    result = _result(tmp_path / "source.cbf")
    original = result.selected_candidate

    original.point_rms_px, original.initial_point_rms_px, original.untilted_point_rms_px = 0.6, 1.2, 0.8
    original.center_x_sigma_px, original.center_y_sigma_px, original.distance_sigma_mm = 0.1, 0.2, 0.3
    original.uncertainty_method = "ring jackknife"
    preview = preview_manual_candidate(
        original,
        enabled=True,
        center_x_px=130.0,
        center_y_px=240.0,
        distance_mm=1500.0,
    )

    assert preview is not original
    assert original.center_x_px == 123.5
    assert preview.center_x_px == 130.0
    assert preview.point_rms_px is None and original.point_rms_px == 0.6
    committed = commit_manual_refinement(
        result,
        enabled=True,
        center_x_px=130.0,
        center_y_px=240.0,
        distance_mm=1500.0,
    )
    commit_manual_refinement(
        result,
        enabled=True,
        center_x_px=130.0,
        center_y_px=240.0,
        distance_mm=1500.0,
    )
    assert committed is original
    assert committed.point_rms_px is committed.initial_point_rms_px is committed.untilted_point_rms_px is None
    assert committed.center_x_sigma_px is committed.center_y_sigma_px is committed.distance_sigma_mm is None
    assert committed.uncertainty_method == ""
    assert committed.warnings.count(MANUAL_REFINEMENT_WARNING) == 1
    assert geometry_change_is_significant(
        {"distance": 1000.0, "beam_center_x": 130.0, "beam_center_y": 240.0},
        committed,
    )


def test_headless_line_selection_keeps_each_centres_own_fit_statistics(tmp_path: Path, monkeypatch) -> None:
    from dataclasses import replace
    from src.gimap.features.calibration.application import headless

    result = _result(tmp_path / "standard.cbf")
    first = result.selected_candidate
    first.point_rms_px = 1.5
    other = replace(first, center_x_px=155.0, point_rms_px=0.4, initial_point_rms_px=1.8, center_x_sigma_px=0.1)
    result.candidates.append(other)
    image = DetectorImage(np.ones((4, 4)), None, Path(result.source_image))
    monkeypatch.setattr(headless, "check_lines", lambda *a, **kw: {})
    monkeypatch.setattr(headless, "best_by_lines", lambda checks: 1)
    report = headless.with_line_checks(headless.describe_calibration(result), image)
    assert (report["initial_point_rms_px"], report["point_rms_px"], report["uncertainty"]["beam_center_px"][0]) == (
        other.initial_point_rms_px, other.point_rms_px, other.center_x_sigma_px)
    assert report["alternatives"][0]["point_rms_px"] == first.point_rms_px


@pytest.mark.parametrize(("guided", "primary_orders", "other_standard", "expected_distance"), [
    (True, (1, 2, 3), "agbh", 1001.0),   # better geometry for the same indexed reflections
    (True, (1, 2), "agbh", 500.0),        # two lines do not independently establish indexing
    (True, (1, 2, 3), "lab6", 500.0),     # a different standard is judged on its own lines
    (False, (1, 2, 3), "agbh", 500.0),    # unmarked records retain the original comparison
])
def test_headless_compares_confirmed_agbh_indexing_on_the_same_lines(
        tmp_path, monkeypatch, guided, primary_orders, other_standard, expected_distance):
    from dataclasses import replace
    from src.gimap.features.calibration.application import headless

    result = _result(tmp_path / "standard.npy")
    first = replace(result.selected_candidate, distance_mm=1000.0)
    alias = replace(first, standard_key=other_standard, distance_mm=500.0)
    accurate = replace(first, distance_mm=1001.0)
    extra_lines = replace(first, distance_mm=1002.0)
    result = replace(result, selected_candidate=first, candidates=[first, alias, accurate, extra_lines],
                     metadata={"guided_ring_ranking": True} if guided else {})
    # Persisting a calibration must preserve the choice of comparison.
    summary = headless.describe_calibration(CalibrationResult.from_dict(result.to_dict()))
    image = DetectorImage(np.ones((4, 4)), None, Path(result.source_image))

    def check(orders, errors):
        return {"lines_checked": len(orders), "mean_relative": np.mean(errors),
                "lines": [{"q": q, "dq": q * error} for q, error in zip(orders, errors)]}

    checks = iter([check(primary_orders, [0.003] * len(primary_orders)),
                   check((2, 4, 6), [0.0001] * 3),
                   check((1, 2, 3), [0.002] * 3),
                   check((1, 2, 3, 4, 5), [0.0025] * 3 + [0.0] * 2)])
    monkeypatch.setattr(headless, "check_lines", lambda *a, **kw: next(checks))
    assert headless.with_line_checks(summary, image)["distance_mm"] == expected_distance


def test_calibration_applies_with_in_memory_context_and_no_qapplication(tmp_path: Path) -> None:
    settings = InMemorySettingsRepository(
        {"detector": {"distance": 2000.0, "beam_center_x": 100.0, "beam_center_y": 200.0}}
    )
    context = AppContext(
        settings=settings,
        session=InMemorySessionRepository(),
        preferences=InMemoryUserPreferencesRepository(),
    )
    view_model = create_calibration_view_model(context)
    defaults = {"distance": 1.0, "beam_center_x": 2.0, "beam_center_y": 3.0}
    # Detector numbers in the settings are not a calibration until one was applied (the store of every
    # installation holds the built-in 2000 mm): see tests/test_release2_calibration_estimate.py.
    assert view_model.current_geometry(defaults) == defaults
    view_model.result = _result(tmp_path / "source.cbf")
    view_model.result.metadata["image_shape"] = [1679, 1475]

    geometry = view_model.apply_result()

    assert geometry["distance"] == 1456.7
    assert geometry["beam_center_y"] == 234.5  # calibration's own (top-origin) value
    assert settings.get("detector", "beam_center_x") == 123.5
    assert settings.get("detector", "beam_center_y") == 234.5
    assert view_model.current_geometry(defaults)["distance"] == 1456.7
    # The former Cut & Fitting detector settings are no longer written.
    assert settings.get("fitting", "detector.beam_center_x") is None


def _in_memory_context() -> AppContext:
    return AppContext(
        settings=InMemorySettingsRepository(),
        session=InMemorySessionRepository(),
        preferences=InMemoryUserPreferencesRepository(),
    )


def _profile_context(profiles) -> AppContext:
    return AppContext(
        settings=InMemorySettingsRepository(),
        session=InMemorySessionRepository(),
        preferences=InMemoryUserPreferencesRepository(),
        instrument_profiles=profiles,
    )


def test_applying_a_calibration_records_a_canonical_instrument_profile(tmp_path: Path) -> None:
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository

    profiles = InMemoryInstrumentProfileRepository()
    view_model = create_calibration_view_model(_profile_context(profiles))
    view_model.result = _result(tmp_path / "source.cbf")
    view_model.result.metadata["image_shape"] = [1679, 1475]

    view_model.apply_result()

    profile = profiles.find("Detector 1475×1679")
    assert view_model.last_profile == profile
    assert profile.detector_name == "Detector"
    assert profile.detector_shape == (1679, 1475)
    geometry = profile.geometry
    # numpy pixel-centre index (123.5, 234.5) -> canonical pixel-corner frame (+0.5)
    assert (geometry.beam_center_x_px, geometry.beam_center_y_px) == (124.0, 235.0)
    assert geometry.distance_m == pytest.approx(1.4567)
    assert geometry.pixel_size_x_m == pytest.approx(172e-6)
    assert geometry.wavelength_angstrom == pytest.approx(energy_to_wavelength(12.0))
    assert geometry.incidence_deg == 0.0
    assert "calibration agbh" in profile.source
    assert profiles.match(detector_name="Detector", shape=(1679, 1475)) == profile


def test_recalibration_updates_the_profile_and_keeps_its_incidence(tmp_path: Path) -> None:
    from dataclasses import replace

    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository

    profiles = InMemoryInstrumentProfileRepository()
    view_model = create_calibration_view_model(_profile_context(profiles))
    view_model.result = _result(tmp_path / "source.cbf")
    view_model.result.metadata["image_shape"] = [1679, 1475]
    view_model.apply_result()
    first = profiles.find("Detector 1475×1679")
    profiles.save(replace(first, geometry=first.geometry.with_incidence(0.4).with_sample_roll(-1.2)))

    moved = replace(view_model.result.selected_candidate, center_x_px=130.0, distance_mm=2000.0)
    view_model.result = replace(view_model.result, selected_candidate=moved)
    view_model.apply_result()

    updated = profiles.find("Detector 1475×1679")
    assert len(profiles.load_all()) == 1
    assert updated.geometry.beam_center_x_px == 130.5
    assert updated.geometry.distance_m == pytest.approx(2.0)
    assert updated.geometry.incidence_deg == 0.4
    assert updated.geometry.sample_roll_deg == -1.2


def test_calibration_without_frame_size_names_the_profile_by_detector_only(tmp_path: Path) -> None:
    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository

    profiles = InMemoryInstrumentProfileRepository()
    view_model = create_calibration_view_model(_profile_context(profiles))
    view_model.result = _result(tmp_path / "source.cbf")

    view_model.apply_result()

    assert view_model.last_profile.name == "Detector"
    assert view_model.last_profile.detector_shape is None


def test_overwriting_a_saved_profile_asks_only_for_a_significant_change(tmp_path: Path) -> None:
    from dataclasses import replace

    from src.gimap.integrations.state import InMemoryInstrumentProfileRepository

    profiles = InMemoryInstrumentProfileRepository()
    view_model = create_calibration_view_model(_profile_context(profiles))
    view_model.result = _result(tmp_path / "source.cbf")
    view_model.result.metadata["image_shape"] = [1679, 1475]
    # Nothing saved yet: nothing to overwrite.
    assert view_model.significantly_changed_profile() is None

    view_model.apply_result()
    # The same point in both conventions (index 123.5 == canonical 124.0).
    assert view_model.significantly_changed_profile() is None

    moved = replace(view_model.result.selected_candidate, center_x_px=150.0)
    view_model.result = replace(view_model.result, selected_candidate=moved)
    assert view_model.significantly_changed_profile() == profiles.find("Detector 1475×1679")

    farther = replace(moved, center_x_px=123.5, distance_mm=1456.7 * 1.1)
    view_model.result = replace(view_model.result, selected_candidate=farther)
    assert view_model.significantly_changed_profile() is not None


def test_the_detector_chosen_for_the_pixel_size_names_the_profile_when_the_file_names_none(tmp_path: Path) -> None:
    """A frame whose file names no detector: the model chosen in Calibration's detector list goes with the request,
    becomes the result's detector and names the instrument profile; a detector the file names comes first."""
    from tests.test_binned_calibration import cropped_agbh

    from src.gimap.features.calibration.domain import CalibrationRequest, profile_name_for
    from src.gimap.features.calibration.domain.engine import CalibrationEngine
    from src.gimap.features.calibration.domain.models import DetectorImage

    data = cropped_agbh()
    path = tmp_path / "rings.npy"
    np.save(path, data)
    image = DetectorImage(data, np.zeros(data.shape, dtype=bool), path, pixel_size_x_m=75e-6, pixel_size_y_m=75e-6)
    request = CalibrationRequest(image, 12.398419843320026 / .9184, standard_key="agbh", detector_name="Eiger2 4M")
    assert request.algorithm_options()["detector_name"] == "Eiger2 4M"
    assert "detector_name" not in CalibrationRequest(image, 12.0).algorithm_options()
    result = CalibrationEngine().calibrate(image, **request.algorithm_options())
    rows, columns = data.shape
    assert result.detector_name == "Eiger2 4M" and profile_name_for(result) == f"Eiger2 4M {columns}×{rows}"
    named = DetectorImage(data, np.zeros(data.shape, dtype=bool), path, pixel_size_x_m=75e-6, pixel_size_y_m=75e-6,
                          detector_name="PILATUS3 1M")
    assert CalibrationEngine().calibrate(named, **request.algorithm_options()).detector_name == "PILATUS3 1M"


def test_contexts_without_a_profile_store_do_not_record_profiles(tmp_path: Path) -> None:
    view_model = create_calibration_view_model(_in_memory_context())
    view_model.result = _result(tmp_path / "source.cbf")

    view_model.apply_result()

    assert view_model.last_profile is None
