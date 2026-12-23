"""Geometry Calibration composition root。"""

from src.gimap.app import AppContext

from .application import (
    ApplyCalibration,
    ExportCalibration,
    HeadlessCalibration,
    ImportCalibration,
    LoadCalibrationImage,
    LoadDetectorCatalog,
    NormalizeCalibrationPath,
    RecordInstrumentProfile,
    RunCalibration,
)
from .infrastructure.adapters import (
    JsonCalibrationStorageAdapter,
    JsonDetectorCatalogAdapter,
    LegacyCalibrationRunnerAdapter,
    LocalCalibrationImageAdapter,
    LocalCalibrationPathAdapter,
    PreferencesCalibrationFolderAdapter,
    SettingsGeometryAdapter,
)
from .presentation import CalibrationViewModel


def create_calibration_view_model(app_context: AppContext) -> CalibrationViewModel:
    images = LocalCalibrationImageAdapter()
    storage = JsonCalibrationStorageAdapter()
    profiles = getattr(app_context, "instrument_profiles", None)
    preferences = getattr(app_context, "preferences", None)
    return CalibrationViewModel(
        app_context=app_context,
        load_image=LoadCalibrationImage(images),
        run_calibration=RunCalibration(LegacyCalibrationRunnerAdapter()),
        export_calibration=ExportCalibration(storage),
        import_calibration=ImportCalibration(storage, images),
        apply_calibration=ApplyCalibration(SettingsGeometryAdapter(app_context.settings)),
        load_detector_catalog=LoadDetectorCatalog(JsonDetectorCatalogAdapter()),
        normalize_path=NormalizeCalibrationPath(LocalCalibrationPathAdapter()),
        record_profile=RecordInstrumentProfile(profiles) if profiles is not None else None,
        input_folders=(
            PreferencesCalibrationFolderAdapter(preferences) if preferences is not None else None
        ),
    )


def create_headless_calibration() -> HeadlessCalibration:
    """Calibration for another component (the assistant): fit or read, never save, never ask."""
    images = LocalCalibrationImageAdapter(ask_dataset=False)
    return HeadlessCalibration(
        load_image=LoadCalibrationImage(images),
        run_calibration=RunCalibration(LegacyCalibrationRunnerAdapter()),
        import_calibration=ImportCalibration(JsonCalibrationStorageAdapter(), images),
    )


def create_standard_frame_check():
    """Analyze's check of a frame whose file name names a standard against the geometry in use:
    ``(path, data, valid, geometry) → record or None`` (``application/standard_frame.py``)."""
    from .application.standard_frame import check_standard_frame

    return check_standard_frame

