"""Trace the sample angle independently of the nominal value entered by the operator."""
import json

import pytest

from src.gimap.features.assistant.application.peak_export import peak_copy_csv, peak_table_csv
from src.gimap.features.assistant.presentation.guided_inputs import applied_inputs, check_angle


FIELD = "/entry/sample/incident_angle"


def test_original_header_survives_manual_reference_and_series_sum(tmp_path):
    from src.gimap.features.analyze.application import AnalysisRequest, AnalyzeFrame, analysis_metadata
    from src.gimap.features.analyze.infrastructure.adapters import DetectorIoFrameSource
    from src.gimap.features.analyze.presentation.automation import header_values
    from tests.test_nexus_metadata import _file

    path = _file(tmp_path / "angles.nxs", {FIELD: ([.3, .15, .15], "deg")})
    analyze = AnalyzeFrame(DetectorIoFrameSource(), profiles=None)
    for first, extra, original, source in ((0, (), .3, FIELD), (1, ((path, 2),), .15, "all summed frame headers"),
                                           (0, ((path, 1),), None, None)):
        analysis = analyze(AnalysisRequest(path, frame_index=first, incidence_deg=.075, summed_frames=extra,
                                           with_map=False, with_record=True))
        record = analysis_metadata(analysis, with_reproduction=False)
        assert record["geometry_resolution"]["nominal_incidence_deg"] == .075
        assert record["header_incidence_deg"] == original
        assert record["header_incidence_source"] == source
        assert header_values(analysis.metadata).get("incidence_source") == source
        assert record["header_incidence_status"] == "unverified"  # no calibrated geometry here


def test_auto_report_and_standalone_peak_tables_keep_angle_provenance(tmp_path, monkeypatch):
    from tests.test_assistant_pipeline import setup, StandardPipeline, PipelineOptions

    catalog, bench, _ = setup(tmp_path, frames=1)
    original = bench.status

    def status():
        data = original()
        data["header"] = dict(data.get("header") or {}, incidence_deg=.315, incidence_source=FIELD)
        if data.get("geometry"):
            data["geometry"]["incidence_deg"] = .225
        return data

    monkeypatch.setattr(bench, "status", status)
    report = StandardPipeline(catalog, PipelineOptions(energy_kev=12.4, incidence_deg=.225)).run()
    assert report["ok"] and report["geometry"]["incidence_deg"] == pytest.approx(.225)
    assert report["header_incidence_deg"] == .315
    assert report["header_incidence_source"] == FIELD
    assert report["header_incidence_status"] == "conflict"
    assert check_angle(report)
    from src.gimap.features.assistant.presentation.guided_inputs import reference_angle
    preview = reference_angle({"header": status()["header"], "incidence_override": .225}, "", None, before_run=True)
    assert "0.315" in preview and "0.225" in preview
    assert "0.315" in applied_inputs(report) and "0.225" in applied_inputs(report)
    full = peak_table_csv(report)
    assert '# header_incidence_deg: 0.315' in full and FIELD in full
    assert "header_incidence=conflict" in full
    copy = peak_copy_csv(report, review_angle=False)
    assert "header_incidence=conflict" in copy and "review_angle=true" in copy
    assert FIELD not in copy and "0.315" not in copy.split("q (A^-1)")[0]
    assert [s for s in full.splitlines() if not s.startswith("#")][1].startswith(str(report["peaks"][0]["q"]))


@pytest.mark.parametrize("original, used, expected", [
    (.3, .3, "within_tolerance"), (.3, .30000000001, "within_tolerance"), (.3, .075, "conflict"),
    (.3, 0, "unverified"), (None, .075, "unverified"), ("private_label", .075, "unverified"),
    (True, 1, "unverified"), (float("nan"), .1, "unverified"), (91., .1, "unverified")])
def test_legacy_and_limited_csv_do_not_invent_or_leak_header_evidence(original, used, expected):
    report = {"geometry": {"incidence_deg": used}, "tables": {"status": {"header": {
        "incidence_deg": original, "incidence_source": "private_label"}}}}
    text = peak_copy_csv(report, review_angle=False)
    assert "header_incidence=" + expected in text and "private_label" not in text
    assert ("review_angle=true" in text) == (expected == "conflict")


def test_regular_table_preserves_numeric_frame_estimate_without_an_analysis_record():
    report = dict(geometry={"incidence_deg": .075}, header_incidence_deg=.3,
                  incidence_measurement={"deg": .501, "error_deg": .012, "reference_deg": .075,
                                         "decision": "user_override"})
    line = next(s for s in peak_table_csv(report).splitlines() if s.startswith("# incidence_measurement:"))
    assert json.loads(line.partition(":")[2]) == report["incidence_measurement"]



def test_reopen_and_batch_keep_the_acquisition_angle(tmp_path):
    import h5py
    from tests.test_guided_novice import (
        AnalyzePage, AppContext, InMemoryInstrumentProfileRepository, InMemorySessionRepository,
        InMemorySettingsRepository, InMemoryUserPreferencesRepository, _app, create_analyze_view_model,
        create_guided_analysis, _attach, POOR_AGBH)
    from tests.test_assistant_calibration import giwaxs_frame
    from src.gimap.features.analyze.application import (
        AnalysisRequest, AnalyzeFrame, BatchChoices, ExportAnalysis, FrameJob, FrameTools, analysis_metadata,
        run_frame_job)
    from src.gimap.features.analyze.infrastructure.adapters import CsvCurveWriter, DetectorIoFrameSource

    _app()
    image = tmp_path / "angles.nxs"
    with h5py.File(image, "w") as handle:
        handle.create_dataset("/entry/data/data", data=giwaxs_frame())
        handle.create_dataset(FIELD, data=.3).attrs["units"] = "deg"
    (tmp_path / "setup.poni").write_text(POOR_AGBH, encoding="utf-8")

    def verify(record, used, state):
        assert record["header_incidence_deg"] == .3
        assert record["header_incidence_source"] == FIELD
        assert record["header_incidence_status"] == state
        assert record["geometry"]["incidence_deg"] == used

    saved = None
    for _ in range(2):
        context = AppContext(settings=InMemorySettingsRepository(), session=InMemorySessionRepository(),
                             preferences=InMemoryUserPreferencesRepository(),
                             instrument_profiles=InMemoryInstrumentProfileRepository([]))
        page = AnalyzePage(create_analyze_view_model(context))
        guided = create_guided_analysis(context, automation=page.automation, parent=page)
        _attach(page, guided)
        try:
            if saved is None:
                page.set_mode_choice("giwaxs")
                page.add_paths([image])
                assert page.tasks.wait(30)
                page.incidence_spin.setValue(.075)
                page.commit_pending_incidence()
                assert page.tasks.wait(30)
                page.incidence_lock_check.setChecked(True)
                assert page.tasks.wait(30)
                saved = json.loads(json.dumps(page.project_state()))
            else:
                page.apply_project_state(saved)
                assert page.tasks.wait(30)
            assert page.view_model.state.incidence_locked
            verify(analysis_metadata(page.view_model.state.analysis), .075, "conflict")
        finally:
            page.dispose()
            page.close()
    tools = FrameTools(AnalyzeFrame(DetectorIoFrameSource(), InMemoryInstrumentProfileRepository([])),
                       ExportAnalysis(CsvCurveWriter()))
    for index, value in enumerate((.075, .3, None)):
        dest = tmp_path / str(index)
        dest.mkdir()
        job = FrameJob(index=0, request=AnalysisRequest(image, mode="giwaxs", incidence_deg=value),
                       choices=BatchChoices(per_frame=True, tables=True), destination=dest, live_key="radial")
        outcome = run_frame_job(tools, job)
        for record in (outcome.metadata, json.loads(next(dest.rglob("*analysis.json")).read_text(encoding="utf-8"))):
            verify(record, value or .3, "conflict" if index == 0 else "within_tolerance")


def test_an_angle_of_the_file_name_is_named_as_such_and_not_as_the_header():
    from src.gimap.app.presentation.i18n import apply_language
    from src.gimap.features.assistant.presentation.guided_inputs import reference_angle

    apply_language("en")
    named = {"incidence_deg": 0.06, "incidence_source": "file name film_ai0.06_00001.tif: ai0.06"}
    assert reference_angle({"header": named}, "", None) == "αi reference 0.06° · File name"
    assert reference_angle({"header": {"incidence_deg": 0.06, "incidence_source": "EDF header"}}, "", None) == (
        "αi reference 0.06° · Image header")
    assert reference_angle({"header": named, "incidence_override": 0.2}, "", None) == (
        "αi reference 0.2° · Entered · The file name says 0.06°. Check the log.")
