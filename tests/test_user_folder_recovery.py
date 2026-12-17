"""GIMaP starts whatever it finds in the user data folder: a file it cannot read is kept beside as
``<name>.damaged-<time>`` and the start goes on, a file of a newer GIMaP is neither read nor replaced, and a folder it
cannot write runs the session in memory. Each says so once at the start (``AppContext.startup_notes``)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from src.gimap.app.bootstrap import (FOLDER_READ_ONLY, PROFILES_NEWER, PROFILES_SET_ASIDE, PROFILES_UNREADABLE,
                                     SESSION_SET_ASIDE, SESSION_UNREADABLE, SETTINGS_NEWER, create_app_context)
from src.gimap.integrations.state.user_store import folder_writable, set_aside
from src.gimap.shared.geometry import DetectorGeometry, InstrumentProfile

CUT = '{"schema_version": 1, "profiles": [{"name": "P03", '  # a file cut off while it was written


def _context(folder: Path, **options):
    context = create_app_context(data_dir=folder, **options)
    context.jobs.shutdown()
    for runner in context.run_jobs:
        runner.shutdown()
    return context


def _profile(name: str = "Pilatus") -> InstrumentProfile:
    geometry = DetectorGeometry(pixel_size_x_m=172e-6, pixel_size_y_m=172e-6, distance_m=4.2, beam_center_x_px=737.5,
                                beam_center_y_px=1400.5, wavelength_angstrom=1.0332, incidence_deg=0.4)
    return InstrumentProfile(name=name, geometry=geometry, detector_name="PILATUS 2M", detector_shape=(1679, 1475),
                             source="calibration: AgBh", updated_at="2026-09-27T20:00:00+00:00")


def _kept(folder: Path, name: str) -> list[Path]:
    return sorted(folder.glob(f"{name}.damaged-*"))


@pytest.mark.parametrize("content", [CUT, json.dumps({"schema_version": 1, "profiles": [{"name": 3}]})])
def test_profiles_it_cannot_read_are_kept_aside_and_the_start_goes_on(tmp_path, content) -> None:
    (tmp_path / "instrument_profiles.json").write_text(content, encoding="utf-8")
    context = _context(tmp_path, restore_session=False)
    [kept] = _kept(tmp_path, "instrument_profiles.json")
    assert kept.read_text(encoding="utf-8") == content  # the bytes, for the user to repair
    assert context.startup_notes == [(PROFILES_SET_ASIDE, {"kept": kept.name})]
    assert context.instrument_profiles.load_all() == []
    context.instrument_profiles.save(_profile())  # a new profile is written to a new file
    assert [p.name for p in create_app_context(data_dir=tmp_path).instrument_profiles.load_all()] == ["Pilatus"]


def test_files_of_a_newer_gimap_are_neither_read_nor_replaced(tmp_path) -> None:
    newer_profiles = json.dumps({"schema_version": 99, "profiles": []})
    newer_settings = json.dumps({"schema_version": 99, "settings": {"beam": {"energy_kev": 99.0}}})
    (tmp_path / "instrument_profiles.json").write_text(newer_profiles, encoding="utf-8")
    (tmp_path / "settings.json").write_text(newer_settings, encoding="utf-8")
    context = _context(tmp_path, restore_session=False)
    assert context.startup_notes == [(SETTINGS_NEWER, {}), (PROFILES_NEWER, {})]
    assert context.settings.get("beam", "energy_kev") != 99.0  # the defaults
    context.settings.set("beam", "energy_kev", 12.0)
    context.settings.save()
    context.instrument_profiles.save(_profile())  # kept for this run only
    assert [p.name for p in context.instrument_profiles.load_all()] == ["Pilatus"]
    assert (tmp_path / "settings.json").read_text(encoding="utf-8") == newer_settings
    assert (tmp_path / "instrument_profiles.json").read_text(encoding="utf-8") == newer_profiles


@pytest.mark.parametrize("content", [CUT, "[1, 2]"])
def test_a_session_it_cannot_read_is_kept_aside_and_a_new_one_starts(tmp_path, content) -> None:
    (tmp_path / "session.json").write_text(content, encoding="utf-8")
    context = _context(tmp_path)
    [kept] = _kept(tmp_path, "session.json")
    assert kept.read_text(encoding="utf-8") == content
    assert context.startup_notes == [(SESSION_SET_ASIDE, {"kept": kept.name})]
    context.save_session()  # the new session replaces nothing the user could still want
    assert json.loads((tmp_path / "session.json").read_text(encoding="utf-8")) == context.project_state.snapshot()


NO_PERMISSION_BITS = pytest.mark.skipif(sys.platform.startswith("win") or (hasattr(os, "geteuid") and os.geteuid() == 0),
                                        reason="permission bits do not take a file or folder away here")


@NO_PERMISSION_BITS
def test_files_it_may_not_open_are_left_as_they_are(tmp_path) -> None:
    """No permission or a lock is not damage: such a file is never renamed (a virus scanner holds healthy files)."""
    profiles, session = tmp_path / "instrument_profiles.json", tmp_path / "session.json"
    profiles.write_text(json.dumps({"schema_version": 1, "profiles": []}), encoding="utf-8")
    session.write_text("{}", encoding="utf-8")
    for path in (profiles, session):
        path.chmod(0o000)
    try:
        context = _context(tmp_path)
        assert [template for template, _ in context.startup_notes] == [PROFILES_UNREADABLE, SESSION_UNREADABLE]
        assert not _kept(tmp_path, "instrument_profiles.json") and not _kept(tmp_path, "session.json")
        context.instrument_profiles.save(_profile())  # in memory: the file stays as it was
        assert profiles.stat().st_mode & 0o777 == 0
    finally:
        for path in (profiles, session):
            path.chmod(0o644)


@NO_PERMISSION_BITS
def test_a_folder_it_cannot_write_runs_the_session_in_memory(tmp_path) -> None:
    folder = tmp_path / "home"
    folder.mkdir()
    (folder / "session.json").write_text(CUT, encoding="utf-8")
    folder.chmod(0o555)
    try:
        assert not folder_writable(folder)
        context = _context(folder)
        assert context.read_only and context.startup_notes == [(FOLDER_READ_ONLY, {"folder": str(folder)})]
        context.settings.set("beam", "energy_kev", 12.0)
        assert context.settings.save() is not False
        context.instrument_profiles.save(_profile())
        context.save_session()
        assert sorted(p.name for p in folder.iterdir()) == ["session.json"]  # nothing written, nothing renamed
    finally:
        folder.chmod(0o755)


def test_set_aside_keeps_every_damaged_copy(tmp_path) -> None:
    path = tmp_path / "session.json"
    for text in ("{", "[", "{{"):
        path.write_text(text, encoding="utf-8")
        assert set_aside(path) is not None and not path.exists()
    assert sorted(p.read_text(encoding="utf-8") for p in _kept(tmp_path, "session.json")) == ["[", "{", "{{"]
    assert set_aside(tmp_path / "missing.json") is None
    assert folder_writable(tmp_path / "new" / "folder")  # made when missing


def test_damaged_fitting_parameters_are_kept_aside_at_the_first_save(tmp_path) -> None:
    from src.gimap.features.fitting.infrastructure.adapters.model_parameters_store import ModelParametersManager

    path = tmp_path / "model_parameters.json"
    path.write_text(CUT, encoding="utf-8")
    manager = ModelParametersManager(str(path))  # reads the file when it is made: defaults, the file as it was
    assert path.read_text(encoding="utf-8") == CUT and not _kept(tmp_path, "model_parameters.json")
    assert manager.save_parameters() is True
    [kept] = _kept(tmp_path, "model_parameters.json")
    assert kept.read_text(encoding="utf-8") == CUT
    assert ModelParametersManager(str(path)).load_parameters() is True  # the defaults, readable again


def test_fitting_parameters_saved_with_a_byte_order_mark_are_read(tmp_path) -> None:
    from src.gimap.features.fitting.infrastructure.adapters.model_parameters_store import ModelParametersManager

    path = tmp_path / "model_parameters.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"fitting": {"global": {"k": 1.5}}}).encode("utf-8"))
    manager = ModelParametersManager(str(path))
    assert manager.load_parameters() is True and manager.get_parameter("fitting", "global") == {"k": 1.5}
