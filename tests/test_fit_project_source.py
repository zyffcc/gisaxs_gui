"""The single curve is checked even when an interruption precedes the first fit."""

import hashlib
import json

import numpy as np
import pytest

from tests.test_fit_page import _curve_file, _page, _sphere, _wait


def test_pre_fit_state_uses_loaded_bytes_and_drops_old_point_selection_on_change(tmp_path):
    page, again = _page(), _page()
    try:
        path = _curve_file(tmp_path)
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        assert page.open_curve(path)
        page.set_model(_sphere(6.125))
        page.set_range((.2, 1.5))
        page.session.excluded.add(.3)
        data = np.loadtxt(path)
        data[:, 1] *= 1.5
        np.savetxt(path, data)
        state = json.loads(json.dumps(page.project_state()))
        assert state["results"] is None and state["curve"]["sha256"] == before
        notes = again.apply_project_state(state)
        assert any("changed" in note and "range" in note for note in notes)
        assert "File changed" in again.curve_info.text()
        assert "q 1 · I 2 · σ 3" in again.curve_info.text()
        assert again.step_rail.state("curve") == again.step_rail.state("fit") == "warn"
        assert again.step_rail.detail("fit") == "Check the curve first"
        assert again.session.q_range is None and not again.session.excluded
        assert again.session.model.get((0, "R")).value == pytest.approx(6.125)
        assert again.session.result is None
        np.testing.assert_allclose(again.session.all_points().intensity, data[:, 1])
        new = again.project_state()
        assert new["curve"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest() != before
        assert not again.apply_project_state(new)
        assert "File matches" in again.curve_info.text()
        assert again.step_rail.state("curve") == "ok"
        assert again.open_curve(path)
        assert "File matches" not in again.curve_info.text()
    finally:
        page.dispose()
        again.dispose()


def test_unverified_legacy_curve_opens_quietly_and_is_not_called_a_match(tmp_path):
    """An older project has no SHA-256 of its curve: it opens as before (no note, the rail stays green), and the
    card does not claim a match it cannot know. Saving it again records the SHA-256."""
    page = _page()
    try:
        path = _curve_file(tmp_path)
        assert page.open_curve(path)
        page.set_range((.2, 1.5))
        page.session.excluded.add(.3)
        state = page.project_state()
        state["curve"].pop("sha256", None)
        assert page.apply_project_state(state) == []
        text = page.curve_info.text()
        assert "File matches" not in text and "File changed" not in text and "⚠" not in text.splitlines()[0]
        assert page.step_rail.state("curve") == "ok"
        assert page.session.q_range == (.2, 1.5) and page.session.excluded == {.3}
        assert page.project_state()["curve"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    finally:
        page.dispose()


def test_a_new_fit_on_the_changed_file_clears_the_file_warning(tmp_path):
    page, again = _page(), _page()
    try:
        path = _curve_file(tmp_path)
        assert page.open_curve(path)
        page.set_model(_sphere(6.125))
        state = json.loads(json.dumps(page.project_state()))
        data = np.loadtxt(path)
        data[:, 1] *= 1.5
        np.savetxt(path, data)
        notes = again.apply_project_state(state)
        assert len(notes) == 1 and "changed" in notes[0]  # said once
        assert again.step_rail.state("curve") == "warn"
        again.set_method("local")
        again.run_fit()
        _wait(again)
        assert again.session.result_is_current()
        assert again.step_rail.state("curve") == "ok" and "File changed" not in again.curve_info.text()
    finally:
        page.dispose()
        again.dispose()


def test_new_header_overrides_saved_unit_and_reordered_uncertainty_is_not_intensity(tmp_path):
    page, again = _page(), _page()
    try:
        path = _curve_file(tmp_path)
        assert page.open_curve(path)
        state = page.project_state()
        q, intensity, sigma = np.loadtxt(path, unpack=True)
        np.savetxt(path, np.column_stack([q * 10, sigma, intensity]), header="q (nm^-1) sigma I")
        notes = again.apply_project_state(state)
        assert any("changed" in note for note in notes)
        points = again.session.all_points()
        np.testing.assert_allclose(points.q, q * 10)
        np.testing.assert_allclose(points.intensity, intensity)
        np.testing.assert_allclose(points.sigma, sigma)
        assert "q 1 · I 3 · σ 2" in again.curve_info.text()
    finally:
        page.dispose()
        again.dispose()
