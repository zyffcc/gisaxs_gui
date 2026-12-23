"""Fit up to χ below 90°: the crystal-orientation fit is repeated 5° either side on the same peaks, and the Pole
Figure panel says whether the orientation holds there (the same planes, determined) or only at this cutoff; the
crystal Hermans f of populations about different planes is named as of each population's own plane."""

from types import SimpleNamespace

from src.gimap.features.analyze.application import crystal_orientation as module
from src.gimap.features.analyze.presentation import crystal_orientation_panel as panel


def _fake_fits(monkeypatch, verdicts):
    """``verdicts``: cutoff → (determined, axes) of the one invented phase."""
    calls = []

    def fit(analysis, specs, *, chi_max=90.0, frame_source=None, check_cancel=None, assignment=None, **_):
        calls.append((chi_max, assignment))
        determined, axes = verdicts[chi_max]
        return [{"phase": "Invented", "determined": determined, "axes": axes}]

    monkeypatch.setattr(module, "frame_crystal_orientation", fit)
    monkeypatch.setattr(module, "_assign", lambda analysis, specs: {"assignments": []})
    return calls


def test_a_cutoff_below_90_is_checked_five_degrees_either_side(monkeypatch):
    spec = SimpleNamespace(visible=True, name="Invented")
    calls = _fake_fits(monkeypatch, {70.0: (True, [[1, 0, 0], [1, 1, 1]]), 65.0: (False, [[1, 0, 0]]),
                                     75.0: (True, [[1, 0, 0]])})
    record, = module.checked_crystal_orientation(None, [spec], chi_max=70.0)
    assert [chi for chi, _ in calls] == [70.0, 65.0, 75.0] and calls[1][1] is calls[2][1]  # (one assignment)
    assert record["cutoff_holds"] is False and [item["same_axes"] for item in record["cutoff_check"]] == [False, False]
    assert record["determined"] is False and record["determined_at_cutoff"] and module.CUTOFF_ONLY in record["reasons"]
    assert panel._cutoff_line(record) == ("With Fit up to χ 65° the orientation is not determined: the planes and "
                                          "widths below rest on where the cut is made.")
    calls = _fake_fits(monkeypatch, {88.0: (True, [[1, 0, 0]]), 83.0: (True, [[1, 0, 0]]), 90.0: (True, [[1, 0, 0]])})
    record, = module.checked_crystal_orientation(None, [spec], chi_max=88.0)
    assert record["cutoff_holds"] and panel._cutoff_line(record) == (
        "Holds with Fit up to χ 83 / 90°: the same planes, determined.")
    calls = _fake_fits(monkeypatch, {4.0: (True, [[1, 0, 0]]), 9.0: (True, [[1, 0, 0]])})
    record, = module.checked_crystal_orientation(None, [spec], chi_max=4.0)
    assert [chi for chi, _ in calls] == [4.0, 9.0]  # (no cutoff at 0° or below)
    calls = _fake_fits(monkeypatch, {90.0: (True, [[1, 0, 0]])})
    record, = module.checked_crystal_orientation(None, [spec], chi_max=90.0)
    assert len(calls) == 1 and "cutoff_check" not in record and panel._cutoff_line(record) == ""


def test_the_crystal_hermans_f_of_two_planes_is_of_each_populations_own_plane():
    one = {"populations": [{"axis": [1, 0, 0]}, {"axis": [1, 0, 0]}]}
    two = {"populations": [{"axis": [1, 0, 0]}, {"axis": [1, 1, 1]}]}
    assert panel._crystal_plane(one) == "(1 0 0)" and panel._crystal_plane(two) == panel.OWN_AXES


def test_the_methods_paragraph_says_the_cutoff_was_checked():
    from src.gimap.shared.orientation_methods import CUTOFF_CHECKED, orientation_methods_text

    phase = {"phase": "Invented", "ok": True, "determined": True, "fitted_up_to_chi_deg": 70.0,
             "cutoff_check": [{"chi_max_deg": 65.0}, {"chi_max_deg": 75.0}], "rings": [{"q": 1.8}]}
    text = orientation_methods_text([phase])
    assert CUTOFF_CHECKED.split("{")[0] in text and "65 and 75°" in text
    from src.gimap.app.presentation.i18n import translate

    zh = orientation_methods_text([phase], lambda text: translate(text, "zh") or text)
    assert "拟合又在 |χ| 上限为 65 和 75° 时各重复一次" in zh
