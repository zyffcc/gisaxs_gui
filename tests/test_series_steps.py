"""The largest step of a series: sudden only when it stands out from the noise, from the usual step and from the
series' overall change (Physics and Methods (11.53a)–(11.53c)); and how Compare says it, in its table, summary, files."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.gimap.shared.series_stages import largest_step

RNG = np.random.default_rng(3)


def _step_of(scores, rows=None):
    scores = np.asarray(scores, dtype=float)
    rows = np.arange(len(scores)) if rows is None else np.asarray(rows)
    return largest_step(scores, rows, start=scores[:10].mean(axis=0), end=scores[-10:].mean(axis=0))


def _noise(n, k=3, sigma=0.03):
    return sigma * RNG.normal(size=(n, k))


def test_a_jump_is_sudden_and_names_its_two_frames():
    scores = _noise(40)
    scores[25:, 0] += 1.0  # frame 26 differs from frame 25
    step = _step_of(scores)
    assert step.sudden and (step.before, step.after) == (24, 25) and step.percent > 80


def test_a_jump_along_the_second_main_change_is_found_too():
    scores = _noise(40)
    scores[:, 0] += np.linspace(0, 1.0, 40)  # a steady drift along the first …
    scores[18:, 1] += 0.8  # … and a jump along the second
    step = _step_of(scores)
    assert step.sudden and step.after == 18


@pytest.mark.parametrize("pace", [0.3, 3.0])
def test_a_steady_drift_slow_or_fast_is_gradual(pace):
    scores = _noise(40)
    scores[:, 0] += np.linspace(0, pace, 40)
    step = _step_of(scores)
    assert step is not None and not step.sudden  # (with noise, the largest step of a slow drift can be most of it)


def test_noise_alone_has_no_sudden_step():
    assert not _step_of(_noise(200)).sudden


def test_a_series_that_comes_back_is_measured_against_its_excursion():
    scores = _noise(40)
    scores[15:30, 0] += 1.0  # away at frame 16 and back at frame 31: start and end alike
    step = _step_of(scores)
    assert step.sudden and step.after in (15, 30) and step.percent > 80


def test_frames_left_out_between_the_two_are_kept_in_the_rows():
    scores = _noise(40)
    scores[25:, 0] += 1.0
    rows = np.array([row for row in range(41) if row != 25])  # row 25 was odd: the kept rows skip it
    step = _step_of(scores, rows)
    assert (step.before, step.after) == (24, 26)


def test_too_few_frames_or_no_change_gives_nothing():
    assert _step_of(_noise(5)) is None
    assert _step_of(np.zeros((20, 2))) is None


def test_compare_says_which_series_jumped_and_which_drifted(tmp_path):
    from src.gimap.features.compare.application import SeriesData
    from src.gimap.features.compare.bootstrap import create_compare_service
    from src.gimap.features.compare.domain import compare

    q = np.linspace(0.2, 3.0, 300)
    peak = np.exp(-0.5 * ((q - 1.0) / 0.05) ** 2)
    frames = np.arange(40)[:, None]
    base = np.log10(40.0 * q ** -2)[None, :]
    jump = base + 0.8 * (frames >= 25) * peak  # frame 26 has the peak
    drift = base + 0.8 * frames / 39 * peak
    noisy = lambda log, seed: 10 ** log * (1 + 0.01 * np.random.default_rng(seed).normal(size=log.shape))  # noqa: E731
    series = [SeriesData(name, q, noisy(log, seed), tuple(f"{name}_{i + 1:05d}" for i in range(40)))
              for name, log, seed in (("A", jump, 1), ("B", drift, 2))]
    comparison = compare(series)
    a, b = (result.step for result in comparison.results)
    assert a.sudden and (a.before + 1, a.after + 1) == (25, 26)
    assert not b.sudden
    service = create_compare_service()
    table = service.export_series_table(series, comparison, tmp_path / "series.csv")
    text = table.read_text(encoding="utf-8")
    assert "largest_step_from,largest_step_to,largest_step_percent,sudden" in text and "A_00025,A_00026," in text
    record = json.loads(table.with_suffix(".json").read_text(encoding="utf-8"))
    assert record["series"][0]["largest_step"]["sudden"] is True
    assert record["series"][0]["largest_step"]["to"] == "A_00026"
    assert record["series"][1]["largest_step"]["sudden"] is False
    assert record["series"][0]["largest_step"]["main_components"] == comparison.results[0].scores.shape[1]
    assert record["series"][0]["largest_step"]["main_components"] == comparison.results[0].scores.shape[1]


def test_the_page_says_it_and_saves_everything_in_one_folder(tmp_path, monkeypatch):
    from src.gimap.features.compare.presentation import page as page_module
    from tests.test_compare import _close, _idle, _process, _shown_page, _wait

    toasts = []
    monkeypatch.setattr(page_module, "show_toast", lambda parent, text, **kw: toasts.append((text, kw)))
    q = np.linspace(0.2, 3.0, 300)
    peak = np.exp(-0.5 * ((q - 1.0) / 0.05) ** 2)
    frames = np.arange(40)[:, None]
    base = np.log10(40.0 * q ** -2)[None, :]
    other = np.exp(-0.5 * ((q - 2.0) / 0.05) ** 2)
    maps = {"A": base + 0.8 * (frames >= 25) * peak, "B": base + 0.8 * frames / 39 * other}  # two main changes
    page = _shown_page()
    try:
        for index, (name, log) in enumerate(maps.items()):
            image = 10 ** log * (1 + 0.01 * np.random.default_rng(index).normal(size=log.shape))
            page.add_map(SimpleNamespace(x=q, image=image, labels=tuple(f"f{i}" for i in range(40)), x_label="q (Å⁻¹)"),
                         name)
            _wait(page, lambda: _idle(page) and page.comparison is not None and len(page.comparison.results) == index + 1)
        summary = page._summary()
        assert "A changed suddenly between frames 25 and 26:" in summary
        assert "B: no sudden step." in summary
        assert "How much each series changed from its start to its end state (curves about x % apart):" in summary
        assert page.component_combo.itemText(0).startswith("Main change 1 (")
        shown = page.component_combo.currentIndex()
        count = len(toasts)
        folder = page.save_all(tmp_path)
        _process()
        assert folder == tmp_path / "compare" and page.component_combo.currentIndex() == shown
        names = sorted(path.name for path in folder.iterdir())
        assert names == ["README.txt", "compare_change_main1.png", "compare_change_main2.png", "compare_end_states.png",
                         "compare_frames.csv", "compare_frames.json", "compare_paths.png", "compare_series.csv",
                         "compare_series.json"]
        assert len(toasts) == count + 1 and toasts[-1][0] == "Saved 9 files to compare."
        readme = (folder / "README.txt").read_text(encoding="utf-8")
        assert "compare_change_main2.png" in readme and "Method:" in readme
        assert page.save_all(tmp_path) == tmp_path / "compare_2"  # nothing written before is replaced
    finally:
        _close(page)
