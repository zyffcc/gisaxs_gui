"""The in-plane length of a GISAXS cut whose maximum has no partner at the next reflections of hexagonal order or of
lamellae (invented one-sided cuts with Poisson noise): the row says that the cut does not tell the arrangement, and
which of those positions a gap of the cut or its end hides. A cut that names a structure, or has a maximum at 2 q*,
says nothing of it."""
from __future__ import annotations

import numpy as np
import pytest

Q1 = 0.02


def _cut(peaks, *, gap=None, end: float = 0.05, seed: int = 0):
    q = np.arange(0.002, end, 0.0003)
    true = 4000 * np.exp(-q / 0.006) + 30
    for centre, height in peaks:
        true = true + height / (1 + ((q - centre) / 0.0006) ** 2)
    counts = np.random.default_rng(seed).poisson(true * 5).astype(float) / 5  # (a mean of 5 pixels per bin)
    pixels = np.full(q.size, 5.0)
    if gap is not None:
        pixels[(q > gap[0]) & (q < gap[1])] = 0  # a module gap: no pixels there
    return q, counts, np.sqrt(np.maximum(counts, 0.2) / 5), pixels


def _notes(*args, **kwargs) -> list[str]:
    from src.gimap.features.analyze.application.gisaxs_model_free import _in_plane_row
    from src.gimap.shared.cut_spacing import cut_spacing

    found = cut_spacing(*_cut(*args, **kwargs), side="positive")
    return [template.format(**values) for template, values in _in_plane_row(found).notes]


@pytest.mark.parametrize("seed", [0, 1])
def test_a_lone_maximum_says_which_positions_the_gap_and_the_end_hide(seed: int) -> None:
    from src.gimap.features.analyze.application.gisaxs_model_free import LONE_NOTE

    notes = _notes([(Q1, 2000)], gap=(0.038, 0.0425), seed=seed)
    assert notes[0] == LONE_NOTE
    assert any(note.startswith("a gap of the cut, from 0.038") and "hides 2 × q*" in note for note in notes)
    assert "the cut ends at 0.05 Å⁻¹, below √7, 3 × q*" in notes  # √3 × q* = 0.035 lies inside: not named
    assert not any("√3" in note for note in notes[1:])


def test_a_form_factor_lobe_far_out_does_not_count_as_a_lattice_reflection() -> None:
    from src.gimap.features.analyze.application.gisaxs_model_free import LONE_NOTE

    notes = _notes([(Q1, 2000), (4.3 * Q1, 60)], end=0.1)
    assert notes == [LONE_NOTE]  # (nothing hidden: no gap, every position measured)


def test_a_named_structure_or_a_second_order_leaves_the_note_out() -> None:
    from src.gimap.features.analyze.application.gisaxs_model_free import LONE_NOTE

    hexagonal = _notes([(Q1, 2000), (3 ** 0.5 * Q1, 300), (2 * Q1, 200)])
    assert LONE_NOTE not in hexagonal
    assert LONE_NOTE not in _notes([(Q1, 2000), (2 * Q1, 300)])  # two maxima: no structure named, but 2 q* is seen


def test_the_notes_speak_chinese() -> None:
    from src.gimap.app.presentation.i18n.zh_model_free import MODEL_FREE_ZH
    from src.gimap.features.analyze.application.gisaxs_model_free import LONE_END_NOTE, LONE_GAP_NOTE, LONE_NOTE

    for template in (LONE_NOTE, LONE_GAP_NOTE, LONE_END_NOTE):
        assert MODEL_FREE_ZH[template] != template and "q*" in MODEL_FREE_ZH[template]
