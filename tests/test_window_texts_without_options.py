"""The window shows a run's advice without the command-line options it also names for ``tools/gimap_agent.py``:
a materials scientist working in the window has its controls, which the same sentence names."""

from __future__ import annotations

import re

import pytest

from src.gimap.app.presentation.i18n import apply_language
from src.gimap.app.presentation.i18n.zh import ZH
from src.gimap.features.assistant.application.pipeline import SWITCHED
from src.gimap.features.assistant.application.pipeline_roll import UNCORROBORATED_HINT
from src.gimap.features.assistant.presentation.guided_words import without_options, words

OPTION = re.compile(r"--[a-z]")


def test_no_translated_advice_keeps_an_option() -> None:
    texts = [text for pair in ZH.items() for text in pair if OPTION.search(text)]
    assert texts  # the run's advice names its options
    for text in texts:
        assert not OPTION.search(without_options(text)), text


def test_an_option_with_a_technique_goes_with_its_value() -> None:
    assert without_options(SWITCHED).endswith("(choose GISAXS in Analyze, for the GISAXS one)")


@pytest.mark.parametrize("language", ["en", "zh"])
def test_the_incidence_advice_names_the_controls_only(language) -> None:
    apply_language(language)
    try:
        shown = words(UNCORROBORATED_HINT.format(rounded="0.50", option="0.501", reference="0.075"))
    finally:
        apply_language("en")
    assert "--" not in shown
    if language == "en":  # the full stop after the option's value stays
        assert "Review αi ▸ Use frame αi. If 0.075° holds, select Keep entered αi." in shown
    assert ("Review αi ▸ Use frame αi" in shown and "Keep entered αi" in shown) if language == "en" else (
        "核对 αi" in shown and "保留输入的 αi" in shown)
