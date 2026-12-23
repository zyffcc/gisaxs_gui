"""Radial sampling of I(χ) is a correction like the others: on by default, kept in a settings file, part of the
Undo history of the intensity corrections, and off it leaves each bin the plain mean of its pixels."""
from __future__ import annotations

from src.gimap.features.analyze.application.settings_file import (AnalyzeSettings, settings_from_record,
                                                                   settings_record)
from src.gimap.features.analyze.domain.corrections import Corrections


def test_it_is_on_by_default_and_kept_in_a_settings_file() -> None:
    assert Corrections().orientation_radial_sampling is True
    record = settings_record(AnalyzeSettings(corrections=Corrections(orientation_radial_sampling=False)))
    assert record["corrections"]["orientation_radial_sampling"] is False
    assert settings_from_record(record).corrections.orientation_radial_sampling is False
    del record["corrections"]["orientation_radial_sampling"]  # (a file written before: on)
    assert settings_from_record(record).corrections.orientation_radial_sampling is True


def test_the_undo_history_names_it_with_the_intensity_corrections() -> None:
    from src.gimap.features.analyze.presentation import setup_history

    groups = [group for group in vars(setup_history).values() if isinstance(group, tuple)]
    assert any(isinstance(entry, tuple) and len(entry) == 2 and "orientation_radial_sampling" in entry[0]
               and entry[1] == "intensity corrections" for group in groups for entry in group)
