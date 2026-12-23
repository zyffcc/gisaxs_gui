"""Every correction of Analyze comes back from a settings file and a project as it was saved.

Settings files, projects and records write the corrections field by field (``settings_file.settings_record``). A new
field that is not written there would come back as its default when a project is reopened: a background scale that
was Auto, a film for absorption or a monitor would silently be gone. Here every field is set away from its default;
the test fails when ``Corrections`` gains a field that it does not set, so that the new field is written and read
too.
"""

from __future__ import annotations

import dataclasses
import json

from src.gimap.features.analyze.application import AnalyzeSettings
from src.gimap.features.analyze.application.settings_file import settings_from_record, settings_record
from src.gimap.features.analyze.domain import Corrections
from src.gimap.features.analyze.domain.corrections import CRITICAL_ENTERED, CRITICAL_SETTINGS, Normalisation
from src.gimap.features.analyze.domain.mask_edits import MaskShape

NORMALISATION = Normalisation(exposure="header", monitor="header", monitor_key="I0", transmission=0.8,
                              thickness_mm=1.5, absolute_factor=2e-3)
CHANGED = dict(
    dark_path="dark.tif", dark_frame=2, dark_scale=0.5, background_path="empty.tif", background_frame=1,
    background_scale=2.5, background_scale_auto=True, background_transmission=0.8, flat_field_path="flat.edf",
    minimum=1.0, maximum=1e6,
    gap_guard_px=2, mask_path="mask.tif",
    mask_shapes=(MaskShape("polygon", ((0, 0), (5, 0), (5, 5)), origin="beam_stop"),
                 MaskShape("rectangle", ((10, 10), (20, 20)), mode="include")),
    mirror_fill=True, bad_pixels=False, solid_angle=True, polarization=0.95, film_thickness_nm=300.0,
    attenuation_length_um=12.0, lorentz=True, normalisation=NORMALISATION, critical_angle_deg=0.12,
    critical_angle_source=CRITICAL_SETTINGS,
    lorentz_band_px=3.0, orientation_min_exit_deg=0.5, orientation_polarization=False,
    orientation_radial_sampling=False, background_dark_scale=0.7,
    background_already_dark_subtracted=True, flat_already_dark_subtracted=True, flat_field_floor=0.1,
    counts_per_adu=2.0, offset_adu=10.0, use_profile_response=False, error_model="poisson", pooled_scatter=False,
    poisson_variance="smoothed",
)
ALTERNATIVES = (dict(film_delta=1e-6, film_beta=1e-8, attenuation_length_um=None),
                dict(film_cif_path="film.cif", attenuation_length_um=None),
                dict(error_model="sigma", sigma_path="sigma.tif"))
"""The film's absorption from δ and β or from a CIF instead of an attenuation length; σ from a file of its own."""


def _round_trip(corrections: Corrections) -> Corrections:
    record = json.loads(json.dumps(settings_record(AnalyzeSettings(corrections=corrections))))
    return settings_from_record(record).corrections


def _differences(saved: Corrections, read: Corrections) -> list[str]:
    return [f"{field.name}: {getattr(saved, field.name)!r} came back as {getattr(read, field.name)!r}"
            for field in dataclasses.fields(Corrections) if getattr(saved, field.name) != getattr(read, field.name)]


def test_every_correction_is_set_away_from_its_default_here():
    names = {field.name for field in dataclasses.fields(Corrections)}
    covered = set(CHANGED) | {key for other in ALTERNATIVES for key in other}
    assert names <= covered, f"set these new fields in CHANGED and check them: {sorted(names - covered)}"
    default = Corrections()
    assert all(getattr(Corrections(**CHANGED), name) != getattr(default, name) for name in CHANGED)


def test_every_correction_comes_back_from_the_settings_record():
    for other in ({}, *ALTERNATIVES):
        saved = Corrections(**{**CHANGED, **other})
        lost = _differences(saved, _round_trip(saved))
        assert lost == []
    # An αc typed in Mask & Corrections and saved is, once read back, an αc read from a settings file.
    typed = Corrections(**{**CHANGED, "critical_angle_source": CRITICAL_ENTERED})
    assert _round_trip(typed).critical_angle_source == CRITICAL_SETTINGS
    assert _round_trip(Corrections()).critical_angle_source is None


def test_an_alpha_c_from_the_film_composition_names_it_in_the_record() -> None:
    from src.gimap.features.analyze.application.series_depth import composition_source, film_from_formula

    film = film_from_formula("PbI2", 6.16, 1.0)
    assert composition_source(film) == "computed from the composition PbI2 at 6.16 g/cm³"
