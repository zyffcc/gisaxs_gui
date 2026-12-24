"""Methods text: below the critical angle only the exit beam is refracted into the film's q_z."""

import copy

from src.gimap.shared.methods_text import methods_text
from tests.test_methods_text import GIWAXS


def _record(incidence: float) -> dict:
    record = copy.deepcopy(GIWAXS)
    record["geometry"]["incidence_deg"] = incidence
    return record


def test_below_the_critical_angle_methods_name_the_exit_beam_and_the_evanescent_depth() -> None:
    text = methods_text(_record(0.06))
    assert "for the refracted exit beam" in text
    assert "incident and exit beams" not in text
    # Λ = λ / (4π √(sin²αc − sin²αi)) with λ = 1 Å, αc 0.12°, αi 0.06°: 1 Å / (4π · 1.814e-3) ≈ 4.4 nm
    assert "(1/e intensity depth about 4.4 nm)" in text


def test_above_the_critical_angle_both_beams_are_refracted() -> None:
    text = methods_text(_record(0.15))
    assert "for the refracted incident and exit beams" in text
    assert "evanescent" not in text
