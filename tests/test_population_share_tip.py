"""With more than one population, a radius row gives its population's share of the intensity, and its tooltip says
why the shares do not add up to 100 %: the rest is the background, the beam tail and the diffuse scattering. One
population: no share, no such tooltip. Invented facts."""

from __future__ import annotations

from src.gimap.app.presentation.i18n import translate
from src.gimap.features.assistant.presentation.guided_glance import SHARE_TIP, _radius


def _fact(share: float) -> dict:
    return {"name": "sphere", "number": 1, "index": 0, "share": share,  # (as guided_glance's facts give them)
            "absent": False, "competing": "", "undetermined": False,
            "biased": False, "within": 0.23, "span": "", "interval": "", "shape_open": False, "unconverged": "",
            "others": [], "radius": "4.50"}


def test_the_share_of_a_population_says_what_the_rest_of_the_intensity_is() -> None:
    row = _radius(_fact(0.62), count=2)
    assert "62 % of the intensity" in row.value and SHARE_TIP in row.tip
    alone = _radius(_fact(0.62), count=1)
    assert "of the intensity" not in alone.value and SHARE_TIP not in alone.tip
    assert translate(SHARE_TIP, "zh") != SHARE_TIP
