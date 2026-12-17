"""On a tilted detector a ring is seen at other distances around it, so a pixel's solid angle changes along the ring:
ring orientation divides that change out, as for a detector perpendicular to the beam, and says so."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

from src.gimap.features.analyze.domain import GiwaxsSettings, intensity_factor, reduce_giwaxs
from src.gimap.features.analyze.domain.corrections import Corrections
from src.gimap.shared.geometry import DetectorGeometry, grazing_q_map
from src.gimap.shared.geometry.q_mapping import geometry_rays

SHAPE = (400, 600)
WINDOW = (2.3, 2.6)  # Å⁻¹ at 1 Å: 2θ ≈ 21–24°


def _geometry(rot1_deg=5.0, rot2_deg=3.0) -> DetectorGeometry:
    return DetectorGeometry(172e-6, 172e-6, 0.1, 300.0, 380.0, 1.0, 0.2,
                            rot1_rad=math.radians(rot1_deg), rot2_rad=math.radians(rot2_deg))


def _tilt_factor(geometry) -> np.ndarray:
    """A pixel's solid angle over that of a detector perpendicular to the beam at the same 2θ (Physics and Methods
    7.7): L/|t|³ over cos³2θ/D², L = D cos τ the perpendicular distance, so cos τ (D/along)³."""
    along, _, _ = geometry_rays(geometry, (0, SHAPE[0]), (0, SHAPE[1]))
    return math.cos(geometry.rot1_rad) * math.cos(geometry.rot2_rad) * (geometry.distance_m / along) ** 3


def _profile(geometry, image, corrections=Corrections(orientation_min_exit_deg=0.0)):
    reduction = reduce_giwaxs(image, np.ones(SHAPE, bool), geometry, GiwaxsSettings(chi_q_window=WINDOW),
                              with_map=False, corrections=corrections)
    return reduction.orientation_profiles[1.0]


def test_an_isotropic_ring_on_a_tilted_detector_stays_isotropic():
    geometry = _geometry()
    tilt = _tilt_factor(geometry)
    # What the tilted detector records of a ring that is the same in every direction.
    image = 100.0 * intensity_factor(SHAPE, geometry, polarization=0.99) * tilt
    curve = _profile(geometry, image)
    measured = curve.pixels > 0
    assert measured.sum() > 30 and curve.x[measured].max() > 80
    np.testing.assert_allclose(curve.intensity[measured], 100.0, rtol=1e-6)
    assert curve.region["tilt_solid_angle"] is True
    # Left in, the solid angle would make the ring stronger in some directions than in others.
    q = grazing_q_map(SHAPE, geometry).q
    ring = (q >= WINDOW[0]) & (q <= WINDOW[1])
    assert 1.05 < tilt[ring].max() / tilt[ring].min() < 1.5


def test_a_frame_divided_by_the_solid_angle_and_an_untilted_detector_need_nothing_more():
    geometry = _geometry()
    frame = 100.0 * intensity_factor(SHAPE, geometry, polarization=0.99)  # already divided by (D/|t|)³
    curve = _profile(geometry, frame, Corrections(solid_angle=True, orientation_min_exit_deg=0.0))
    assert curve.region["tilt_solid_angle"] is False
    flat = _geometry(0.0, 0.0)
    assert np.all(_tilt_factor(flat) == 1.0)
    curve = _profile(flat, 100.0 * intensity_factor(SHAPE, flat, polarization=0.99))
    assert curve.region["tilt_solid_angle"] is False
    np.testing.assert_allclose(curve.intensity[curve.pixels > 0], 100.0, rtol=1e-6)


def test_the_report_says_the_solid_angle_of_the_tilt_was_divided_out():
    from src.gimap.features.assistant.application.giwaxs_decisions import horizon_decision

    settings = {"min_exit_deg": 0.4, "exit_angle_source": "2 × αi", "polarization": 0.99,
                "polarization_source": "synchrotron", "tilt_solid_angle": True}
    decision = horizon_decision([SimpleNamespace(orientation_settings=settings)])["decision"]
    assert decision.endswith("Tilted detector: the change of a pixel's solid angle around the ring is divided out, "
                             "as for a detector perpendicular to the beam.")
