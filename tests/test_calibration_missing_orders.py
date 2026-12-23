"""An AgBH solution at half the distance pairs every other predicted order with the rings of the image: it is not
rated High, says that the orders between are missing, and the solution at the true distance keeps High."""

from src.gimap.features.calibration.domain.candidate_ranker import (MISSING_ORDERS, rank_candidates, score_candidate,
                                                                    short_of_high)
from src.gimap.features.calibration.domain.models import CalibrationCandidate, MatchedRing


def _candidate(distance, indices):
    rings = [MatchedRing(index, 0.1 * (index + 1), 100.0 * (n + 1), 100.0 * (n + 1), 0.0, 1.0, 0.06)
             for n, index in enumerate(indices)]
    item = CalibrationCandidate("agbh", 180, 264, distance, matched_ring_count=len(rings), rms_residual_px=0.3,
                                distance_consistency=0.001, azimuthal_coverage=0.9, matched_rings=rings)
    item.center_support, item.valid_data_fraction, item.order_completeness = 0.95, 0.9, 1.0
    return item


def test_a_half_distance_alias_is_low_and_says_why():
    alias = score_candidate(_candidate(816.0, (1, 3, 5, 7, 9)))
    assert alias.confidence == "Low" and MISSING_ORDERS in alias.warnings
    assert any("of the AgBH orders expected" in template for template, _values in short_of_high(alias))
    true = score_candidate(_candidate(1633.0, (0, 1, 2, 3, 4)))
    assert true.confidence == "High" and MISSING_ORDERS not in true.warnings
    assert rank_candidates([alias, true])[0].distance_mm == 1633.0
    one_hidden = score_candidate(_candidate(1633.0, (0, 1, 3, 4, 5)))  # (one order on a detector gap)
    assert one_hidden.confidence == "High"
    sparse = score_candidate(_candidate(1633.0, (0, 1, 2, 5, 6)))  # (two orders of seven missing)
    assert sparse.confidence == "Medium" and MISSING_ORDERS in sparse.warnings
