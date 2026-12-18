"""Si, Au, corundum (Al₂O₃) and Cr₂O₃ are calibrants of Geometry Calibration: their lines follow from the cell and
the space group, the window fits them when they are chosen or named, and Auto Detect leaves them out (the 111 line of
Si lies 0.4 % from that of CeO₂, close enough for the wrong standard to fit and give a distance 0.4 % off). The
assistant recognises and fits them, and compares only the four standards Auto Detect compares."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.calibration.domain import engine as engine_module
from src.gimap.features.calibration.domain.engine import CalibrationEngine, CalibrationError
from src.gimap.features.calibration.domain.instrument_profile import calibrated_geometry
from src.gimap.features.calibration.domain.models import DetectorImage
from src.gimap.features.calibration.domain.standard_selection import detect_standard_keys
from src.gimap.features.calibration.domain.standards import AUTO_STANDARDS, STANDARDS
from src.gimap.shared.detector_io.radiation import energy_to_wavelength
from src.gimap.shared.geometry import DetectorGeometry, transmission_map


def _spacings(key: str) -> list[float]:
    return [2 * math.pi / q for q in STANDARDS[key].q_values_inv_angstrom]


def _cubic(a: float, *hkl: int) -> float:
    return a / math.sqrt(sum(index * index for index in hkl))


def _hexagonal(a: float, c: float, h: int, k: int, l: int) -> float:
    return 1 / math.sqrt(4 / 3 * (h * h + h * k + k * k) / a ** 2 + l * l / c ** 2)


def test_the_lines_follow_from_the_cell_and_the_space_group() -> None:
    si = _spacings("si")  # diamond: 200 and 222 are absent, 400 is not
    assert si[:5] == pytest.approx([_cubic(5.4312, *hkl) for hkl in ((1, 1, 1), (2, 2, 0), (3, 1, 1), (4, 0, 0), (3, 3, 1))])
    assert not any(abs(d - _cubic(5.4312, 2, 0, 0)) < 1e-4 or abs(d - _cubic(5.4312, 2, 2, 2)) < 1e-4 for d in si)
    au = _spacings("au")  # face-centred cubic: all odd or all even
    assert au[:5] == pytest.approx([_cubic(4.0782, *hkl) for hkl in ((1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1), (2, 2, 2))])
    corundum = _spacings("al2o3")  # R-3c: the powder lines of corundum, from 012 on
    first = ((0, 1, 2), (1, 0, 4), (1, 1, 0), (0, 0, 6), (1, 1, 3), (2, 0, 2), (0, 2, 4), (1, 1, 6))
    assert corundum[:8] == pytest.approx([_hexagonal(4.7570, 12.9877, *hkl) for hkl in first])
    assert corundum[0] == pytest.approx(3.4787, abs=1e-4) and len(corundum) == 20
    assert any(d == pytest.approx(_hexagonal(4.7570, 12.9877, 3, 0, 0)) for d in corundum)  # 300 is a strong line
    for absent in ((0, 0, 3), (1, 0, 1), (1, 0, 7)):  # the R centring and the c glide
        assert not any(d == pytest.approx(_hexagonal(4.7570, 12.9877, *absent), rel=1e-6) for d in corundum)
    assert _spacings("cr2o3")[0] == pytest.approx(_hexagonal(4.9590, 13.5959, 0, 1, 2))


def test_auto_detect_compares_only_the_standards_whose_lines_are_well_apart(monkeypatch) -> None:
    assert set(AUTO_STANDARDS) == {"agbh", "lab6", "ceo2", "lab6_ceo2"} and set(AUTO_STANDARDS) < set(STANDARDS)
    si, ceo2 = _spacings("si")[0], _spacings("ceo2")[0]
    assert abs(si - ceo2) / ceo2 < 0.005  # (why: the two 111 lines)
    tried = []

    def generate(peaks, standard, *_rest, **_options):
        tried.append(standard.key)
        return []

    monkeypatch.setattr(engine_module, "generate_distance_candidates", generate)
    data = _powder("si", 90.0)[0]
    with pytest.raises(CalibrationError):
        _calibrate(data, "auto")
    assert tried and set(tried) == set(AUTO_STANDARDS)


def _powder(key: str, distance_mm: float, lines: int = 6):
    energy, pixel, shape, centre = 12.0, 172e-6, (900, 900), (440.3, 461.7)
    geometry = DetectorGeometry(pixel, pixel, distance_mm * 1e-3, centre[0], centre[1], energy_to_wavelength(energy))
    q = transmission_map(shape, geometry).q
    data = np.zeros(shape, np.float32)
    for order, value in enumerate(STANDARDS[key].q_values_inv_angstrom[:lines]):
        data += 300.0 / (1 + 0.3 * order) * np.exp(-0.5 * ((q - value) / 0.0025) ** 2)
    data += np.random.default_rng(5).poisson(2.0, shape).astype(np.float32)
    return data, geometry


def _calibrate(data, standard: str):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "powder_synthetic.npy"
        path.write_bytes(b"synthetic standard")
        image = DetectorImage(data, np.zeros(data.shape, bool), path, pixel_size_x_m=172e-6, pixel_size_y_m=172e-6)
        return CalibrationEngine().calibrate(image, energy_kev=12.0, standard_key=standard, estimated_distance_mm=85,
                                             distance_range_mm=(50, 300), tilt="off")


@pytest.mark.parametrize("key", ["si", "al2o3"])
def test_a_chosen_calibrant_gives_the_distance_and_the_centre(key: str) -> None:
    data, truth = _powder(key, 90.0)
    result = _calibrate(data, key)
    best = result.selected_candidate
    assert best.standard_key == key and best.matched_ring_count >= 4
    geometry = calibrated_geometry(result)  # (the engine counts pixel centres from 0; the profile, corners)
    assert geometry.distance_m == pytest.approx(truth.distance_m, rel=1e-3)
    assert (geometry.beam_center_x_px, geometry.beam_center_y_px) == pytest.approx(
        (truth.beam_center_x_px, truth.beam_center_y_px), abs=0.1)


def test_a_name_that_is_also_a_sample_is_a_standard_only_beside_a_calibration_word() -> None:
    assert detect_standard_keys("raw/calib/Si_powder_001.tif") == ("si",)
    assert detect_standard_keys("film_on_Si_0p2deg.tif") == ()  # a substrate
    assert detect_standard_keys("Au_nanoparticles_001.cbf") == ()  # a sample
    assert detect_standard_keys("gold_std.cbf") == ("au",) and detect_standard_keys("Al2O3_calibrant.edf") == ("al2o3",)
    assert detect_standard_keys("NIST_SRM640d_12keV.tif") == ("si",) and detect_standard_keys("srm_676a.cbf") == ("al2o3",)
    assert detect_standard_keys("SiPowder_001.tif") == ("si",) and detect_standard_keys("Silicon_wafer.tif") == ()
    assert detect_standard_keys("CeO2_std.tif") == ("ceo2",)  # (as before)


def test_the_assistant_fits_them_and_compares_the_four() -> None:
    from src.gimap.features.assistant.domain import COMPARED_STANDARDS, SUPPORTED_STANDARDS
    from src.gimap.features.assistant.domain.calibration_files import standard_from_name
    from src.gimap.features.assistant.domain.notes import calibrants_in_notes
    from tools import gimap_agent

    assert set(SUPPORTED_STANDARDS) == set(STANDARDS) and COMPARED_STANDARDS == AUTO_STANDARDS
    assert standard_from_name("Au_powder_calib.tif") == "au" and standard_from_name("Au_on_Si_0p3deg.tif") is None
    assert standard_from_name("NIST_SRM640d_12keV.tif") == "si" and standard_from_name("srm_676a.cbf") == "al2o3"
    assert calibrants_in_notes("Calibrated with Si powder (NIST SRM 640d).") == ["si"]
    assert calibrants_in_notes("P3HT on Si, AgBH for the distance") == ["agbh"]  # Si is the substrate
    assert calibrants_in_notes("corundum standard, 12 keV") == ["al2o3"] and calibrants_in_notes("Au particles") == []
    choices = next(action.choices for action in gimap_agent.parser()._subparsers._group_actions[0].choices["auto"]._actions
                   if action.dest == "standard")
    assert tuple(choices) == SUPPORTED_STANDARDS
