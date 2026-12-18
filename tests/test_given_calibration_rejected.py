"""A calibration the person gave that was made for another detector is named in the report, also when the search
that follows stops on an unverified calibration found one folder up."""

from __future__ import annotations

import shutil
from pathlib import Path

from tests.test_user_round2_agent import GALAXI, XEUSS_PONI, _run


def test_a_given_calibration_of_another_detector_is_named_when_the_search_stops_on_an_unverified_one(
        tmp_path: Path) -> None:
    from src.gimap.shared.geometry.poni import UNVERIFIED_RINGS

    folder = tmp_path / "beamtime" / "data"
    folder.mkdir(parents=True)
    frame = Path(shutil.copy(GALAXI / "galaxi_data.tif", folder / "galaxi_data.tif"))
    unverified = f"# {UNVERIFIED_RINGS}\n" + (GALAXI / "galaxi_bornagain.poni").read_text(encoding="utf-8")
    (tmp_path / "beamtime" / "standard.poni").write_text(unverified, encoding="utf-8")  # one folder up: searched
    report = _run(frame, tmp_path / "out", calibration=str(XEUSS_PONI))
    whys = " ".join(item["why"] for item in report["needs_attention"])
    assert "does not match this frame" in whys and "Pilatus300k" in whys
    assert "Unverified calibration" in whys  # (and why the run stopped)
