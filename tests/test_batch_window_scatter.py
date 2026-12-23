"""A window fit in every frame of a batch whose points scatter about it far more than their σ in some frames
(χ²ᵣ above 10: a peak moved to the edge of a fixed window, a background that is not straight) is said, with the
frames, in the end line and the README, not only in each frame's note."""

from __future__ import annotations

from src.gimap.features.analyze.application.batch_report import number_ranges, scattered_frames
from src.gimap.features.analyze.presentation.batch_texts import _window_end_text


def _frames():
    chi2 = [1.1, 3.2, 12.0, 25.0, 40.0, 2.0, 191.0]
    frames = [{"frame": f"f{index}", "number": index, "state": "ok", "chi2": value, "peaks": [], "seen": {}}
              for index, value in enumerate(chi2, start=1)]
    frames.append({"frame": "f8", "number": 8, "state": "failed", "reason": "no curve", "chi2": None})
    return frames


def test_frames_with_a_reduced_chi2_above_ten_are_named_in_the_end_line_and_the_readme() -> None:
    assert number_ranges([7, 3, 4, 5, 1]) == "1, 3–5, 7"
    found = scattered_frames(_frames())
    assert found == {"k": 4, "n": 7, "frames": "3–5, 7", "limit": 10.0, "top": 191.0, "gisaxs": False}
    text = _window_end_text(_frames())
    assert "in 4 frame(s) (3–5, 7; χ²ᵣ up to 191) the peak and the straight background do not follow" in text
    assert scattered_frames([frame for frame in _frames() if (frame["chi2"] or 0) < 10]) is None
    labels = [dict(frame, number=None) for frame in _frames()]
    assert scattered_frames(labels)["frames"] == "f3, f4, f5, f7"
