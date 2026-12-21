"""The automatic analysis fits the most prominent candidate peaks only (12 by default).

When the cap cut the list, Results says how many of how many were fitted under the peak table, and Fit the N Most
Prominent runs the analysis again with a larger cap, which the next runs keep. The cap was visible only in Details,
in the words of the command line (a blind walkthrough on the public P08 frame).
"""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QLabel, QPushButton


def _report(truncated: bool) -> dict:
    return {"ok": True, "procedure": "transmission", "frame": "/data/film_0001.tif", "needs_attention": [],
            "rings": [], "decisions": [], "transmission": None,
            "peak_search": {"status": "ok", "candidates": 111 if truncated else 9, "max_peaks": 12,
                            "truncated": truncated},
            "peaks": [{"q": 1.0 + k / 10, "d_A": 6.0, "fwhm": 0.012, "snr": 40.0, "flags": [], "caveat": ""}
                      for k in range(3)],
            "geometry": {"source": "setup.poni", "distance_mm": 200.0, "wavelength_A": 1.0}}


def test_results_say_the_cap_and_fit_more_asks_for_twice_as_many() -> None:
    from src.gimap.features.assistant.presentation.guided_results import GuidedResultsPanel

    panel = GuidedResultsPanel(lambda: None)
    asked = []
    panel.morePeaksRequested.connect(asked.append)
    try:
        panel.show_report(_report(True))
        line = panel.findChild(QLabel, "guidedPeaksCapped")
        assert line is not None and line.text().startswith("The 12 most prominent of 111 candidate peaks were fitted")
        button = panel.findChild(QPushButton, "guidedMorePeaks")
        assert button.text() == "Fit the 24 Most Prominent"
        button.click()
        assert asked == [24]
        panel.show_report(_report(False))  # every candidate fitted: nothing to say
        assert panel.findChild(QLabel, "guidedPeaksCapped") is None
        assert panel.findChild(QPushButton, "guidedMorePeaks") is None
    finally:
        panel._dispose()


def test_the_cap_asked_for_goes_into_the_runs_options() -> None:
    from src.gimap.features.assistant.application.giwaxs_decisions import MORE_PEAKS
    from src.gimap.features.assistant.presentation.guided_analysis import GuidedAnalysis

    assert MORE_PEAKS.startswith("Fit More Peaks under the peak table of Results")
    analysis = GuidedAnalysis.__new__(GuidedAnalysis)
    runs = []
    analysis._busy = lambda: False
    analysis.run = lambda: runs.append(analysis.peak_cap)
    analysis._fit_more_peaks(24)
    assert runs == [24] and analysis.peak_cap == 24
