"""Fit Peaks in a Window ▸ Save Table…: the table says where its curve was cut (the χ and q range of a region or
sector, and whether the two sides of the surface normal are folded onto |χ|) and, before the window and the model,
the frame's inputs with their SHA-256 and its geometry, as every curve export does. Synthetic records only."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.gimap.features.analyze.application.peak_window_table import write_window_table
from src.gimap.features.analyze.application.peak_window_provenance import cut_line, cut_of, frame_lines


def test_the_cut_line_says_the_range_and_the_folding() -> None:
    folded = cut_of({"cut_region": "ring", "chi_deg": (40.0, 50.0), "both_sides": True, "q": (0.95, 1.05),
                     "x_label": "q"})
    assert folded == {"cut_region": "ring", "chi_deg": [40.0, 50.0], "both_sides": True, "q": [0.95, 1.05]}
    assert cut_line(folded) == ("cut: region ring; |chi| 40 to 50 deg, both sides of the surface normal folded onto "
                                "|chi|, chi 0 = normal; q 0.95 to 1.05 1/A")
    one_side = cut_of({"chi_deg": (-50.0, -40.0), "both_sides": False})
    assert cut_line(one_side) == "cut: chi -50 to -40 deg on one side of the surface normal, chi 0 = normal"
    assert cut_line({"sector": "full"}) == "cut: the full ring"
    assert cut_of({"cut_region": "ring"}) is None and cut_of(None) is None


class _Writer:
    def __init__(self) -> None:
        self.comments, self.record = [], None

    def write_table(self, path, comments, columns, rows):
        self.comments = list(comments)
        return Path(path)

    def write_record(self, path, record):
        self.record = record


def test_the_frame_lines_come_after_the_source_and_the_record_keeps_the_frame(monkeypatch) -> None:
    from src.gimap.features.analyze.application import peak_window_table as peak_window

    frame = {"input_sha256": [{"file": "film.tif", "sha256": "0" * 64}], "frame": "1 of 1",
             "geometry": {"distance_m": 0.2, "beam_center_x_px": 10.0, "beam_center_y_px": 20.0,
                          "wavelength_angstrom": 1.0, "incidence_deg": 0.2}}
    lines = frame_lines(frame)
    assert lines[0] == "input: film.tif sha256 " + "0" * 64 and lines[1].startswith("frame: ")
    assert lines[2].startswith("geometry: distance 200.0000 mm") and frame_lines(None) == []
    said = ["head", "software", "source: film.tif", "window: q = 1 to 2 1/A", "model: …"]
    result = SimpleNamespace(record=lambda: {"peaks": []})
    monkeypatch.setattr(peak_window, "table_comments", lambda _result: said)
    monkeypatch.setattr(peak_window, "table_columns", lambda _result: ["q (1/A)"])
    monkeypatch.setattr(peak_window, "table_rows", lambda _result: [])
    writer = _Writer()
    write_window_table(writer, result, Path("film_radial_peaks.csv"), frame)
    assert writer.comments[:3] == said[:3] and writer.comments[3:3 + len(lines)] == lines
    assert writer.comments[3 + len(lines):-1] == said[3:]
    assert writer.comments[-1] == "record with the settings: film_radial_peaks.json"
    assert writer.record == {"peaks": [], "frame_record": frame}
    write_window_table(writer, result, Path("film_radial_peaks.csv"))
    assert writer.comments == [*said, "record with the settings: film_radial_peaks.json"]
    assert writer.record == {"peaks": []}
