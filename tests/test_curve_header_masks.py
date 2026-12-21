"""The ``#`` lines above a curve's columns say what was masked (Physics and Methods 14.3): the user mask's pixels and
share and each edit in short, so a table read without its JSON record still says which pixels were left out."""

from __future__ import annotations

from src.gimap.features.analyze.application.export_record import mask_lines, provenance_lines


def test_the_header_names_each_mask_edit_and_the_bad_pixels() -> None:
    record = {"frame_shape": [400, 500], "drawn_mask_pixels": 10000,
              "corrections": {"mask_path": "/masks/stop.edf", "mask_shapes": [
                  {"kind": "polygon", "origin": "beam_stop"}, {"kind": "polygon", "origin": "edge_shadow"},
                  {"kind": "q_annulus", "points": [[0.02, 0.01]]}, {"kind": "above", "value": 1e6},
                  {"kind": "below", "value": 0.2, "relative": True}, {"kind": "rectangle"}, {"kind": "circle"},
                  {"kind": "rectangle", "mode": "include"}]},
              "bad_pixels_left_out": {"hot": 3, "dead": 1}}
    assert mask_lines(record) == [
        "user mask: 10000 px (5 % of the detector): mask image stop.edf; beam stop traced in the frame; shadow at the "
        "detector edge traced in the frame; |q| 0.01-0.02 A^-1; above 1e+06; below 0.2 x median; 2 drawn regions; "
        "1 drawn region restored",
        "bad pixels left out: 3 hot, 1 dead, 0 in defective lines"]
    assert mask_lines(record)[0] in provenance_lines(record, "Analyze")


def test_no_mask_and_no_bad_pixels_give_no_line() -> None:
    assert mask_lines({"frame_shape": [10, 10], "corrections": {"mask_shapes": []}}) == []


def test_a_clear_a_traced_only_mask_and_a_missing_frame_shape() -> None:
    """Edits before a Clear (the mask image too) are gone; a mask of traced shadows alone is not called a user
    mask; without the frame's shape the share is left out rather than computed on one pixel."""
    stop = {"kind": "polygon", "origin": "beam_stop"}
    record = {"frame_shape": [100, 100], "drawn_mask_pixels": 500,
              "corrections": {"mask_path": "/masks/old.edf", "mask_shapes": [{"kind": "circle"}, {"kind": "clear"},
                                                                             stop]}}
    assert mask_lines(record) == ["mask traced in the frame: 500 px (5 % of the detector): beam stop traced in the "
                                  "frame"]
    record.pop("frame_shape")
    assert mask_lines(record) == ["mask traced in the frame: 500 px: beam stop traced in the frame"]
    record["corrections"]["mask_shapes"].append({"kind": "image", "path": "/masks/gaps.edf"})  # an image as an edit
    assert mask_lines(record) == ["user mask: 500 px: beam stop traced in the frame; mask image gaps.edf"]
    record["drawn_mask_pixels"] = 0  # the mask leaves nothing out
    assert mask_lines(record) == []
