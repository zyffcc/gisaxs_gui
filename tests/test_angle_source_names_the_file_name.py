"""Review ▸ αi: an angle read from the frame's file name is said to come from the file name, not the image header."""


def test_a_nominal_angle_from_the_file_name_is_labelled_file_name() -> None:
    from src.gimap.features.assistant.presentation.guided_angle import nominal

    from_name = {"reference_deg": 0.08, "reference_source": "file name film_ai0.080_0002.tif: ai0.080"}
    assert nominal(from_name) == (0.08, "File name")
    summed = {"reference_deg": 0.08, "reference_source": "all summed file names (0.08°)"}
    assert nominal(summed)[1] == "File name"
    assert nominal({"reference_deg": 0.1, "reference_source": "the image header"})[1] == "Image header"
    assert nominal({"reference_deg": 0.1, "reference_source": "the notes"})[1] == "Notes"
