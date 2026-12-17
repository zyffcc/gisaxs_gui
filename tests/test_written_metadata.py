"""A frame GIMaP saved (Format Converter, Batch Export) reads back with the values it was written with."""

import numpy as np
import pytest

from src.gimap.shared.detector_io import load_detector_image
from src.gimap.shared.detector_io.written_metadata import FROM, restore_written
from src.gimap.shared.detector_io.writing import write_frame

# made-up values of a measurement, as a reader would have found them in the source file
RECORD = {"detector_name": "Example 1M", "pixel_size_x_m": 75e-6, "pixel_size_y_m": 75e-6, "energy_kev": 12.0,
          "wavelength_angstrom": None, "distance_m": None, "exposure_time_s": 0.5, "format": "source-format",
          "stored_dtype": "int32", "frame_index": 7, "transformations": ["flipped"]}


@pytest.mark.parametrize("fmt, suffix", [("hdf5", "h5"), ("tiff", "tif"), ("edf", "edf"), ("cbf", "cbf")])
def test_a_converted_frame_keeps_its_detector_pixel_size_energy_and_exposure(tmp_path, fmt, suffix):
    data = np.arange(40 * 30, dtype=np.int32).reshape(40, 30)
    path = write_frame(tmp_path / f"frame.{suffix}", data, fmt, RECORD)
    image = load_detector_image(path)
    assert image.detector_name == "Example 1M"
    assert image.pixel_size_x_m == pytest.approx(75e-6) and image.pixel_size_y_m == pytest.approx(75e-6)
    assert image.energy_kev == pytest.approx(12.0)
    assert image.wavelength_angstrom == pytest.approx(12.398419843320026 / 12.0)
    assert image.metadata["exposure_time_s"] == 0.5 and image.metadata["exposure_source"] == FROM
    assert image.metadata["restored_metadata"]["from"] == FROM
    # what describes the source file is not taken for this file's own
    assert image.metadata.get("frame_index", 0) == 0 and image.metadata.get("format") != "source-format"
    assert "flipped" not in image.metadata.get("transformations", [])
    np.testing.assert_array_equal(image.data, data)


def test_the_files_own_values_win_and_a_shape_guess_gives_way():
    metadata = {"detector_name": "Header", "pixel_size_x_m": 172e-6, "pixel_size_y_m": 172e-6,
                "pixel_size_source": "frame shape", "energy_kev": 8.0, "exposure_time_s": None}
    keys = restore_written(metadata, '{"detector_name": "Old", "pixel_size_x_m": 7.5e-5, "pixel_size_y_m": 7.5e-5,'
                                     ' "energy_kev": 12.0, "exposure_time_s": 2}')
    assert metadata["detector_name"] == "Header" and metadata["energy_kev"] == 8.0
    assert metadata["pixel_size_x_m"] == 7.5e-5 and "pixel_size_source" not in metadata
    assert metadata["exposure_time_s"] == 2.0
    assert keys == ["pixel_size_x_m", "pixel_size_y_m", "exposure_time_s"]


@pytest.mark.parametrize("text", ["", "not json", "[1, 2]", '{"energy_kev": -1, "exposure_time_s": "1 s"}',
                                  '{"energy_kev": NaN}', None, b"\xff\xfe"])
def test_nothing_comes_back_from_text_that_is_not_a_record_of_valid_values(text):
    metadata = {"energy_kev": None, "exposure_time_s": None}
    assert restore_written(metadata, text) == []
    assert metadata == {"energy_kev": None, "exposure_time_s": None}


def test_a_saved_sum_takes_its_exposure_from_the_sum_record_only():
    metadata = {"exposure_time_s": None}
    restore_written(metadata, '{"exposure_time_s": 1.0, "gimap_raw_sum": {"schema": 1}}')
    assert metadata["exposure_time_s"] is None
    shape_guess = {"pixel_size_x_m": None, "pixel_size_y_m": None}
    restore_written(shape_guess, '{"pixel_size_x_m": 1.72e-4, "pixel_size_y_m": 1.72e-4, '
                                 '"pixel_size_source": "frame shape"}')
    assert shape_guess["pixel_size_source"] == "frame shape"  # still a guess to check
