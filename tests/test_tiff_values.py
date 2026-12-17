"""TIFF frames: the missing-pixel code of unsigned 32-bit frames, and which samples a written TIFF holds."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.gimap.features.analyze.domain.validity import valid_pixels
from src.gimap.shared.detector_io import load_detector_image, output_frame, write_frame
from src.gimap.shared.detector_io.output_values import FLOAT64_TIFF, FLOAT64_WHOLE_TIFF, UINT32_WHOLE_TIFF


def _uint32_tiff(path: Path, data: np.ndarray) -> Path:
    Image.fromarray(data.astype(np.uint32).view(np.int32), mode="I").save(path)
    with Image.open(path) as image:  # Pillow writes mode I as signed: mark the samples as unsigned
        assert image.tag_v2.get(258) == (32,)
    from fabio.tifimage import TifImage

    TifImage(data=data.astype(np.uint32), header={}).write(str(path))
    return path


def test_a_uint32_tiff_reads_large_counts_and_leaves_out_its_0xffffffff_pixels(tmp_path):
    raw = np.full((6, 8), 10, dtype=np.uint32)
    raw[1, 2] = 3_000_000_000  # above 2^31: a count, not a gap code
    raw[4, :] = np.iinfo(np.uint32).max  # a gap row coded as 0xFFFFFFFF
    image = load_detector_image(_uint32_tiff(tmp_path / "frame_00001.tif", raw))

    assert image.metadata["stored_dtype"] == "uint32"
    assert image.metadata["sentinel_pixels"] == 8
    assert image.data[1, 2] == 3_000_000_000
    assert np.all(np.isnan(image.data[4])) and np.all(image.mask[4])
    valid = valid_pixels(image.data, image.mask)
    assert valid.sum() == raw.size - 8 and valid[1, 2]
    assert float(np.sum(image.data[valid])) == 3_000_000_000 + 10 * (raw.size - 9)


def test_a_uint32_tiff_without_the_code_keeps_four_byte_values(tmp_path):
    raw = np.arange(48, dtype=np.uint32).reshape(6, 8)
    image = load_detector_image(_uint32_tiff(tmp_path / "frame_00002.tif", raw))
    assert image.metadata["sentinel_pixels"] == 0 and image.data.dtype == np.float32
    assert not image.mask.any()


def test_the_largest_value_of_a_16_bit_tiff_is_a_saturated_count_not_a_missing_pixel(tmp_path):
    raw = np.full((4, 5), 100, dtype=np.uint16)
    raw[2, 3] = np.iinfo(np.uint16).max
    path = tmp_path / "frame_00003.tif"
    Image.fromarray(raw).save(path)
    image = load_detector_image(path)
    assert image.data[2, 3] == 65535 and not image.mask[2, 3] and "sentinel_pixels" not in image.metadata


def test_a_signed_32_bit_tiff_keeps_its_negative_gap_codes(tmp_path):
    raw = np.full((4, 5), 7, dtype=np.int32)
    raw[0, 0], raw[1, 1] = -1, -2
    path = tmp_path / "frame_00004.tif"
    Image.fromarray(raw, mode="I").save(path)
    image = load_detector_image(path)
    valid = valid_pixels(image.data, image.mask)
    assert not valid[0, 0] and not valid[1, 1] and valid.sum() == raw.size - 2


def test_a_double_frame_is_written_to_tiff_as_32_bit_float_and_the_rounding_is_recorded(tmp_path):
    values = np.full((3, 4), np.pi)
    values[0, 0] = np.nan
    frame = output_frame(values, "tiff", stored_dtype="float64")
    assert frame.data.dtype == np.float32 and frame.record["written_dtype"] == "float32"
    assert frame.record["values_rounded_to_float32"] == values.size - 1
    path = write_frame(tmp_path / "double.tif", frame.data, "tiff", {"pixel_values": frame.record},
                       invalid=frame.invalid)
    back = load_detector_image(path)
    assert back.metadata["stored_dtype"] == "float32" and np.isnan(back.data[0, 0])
    assert np.allclose(back.data[1:], np.float32(np.pi))


def test_values_beyond_the_32_bit_float_range_are_written_as_a_64_bit_float_tiff(tmp_path):
    values = np.array([[1.5, 2.0e39], [-3.25, np.nan]])
    frame = output_frame(values, "tiff", stored_dtype="float64")
    assert frame.data.dtype == np.float64 and frame.record["tiff_sample"] == FLOAT64_TIFF
    path = write_frame(tmp_path / "huge.tif", frame.data, "tiff", {"pixel_values": frame.record})
    back = load_detector_image(path)
    assert back.metadata["stored_dtype"] == "float64"
    assert back.data[0, 1] == 2.0e39 and back.data[1, 0] == -3.25 and np.isnan(back.data[1, 1])


def test_an_integer_sum_beyond_32_bits_is_written_exactly_as_a_64_bit_float_tiff(tmp_path):
    # Two uint32 frames of 2.5e9 counts each: the sum needs more than 32 bits; 64-bit float holds it exactly.
    summed = np.full((3, 3), 5.0e9)
    summed[0, 0] = 5.0e9 + 1
    invalid = np.zeros((3, 3), dtype=bool)
    invalid[2, 2] = True
    frame = output_frame(summed, "tiff", invalid=invalid, stored_dtype="uint32")
    assert frame.data.dtype == np.float64 and frame.record["tiff_sample"] == FLOAT64_WHOLE_TIFF
    back = load_detector_image(write_frame(tmp_path / "sum.tif", frame.data, "tiff", invalid=frame.invalid))
    valid = valid_pixels(back.data, back.mask)
    assert back.data[0, 0] == 5_000_000_001 and back.data[0, 1] == 5_000_000_000
    assert not valid[2, 2] and valid.sum() == 8


def test_a_floating_point_sum_of_whole_counts_above_2_24_reads_back_unchanged(tmp_path):
    summed = np.full((4, 5), 2.0**24 + 1)  # a float32 sample would read 2^24
    summed[1, 2] = 7.0
    summed[3, 4] = np.nan  # no data
    frame = output_frame(summed, "tiff", stored_dtype="float64")
    assert frame.data.dtype == np.uint32 and frame.record["tiff_sample"] == UINT32_WHOLE_TIFF
    assert frame.record["written_dtype"] == "uint32" and "values_rounded_to_float32" not in frame.record
    back = load_detector_image(write_frame(tmp_path / "sum.tif", frame.data, "tiff", invalid=frame.invalid))
    valid = valid_pixels(back.data, back.mask)
    assert back.metadata["stored_dtype"] == "uint32" and back.data[0, 0] == 2**24 + 1 and back.data[1, 2] == 7
    assert not valid[3, 4] and valid.sum() == summed.size - 1
    # Written directly, the float frame keeps 64-bit samples rather than rounding the counts.
    direct = load_detector_image(write_frame(tmp_path / "direct.tif", summed, "tiff"))
    assert direct.metadata["stored_dtype"] == "float64" and direct.data[0, 0] == 2**24 + 1


def test_whole_numbers_in_a_floating_point_frame_keep_their_negative_data(tmp_path):
    small = np.array([[-3.0, 4.0], [5.0, 6.0]])
    frame = output_frame(small, "tiff", stored_dtype="float32")
    assert frame.data.dtype == np.float32  # a negative integer would read back as a gap code
    large = np.array([[-3.0, 2.0**24 + 1], [5.0, np.nan]])
    frame = output_frame(large, "tiff", stored_dtype="float64")
    assert frame.data.dtype == np.float64 and frame.record["tiff_sample"] == FLOAT64_WHOLE_TIFF
    back = load_detector_image(write_frame(tmp_path / "dark.tif", frame.data, "tiff"))
    valid = valid_pixels(back.data, back.mask, negatives_valid=True)
    assert back.data[0, 0] == -3 and back.data[0, 1] == 2**24 + 1 and valid[0, 0] and not valid[1, 1]


def test_a_float_type_the_person_chose_is_not_turned_into_integers():
    values = np.array([[1.0, 2.0], [3.0, np.nan]])
    frame = output_frame(values, "tiff", stored_dtype="float64", chosen_dtype="float32")
    assert frame.data.dtype == np.float32 and "tiff_sample" not in frame.record


def test_an_unsigned_32_bit_sum_that_fits_is_written_as_uint32_with_the_missing_code(tmp_path):
    summed = np.full((3, 3), 3.0e9)
    invalid = np.zeros((3, 3), dtype=bool)
    invalid[0, 1] = True
    frame = output_frame(summed, "tiff", invalid=invalid, stored_dtype="uint32")
    assert frame.data.dtype == np.uint32 and frame.data[0, 1] == np.iinfo(np.uint32).max
    back = load_detector_image(write_frame(tmp_path / "sum32.tif", frame.data, "tiff", invalid=frame.invalid))
    assert back.metadata["stored_dtype"] == "uint32" and back.metadata["sentinel_pixels"] == 1
    assert back.data[0, 0] == 3_000_000_000 and back.mask[0, 1]
