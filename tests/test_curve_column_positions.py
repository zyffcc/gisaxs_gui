"""Which columns of a text curve are q, I and σ when its header does not name them all (synthetic files).

A name that says nothing does not drop σ; a sentence above the data is no header; names known in their places are read
by place; a table that cannot be read by place is to be chosen, not guessed."""

from pathlib import Path

import numpy as np
import pytest

from src.gimap.features.fitting.application.curve_sources import by_position, sources_from_table, unnamed_roles
from src.gimap.features.fitting.application.models import COLUMNS_TO_CHOOSE, LoadCurveRequest
from src.gimap.features.fitting.infrastructure.adapters.curve_columns import curve_columns
from src.gimap.features.fitting.infrastructure.adapters.curve_tables import inspect_curve_table
from src.gimap.features.fitting.infrastructure.adapters.local_files import LocalCurveRepository

Q = np.round(np.linspace(0.1, 2.0, 20), 4)
I = np.round(100.0 / (1.0 + 10 * Q ** 2), 4)
SIGMA = np.round(np.sqrt(I) / 10, 4)


def _rows(*columns, separator=" ") -> str:
    return "".join(separator.join(f"{value:g}" for value in row) + "\n" for row in zip(*columns))


def _write(tmp_path: Path, name: str, header: str, body: str) -> Path:
    path = tmp_path / name
    path.write_text(header + body, encoding="utf-8")
    return path


def _load(path: Path):
    return LocalCurveRepository().load(LoadCurveRequest(path, "angstrom", keep_missing_sigma=True))


@pytest.mark.parametrize("header", ["q I sig\n", "# q I e\n", "q (1/A)  I  sd\n", "X Y Z\n"])
def test_a_third_column_with_a_name_that_says_nothing_is_still_sigma(tmp_path, header):
    path = _write(tmp_path, "curve.dat", header, _rows(Q, I, SIGMA))
    data = _load(path)
    np.testing.assert_allclose(data.intensity, I)
    np.testing.assert_allclose(data.error, SIGMA)  # as before the names were read: not left out


def test_a_sentence_above_the_data_is_no_header(tmp_path):
    for sentence in ("# I measured q from 0.1 to 2\n", "# Intensity I vs q, background subtracted\n"):
        path = _write(tmp_path, "notes.dat", sentence, _rows(Q, I, SIGMA))
        assert not inspect_curve_table(path).has_header
        data = _load(path)  # by place, as a file without a header
        np.testing.assert_allclose(data.q, Q)
        np.testing.assert_allclose(data.intensity, I)
        np.testing.assert_allclose(data.error, SIGMA)


def test_two_unnamed_columns_are_q_and_intensity(tmp_path):
    for name, separator in (("xy.dat", "\t"), ("xy.csv", ",")):
        path = _write(tmp_path, name, separator.join(("X", "Y")) + "\n", _rows(Q, I, separator=separator))
        preview = inspect_curve_table(path)
        assert unnamed_roles(preview) and by_position(preview)
        data = _load(path)
        np.testing.assert_allclose(data.q, Q)
        np.testing.assert_allclose(data.intensity, I)
        assert data.error is None


@pytest.mark.parametrize("third", [-SIGMA, I * 5])  # negative, or larger than I: not like σ
def test_a_third_column_that_is_not_like_sigma_is_to_be_chosen(tmp_path, third):
    path = _write(tmp_path, "odd.dat", "X Y Z\n", _rows(Q, I, third))
    assert not by_position(inspect_curve_table(path))
    with pytest.raises(ValueError, match="choose them"):
        curve_columns(path)
    assert COLUMNS_TO_CHOOSE.startswith("The header")


def test_more_than_three_unnamed_columns_are_to_be_chosen(tmp_path):
    path = _write(tmp_path, "wide.dat", "A B C D\n", _rows(Q, I, SIGMA, np.full(Q.size, 5.0)))
    with pytest.raises(ValueError, match="choose them"):
        curve_columns(path)


def test_names_that_move_a_column_are_read_by_name_only_when_all_are_known(tmp_path):
    named = _write(tmp_path, "swapped.dat", "q sigma I\n", _rows(Q, SIGMA, I))
    data = _load(named)
    np.testing.assert_allclose(data.intensity, I)
    np.testing.assert_allclose(data.error, SIGMA)
    words = _write(tmp_path, "words.dat", "# I vs q\n", _rows(Q, I, SIGMA))
    with pytest.raises(ValueError, match="choose them"):  # not q from the third column on a guess
        curve_columns(words)


def test_the_import_preview_reads_unnamed_columns_by_place(tmp_path):
    path = _write(tmp_path, "curve.dat", "# q I e\n", _rows(Q, I, SIGMA))
    preview = inspect_curve_table(path)
    assert unnamed_roles(preview) and by_position(preview)
    (source,) = sources_from_table(preview, "single")
    assert (source.columns.q, source.columns.intensity, source.columns.sigma) == (0, 1, 2)
    data = _load(Path(source.token))
    np.testing.assert_allclose(data.error, SIGMA)
