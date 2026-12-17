"""Units declared by later blocks of an exported text curve."""
import pytest

from src.gimap.shared.curve_units import q_header
from src.gimap.features.fitting.infrastructure.adapters.local_files import LocalCurveRepository
from src.gimap.features.fitting.application import LoadCurve, LoadCurveRequest
from src.gimap.features.compare.application.sources import ConflictingQUnit
from src.gimap.features.compare.infrastructure.files import TextCurveReader


def split_file(path):
    with path.open("w", encoding="utf-8") as stream:
        print("# columns: q (1/A) I sigma", file=stream)
        for i in range(2401):
            if i == 1720:
                print("# columns: q (1/nm) I sigma", file=stream)
            q = .13 + (2.1 - .13) * i / 2400
            print(q / 10 if i < 1720 else q, 5 + 2 / q, 1, file=stream)
    return path


def test_repeated_header_past_preview_blocks_fit_predict_and_comparison(tmp_path):
    path = split_file(tmp_path / "joined.dat")
    files = LocalCurveRepository()
    # The ten-row layout preview is deliberately bounded. Actual reads must check all blocks.
    assert len(files.inspect_table(path).sample_rows) == 10
    with pytest.raises(ValueError, match="1722"):
        files.stated_q_unit(path)
    loaded = LoadCurve(files).execute(LoadCurveRequest(path, "nm"))
    assert loaded.value is None and "1722" in loaded.error.message
    with pytest.raises(ConflictingQUnit):
        TextCurveReader().read(path)


@pytest.mark.parametrize("header", [
    "# columns: q (1/nm) I sigma", "# q_nm^-1 I", "q (nm⁻¹),I", "q(nm-1) I",
    "% q [1/nm] intensity", "// q in 1/nm", "# GIMaP Analyze fit input (q in 1/nm)",
])
def test_check_new_block_only_when_followed_by_numbers(header):
    block = ["# columns: q (1/A) I", ".01 5", ".02 4", header]
    assert q_header(iter(block))[1] == "angstrom"
    with pytest.raises(ValueError, match="4"):
        q_header(iter(block + ["", "# later scan", "0.3 4"]))


def test_keep_repeated_units_and_ignore_metadata_and_other_columns():
    lines = ["q_A^-1,q_nm^-1,I", "0.01,0.1,50", "# source: note_nm-1",
             "# original export used q in 1/nm", "# columns: q (Å⁻¹),q_nm^-1,I", "0.02,0.2,46"]
    assert q_header(lines) == ("q_A^-1", "angstrom")
    with pytest.raises(ValueError):
        q_header([".1 3", "# columns: q (1/A) I", ".2 4"])


def test_unit_error_names_the_block_in_both_languages(tmp_path):
    from src.gimap.app.presentation.i18n import apply_language, current_language
    from tests.test_release3_curve_units import _pages, _dispose

    single, series = _pages()
    original = current_language()
    try:
        path = split_file(tmp_path / "scans.dat")
        for code, line in (("zh", "第 1722 行"), ("en", "Line 1722")):
            apply_language(code, [single])
            assert not single.open_curve(path)
            assert single.session.curve is None
            assert line in single.status_label.text()
            assert "Å⁻¹ → nm⁻¹" in single.status_label.text()
    finally:
        apply_language(original, [single])
        _dispose(series, single)


@pytest.mark.parametrize("ext,sep", [("dat"," "), ("csv",","), ("txt","\t"), ("txt",";")])
def test_named_uncertainty_before_intensity_used_everywhere(tmp_path, ext, sep):
    import numpy as np
    from src.gimap.features.fitting.application.curve_sources import sources_from_table

    file = tmp_path / ("curve." + ext)
    rows = ["# columns: " + sep.join(("q (1/nm)", "sigma", "I"))]
    rows.extend(sep.join(map(str, (n, n / 10, n * 10))) for n in range(1, 21))
    file.write_text("\n".join(rows), encoding="utf-8")
    files = LocalCurveRepository()
    preview = files.inspect_table(file)
    assert preview.suggested_layout == "single"
    source, = sources_from_table(preview, "single")
    assert source.columns.intensity == 2 and source.columns.sigma == 1
    for p in (file, source.token):
        curve = files.load(LoadCurveRequest(p, "nm"))
        np.testing.assert_array_equal(curve.intensity, np.arange(1, 21)*10)
        np.testing.assert_allclose(curve.error, np.arange(1, 21)/10)
        assert curve.observation["curve_source"]["columns"]["intensity"] == 2
    q, intensity, _ = TextCurveReader().read(file)
    np.testing.assert_allclose(q, np.arange(1, 21)/10)
    np.testing.assert_array_equal(intensity, np.arange(1, 21)*10)
    rows.insert(14, "# columns: " + sep.join(("q (1/nm)", "I", "sigma")))
    file.write_text("\n".join(rows), encoding="utf-8")
    for p in (file, source.token):
        with pytest.raises(ValueError, match="order"):
            files.load(LoadCurveRequest(p, "nm"))
    with pytest.raises(ValueError, match="intensity column"):
        TextCurveReader().read(file)


def test_one_missing_named_intensity_cannot_be_filled_from_sigma(tmp_path):
    import numpy as np
    file = tmp_path / "synthetic.csv"
    file.write_text("q (1/A),sigma,I\n0.1,1,11\n0.2,2,\n0.3,,33\n0.4,4,44\n", encoding="utf-8")
    _, intensity, _ = TextCurveReader().read(file)
    np.testing.assert_allclose(intensity, [11, np.nan, 33, 44])
    curve = LocalCurveRepository().load(LoadCurveRequest(file, "angstrom"))
    np.testing.assert_array_equal(curve.intensity, [11, 44])
    np.testing.assert_array_equal(curve.error, [1, 4])


def test_direct_open_of_two_named_intensities_does_not_invent_error_bars(tmp_path):
    file = tmp_path / "synthetic.dat"
    file.write_text("# q (1/nm) I1 I2\n0.1 11 15\n0.2 12 16\n0.3 13 17\n", encoding="utf-8")
    curve = LocalCurveRepository().load(LoadCurveRequest(file, "nm"))
    assert curve.error is None
    assert curve.observation["curve_source"]["columns"]["intensity"] == 1
    with pytest.raises(ValueError, match="intensity column"):
        TextCurveReader().read(file)
