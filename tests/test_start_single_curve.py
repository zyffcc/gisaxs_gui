"""An independent single curve from Start goes to a free Single analysis page."""

import time
from threading import get_ident

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from src.gimap.features.fitting.presentation.curve_import import CurveImportDialog
from tests.test_project import _window


def _until(ready):
    end = time.monotonic() + 15
    while not ready() and time.monotonic() < end:
        QApplication.processEvents()
        time.sleep(.005)
    assert ready()


@pytest.mark.parametrize("header,scale", [("q (1/A) sigma I", 10), ("q sigma I", 1)])
def test_start_confirm_single_reads_off_thread_and_preserves_choice(monkeypatch, tmp_path, header, scale):
    path = tmp_path / "sphere.dat"
    q = np.linspace(.01, .20, 91)
    np.savetxt(path, np.column_stack((q, .01 * q, 200 * q)), header=header)
    w = _window()
    ws = w.components.fitting_workspace
    single = ws.fit_page
    threads = []
    read = ws.view_model.read_series_curve

    def load(request):
        threads.append(get_ident())
        return read(request)

    def confirm(d):
        _until(lambda: d._complete)
        if scale == 1:
            d.q_unit_combo.setCurrentIndex(d.q_unit_combo.findData("nm^-1"))
        assert d.import_button.text() == "Open in Single analysis"
        d.accept()
        _until(lambda: d._disposed or not d._reading)
        assert d.single_curve is not None, d.error_details.toPlainText()
        return d.result()

    monkeypatch.setattr(ws.view_model, "read_series_curve", load)
    monkeypatch.setattr(CurveImportDialog, "exec_", confirm)
    try:
        assert w.components._start_curve_selection([str(path)])
        assert threads and get_ident() not in threads
        assert w.components.current_page_key() == "fitting"
        assert ws.context_stack.currentWidget() is single
        curve = single.session.curve
        np.testing.assert_allclose(curve.q, scale * q)
        np.testing.assert_allclose(curve.sigma, .01 * q)
        np.testing.assert_allclose(curve.intensity, 200 * q)
        assert curve.columns["intensity"] == 2 and curve.columns["sigma"] == 1
        assert not single.session.result and not single.session.solutions
        assert not ws.series_page.paths
        state = single.project_state()
        assert not single.apply_project_state(state)
        np.testing.assert_allclose(single.session.curve.q, scale * q)
    finally:
        w.close()


@pytest.mark.parametrize("case", ["shared", "skip", "sequence", "occupied", "cancel", "late_error"])
def test_open_from_start_preserves_other_choices(monkeypatch, tmp_path, case):
    path = tmp_path / "curve.dat"
    path.write_text("# q[nm^-1] I sigma\n" + "0.12 5 1\n0.19 6 1\n0.2 7 1\n" * 6, encoding="utf-8")
    paths = [str(path)]
    if case == "shared":
        path.write_text(path.read_text(encoding="utf-8").replace("I sigma", "I1 I2"), encoding="utf-8")
    if case == "skip":
        bad = tmp_path / "broken.dat"
        bad.write_text("invalid", encoding="utf-8")
        paths.append(str(bad))
    w = _window()
    ws = w.components.fitting_workspace
    batch = []
    if case == "occupied":
        assert ws.fit_page.open_curve(path)
    original = ws.fit_page.session.curve

    def confirm(d):
        _until(lambda: d._complete)
        if case == "skip":
            d.skip_failed.setChecked(True)
        elif case == "sequence":
            d.mode_combo.setCurrentIndex(1)
        elif case == "cancel":
            d.accept()
            d.reject()
            return d.result()
        elif case == "late_error":
            path.unlink()
            d.accept()
            _until(lambda: not d._reading)
            assert not d._disposed and d.error_details.toPlainText()
            d.reject()
            return d.result()
        assert d.import_button.text() != "Open in Single analysis"
        d.accept()
        return d.result()

    monkeypatch.setattr(CurveImportDialog, "exec_", confirm)
    monkeypatch.setattr(ws.series_page, "open_imported_sources",
                        lambda sources, **kw: batch.append((sources, kw)) or True)
    try:
        opened = w.components._start_curve_selection(paths)
        assert ws.fit_page.session.curve is original
        if case in {"cancel", "late_error"}:
            assert not opened and not batch
        else:
            assert opened and len(batch) == 1
            assert len(batch[0][0]) == (2 if case == "shared" else 1)
            assert batch[0][1]["independent"] == (case != "sequence")
    finally:
        w.close()


def test_cancel_full_read_then_open_other_sample(monkeypatch, tmp_path):
    from threading import Event
    from PyQt5 import sip

    a, b = [tmp_path / name for name in ("first.dat", "next.dat")]
    for n, path in enumerate([a, b], 1):
        q = np.linspace(.1, 1., 50)
        np.savetxt(path, np.column_stack((q, n * q, .01 * q)), header="q[nm^-1] I sigma")
    w = _window()
    ws = w.components.fitting_workspace
    entered, release, completed = Event(), Event(), Event()
    read = ws.view_model.read_series_curve
    workers = []

    def delayed(request):
        if not entered.is_set():
            entered.set()
            assert release.wait(10)
            try:
                return read(request)
            finally:
                completed.set()
        return read(request)

    def choose(d):
        _until(lambda: d._complete)
        d.accept()
        if not workers:
            workers.append(d.tasks)
            _until(entered.is_set)
            assert not d.import_button.isEnabled()
            d.reject()
        else:
            _until(lambda: d._disposed)
        return d.result()

    monkeypatch.setattr(ws.view_model, "read_series_curve", delayed)
    monkeypatch.setattr(CurveImportDialog, "exec_", choose)
    try:
        assert not w.components._start_curve_selection([str(a)])
        assert w.components._start_curve_selection([str(b)])
        curve = ws.fit_page.session.curve
        np.testing.assert_allclose(curve.intensity, 2 * q)
        release.set()
        _until(completed.is_set)
        _until(lambda: sip.isdeleted(workers[0]) or not workers[0].is_busy())
        assert ws.fit_page.session.curve is curve
    finally:
        release.set()
        w.close()
